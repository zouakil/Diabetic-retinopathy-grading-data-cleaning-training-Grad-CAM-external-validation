"""
prepare_v4.py - Data preparation for v4: EyePACS 2015 as extra training data, Messidor-2
as a fresh external test set, and a cross-dataset duplicate check.

PURPOSE
    1. preprocess EyePACS (88,702 graded images) and Messidor-2 (1,748 images) with
       exactly the v3 preprocessing (src.preprocess.preprocess, mask=True)
    2. split EyePACS 90 / 5 / 5 into train / val / test, GROUPED BY PATIENT (both eyes of
       a patient stay together) and stratified by the patient's worst grade
    3. look for the same eye across datasets (EyePACS vs APTOS, IDRiD, Messidor-2) with
       the v3 method (ImageNet embeddings -> SIFT + RANSAC inliers >= 20)
    4. store a 64x64 field-of-view mask per image, used to design the fixed crop

SEALED TEST
    Messidor-2 grades are NOT read here. They are read only by the final evaluation,
    after the v4 protocol (docs/PROTOCOL_v4.md) is committed and every choice is made.

INPUTS (Kaggle paths are passed on the command line)
    --eyepacs   folder with "resized train 15/", "resized test 15/" and labels/*.csv
                (Kaggle dataset benjaminwarner/resized-2015-2019-blindness-detection-images)
    --messidor  folder with the Messidor-2 images (*.png, *.JPG)
    --aptos     data/processed_512_masked (v3), --idrid its masked folder + labels.csv

OUTPUTS (--out)
    eyepacs_512/<image>.jpg, messidor2_512/<image>.jpg   JPEG quality 95, re-read after write
    eyepacs_split.csv    image, patient, eye, diagnosis, split, fov_area
    messidor2_files.csv  image, fov_area (no grades)
    fov64.npz            packed 64x64 FOV masks per dataset (for the crop design)
    cross_dataset_pairs.csv   verified same-eye pairs across datasets
    prep_summary.json
"""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import timm
from sklearn.model_selection import StratifiedGroupKFold

from src.find_near_duplicates import MIN_INLIERS, count_inliers, sift_features
from src.preprocess import preprocess

JPEG_Q = 95
EMB_SIZE = 256
TOP_K = 5             # EyePACS neighbours verified per APTOS / IDRiD / Messidor-2 image
COS_CANDIDATE = 0.93  # same cut-off as v3
MAX_CAND = 20         # at most this many candidates per query image


def _process_one(job):
    """Read, preprocess, write as JPEG, re-read. Returns (name, fov_area, packed 64x64 FOV)."""
    src, dst = job
    img = cv2.imread(str(src))
    if img is None:
        return Path(dst).stem, -1.0, None
    out = preprocess(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), mask=True)
    if not Path(dst).exists():
        cv2.imwrite(str(dst), cv2.cvtColor(out, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, JPEG_Q])
        assert cv2.imread(str(dst)) is not None, f"write failed: {dst}"
    fov = (out > 0).any(2)
    small = cv2.resize(fov.astype(np.uint8), (64, 64), interpolation=cv2.INTER_AREA) > 0
    return Path(dst).stem, float(fov.mean()), np.packbits(small)


def process(jobs, workers):
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(_process_one, jobs, chunksize=64))
    names = [r[0] for r in res]
    area = {r[0]: r[1] for r in res}
    fov = np.stack([r[2] if r[2] is not None else np.zeros(512, np.uint8) for r in res])
    return names, area, fov


def eyepacs_split(labels, seed=42):
    """90 / 5 / 5 by patient, stratified by the patient's worst grade."""
    df = labels.copy()
    df["patient"] = df.image.str.rsplit("_", n=1).str[0]
    df["eye"] = df.image.str.rsplit("_", n=1).str[1]
    worst = df.groupby("patient").diagnosis.transform("max")
    df["split"] = "train"
    idx = np.arange(len(df))
    test_fold = next(StratifiedGroupKFold(20, shuffle=True, random_state=seed)
                     .split(idx, worst, df.patient))[1]
    df.loc[df.index[test_fold], "split"] = "test"
    rest = df.index[df.split == "train"]
    val_fold = next(StratifiedGroupKFold(19, shuffle=True, random_state=seed)
                    .split(rest, worst[rest], df.patient[rest]))[1]
    df.loc[rest[val_fold], "split"] = "val"
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        assert not set(df.patient[df.split == a]) & set(df.patient[df.split == b]), (a, b)
    return df


def embed(paths, batch=64):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m = timm.create_model("efficientnet_b0", pretrained=True, num_classes=0).to(device).eval()
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    out = []
    with torch.no_grad():
        for s in range(0, len(paths), batch):
            x = np.stack([cv2.resize(cv2.imread(str(p))[..., ::-1], (EMB_SIZE, EMB_SIZE))
                          for p in paths[s:s + batch]])
            x = torch.from_numpy(x).to(device).permute(0, 3, 1, 2).float() / 255
            out.append(torch.nn.functional.normalize(m((x - mean) / std), dim=1).cpu())
    return torch.cat(out).numpy()


_SIFT = None


def _sift(path):
    """v3 features (src.find_near_duplicates.sift_features), the inlier cut-off is calibrated on them."""
    global _SIFT
    _SIFT = _SIFT or cv2.SIFT_create(nfeatures=1500)
    return sift_features(path, _SIFT)


def _verify(pair):
    a, b = pair
    return count_inliers(_sift(a), _sift(b))


def _verify_query(job):
    """All candidates of one query image: its SIFT features are computed once."""
    q, others = job
    fq = _sift(q)
    return [count_inliers(fq, _sift(o)) for o in others]


def cross_check(query, base, workers):
    """query/base: DataFrames with columns dataset, image, path. Returns verified pairs."""
    print(f"embedding {len(query)} query and {len(base)} base images", flush=True)
    eq, eb = embed(list(query.path)), embed(list(base.path))
    qd, bd = query.dataset.to_numpy(), base.dataset.to_numpy()
    cand = []
    for s in range(0, len(eq), 1024):
        sim = eq[s:s + 1024] @ eb.T
        for i in range(sim.shape[0]):
            row = np.where(bd != qd[s + i], sim[i], -1.0)   # other datasets only
            order = np.argsort(-row)[:MAX_CAND]
            keep = [j for r, j in enumerate(order) if r < TOP_K or row[j] >= COS_CANDIDATE]
            cand += [(s + i, int(j)) for j in keep]
    by_query = {}
    for i, j in cand:
        by_query.setdefault(i, []).append(j)
    order = sorted(by_query)
    jobs = [(query.path.iloc[i], [base.path.iloc[j] for j in by_query[i]]) for i in order]
    print(f"verifying {len(cand)} candidate pairs for {len(order)} query images", flush=True)
    res = {}
    with ProcessPoolExecutor(workers) as ex:
        for n, (i, r) in enumerate(zip(order, ex.map(_verify_query, jobs, chunksize=8))):
            res[i] = r
            if n % 500 == 0:
                print(f"  verified {n}/{len(order)} query images", flush=True)
    cand = [(i, j) for i in order for j in by_query[i]]
    inl = [res[i][k] for i in order for k in range(len(by_query[i]))]
    rows = [{"dataset_a": query.dataset.iloc[i], "image_a": query.image.iloc[i],
             "dataset_b": base.dataset.iloc[j], "image_b": base.image.iloc[j],
             "cosine": float(eq[i] @ eb[j]), "inliers": n} for (i, j), n in zip(cand, inl)]
    allp = pd.DataFrame(rows)
    return allp, allp[allp.inliers >= MIN_INLIERS]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--eyepacs", type=Path, required=True)
    ap.add_argument("--messidor", type=Path, required=True)
    ap.add_argument("--aptos", type=Path, required=True)
    ap.add_argument("--idrid", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--limit", type=int, default=0, help="debug: only the first N EyePACS images")
    a = ap.parse_args(argv)
    for d in ["eyepacs_512", "messidor2_512"]:
        (a.out / d).mkdir(parents=True, exist_ok=True)

    # ---- EyePACS: labels, files, preprocessing
    tr = pd.read_csv(a.eyepacs / "labels" / "trainLabels15.csv").assign(source="train15")
    te = pd.read_csv(a.eyepacs / "labels" / "testLabels15.csv").assign(source="test15")
    lab = pd.concat([tr, te[["image", "level", "source"]]]).rename(columns={"level": "diagnosis"})
    folder = {"train15": a.eyepacs / "resized train 15", "test15": a.eyepacs / "resized test 15"}
    lab["src"] = [folder[s] / f"{i}.jpg" for s, i in zip(lab.source, lab.image)]
    missing = int((~lab.src.map(Path.exists)).sum())
    lab = lab[lab.src.map(Path.exists)].reset_index(drop=True)
    if a.limit:
        lab = lab.iloc[:a.limit]
    names, area, fov_e = process([(s, a.out / "eyepacs_512" / f"{i}.jpg")
                                  for s, i in zip(lab.src, lab.image)], a.workers)
    lab["fov_area"] = lab.image.map(area)
    unreadable = int((lab.fov_area < 0).sum())
    lab = lab[lab.fov_area >= 0]
    split = eyepacs_split(lab[["image", "diagnosis", "source", "fov_area"]])
    split.to_csv(a.out / "eyepacs_split.csv", index=False)

    # ---- Messidor-2: images only, grades stay sealed
    mfiles = sorted(p for p in a.messidor.rglob("*") if p.suffix.lower() in (".png", ".jpg", ".tif"))
    mnames, marea, fov_m = process([(p, a.out / "messidor2_512" / f"{p.stem}.jpg") for p in mfiles],
                                   a.workers)
    pd.DataFrame({"image": [p.name for p in mfiles], "stem": mnames,
                  "fov_area": [marea[n] for n in mnames]}).to_csv(a.out / "messidor2_files.csv",
                                                                   index=False)

    # ---- APTOS FOV masks (for the crop design)
    apt = sorted(a.aptos.glob("*.png"))
    fov_a = np.stack([np.packbits(cv2.resize((cv2.imread(str(p)) > 0).any(2).astype(np.uint8),
                                             (64, 64), interpolation=cv2.INTER_AREA) > 0) for p in apt])
    np.savez_compressed(a.out / "fov64.npz", eyepacs=fov_e, eyepacs_names=np.array(names),
                        messidor2=fov_m, aptos=fov_a, aptos_names=np.array([p.stem for p in apt]))

    # ---- cross-dataset same-eye check
    ilab = pd.read_csv(a.idrid / "labels.csv")
    query = pd.concat([
        pd.DataFrame({"dataset": "aptos", "image": [p.stem for p in apt], "path": apt}),
        pd.DataFrame({"dataset": "idrid", "image": ilab.id_code,
                      "path": [a.idrid / "processed_512_masked" / f"{c}.png" for c in ilab.id_code]}),
        pd.DataFrame({"dataset": "messidor2", "image": mnames,
                      "path": [a.out / "messidor2_512" / f"{n}.jpg" for n in mnames]}),
    ], ignore_index=True)
    base = pd.concat([pd.DataFrame({"dataset": "eyepacs", "image": split.image,
                                    "path": [a.out / "eyepacs_512" / f"{i}.jpg" for i in split.image]}),
                      query], ignore_index=True)
    allp, pairs = cross_check(query, base, a.workers)
    pairs.to_csv(a.out / "cross_dataset_pairs.csv", index=False)
    allp.to_csv(a.out / "cross_dataset_candidates.csv", index=False)

    summary = {
        "eyepacs_labelled": int(len(tr) + len(te)), "eyepacs_missing_files": missing,
        "eyepacs_unreadable": unreadable, "eyepacs_used": int(len(split)),
        "eyepacs_split": split.groupby("split").agg(images=("image", "size"),
                                                    patients=("patient", "nunique")).to_dict("index"),
        "eyepacs_grades": split.diagnosis.value_counts().sort_index().to_dict(),
        "eyepacs_tiny_fov(<0.2)": int((split.fov_area < 0.2).sum()),
        "messidor2_images": len(mfiles),
        "cross_candidates_checked": int(len(allp)),
        "cross_pairs_verified": pairs.groupby(["dataset_a", "dataset_b"]).size()
                                     .rename("pairs").reset_index().to_dict("records"),
    }
    (a.out / "prep_summary.json").write_text(json.dumps(summary, indent=1, default=int))
    print(json.dumps(summary, indent=1, default=int))


if __name__ == "__main__":
    main()
