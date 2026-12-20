"""
find_near_duplicates.py - Find images of the SAME EYE and group them, so that a
split can never put two photos of one eye on different sides.

WHY THIS STEP EXISTS
    src/clean_data.py only removes EXACT duplicates (identical pixels). APTOS also
    contains the same eye photographed again (shifted, zoomed, re-exposed) and the
    same photo re-encoded at another resolution. APTOS has no patient ids, so a
    plain stratified split puts such pairs on both sides of train/validation. The
    model then "recognises" a validation eye it has already seen with its label,
    which inflates validation scores. This is patient-level leakage.

METHOD (two stages, no labels are used, so the grouping itself cannot leak)
    1. Candidates: ImageNet-pretrained EfficientNet-B0 embeddings (NOT our trained
       model), cosine similarity. A pair is a candidate if one image is among the
       other's TOP_K nearest neighbours, or if cosine >= COS_CANDIDATE.
    2. Verification: SIFT keypoints on the green-ish gray image + CLAHE, ratio test,
       then RANSAC similarity transform. Two photos of the same eye share the vessel
       tree, so they give many geometrically consistent matches; two different eyes
       give almost none (median 2). A pair is "same eye" if inliers >= MIN_INLIERS.
       Visual review of the pairs on both sides of the threshold: >= 40 inliers were
       always the same eye; 21-40 nearly always; 12-19 were mostly DIFFERENT eyes
       (often left vs right) and chained unrelated healthy eyes into a 33-image
       group, hence the threshold of 20. A few false links are harmless for leakage
       (two unrelated images just land in the same set); missed links are not.
    3. Groups: connected components (union-find) over the verified pairs. Every
       image gets a group id; singletons are their own group.

INPUTS
    data/clean.csv              from src/clean_data.py
    data/processed_512/*.png    from src/preprocess.py

OUTPUTS
    data/near_dup_pairs.csv     every verified pair: ids, inliers, cosine, grades
    data/eye_groups.csv         id_code, diagnosis, group (used by src/make_split.py)

LIMITATIONS
    - Recall depends on the candidate stage; a same-eye pair that is not among the
      TOP_K neighbours is missed. Raising TOP_K from 40 to 100 added only 7 pairs
      with >= 20 inliers, so recall is close to saturation at 100.
    - The left and right eye of one patient are NOT grouped (different images).
      Patient-level grouping is impossible without patient ids.

USAGE (from the project root, with the virtual environment active)
    python -m src.find_near_duplicates
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import timm
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

TOP_K = 100           # nearest neighbours per image sent to verification
COS_CANDIDATE = 0.93  # any pair above this cosine is also verified
MIN_INLIERS = 20      # RANSAC inliers needed to call two images the same eye


def embed(codes, img_dir, batch=64, size=256):
    """L2-normalised ImageNet EfficientNet-B0 features, one row per image."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    m = timm.create_model("efficientnet_b0", pretrained=True, num_classes=0).to(device).eval()
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    out = []
    with torch.no_grad():
        for s in tqdm(range(0, len(codes), batch), desc="embeddings"):
            imgs = [cv2.resize(cv2.imread(str(img_dir / f"{c}.png"))[..., ::-1], (size, size))
                    for c in codes[s:s + batch]]
            x = torch.from_numpy(np.stack(imgs)).to(device).permute(0, 3, 1, 2).float() / 255
            out.append(torch.nn.functional.normalize(m((x - mean) / std), dim=1).cpu())
    return torch.cat(out).numpy()


def sift_features(path, sift):
    """Keypoint positions and descriptors inside the retina (border eroded away)."""
    g = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    g = cv2.createCLAHE(3.0, (8, 8)).apply(g)
    mask = cv2.erode((g > 15).astype(np.uint8) * 255, np.ones((15, 15), np.uint8))
    kp, desc = sift.detectAndCompute(g, mask)
    return np.float32([k.pt for k in kp]), desc


def count_inliers(fa, fb):
    """RANSAC inliers of a similarity transform between two images' SIFT matches."""
    (pa, da), (pb, db) = fa, fb
    if da is None or db is None or len(da) < 8 or len(db) < 8:
        return 0
    matches = cv2.BFMatcher(cv2.NORM_L2).knnMatch(da, db, k=2)
    good = [m[0] for m in matches if len(m) == 2 and m[0].distance < 0.75 * m[1].distance]
    if len(good) < 8:
        return 0
    a = pa[[g.queryIdx for g in good]]
    b = pb[[g.trainIdx for g in good]]
    _, mask = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=5.0)
    return int(mask.sum()) if mask is not None else 0


def connected_groups(n, pairs):
    """Union-find: group index for each of n items given a list of (i, j) links."""
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j in pairs:
        parent[find(i)] = find(j)
    roots = [find(i) for i in range(n)]
    remap = {r: k for k, r in enumerate(dict.fromkeys(roots))}
    return np.array([remap[r] for r in roots])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=DATA / "clean.csv", type=Path)
    ap.add_argument("--img-dir", default=DATA / "processed_512", type=Path)
    ap.add_argument("--top-k", default=TOP_K, type=int)
    ap.add_argument("--min-inliers", default=MIN_INLIERS, type=int)
    ap.add_argument("--regroup", action="store_true",
                    help="skip detection; re-apply --min-inliers to data/near_dup_pairs.csv")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    codes = df["id_code"].tolist()

    if args.regroup:
        pairs = pd.read_csv(DATA / "near_dup_pairs.csv")
        pairs = pairs[pairs.inliers >= args.min_inliers]
        pairs.to_csv(DATA / "near_dup_pairs.csv", index=False)
        pos = {c: k for k, c in enumerate(codes)}
        a, b = pairs.id_a.map(pos).values, pairs.id_b.map(pos).values
        df["group"] = connected_groups(len(df), zip(a, b))
        df.to_csv(DATA / "eye_groups.csv", index=False)
        summarize(df, pairs)
        return

    # 1. Candidate pairs from embeddings
    emb = embed(codes, args.img_dir)
    sim = emb @ emb.T
    np.fill_diagonal(sim, -1)
    nn_idx = np.argsort(-sim, axis=1)[:, :args.top_k]
    cand = {(min(a, b), max(a, b)) for a in range(len(codes)) for b in nn_idx[a]}
    i, j = np.where(np.triu(sim >= COS_CANDIDATE))
    cand |= set(zip(i.tolist(), j.tolist()))
    cand = sorted(cand)
    print(f"Candidate pairs: {len(cand)}")

    # 2. Geometric verification
    sift = cv2.SIFT_create(nfeatures=1500)
    with ThreadPoolExecutor(8) as ex:
        feats = list(tqdm(ex.map(lambda c: sift_features(args.img_dir / f"{c}.png", sift), codes),
                          total=len(codes), desc="SIFT"))
    with ThreadPoolExecutor(8) as ex:
        inl = np.array(list(tqdm(ex.map(lambda p: count_inliers(feats[p[0]], feats[p[1]]), cand),
                                 total=len(cand), desc="verify")))

    cand = np.array(cand)
    keep = inl >= args.min_inliers
    a, b = cand[keep, 0], cand[keep, 1]
    y = df["diagnosis"].values
    pairs = pd.DataFrame({"id_a": df.id_code.values[a], "id_b": df.id_code.values[b],
                          "inliers": inl[keep], "cosine": sim[a, b].round(4),
                          "grade_a": y[a], "grade_b": y[b]}).sort_values("inliers", ascending=False)
    pairs.to_csv(DATA / "near_dup_pairs.csv", index=False)

    # 3. Groups
    df["group"] = connected_groups(len(df), zip(a, b))
    df.to_csv(DATA / "eye_groups.csv", index=False)

    summarize(df, pairs)
    print(f"Inlier histogram of ALL candidates (threshold {args.min_inliers}):")
    print(np.histogram(inl, bins=[0, 5, 10, 12, 15, 20, 30, 40, 60, 100, 10**6])[0])


def summarize(df, pairs):
    sizes = df.groupby("group").size()
    n_lab = df.groupby("group")["diagnosis"].nunique()
    print("\n=== Near-duplicate summary ===")
    print("Verified same-eye pairs:        ", len(pairs))
    print("Pairs whose grades disagree:    ", int((pairs.grade_a != pairs.grade_b).sum()))
    print("Images in a multi-image group:  ", int(sizes[sizes > 1].sum()))
    print("Multi-image groups:             ", int((sizes > 1).sum()), "| largest:", int(sizes.max()))
    print("Groups with conflicting grades: ", int((n_lab > 1).sum()))


if __name__ == "__main__":
    main()
