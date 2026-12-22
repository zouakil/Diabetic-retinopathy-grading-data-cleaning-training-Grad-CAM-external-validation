"""
evaluate_v4.py - Final v4 decision and evaluation, run ONCE (docs/PROTOCOL_v4.md).

ORDER
    1. selection on validation only: winner or ensemble, grade cut-offs, referable
       threshold; written to selection_v4.json BEFORE any test image is read
    2. internal tests: APTOS test (comparison with v3), EyePACS test
    3. IDRiD 516 and 103 (secondary, not zero-shot)
    4. Messidor-2 (primary, sealed until here): metrics, the pre-specified rule
    5. background stress test (APTOS val and Messidor-2), v4 and v3
    Every test metric has a bootstrap 95 % CI; v4 vs v3 are compared on the same images.

INPUTS
    --models   folder with v4_*_best.pth, *_config.json, *_val_probs_*.npy, fixed_shape.json,
               v4_tables/val_*.csv (output of src/train_v4.py)
    --root     aptos/, eyepacs_512/, messidor2_512/, idrid/processed_512_masked/, idrid/labels.csv,
               prep/eyepacs_split.csv, prep/messidor2_files.csv, splits_v3/
    --v3       v3 weights (v3_ce_strong_best.pth), for the paired comparison
    --messidor-grades   messidor_data.csv (Krause et al. 2018)
OUTPUT
    --out/final_v4.json, selection_v4.json, probs_v4_<set>.npy, probs_v3_<set>.npy
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from scipy.stats import binomtest
from sklearn.metrics import cohen_kappa_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset

from src.dataset import get_transforms
from src.model import create_model
from src.train_v4 import DARK, V4Dataset, load_fixed, predict, shape_mask, transforms

KEEP = {"referable AUC": 0.95, "sensitivity": 0.85, "QWK": 0.80}
RETRAIN = {"referable AUC": 0.90, "sensitivity": 0.75, "QWK": 0.70}
ENSEMBLE_MARGIN = CUTOFF_MARGIN = 0.005
TARGET_SENS = 0.90
N_BOOT = 2000


# ------------------------------------------------------------------ decisions on validation
def grades(p, cut):
    return p.argmax(1) if cut is None else np.digitize(p @ np.arange(5), cut)


def score(probs, ys, cut=None):
    return float(np.mean([cohen_kappa_score(y, grades(p, cut), weights="quadratic")
                          for p, y in zip(probs, ys)]))


def fit_cutoffs(probs, ys, rounds=3):
    cut = np.array([0.5, 1.5, 2.5, 3.5])
    for _ in range(rounds):
        for k in range(4):
            lo = cut[k - 1] + 0.05 if k else 0.05
            hi = cut[k + 1] - 0.05 if k < 3 else 3.95
            grid = np.arange(lo, hi + 1e-9, 0.02)
            vals = [score(probs, ys, np.r_[cut[:k], g, cut[k + 1:]]) for g in grid]
            cut[k] = grid[int(np.argmax(vals))]
    return cut


def choose_threshold(p_ref, is_ref, target=TARGET_SENS):
    for t in np.round(np.arange(0.95, 0.0, -0.01), 2):
        if ((p_ref >= t) & is_ref).sum() / is_ref.sum() >= target:
            return float(t)
    return 0.01


# ------------------------------------------------------------------ metrics
def point(p, y, cut, thr):
    g, pr, isr = grades(p, cut), p[:, 2:].sum(1), y >= 2
    f = pr >= thr
    return {"QWK": cohen_kappa_score(y, g, weights="quadratic"), "accuracy": float((g == y).mean()),
            "referable AUC": roc_auc_score(isr, pr),
            "sensitivity": float((f & isr).sum() / isr.sum()),
            "specificity": float((~f & ~isr).sum() / (~isr).sum())}


def boot(p4, y, cut4, thr4, p3=None, thr3=0.5, seed=0):
    """Point estimates + 95 % CI for v4, and for v4 - v3 if p3 is given (paired)."""
    rng = np.random.default_rng(seed)
    a = point(p4, y, cut4, thr4)
    b = point(p3, y, None, thr3) if p3 is not None else None
    bs4, bsd = [], []
    for _ in range(N_BOOT):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i] >= 2)) < 2:
            continue
        m4 = point(p4[i], y[i], cut4, thr4); bs4.append(m4)
        if b is not None:
            m3 = point(p3[i], y[i], None, thr3); bsd.append({k: m4[k] - m3[k] for k in m4})
    def ci(rows, k):
        if not rows:
            return [None, None]
        return [round(float(np.quantile([r[k] for r in rows], q)), 4) for q in (0.025, 0.975)]
    out = {"n": int(len(y)), "v4": {k: {"value": round(v, 4), "ci95": ci(bs4, k)} for k, v in a.items()}}
    if b is not None:
        out["v3"] = {k: round(v, 4) for k, v in b.items()}
        out["v4 - v3"] = {k: {"value": round(a[k] - b[k], 4), "ci95": ci(bsd, k)} for k in a}
        c4 = (p4[:, 2:].sum(1) >= thr4) == (y >= 2)
        c3 = (p3[:, 2:].sum(1) >= thr3) == (y >= 2)
        n43, n34 = int((c4 & ~c3).sum()), int((~c4 & c3).sum())
        out["mcnemar referable"] = {"only v4 right": n43, "only v3 right": n34,
                                    "p": float(binomtest(n43, n43 + n34).pvalue) if n43 + n34 else 1.0}
    return out


def rule(m):
    v = {"referable AUC": m["referable AUC"]["value"], "sensitivity": m["sensitivity"]["value"],
         "QWK": m["QWK"]["value"]}
    if all(v[k] >= KEEP[k] for k in KEEP):
        return "KEEP", v
    if any(v[k] < RETRAIN[k] for k in RETRAIN):
        return "RETRAIN", v
    return "INCONCLUSIVE", v


# ------------------------------------------------------------------ v3 inputs
class V3Dataset(Dataset):
    """v3 inputs: the masked image as stored, no fixed crop (exactly how v3 was evaluated)."""

    def __init__(self, files, root, fill=None):
        self.files, self.root, self.fill, self.t = list(files), Path(root), fill, get_transforms(False)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        img = cv2.cvtColor(cv2.imread(str(self.root / self.files[i])), cv2.COLOR_BGR2RGB)
        if self.fill is not None:
            img = apply_fill(img, img.max(2) <= DARK, self.fill, i)
        return self.t(img), 0


class FilledV4(V4Dataset):
    def __init__(self, df, root, fixed, fill):
        super().__init__(df, root, fixed, transforms(False))
        self.fill = fill

    def __getitem__(self, i):
        img = load_fixed(cv2.imread(str(self.root / self.df.file.iloc[i])), self.fixed)
        img = apply_fill(img, (img == 0).all(2), self.fill, i)
        return self.transform(img), 0


def apply_fill(img, outside, fill, i):
    img = img.copy()
    if fill == "noise":
        rng = np.random.default_rng(i)
        img[outside] = rng.integers(0, 256, (int(outside.sum()), 3), dtype=np.uint8)
    else:
        img[outside] = fill
    return img


def loader(ds):
    return DataLoader(ds, 32, shuffle=False, num_workers=4, pin_memory=torch.cuda.is_available())


# ------------------------------------------------------------------ main
def main(argv=None):
    ap = argparse.ArgumentParser()
    for k in ["models", "root", "v3", "messidor_grades", "out"]:
        ap.add_argument(f"--{k.replace('_', '-')}", type=Path, required=True)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    assert not (a.out / "final_v4.json").exists(), "final evaluation already run: it runs once"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---- 1. decisions on validation only
    shape = json.loads((a.models / "fixed_shape.json").read_text())
    fixed = shape_mask(512, shape["h"], shape["w"])
    vt = {k: pd.read_csv(a.models / "v4_tables" / f"val_{k}.csv") for k in ["aptos", "eyepacs"]}
    yv = [vt["aptos"].diagnosis.to_numpy(), vt["eyepacs"].diagnosis.to_numpy()]
    cands = sorted(p.name[:-len("_config.json")] for p in a.models.glob("v4_*_config.json"))
    vp = {c: [np.load(a.models / f"{c}_val_probs_{k}.npy") for k in ["aptos", "eyepacs"]] for c in cands}
    single = {c: score(vp[c], yv) for c in cands}
    best = max(single, key=single.get)
    members = [best]
    if len(cands) > 1:
        ens = [np.mean([vp[c][j] for c in cands], 0) for j in range(2)]
        if score(ens, yv) >= single[best] + ENSEMBLE_MARGIN:
            members = cands
    pv = [np.mean([vp[c][j] for c in members], 0) for j in range(2)]
    base = score(pv, yv)
    cut = fit_cutoffs(pv, yv)
    use_cut = score(pv, yv, cut) >= base + CUTOFF_MARGIN
    cut = cut if use_cut else None
    pool_p, pool_y = np.concatenate(pv), np.concatenate(yv)
    thr = choose_threshold(pool_p[:, 2:].sum(1), pool_y >= 2)
    selection = {"candidates_val_score": single, "ensemble_val_score": score(ens, yv) if len(cands) > 1 else None,
                 "members": members, "val_score_argmax": base,
                 "cutoffs": None if cut is None else [round(float(c), 2) for c in cut],
                 "val_score_final": score(pv, yv, cut), "referable_threshold": thr, "fixed_shape": shape}
    (a.out / "selection_v4.json").write_text(json.dumps(selection, indent=1))
    print("SELECTION (validation only):", json.dumps(selection), flush=True)

    models = []
    for c in members:
        cfg = json.loads((a.models / f"{c}_config.json").read_text())
        m = create_model(cfg["arch"], num_classes=5, pretrained=False)
        m.load_state_dict(torch.load(a.models / f"{c}_best.pth", map_location=device))
        models.append(m.to(device).eval())
    v3 = create_model("efficientnet_b0", num_classes=5, pretrained=False)
    v3.load_state_dict(torch.load(a.v3, map_location=device)); v3.to(device).eval()

    def p4(df, fill=None):
        ds = V4Dataset(df, a.root, fixed, transforms(False)) if fill is None else FilledV4(df, a.root, fixed, fill)
        return np.mean([predict(m, loader(ds), device) for m in models], 0)

    def p3(files, fill=None):
        return predict(v3, loader(V3Dataset(files, a.root, fill)), device, tta=False)

    # ---- 2-4. test sets (Messidor-2 last)
    ap_test = pd.read_csv(a.root / "splits_v3" / "test.csv")
    ep = pd.read_csv(a.root / "prep" / "eyepacs_split.csv")
    ep_kept = set(pd.read_csv(a.models / "v4_tables" / "val_eyepacs.csv").file)  # sanity only
    il = pd.read_csv(a.root / "idrid" / "labels.csv")
    sets = {
        "APTOS test": pd.DataFrame({"file": "aptos/" + ap_test.id_code + ".png", "diagnosis": ap_test.diagnosis}),
        "EyePACS test": pd.DataFrame({"file": "eyepacs_512/" + ep[ep.split == "test"].image + ".jpg",
                                      "diagnosis": ep[ep.split == "test"].diagnosis}),
        "IDRiD all": pd.DataFrame({"file": "idrid/processed_512_masked/" + il.id_code + ".png",
                                   "diagnosis": il.diagnosis, "part": il.split}),
    }
    assert not ep_kept & set(sets["EyePACS test"].file)
    results, probs = {}, {}
    for name, df in sets.items():
        df = df.reset_index(drop=True)
        probs[name] = (p4(df), p3(df.file))
        results[name] = boot(probs[name][0], df.diagnosis.to_numpy(), cut, thr, probs[name][1])
        print(name, json.dumps(results[name]["v4"]), flush=True)
    idr = sets["IDRiD all"].reset_index(drop=True)
    t = (idr.part == "test").to_numpy()
    results["IDRiD test 103"] = boot(probs["IDRiD all"][0][t], idr.diagnosis.to_numpy()[t], cut, thr,
                                     probs["IDRiD all"][1][t])

    g = pd.read_csv(a.messidor_grades)
    g = g[g.adjudicated_gradable == 1]
    mf = pd.read_csv(a.root / "prep" / "messidor2_files.csv").merge(g, left_on="image", right_on="image_id")
    mes = pd.DataFrame({"file": "messidor2_512/" + mf.stem + ".jpg",
                        "diagnosis": mf.adjudicated_dr_grade.astype(int)})
    probs["Messidor-2"] = (p4(mes), p3(mes.file))
    results["Messidor-2"] = boot(probs["Messidor-2"][0], mes.diagnosis.to_numpy(), cut, thr, probs["Messidor-2"][1])
    decision, vals = rule(results["Messidor-2"]["v4"])
    results["rule (Messidor-2)"] = {"decision": decision, "values": vals, "KEEP": KEEP, "RETRAIN": RETRAIN}
    print("Messidor-2", json.dumps(results["Messidor-2"]["v4"]), "| RULE:", decision, flush=True)

    # ---- 5. background stress test
    val_ap = vt["aptos"]
    stress = {}
    for set_name, df in [("APTOS val", val_ap), ("Messidor-2", mes)]:
        y = df.diagnosis.to_numpy()
        b4 = p4(df) if set_name == "APTOS val" else probs["Messidor-2"][0]
        b3 = p3(df.file) if set_name == "APTOS val" else probs["Messidor-2"][1]
        for fill in [128, 200, "noise"]:
            for ver, base_p, f_p, t_ in [("v4", b4, p4(df, fill), thr), ("v3", b3, p3(df.file, fill), 0.5)]:
                a_, b_ = base_p[:, 2:].sum(1) >= t_, f_p[:, 2:].sum(1) >= t_
                isr = y >= 2
                nm, nc = int((isr & a_ & ~b_).sum()), int((isr & ~a_ & b_).sum())
                cc = cut if ver == "v4" else None
                stress[f"{set_name} | {fill} | {ver}"] = {
                    "QWK black": round(cohen_kappa_score(y, grades(base_p, cc), weights="quadratic"), 4),
                    "QWK filled": round(cohen_kappa_score(y, grades(f_p, cc), weights="quadratic"), 4),
                    "grade changes": int((grades(f_p, cc) != grades(base_p, cc)).sum()),
                    "newly missed": nm, "newly caught": nc,
                    "p": float(binomtest(nm, nm + nc).pvalue) if nm + nc else 1.0}
                print(set_name, fill, ver, stress[f"{set_name} | {fill} | {ver}"], flush=True)
    v4s = [v for k, v in stress.items() if k.endswith("v4")]
    stress["success (v4)"] = all(v["p"] >= 0.05 and abs(v["QWK filled"] - v["QWK black"]) < 0.01 for v in v4s)
    results["background stress test"] = stress

    for k, (q4, q3) in probs.items():
        tag = k.replace(" ", "_")
        np.save(a.out / f"probs_v4_{tag}.npy", q4); np.save(a.out / f"probs_v3_{tag}.npy", q3)
    (a.out / "final_v4.json").write_text(json.dumps({"selection": selection, **results}, indent=1))
    print("done; rule:", decision, "| background test success:", stress["success (v4)"])


if __name__ == "__main__":
    main()
