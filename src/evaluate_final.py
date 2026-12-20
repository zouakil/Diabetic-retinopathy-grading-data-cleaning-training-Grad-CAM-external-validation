"""
evaluate_final.py - The ONE final evaluation of a trained v3 model.

ORDER OF OPERATIONS (nothing measured on test/IDRiD feeds back into a choice)
    1. validation set: choose the referable-DR threshold = the highest threshold
       whose validation sensitivity is >= --target-sens (default 0.90)
    2. APTOS test set (grouped, never used before): all metrics, with 95% bootstrap
       CIs, at threshold 0.5 and at the validation-chosen threshold
    3. IDRiD (external, other clinic and camera): same metrics. Reported for all
       516 images and for the official 103-image test part separately.

GUARD
    The result is written to models/<name>_final.json. If that file exists the
    script refuses to run: re-running after looking at test results and changing
    something is how test sets silently become validation sets. --force exists
    for genuine bugs; every forced run is appended to models/forced_reruns.log.

USAGE (from the project root, with the virtual environment active)
    python -m src.evaluate_final --name v3_ce
"""

import argparse
import datetime
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import cohen_kappa_score, roc_auc_score

from src.dataset import DATA, get_eval_loader
from src.engine import OrdinalLoss, evaluate, predict
from src.model import create_model

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
IDRID = DATA / "external" / "idrid"


def choose_threshold(p_ref, is_ref, target):
    """Highest threshold with sensitivity >= target (so specificity is as high as possible)."""
    for t in np.round(np.arange(0.95, 0.0, -0.01), 2):
        if ((p_ref >= t) & is_ref).sum() / is_ref.sum() >= target:
            return float(t)
    return 0.01


def point_metrics(probs, y, head, thr):
    pred = predict(probs, head)
    p_ref, is_ref = probs[:, 2:].sum(1), y >= 2
    out = {"n": int(len(y)), "QWK": cohen_kappa_score(y, pred, weights="quadratic"),
           "accuracy": float((pred == y).mean()),
           "referable AUC": roc_auc_score(is_ref, p_ref)}
    for name, t in [("0.5", 0.5), ("val-chosen", thr)]:
        flag = p_ref >= t
        out[f"sensitivity @{name}"] = float((flag & is_ref).sum() / is_ref.sum())
        out[f"specificity @{name}"] = float((~flag & ~is_ref).sum() / (~is_ref).sum())
    return out


def with_ci(probs, y, head, thr, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    point = point_metrics(probs, y, head, thr)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx] >= 2)) < 2:
            continue
        boots.append(point_metrics(probs[idx], y[idx], head, thr))
    b = pd.DataFrame(boots)
    return {k: (v if k == "n" else {"value": round(float(v), 4),
                                    "ci95": [round(float(b[k].quantile(0.025)), 4),
                                             round(float(b[k].quantile(0.975)), 4)]})
            for k, v in point.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--target-sens", type=float, default=0.90)
    ap.add_argument("--tta", action="store_true", help="average with the horizontal flip")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    out_file = MODELS / f"{args.name}_final.json"
    if out_file.exists() and not args.force:
        raise SystemExit(f"{out_file.name} exists: the test set was already used for this "
                         "model. Do not re-run after changing anything.")
    if args.force:
        with open(MODELS / "forced_reruns.log", "a") as f:
            f.write(f"{datetime.datetime.now().isoformat()} forced final evaluation of {args.name}\n")

    cfg = json.loads((MODELS / f"{args.name}_config.json").read_text())
    head, split_dir, img_dir = cfg["head"], ROOT / cfg["split_dir"], ROOT / cfg["img_dir"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = create_model(cfg["arch"], num_classes=5 if head == "ce" else 4, pretrained=False)
    model.load_state_dict(torch.load(MODELS / f"{args.name}_best.pth", map_location=device))
    model.to(device).eval()
    crit = (nn.CrossEntropyLoss() if head == "ce" else OrdinalLoss()).to(device)

    def run(csv, folder):
        loader, ds = get_eval_loader(csv, folder)
        m = evaluate(model, loader, crit, device, head=head, tta=args.tta)
        return m["probs"], m["y_true"], ds.df

    # 1. threshold on validation only
    pv, yv, _ = run(split_dir / "val.csv", img_dir)
    thr = choose_threshold(pv[:, 2:].sum(1), yv >= 2, args.target_sens)
    print(f"Validation-chosen referable threshold: {thr} (target sensitivity {args.target_sens})")

    # 2. APTOS test, 3. IDRiD
    pt, yt, _ = run(split_dir / "test.csv", img_dir)
    idrid_img = IDRID / ("processed_512_masked" if "masked" in img_dir.name else "processed_512")
    pi, yi, dfi = run(IDRID / "labels.csv", idrid_img)
    is_test = (dfi["split"] == "test").values

    result = {"name": args.name, "head": head, "tta": args.tta, "threshold": thr,
              "best_epoch": cfg["best_epoch"], "date": datetime.date.today().isoformat(),
              "validation (used for choices)": with_ci(pv, yv, head, thr),
              "APTOS test": with_ci(pt, yt, head, thr),
              "IDRiD all 516": with_ci(pi, yi, head, thr),
              "IDRiD official test 103": with_ci(pi[is_test], yi[is_test], head, thr)}
    out_file.write_text(json.dumps(result, indent=2))
    for name, pr in [("APTOS test", pt), ("IDRiD all 516", pi)]:
        np.save(MODELS / f"{args.name}_{name.split()[0].lower()}_probs.npy", pr)

    rows = {k: {m: (v["value"] if isinstance(v, dict) else v) for m, v in r.items()}
            for k, r in result.items() if isinstance(r, dict)}
    print(pd.DataFrame(rows).round(3).to_string())
    print(f"\nSaved {out_file.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
