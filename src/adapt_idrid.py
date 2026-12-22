"""
v4 IDRiD site adaptation (docs/PROTOCOL_v4.md), run after the final evaluation.

The final single v4 model (best candidate on validation) is fine-tuned on the 413 IDRiD train images:
80 % to train, 20 % (stratified, seed 42) to choose the epoch. The 103 IDRiD test images are read once,
with the chosen checkpoint, and the result is reported as "site-adapted".

Usage:
    python -m src.adapt_idrid --models models_v4 --selection eval_v4/selection_v4.json \
        --idrid data/external/idrid --out eval_v4
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import cohen_kappa_score, roc_auc_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

from src.engine import train_one_epoch
from src.model import create_model
from src.train_v4 import V4Dataset, predict, shape_mask, transforms


def scores(p, y):
    pr = p.argmax(1)
    return {"qwk": cohen_kappa_score(y, pr, weights="quadratic"), "acc": float((pr == y).mean()),
            "auc_referable": roc_auc_score(y >= 2, p[:, 2:].sum(1))}


def boot_ci(p, y, n=2000, seed=0):
    rng, out = np.random.default_rng(seed), {k: [] for k in ["qwk", "acc", "auc_referable"]}
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i] >= 2)) < 2:
            continue
        for k, v in scores(p[i], y[i]).items():
            out[k].append(v)
    return {k: [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)] if v else None
            for k, v in out.items()}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", type=Path, required=True)
    ap.add_argument("--selection", type=Path, required=True)
    ap.add_argument("--idrid", type=Path, required=True, help="folder with processed_512_masked/ and labels.csv")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--num-workers", type=int, default=4)
    a = ap.parse_args(argv)
    assert not (a.out / "idrid_adapted.json").exists(), "adaptation already run: the test is read once"
    torch.manual_seed(42); np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    sel = json.loads(a.selection.read_text())
    name = max(sel["candidates_val_score"], key=sel["candidates_val_score"].get)   # final single model
    cfg = json.loads((a.models / f"{name}_config.json").read_text())
    shape = json.loads((a.models / "fixed_shape.json").read_text())
    fixed = shape_mask(512, shape["h"], shape["w"])

    lab = pd.read_csv(a.idrid / "labels.csv")
    lab["file"] = "processed_512_masked/" + lab.id_code + ".png"
    tr_all, test = lab[lab.split == "train"], lab[lab.split == "test"]
    tr, ho = train_test_split(tr_all, test_size=0.2, stratify=tr_all.diagnosis, random_state=42)

    def loader(df, train):
        return DataLoader(V4Dataset(df, a.idrid, fixed, transforms(train)), batch_size=a.batch_size,
                          shuffle=train, num_workers=a.num_workers, pin_memory=True, drop_last=train)

    model = create_model(cfg["arch"], num_classes=5, pretrained=False)
    model.load_state_dict(torch.load(a.models / f"{name}_best.pth", map_location=device))
    model.to(device)
    tl, hl = loader(tr, True), loader(ho, False)
    yh = ho.diagnosis.to_numpy()
    before = scores(predict(model, hl, device), yh)
    print("holdout before adaptation:", {k: round(v, 4) for k, v in before.items()}, flush=True)

    crit = nn.CrossEntropyLoss(label_smoothing=0.1)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-2)
    steps = a.epochs * len(tl)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * s / steps)))
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
    hist, best_state, best = [], None, (0, before["qwk"])            # epoch 0 = no adaptation
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    for epoch in range(1, a.epochs + 1):
        loss = train_one_epoch(model, tl, crit, opt, scaler, device, sched)
        s = scores(predict(model, hl, device), yh)
        hist.append({"epoch": epoch, "loss": loss, **s})
        print(f"epoch {epoch:2d} | loss {loss:.3f} | holdout QWK {s['qwk']:.3f} AUC {s['auc_referable']:.3f}",
              flush=True)
        if s["qwk"] > best[1]:
            best = (epoch, s["qwk"])
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)                               # the test is read once, from here on
    yt = test.diagnosis.to_numpy()
    pt = predict(model, loader(test, False), device)
    res = {"model": name, "chosen_epoch": best[0], "holdout_qwk": round(best[1], 4),
           "holdout_before": {k: round(v, 4) for k, v in before.items()},
           "n_train": len(tr), "n_holdout": len(ho), "n_test": len(test),
           "test (site-adapted)": {k: round(v, 4) for k, v in scores(pt, yt).items()},
           "test ci95": boot_ci(pt, yt), "history": hist}
    a.out.mkdir(parents=True, exist_ok=True)
    np.save(a.out / "probs_v4_IDRiD_test_adapted.npy", pt)
    (a.out / "idrid_adapted.json").write_text(json.dumps(res, indent=1))
    print("IDRiD test 103 (site-adapted):", json.dumps(res["test (site-adapted)"]), "| CI", res["test ci95"])


if __name__ == "__main__":
    main()
