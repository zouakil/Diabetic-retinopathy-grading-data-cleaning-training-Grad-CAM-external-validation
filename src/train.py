"""
train.py - Train a DR grading model (v3 protocol) from the command line.

PROTOCOL
    - data:      data/splits_v3 (grouped by eye, see src/make_split.py) and
                 data/processed_512_masked (background set to black)
    - selection: the epoch with the best VALIDATION QWK is kept
    - the TEST set and IDRiD are never loaded here. Run src/evaluate_final.py
      once, after every choice (epochs, head, augmentation, threshold) is final.

WHAT CHANGED FROM v2 (notebook 03)
    - grouped split with a held-out test set (fixes same-eye leakage and the
      "selected and reported on the same set" optimism)
    - background masked in preprocessing
    - optional stronger colour/blur augmentation (--strong-aug)
    - optional ordinal head (--head ordinal)
    - 1 epoch linear warm-up, then per-iteration cosine decay
    - every run writes its config, history and validation probabilities

OUTPUTS (models/)
    <name>_best.pth          weights of the best validation epoch
    <name>_history.csv       one row per epoch
    <name>_config.json       all arguments + best epoch + best validation metrics
    <name>_val_probs.npy     validation probabilities of the best epoch

USAGE (from the project root, with the virtual environment active)
    python -m src.train --name v3_ce
    python -m src.train --name v3_ord --head ordinal --strong-aug
"""

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.dataset import DATA, get_dataloaders
from src.engine import OrdinalLoss, evaluate, train_one_epoch
from src.model import create_model

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--name", required=True, help="run name, used for the output files")
    ap.add_argument("--head", choices=["ce", "ordinal"], default="ce")
    ap.add_argument("--arch", default="efficientnet_b0")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--label-smoothing", type=float, default=0.1, help="ce head only")
    ap.add_argument("--sampler-power", type=float, default=0.5)
    ap.add_argument("--strong-aug", action="store_true")
    ap.add_argument("--split-dir", type=Path, default=DATA / "splits_v3")
    ap.add_argument("--img-dir", type=Path, default=DATA / "processed_512_masked")
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    MODELS.mkdir(exist_ok=True)
    out = {k: MODELS / f"{args.name}_{k}" for k in ["best.pth", "history.csv", "config.json",
                                                   "val_probs.npy"]}

    train_loader, val_loader, train_ds, val_ds = get_dataloaders(
        batch_size=args.batch_size, num_workers=args.num_workers,
        sampler_power=args.sampler_power, split_dir=args.split_dir,
        img_dir=args.img_dir, strong_aug=args.strong_aug)
    print(f"Device {device} | train {len(train_ds)} | val {len(val_ds)} | head {args.head}")

    n_out = 5 if args.head == "ce" else 4
    model = create_model(args.arch, num_classes=n_out).to(device)
    criterion = (nn.CrossEntropyLoss(label_smoothing=args.label_smoothing) if args.head == "ce"
                 else OrdinalLoss()).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps, warm = args.epochs * len(train_loader), len(train_loader)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: (s + 1) / warm if s < warm
        else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")

    history, best, bad = [], None, 0
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, scaler, device,
                                     scheduler)
        m = evaluate(model, val_loader, criterion, device, head=args.head)
        row = {"epoch": epoch, "train_loss": train_loss, "lr": scheduler.get_last_lr()[0],
               **{k: m[k] for k in ["loss", "acc", "qwk", "auc_macro", "auc_referable"]}}
        history.append(row)
        pd.DataFrame(history).to_csv(out["history.csv"], index=False)
        print(f"Epoch {epoch:2d} | train {train_loss:.3f} | val {m['loss']:.3f} | "
              f"acc {m['acc']:.3f} | QWK {m['qwk']:.3f} | ref AUC {m['auc_referable']:.3f} | "
              f"{time.time() - t0:.0f}s | recall {m['sensitivity']}", flush=True)

        if best is None or m["qwk"] > best["qwk"]:
            best, bad = row, 0
            torch.save(model.state_dict(), out["best.pth"])
            np.save(out["val_probs.npy"], m["probs"])
        else:
            bad += 1
            if bad >= args.patience:
                print(f"Early stopping: no QWK improvement for {args.patience} epochs")
                break

    def portable(v):
        """Paths inside the project are stored relative to it, so a model trained on
        another machine (e.g. Kaggle) can be evaluated here."""
        try:
            return Path(v).resolve().relative_to(ROOT.resolve()).as_posix()
        except ValueError:
            return str(v)

    cfg = {k: portable(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    cfg.update({"best_epoch": best["epoch"], "best_val": {k: best[k] for k in
                ["acc", "qwk", "auc_macro", "auc_referable"]},
                "torch": torch.__version__, "device": str(device)})
    out["config.json"].write_text(json.dumps(cfg, indent=2))
    print(f"Best epoch {best['epoch']} | val QWK {best['qwk']:.4f} | saved {out['best.pth'].name}")


if __name__ == "__main__":
    main()
