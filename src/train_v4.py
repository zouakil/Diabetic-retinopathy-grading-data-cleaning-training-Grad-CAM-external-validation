"""
train_v4.py - Train a v4 candidate (protocol: docs/PROTOCOL_v4.md).

WHAT IS NEW COMPARED WITH v3 (src/train.py)
    - data: APTOS v3 train (minus same-eye groups with conflicting grades) + EyePACS 2015,
      split by patient; EyePACS images that match APTOS val/test, IDRiD or Messidor-2
      are dropped (cross-dataset check of src/prepare_v4.py)
    - fixed crop: every image is cut to the same shape (design_fixed_shape), so the
      outline of the field of view no longer identifies the camera
    - random background during training: grey, colour or noise outside the retina
    - an epoch is a fixed number of sampled images; APTOS makes up --aptos-share of it
    - selection score = mean of APTOS-val and EyePACS-val QWK, with flip TTA

DATA LAYOUT (--root)
    aptos/<id_code>.png            v3 masked APTOS images
    eyepacs_512/<image>.jpg        from src/prepare_v4.py
    prep/                          eyepacs_split.csv, cross_dataset_pairs.csv, fov64.npz
    splits_v3/{train,val}.csv      v3 split (test is never read here)

OUTPUTS (--out)
    <name>_best.pth, <name>_history.csv, <name>_config.json,
    <name>_val_probs_{aptos,eyepacs}.npy, fixed_shape.json, v4_tables/*.csv
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import cohen_kappa_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision.transforms import v2

from src.dataset import IMAGENET_MEAN, IMAGENET_STD, _random_gamma
from src.engine import train_one_epoch
from src.model import create_model

DARK = 10            # pixels with every channel <= DARK are treated as background
COVERAGE = 0.95      # fixed shape must lie inside the FOV of >= 95 % of training images


# ------------------------------------------------------------------ fixed crop
def shape_mask(size, h, w):
    """Centred circle (diameter = size) cut by |y| <= h and |x| <= w (fractions of size)."""
    c = (np.arange(size) + 0.5) / size - 0.5
    y, x = np.meshgrid(c, c, indexing="ij")
    return (x ** 2 + y ** 2 <= 0.25) & (np.abs(y) <= h) & (np.abs(x) <= w)


def design_fixed_shape(fov_packed, coverage=COVERAGE):
    """Largest (h, w) whose shape lies inside the FOV of >= coverage of the given images.

    fov_packed: packed 64x64 FOV masks (np.packbits), TRAINING images only.
    """
    fov = np.unpackbits(fov_packed, axis=1)[:, :4096].reshape(-1, 64, 64).astype(bool)
    best = None
    for h in np.arange(0.50, 0.29, -0.01):
        for w in np.arange(0.50, 0.29, -0.01):
            s = shape_mask(64, h, w)
            inside = (fov[:, s].mean(1) >= 0.99).mean()
            if inside >= coverage and (best is None or s.sum() > best[2]):
                best = (round(float(h), 2), round(float(w), 2), int(s.sum()), float(inside))
    h, w, _, inside = best
    return {"h": h, "w": w, "coverage": round(inside, 4), "n_images": int(len(fov))}


# ------------------------------------------------------------------ data
def build_tables(root, seed=42):
    """Training table and the two validation tables (columns: file, diagnosis, dataset)."""
    prep = root / "prep"
    apt_tr = pd.read_csv(root / "splits_v3" / "train.csv")
    conflict = apt_tr.groupby("group").diagnosis.nunique()
    apt_tr = apt_tr[~apt_tr.group.isin(conflict[conflict > 1].index)]
    apt_val = pd.read_csv(root / "splits_v3" / "val.csv")
    apt_test_ids = set(pd.read_csv(root / "splits_v3" / "test.csv").id_code) \
        if (root / "splits_v3" / "test.csv").exists() else set()

    ep = pd.read_csv(prep / "eyepacs_split.csv")
    pairs = pd.read_csv(prep / "cross_dataset_pairs.csv")
    ep_pairs = pairs[pairs.dataset_b == "eyepacs"]
    protected = (ep_pairs.dataset_a.isin(["idrid", "messidor2"])
                 | ep_pairs.image_a.isin(set(apt_val.id_code) | apt_test_ids))
    drop = set(ep_pairs.image_b[protected])
    ep = ep[~ep.image.isin(drop)]

    def apt(df):
        return pd.DataFrame({"file": "aptos/" + df.id_code + ".png", "diagnosis": df.diagnosis,
                             "dataset": "aptos"})

    def eye(df):
        return pd.DataFrame({"file": "eyepacs_512/" + df.image + ".jpg", "diagnosis": df.diagnosis,
                             "dataset": "eyepacs"})

    train = pd.concat([apt(apt_tr), eye(ep[ep.split == "train"])], ignore_index=True)
    val = {"aptos": apt(apt_val).reset_index(drop=True),
           "eyepacs": eye(ep[ep.split == "val"]).reset_index(drop=True)}
    info = {"aptos_train": len(apt_tr), "aptos_conflict_removed": int(len(pd.read_csv(
        root / "splits_v3" / "train.csv")) - len(apt_tr)), "eyepacs_dropped_cross_match": len(drop),
        "eyepacs_train": int((ep.split == "train").sum()), "val_aptos": len(val["aptos"]),
        "val_eyepacs": len(val["eyepacs"])}
    return train, val, info


class V4Dataset(Dataset):
    def __init__(self, df, root, fixed, transform):
        self.df, self.root, self.fixed, self.transform = df.reset_index(drop=True), Path(root), fixed, transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        img = cv2.imread(str(self.root / r.file))
        assert img is not None, f"cannot read {r.file}"
        img = load_fixed(img, self.fixed)
        return self.transform(img), int(r.diagnosis)


def load_fixed(bgr, fixed):
    """BGR file -> RGB with the fixed crop and an exactly black background."""
    img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    img[(img.max(2) <= DARK) | ~fixed] = 0
    return img


class RandomBackground:
    """Training only: fill the black area outside the retina (after geometry, before colour)."""

    def __init__(self, p=0.8):
        self.p = p

    def __call__(self, x):
        if random.random() > self.p:
            return x
        out = x.amax(0) < 0.02
        kind = random.choice(["grey", "colour", "noise"])
        if kind == "grey":
            fill = torch.full_like(x, random.random())
        elif kind == "colour":
            fill = torch.rand(3, 1, 1).expand_as(x).clone()
        else:
            fill = (torch.randn_like(x) * random.uniform(0.05, 0.3) + random.uniform(0.2, 0.8)).clamp(0, 1)
        return torch.where(out.unsqueeze(0), fill, x)


def transforms(train, size=512):
    base = [v2.ToImage(), v2.ToDtype(torch.float32, scale=True), v2.Resize((size, size), antialias=True)]
    if not train:
        return v2.Compose(base + [v2.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
    return v2.Compose(base + [
        v2.RandomAffine(degrees=0, translate=(0.05, 0.05), scale=(0.9, 1.1)),
        v2.RandomHorizontalFlip(), v2.RandomVerticalFlip(), v2.RandomRotation(20),
        RandomBackground(0.8),
        v2.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.25, hue=0.03),
        v2.RandomApply([v2.Lambda(_random_gamma)], p=0.5),
        v2.RandomApply([v2.GaussianBlur(kernel_size=7, sigma=(0.1, 2.0))], p=0.3),
        v2.Normalize(IMAGENET_MEAN, IMAGENET_STD)])


def sampler_weights(df, aptos_share, power=0.5):
    """Each dataset gets its share of the epoch; grades balanced with `power` inside it."""
    w = np.zeros(len(df))
    shares = {"aptos": aptos_share, "eyepacs": 1 - aptos_share}
    for d, share in shares.items():
        m = (df.dataset == d).to_numpy()
        cnt = df.diagnosis[m].value_counts()
        wd = 1.0 / df.diagnosis[m].map(cnt).to_numpy() ** power
        w[m] = share * wd / wd.sum()
    return w


# ------------------------------------------------------------------ evaluation
@torch.no_grad()
def predict(model, loader, device, tta=True):
    model.eval()
    out = []
    for x, _ in loader:
        x = x.to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            p = torch.softmax(model(x).float(), 1)
            if tta:
                p = (p + torch.softmax(model(torch.flip(x, dims=[3])).float(), 1)) / 2
        out.append(p.float().cpu().numpy())
    return np.concatenate(out)


def metrics(p, y):
    pr, ref = p.argmax(1), p[:, 2:].sum(1)
    return {"qwk": cohen_kappa_score(y, pr, weights="quadratic"), "acc": float((pr == y).mean()),
            "auc_referable": roc_auc_score(y >= 2, ref)}


# ------------------------------------------------------------------ main
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--arch", default="efficientnet_b0")
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--epoch-size", type=int, default=20000)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--aptos-share", type=float, default=0.25)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-batches", type=int, default=0, help="debug only")
    ap.add_argument("--deadline", type=float, default=0,
                    help="unix time; stop before an epoch that would end after it (session limit)")
    a = ap.parse_args(argv)
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    a.out.mkdir(parents=True, exist_ok=True)

    train_df, val, info = build_tables(a.root)
    (a.out / "v4_tables").mkdir(exist_ok=True)
    train_df.to_csv(a.out / "v4_tables" / "train.csv", index=False)
    for k, d in val.items():
        d.to_csv(a.out / "v4_tables" / f"val_{k}.csv", index=False)

    fov = np.load(a.root / "prep" / "fov64.npz")
    train_files = set(train_df.file)
    ep_names = [f"eyepacs_512/{n}.jpg" for n in fov["eyepacs_names"]]
    ap_names = [f"aptos/{n}.png" for n in fov["aptos_names"]]
    sel = np.concatenate([fov["eyepacs"][[n in train_files for n in ep_names]],
                          fov["aptos"][[n in train_files for n in ap_names]]])
    shape_file = a.out / "fixed_shape.json"
    shape = json.loads(shape_file.read_text()) if shape_file.exists() else design_fixed_shape(sel)
    shape_file.write_text(json.dumps(shape, indent=1))
    fixed = shape_mask(512, shape["h"], shape["w"])
    print("data:", info, "| fixed shape:", shape, flush=True)

    pin = device.type == "cuda"
    w = sampler_weights(train_df, a.aptos_share)
    sampler = WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), a.epoch_size, replacement=True)
    train_loader = DataLoader(V4Dataset(train_df, a.root, fixed, transforms(True)), a.batch_size,
                              sampler=sampler, num_workers=a.num_workers, pin_memory=pin,
                              drop_last=True, persistent_workers=a.num_workers > 0)
    val_loaders = {k: DataLoader(V4Dataset(d, a.root, fixed, transforms(False)), 32, shuffle=False,
                                 num_workers=a.num_workers, pin_memory=pin) for k, d in val.items()}
    if a.max_batches:
        import itertools
        class _Cut:
            def __init__(self, dl, n): self.dl, self.n = dl, n
            def __iter__(self): return itertools.islice(iter(self.dl), self.n)
            def __len__(self): return self.n
        train_loader = _Cut(train_loader, a.max_batches)
        val_loaders = {k: _Cut(v, 2) for k, v in val_loaders.items()}
        val = {k: d.iloc[:64] for k, d in val.items()}

    model = create_model(a.arch, num_classes=5).to(device)
    crit = nn.CrossEntropyLoss(label_smoothing=a.label_smoothing)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    steps, warm = a.epochs * len(train_loader), len(train_loader)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else
                                              0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")

    hist, best, bad = [], None, 0
    for epoch in range(1, a.epochs + 1):
        t0 = time.time()
        tl = train_one_epoch(model, train_loader, crit, opt, scaler, device, sched)
        probs = {k: predict(model, dl, device) for k, dl in val_loaders.items()}
        m = {k: metrics(probs[k], val[k].diagnosis.to_numpy()[:len(probs[k])]) for k in probs}
        score = (m["aptos"]["qwk"] + m["eyepacs"]["qwk"]) / 2
        row = {"epoch": epoch, "train_loss": tl, "lr": sched.get_last_lr()[0], "score": score,
               **{f"{k}_{n}": v for k in m for n, v in m[k].items()}}
        hist.append(row)
        pd.DataFrame(hist).to_csv(a.out / f"{a.name}_history.csv", index=False)
        print(f"epoch {epoch:2d} | loss {tl:.3f} | score {score:.4f} | APTOS QWK {m['aptos']['qwk']:.3f} "
              f"AUC {m['aptos']['auc_referable']:.3f} | EyePACS QWK {m['eyepacs']['qwk']:.3f} "
              f"AUC {m['eyepacs']['auc_referable']:.3f} | {time.time() - t0:.0f}s", flush=True)
        if best is None or score > best["score"]:
            best, bad = row, 0
            torch.save(model.state_dict(), a.out / f"{a.name}_best.pth")
            for k, p in probs.items():
                np.save(a.out / f"{a.name}_val_probs_{k}.npy", p)
        else:
            bad += 1
            if bad >= a.patience:
                print("early stopping"); break
        if a.deadline and time.time() + (time.time() - t0) > a.deadline:
            print("stopping: the next epoch would pass the session deadline"); break

    cfg = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}
    cfg.update({"best_epoch": best["epoch"], "best": best, "data": info, "fixed_shape": shape,
                "torch": torch.__version__, "device": str(device)})
    (a.out / f"{a.name}_config.json").write_text(json.dumps(cfg, indent=1, default=float))
    print(f"best epoch {best['epoch']} | score {best['score']:.4f}")


if __name__ == "__main__":
    main()
