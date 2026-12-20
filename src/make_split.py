"""
make_split.py - Create the train / validation / test split from the cleaned dataset.

PURPOSE
    Split the cleaned APTOS images once and save the lists so every later script
    and notebook uses exactly the same images. Never re-split later: a new split
    could put former validation or test images into training.

TWO VERSIONS
    v2 (legacy, --version v2)  80/20 train/val, stratified on grade, seed 42.
        Written to data/splits_v2/. Kept only to reproduce the reported v2 results.
        It has two known problems: (1) photos of the SAME EYE (not pixel-identical)
        fall on both sides, see src/find_near_duplicates.py; (2) there is no test
        set, so epoch and threshold were chosen on the set the results are
        reported on.
    v3 (default)               70/15/15 train/val/test, GROUPED by eye
        (data/eye_groups.csv) and stratified on grade, seed 42. Written to
        data/splits_v3/. All images of one eye are in one set only.
        - train: fit the weights
        - val:   choose the epoch and any decision threshold
        - test:  touched ONCE, by the final evaluation, after all choices are made

CHECKS (the script stops if any fails)
    - no id_code in two sets
    - no exact image hash in two sets (data/image_report.csv)
    - no eye group in two sets (v3)

INPUTS
    data/clean.csv           from src/clean_data.py
    data/image_report.csv    from src/clean_data.py (hash check)
    data/eye_groups.csv      from src/find_near_duplicates.py (v3 only)

USAGE (from the project root, with the virtual environment active)
    python -m src.make_split              # v3
    python -m src.make_split --version v2 # legacy
    Re-running refuses to overwrite an existing split unless --force is given.
"""

import argparse
from itertools import combinations
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
SEED = 42


def split_v2(clean):
    train, val = train_test_split(clean, test_size=0.2, stratify=clean["diagnosis"],
                                  random_state=SEED)
    return {"train": train, "val": val}


def split_v3(df):
    """70/15/15 grouped split: carve test (1/7 ~ 15%) then val from the rest."""
    def grouped(d, n_folds):
        sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=SEED)
        rest_idx, held_idx = next(sgkf.split(d, d["diagnosis"], d["group"]))
        return d.iloc[rest_idx], d.iloc[held_idx]

    rest, test = grouped(df, 7)             # 1/7 of 100% ~ 14.3%
    train, val = grouped(rest, 6)           # 1/6 of 85.7% ~ 14.3%
    return {"train": train, "val": val, "test": test}


def check(sets, report):
    h = report.set_index("id_code")["hash"]
    for (na, a), (nb, b) in combinations(sets.items(), 2):
        ids = set(a.id_code) & set(b.id_code)
        hashes = set(h[a.id_code]) & set(h[b.id_code])
        assert not ids, f"{len(ids)} ids in both {na} and {nb}"
        assert not hashes, f"{len(hashes)} identical images in both {na} and {nb}"
        if "group" in a:
            groups = set(a.group) & set(b.group)
            assert not groups, f"{len(groups)} eye groups in both {na} and {nb}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", choices=["v2", "v3"], default="v3")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    report = pd.read_csv(DATA / "image_report.csv")[["id_code", "hash"]]
    if args.version == "v2":
        sets, out = split_v2(pd.read_csv(DATA / "clean.csv")), DATA / "splits_v2"
    else:
        groups = pd.read_csv(DATA / "eye_groups.csv")
        clean = pd.read_csv(DATA / "clean.csv")
        assert set(groups.id_code) == set(clean.id_code), \
            "eye_groups.csv is stale: re-run python -m src.find_near_duplicates"
        sets, out = split_v3(groups), DATA / "splits_v3"

    check(sets, report)

    if (out / "train.csv").exists() and not args.force:
        raise SystemExit(f"{out.relative_to(ROOT)} already exists. Refusing to overwrite it "
                         "(re-splitting would invalidate earlier results). Use --force only "
                         "if you really mean it.")
    out.mkdir(parents=True, exist_ok=True)
    cols = ["id_code", "diagnosis"] + (["group"] if args.version == "v3" else [])
    for name, d in sets.items():
        d.sort_values("id_code")[cols].to_csv(out / f"{name}.csv", index=False)

    print(" | ".join(f"{k}: {len(v)}" for k, v in sets.items()))
    print("Overlap by id, image hash" + (", eye group" if args.version == "v3" else "")
          + ": 0 (checks passed)")
    print("\nImages per grade:")
    print(pd.DataFrame({k: v["diagnosis"].value_counts().sort_index() for k, v in sets.items()})
          .to_string())


if __name__ == "__main__":
    main()
