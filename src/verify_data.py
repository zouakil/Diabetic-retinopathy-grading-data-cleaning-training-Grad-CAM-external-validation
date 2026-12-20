"""
verify_data.py - Check that no image file has been silently corrupted.

WHY
    During the v3 work one raw APTOS image that had been readable when
    src/clean_data.py ran became unreadable later, and one freshly written
    preprocessed PNG had a CRC error. Training only crashes when the sampler
    happens to draw the bad file, possibly many epochs in. Run this before
    training and before the final evaluation.

CHECKS
    raw APTOS images     decoded-pixel MD5 must equal the hash recorded in
                         data/image_report.csv (same fingerprint as clean_data)
    processed folders    every file listed in clean.csv / labels.csv must decode

USAGE (from the project root)
    python -m src.verify_data
    Exit code 1 if any file fails.
"""
import hashlib
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


def pixel_hash(path):
    img = cv2.imread(str(path))
    if img is None:
        return None
    return hashlib.md5(img.tobytes() + str(img.shape).encode()).hexdigest()


def main():
    failures = []
    rep = pd.read_csv(DATA / "image_report.csv")
    rep = rep[rep["readable"]]
    with ThreadPoolExecutor(8) as ex:
        got = list(ex.map(lambda c: pixel_hash(DATA / "train_images" / f"{c}.png"), rep.id_code))
    bad_raw = [c for c, h, ref in zip(rep.id_code, got, rep.hash) if h != ref]
    print(f"raw train_images: {len(rep)} checked, {len(bad_raw)} changed or unreadable")
    failures += [f"train_images/{c}.png" for c in bad_raw]

    clean = pd.read_csv(DATA / "clean.csv").id_code
    idrid = pd.read_csv(DATA / "external" / "idrid" / "labels.csv").id_code
    folders = [(DATA / "processed_512", clean), (DATA / "processed_512_masked", clean),
               (DATA / "external" / "idrid" / "processed_512", idrid),
               (DATA / "external" / "idrid" / "processed_512_masked", idrid)]
    for folder, codes in folders:
        if not folder.exists():
            continue
        with ThreadPoolExecutor(8) as ex:
            ok = list(ex.map(lambda c: cv2.imread(str(folder / f"{c}.png")) is not None, codes))
        bad = [c for c, o in zip(codes, ok) if not o]
        print(f"{folder.relative_to(DATA)}: {len(codes)} checked, {len(bad)} unreadable")
        failures += [f"{folder.relative_to(DATA)}/{c}.png" for c in bad]

    if failures:
        print("\nFAILED:", *failures, sep="\n  ")
        sys.exit(1)
    print("\nAll files OK.")


if __name__ == "__main__":
    main()
