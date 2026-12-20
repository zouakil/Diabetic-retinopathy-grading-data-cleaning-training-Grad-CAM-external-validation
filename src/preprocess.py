"""
preprocess.py - Crop, resize and enhance the cleaned retinal images.

PURPOSE
    Turn every KEPT raw image (listed in data/clean.csv) into a standardized
    512x512 image, saved once to disk so training does not repeat this work
    at every epoch.

STEPS (applied to each image, in this order)
    1. crop_black_borders  remove the black frame around the retina
    2. resize              force 512x512 (INTER_AREA keeps small details)
    3. CLAHE               local contrast boost on the L channel of LAB, so small
                           lesions stand out without changing the colors

INPUTS
    data/clean.csv           produced by src/clean_data.py (id_code, diagnosis)
    data/train_images/*.png  the raw images

OUTPUT
    data/processed_512/<id_code>.png   one file per kept image

NOTES
    - Resizing a non-square crop to 512x512 stretches it slightly. This is an
      accepted simplification.
    - Runs are resumable: files that already exist are skipped. Delete
      data/processed_512 to reprocess everything (needed if you change the steps).
    - OpenCV reads and writes BGR, other libraries expect RGB, hence the
      conversions around the processing.

USAGE (from the project root, with the virtual environment active)
    python -m src.preprocess           # v2: data/processed_512
    python -m src.preprocess --mask    # v3: data/processed_512_masked (background
                                       #     outside the retina set to pure black)
"""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


def crop_black_borders(img, tol=7):
    """Crop to the bounding box of pixels brighter than tol (RGB image in, RGB out)."""
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    mask = gray > tol                      # True where there is retina; only used to FIND the box
    if mask.sum() == 0:
        return img                         # fully black image: return unchanged
    ys, xs = np.where(mask)
    return img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def fov_mask(img, thr=15, erode=5):
    """True inside the retina: convex hull of the largest bright region (RGB in).

    Same idea as the mask used in notebook 04, computed BEFORE CLAHE (CLAHE lifts
    background noise). A small erosion removes the bright rim at the edge.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    m = (gray > thr).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    if n < 2:
        return np.ones(gray.shape, dtype=bool)
    m = (lab == 1 + stats[1:, cv2.CC_STAT_AREA].argmax()).astype(np.uint8)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(m)
    cv2.fillConvexPoly(out, cv2.convexHull(max(cnts, key=cv2.contourArea)), 1)
    if erode:
        out = cv2.erode(out, np.ones((2 * erode + 1, 2 * erode + 1), np.uint8))
    return out.astype(bool)


def preprocess(img, size=512, mask=False):
    """Crop, resize to size x size, then apply CLAHE on the L channel (RGB in, RGB out).

    mask=True (v3) also sets every pixel outside the retina to pure black, so the
    background carries no camera- or clinic-specific values the model could use.
    """
    img = crop_black_borders(img)
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    fov = fov_mask(img) if mask else None
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    lab[..., 0] = clahe.apply(lab[..., 0])
    img = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    if mask:
        img[~fov] = 0
    return img


def main(csv_path=DATA / "clean.csv",
         img_dir=DATA / "train_images",
         out_dir=None,
         size=512,
         mask=False):
    """Preprocess every image listed in csv_path and save it to out_dir."""
    if out_dir is None:
        out_dir = DATA / ("processed_512_masked" if mask else "processed_512")
    df = pd.read_csv(csv_path)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    for code in tqdm(df["id_code"]):
        dst = out / f"{code}.png"
        if dst.exists():                   # lets you resume if interrupted
            continue
        img = cv2.imread(str(Path(img_dir) / f"{code}.png"))
        if img is None:
            print(f"Could not read {code}")
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = preprocess(img, size, mask=mask)
        cv2.imwrite(str(dst), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        assert cv2.imread(str(dst)) is not None, f"Written file is unreadable: {dst}"

    n_files = len(list(out.glob("*.png")))
    print(f"\nImages in clean.csv: {len(df)} | files in {out.name}: {n_files}")


if __name__ == "__main__":
    import sys
    main(mask="--mask" in sys.argv)