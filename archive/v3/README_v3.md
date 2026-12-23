# Diabetic Retinopathy Grading

A PyTorch project for five-class diabetic retinopathy (DR) grading from retinal fundus photographs. Training, validation and testing use APTOS 2019; IDRiD is used for external validation.

**Current version: v3.** It retrains the model after v2 failed its pre-specified external-validation rule. v3 fixes a same-eye leakage in the split, adds a held-out test set and masks the background outside the retina. Five candidate models were compared under a protocol fixed in advance.

- **APTOS test** (500 images, used once): QWK **0.910**, referable-DR AUC 0.976, sensitivity 0.903, specificity 0.944.
- **IDRiD** (516 images, another clinic and camera): QWK **0.735**, against 0.645 for v2. Referable sensitivity is 0.789 against 0.678. A paired test on the same images shows a significant improvement.
- **Pre-specified rule:** RETRAIN in v2, now **INCONCLUSIVE**. v3 no longer fails the rule but does not pass it.

Student project, Digital Health Engineering, UM6SS. Author: Zakaria OUAKIL
License: MIT

## Key results (v3)

Model: `v3_ce_strong`, a timm EfficientNet-B0 with a cross-entropy head and strong colour and blur augmentation; epoch 17 was selected on validation. Referable DR means grade 2 or higher, flagged when the summed probability of grades 2 to 4 reaches the threshold (0.5, or 0.49 chosen on validation; the two give practically the same result).

### APTOS: held-out test set

| Metric | Validation (502, used for choices) | **Test (500, used once)** |
|---|---:|---:|
| QWK | 0.909 (0.883–0.932) | **0.910** (0.880–0.934) |
| Accuracy | 0.839 | 0.846 (0.814–0.876) |
| Referable AUC | 0.971 | 0.976 (0.960–0.988) |
| Referable sensitivity at 0.5 | 0.898 | 0.903 (0.858–0.941) |
| Referable specificity at 0.5 | 0.928 | 0.944 (0.917–0.968) |

Test agrees with validation, so the selection was not optimistic. Recall is weakest for the rare grades (test: Severe 0.50, Mild and Proliferative 0.67).

### IDRiD: external, v2 against v3 on the same 516 images

| Metric | v2 | **v3** | v3 minus v2 (paired 95% CI) |
|---|---:|---:|---:|
| QWK | 0.645 | **0.735** | +0.090 (0.042 to 0.141) |
| Accuracy | 0.405 | **0.502** | +0.097 (0.054 to 0.140) |
| Referable AUC | 0.910 | **0.933** | +0.023 (0.002 to 0.045) |
| Referable sensitivity at 0.5 | 0.678 | **0.789** | +0.111 (0.069 to 0.151) |
| Referable specificity at 0.5 | 0.969 | 0.959 | −0.010 (−0.047 to 0.025) |

43 referable patients are caught only by v3 and 7 only by v2 (exact McNemar p = 2×10⁻⁷). v2 was archived with QWK 0.650; re-running it on the Kaggle GPU gives 0.645, with identical accuracy, AUC, sensitivity and specificity, which fits small half-precision differences between GPUs. On the official 103-image IDRiD test part alone, v3 has QWK 0.569 (0.433–0.685); 103 images are too few to separate the models.

**Pre-specified rule** (unchanged from v2): KEEP if referable AUC ≥ 0.95, sensitivity ≥ 0.85 and QWK ≥ 0.80; RETRAIN if any is below 0.90, 0.75 or 0.70 respectively; otherwise INCONCLUSIVE.

| | Referable AUC | Sensitivity | QWK | Overall |
|---|---|---|---|---|
| v2 | 0.910 inconclusive | 0.678 retrain | 0.645 retrain | **RETRAIN** |
| v3 | 0.933 inconclusive | 0.789 inconclusive | 0.735 inconclusive | **INCONCLUSIVE** |

**The main remaining error** is systematic under-grading of IDRiD: Severe and Proliferative images are pulled towards Moderate. For truly Severe images the expected grade is 2.31. IDRiD retinas are redder and their field of view is clipped flat at the sides. IDRiD results led to the decision to retrain, so these figures are not a pure zero-shot test.

## What changed in v3, and why

1. **Same-eye leakage** ([notebook 06](../../notebooks/06_leakage_analysis.ipynb)). v2 removed only pixel-identical duplicates. APTOS also contains the same eye photographed again or re-encoded. `src/find_near_duplicates.py` finds these pairs: ImageNet-embedding neighbours serve as candidates (268,128 pairs), and SIFT plus RANSAC verification of the vessel pattern (at least 20 inliers) confirms the same eye. The threshold was set by visual review. It found 81 pairs in 65 eye groups (138 images). The v2 split had 30 pairs across train and validation, so 24 validation images (3.4%) had a twin in training. The v2 model was not better on them (accuracy 0.833 against 0.863, Fisher p = 0.76), so this did not measurably inflate v2; it is still fixed.
2. **No test set.** v2 reported results on the set it used to choose its epoch. v3 uses a 70/15/15 train/validation/test split grouped by eye and stratified by grade (`StratifiedGroupKFold`, seed 42): 2,502 / 502 / 500 images. The split script checks that no id, pixel hash or eye group is shared between sets.
3. **Background.** v2 predictions changed when pixels outside the retina changed. `python -m src.preprocess --mask` sets everything outside the field of view to pure black.
4. **Training.** Training moved to a script (`src/train.py`): 1 warm-up epoch then cosine decay, up to 20 epochs, patience 6. It adds optional strong augmentation (wider brightness, contrast, saturation and hue jitter, random gamma, occasional blur) and an optional ordinal head.
5. **One final evaluation.** `src/evaluate_final.py` chooses the referable threshold on validation (the highest threshold with sensitivity ≥ 0.90), then evaluates the APTOS test set and IDRiD once, with 95% bootstrap CIs. It refuses to run a second time.
6. **Silent file corruption.** During this work one raw APTOS image (`d9311f7497cb.png`) became unreadable after it had been read successfully, and one newly written PNG was corrupt. Preprocessing now re-reads every file it writes, and `python -m src.verify_data` checks every raw image against its recorded pixel hash. `d9311f7497cb.png` should be re-downloaded before re-running preprocessing; its processed copies are intact.

### Model selection ([notebook 03](../../notebooks/03_training_v3.ipynb))

Fixed before training: each run keeps its best-validation-QWK epoch, and the highest validation QWK wins.

| Candidate | Backbone | Head | Strong aug | Best epoch | Val QWK |
|---|---|---|---|---:|---:|
| `v3_ce` | B0 | CE | no | 5 | 0.889 |
| **`v3_ce_strong`** | B0 | CE | yes | 17 | **0.909** |
| `v3_ord_strong` | B0 | ordinal | yes | 14 | 0.904 |
| `v3_b3_ce_strong` | B3 | CE | yes | 14 | 0.907 |
| `v3_b3_ord_strong` | B3 | ordinal | yes | 3 | 0.905 |

Paired bootstrap on validation: strong augmentation is better than the baseline in 97% of resamples (+0.020). The ordinal head and the B3 backbone differ from the winner by 0.001 to 0.005, which is within noise. The larger and ordinal models overfit sooner. With 2,502 training images, the limit is data, not capacity.

## Explainability findings ([notebook 04](../../notebooks/04_gradcam_v3.ipynb))

- **What the maps cover.** On correct predictions, Grad-CAM (16×16, coarse) often covers regions that could be lesions: exudate-like spots and what look like laser scars. It also often covers the optic disc and the edge of the retina. These are visual impressions, not clinical validation.
- **Moderate predicted as Mild** (17 of 132). Heat sits on a few small spots. For 4 of 5 images, the map for the true class (Moderate) is centred on the optic disc, which is unexplained and could be a shortcut.
- **Background reliance remains.** Heat outside the retina is as dense as inside it: heat-to-area ratio 1.04 against 0.86 in v2, and 39% of images have more than 25% of their heat outside. Replacing the black background without retraining changes predictions significantly:

  | Background replaced with | QWK (from 0.909) | Newly missed referable | Newly caught | p |
  |---|---:|---:|---:|---:|
  | Mid-gray | 0.883 | 12 | 1 | 0.003 |
  | Uniform noise | 0.773 | 16 | 4 | 0.012 |

  v2 shows effects of the same size. Masking made the background constant; it did not make the model ignore it. Every input is masked the same way, so this does not occur in deployment, but the model still uses information outside the retina, possibly the shape of the field of view, which identifies the camera.

## Data quality findings ([notebooks 01](../../notebooks/01_data_cleaning.ipynb) and [06](../../notebooks/06_leakage_analysis.ipynb))

- **Exact duplicates.** 123 groups (251 images). The 30 groups with contradictory grades were removed entirely (62 images), along with 96 extra copies, leaving 3,504 images. 114 dark, bright, blurry or low-retina-area images were reviewed and kept.
- **Same photo, different grades.** Nine pairs are the same photo re-encoded (over 1,000 inliers, cosine 1.00) yet graded differently (3/2, 4/3, 4/2). One photo appears three times with grades 2, 3 and 4. In total, 11 same-eye groups disagree on grade, two of them by 3 grades.
- **Consequences.** These groups are still in the data. The grouped split stops them leaking across sets, but they add contradictory labels exactly where the model is weakest (grades 2 to 4).

## Limitations

- **One source.** Training used a single dataset (APTOS) with noisy labels between grades 2 and 4.
- **Rare grades.** There are few examples: 25 Severe and 39 Proliferative in v3 validation, 25 Mild in IDRiD.
- **Not a zero-shot test.** IDRiD informed the decision to retrain. Several changes were made at once, so the IDRiD gain cannot be attributed to any single one.
- **No patient grouping.** Grouping is by eye; left and right eyes of the same patient cannot be grouped without patient ids.
- **Background.** The model reacts to the background and to the field-of-view boundary (see above).
- **Image geometry.** Non-square crops are stretched to 512×512.
- **Explanations.** Grad-CAM is coarse and does not establish the model's reasoning, and no clinician reviewed hard cases.
- **External rule.** IDRiD comes from one clinic and camera, with images selected for quality. Its grade mix (62.6% referable) differs from APTOS (39%). The pre-specified rule is not met.
- This is not a clinical tool.

## Version history

| Version | Where | What |
|---|---|---|
| v1 | `archive/v1/` (local only, not in git) | First model on a random split that put exact duplicates on both sides. Preliminary; not comparable. |
| v2 | git tag `v2`, `archive/v2/` | Exact duplicates removed, random stratified 80/20 split, Grad-CAM, IDRiD validation (decision: RETRAIN). The full v2 README is kept as [`archive/v2/README_v2.md`](../v2/README_v2.md), and its notebooks are in `archive/v2/notebooks/` with their original outputs. `git checkout v2` restores the exact v2 repository. |
| **v3** | `main` | Retraining described above. The four non-selected candidates are in `archive/v3_candidates/`. |

## Repository structure

    dr-project/
    ├── README.md
    ├── LICENSE, requirements.txt, .gitignore
    ├── src/
    │   ├── clean_data.py            # exact duplicates, unusable images
    │   ├── preprocess.py            # crop, resize, CLAHE, optional background mask
    │   ├── find_near_duplicates.py  # same-eye detection and grouping
    │   ├── make_split.py            # v3 grouped split (and v2 legacy split)
    │   ├── verify_data.py           # file integrity check
    │   ├── dataset.py, model.py, engine.py, gradcam.py
    │   ├── train.py                 # training script
    │   ├── evaluate_final.py        # the single test + IDRiD evaluation
    │   └── prepare_external.py      # IDRiD preparation
    ├── notebooks/
    │   ├── 00_exploration.ipynb
    │   ├── 01_data_cleaning.ipynb
    │   ├── 02_preprocessing.ipynb
    │   ├── 03_training_v3.ipynb
    │   ├── 04_gradcam_v3.ipynb
    │   ├── 05_external_validation_v3.ipynb
    │   └── 06_leakage_analysis.ipynb
    ├── models/                      # v3 winner: config, history, final results, selection record
    └── archive/
        ├── v1/                      # local only
        ├── v2/                      # README_v2.md, notebooks, history
        └── v3_candidates/           # configs and histories of the other candidates

Data, model weights and probability files are not in the repository (see `.gitignore`).

## How to reproduce

Use Python 3.13. Install a CUDA build of torch and torchvision from pytorch.org, then the pinned packages:

    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    pip install -r requirements.txt

Put APTOS 2019 (`train.csv`, `train_images/`) in `data/` and IDRiD "B. Disease Grading" in `data/external/idrid/raw/`. From the project root:

    python -m src.clean_data
    python -m src.preprocess --mask
    python -m src.prepare_external --mask
    python -m src.preprocess                  # unmasked images, only needed for v2 comparisons
    python -m src.prepare_external
    python -m src.find_near_duplicates        # data/eye_groups.csv
    python -m src.make_split                  # data/splits_v3
    python -m src.verify_data

Train and evaluate locally:

    python -m src.train --name v3_ce_strong --strong-aug
    python -m src.evaluate_final --name v3_ce_strong

The reported v3 runs used these same scripts on a Kaggle Tesla T4 GPU, training the five candidates in sequence and then running `evaluate_final.py` once on the winner. Sampling and augmentation are random, so retraining gives slightly different numbers.

To reproduce v2 exactly, run `git checkout v2`, or use `python -m src.make_split --version v2` with the unmasked images and the notebooks in `archive/v2/notebooks/`.

## Next steps (v4)

- **More diverse training data.** Add EyePACS (about 88,000 images from many clinics and cameras, available on Kaggle). This is the change most likely to reduce the IDRiD under-grading.
- **A fresh external test set** that no decision has seen, for example Messidor-2.
- **Background invariance.** Fill the background randomly during training, and crop to a fixed circular field of view so its shape no longer identifies the camera.
- **Label cleaning.** Remove the conflicting same-eye groups, as was done for exact duplicates.
- **Cheap additions,** chosen on validation only: an ensemble of the five candidates, flip test-time augmentation, and QWK-optimised grade cut-offs.
- **IDRiD site adaptation.** Fine-tune on its 413 training images and test once on its 103 test images, reported separately as "adapted".
- **Clinician review** of the hard cases from notebook 04.

## Data sources, citations and license notes

- APTOS 2019: [Kaggle competition](https://www.kaggle.com/c/aptos2019-blindness-detection). Follow its terms; data is not redistributed here.
- IDRiD: Porwal P. et al., "Indian Diabetic Retinopathy Image Dataset (IDRiD): A Database for Diabetic Retinopathy Screening Research", Data 2018, 3(3), 25 ([DOI](https://doi.org/10.3390/data3030025)). CC BY 4.0; credit is required.
- Tan and Le (2019), EfficientNet. Selvaraju et al. (2017), Grad-CAM. Lowe (2004), SIFT. Ross Wightman, PyTorch Image Models (timm).

Project code license: MIT (see `LICENSE`). The datasets and dependencies have their own terms.

Environments: local Windows with an NVIDIA RTX 3070 Laptop GPU, Python 3.13 and torch 2.14.1+cu126; v3 training and notebooks ran on a Kaggle Tesla T4.

## Disclaimer

This is a research prototype, not a medical device, and is not for clinical use.
