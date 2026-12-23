# Diabetic Retinopathy Grading

A PyTorch project for five-class diabetic retinopathy (DR) grading from retinal fundus photographs. It is trained on APTOS 2019 and EyePACS, and tested on **Messidor-2**, a hospital network and camera never used for training or for any decision.

**Current version: v4.** v3 graded APTOS well but did not generalise: on new cameras it under-graded, and it reacted to the black background. v4 adds EyePACS to training, crops every image to the same fixed shape, randomises the background during training and removes conflicting same-eye labels. Every decision was fixed in a protocol written before training ([`docs/PROTOCOL_v4.md`](docs/PROTOCOL_v4.md)).

- **Messidor-2** (1,744 gradable images, France, sealed until the final run):
  - v4 reaches QWK **0.846**, referable-DR AUC **0.956** and sensitivity **0.926** at specificity 0.805;
  - v3 on the same images: QWK 0.522, AUC 0.848, sensitivity 0.383;
  - pre-specified rule: **KEEP**. v3 had been INCONCLUSIVE and v2 RETRAIN (on IDRiD).
- **APTOS test:** QWK 0.918 against 0.910 for v3, so the gain on new cameras cost nothing on APTOS.
- **IDRiD** (India): QWK 0.828 against 0.735 for v3. After fine-tuning on 330 local images, v4 reaches QWK 0.841 and accuracy 0.738 on the 103-image IDRiD test set.
- **Background shortcut:**
  - Grad-CAM heat outside the retina falls from 1.04–1.05 to 0.60–0.77 times the density inside it.
  - Replacing the background moves v4's QWK by at most 0.01; v3 lost 85 referable eyes on Messidor-2.

Student project, Digital Health Engineering, UM6SS. Author: Zakaria OUAKIL
License: MIT

## Key results (v4)

Model: an ensemble of two timm EfficientNets, B0 (epoch 16) and B3 (epoch 18), trained with cross-entropy and label smoothing 0.1. Inputs use the fixed crop and horizontal-flip test-time augmentation. Grades come from cut-offs on the expected grade (0.87, 1.50, 2.31, 3.28), and an eye is flagged as referable (grade 2 or higher) when the summed probability of grades 2–4 reaches **0.20**. All of these settings were chosen on validation only ([notebook 07](notebooks/07_training_v4.ipynb)).

### All test sets, v4 against v3 on the same images ([notebook 08](notebooks/08_evaluation_v4.ipynb))

Bootstrap 95% CIs (2,000 resamples). v3 is used exactly as it was evaluated: masked image, no TTA, threshold 0.5.

| Test set | n | QWK v3 | **QWK v4** (95% CI) | AUC v3 | **AUC v4** (95% CI) | Sens. v4 | Spec. v4 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Messidor-2** (primary, first use) | 1,744 | 0.522 | **0.846** (0.825–0.864) | 0.848 | **0.956** (0.944–0.967) | 0.926 | 0.805 |
| IDRiD, all | 516 | 0.735 | **0.828** (0.794–0.858) | 0.933 | **0.970** (0.957–0.981) | 0.898 | 0.917 |
| IDRiD, official test | 103 | 0.569 | **0.711** (0.602–0.801) | 0.878 | 0.927 (0.874–0.966) | 0.828 | 0.820 |
| APTOS test | 500 | 0.910 | 0.918 (0.893–0.939) | 0.976 | 0.982 (0.972–0.991) | 0.990 | 0.901 |
| EyePACS test (internal for v4) | 4,436 | 0.491 | 0.838 (0.821–0.854) | 0.806 | 0.956 (0.947–0.964) | 0.899 | 0.878 |

- **Messidor-2:** the paired v4 − v3 difference is +0.324 QWK (0.284–0.365) and +0.108 AUC (0.087–0.128). On the same images, v4 flags 248 referable eyes that v3 misses, and the reverse never happens.
- **APTOS:** v4 and v3 are indistinguishable (difference +0.008, CI −0.013 to 0.032).
- **EyePACS** is part of v4's training data, so the comparison with v3 there is not fair.
- **The trade-off:** v4 is more sensitive and less specific than v3 everywhere. On Messidor-2, about one healthy eye in five would be referred.

**Pre-specified rule** (unchanged since v2): KEEP if referable AUC ≥ 0.95, sensitivity ≥ 0.85 and QWK ≥ 0.80; RETRAIN if any is below 0.90, 0.75 or 0.70 respectively; otherwise INCONCLUSIVE.

| | Referable AUC | Sensitivity | QWK | Overall |
|---|---|---|---|---|
| v2 on IDRiD | 0.910 | 0.678 | 0.645 | RETRAIN |
| v3 on IDRiD | 0.933 | 0.789 | 0.735 | INCONCLUSIVE |
| **v4 on Messidor-2** | **0.956** | **0.926** | **0.846** | **KEEP** |

The AUC criterion is met by a small margin: the lower end of its 95% CI is 0.944.

**Errors:**
- On Messidor-2, 97.9% of grades are within one grade of the truth. Most errors fall between No DR and Mild, the boundary that graders also disagree on most.
- On IDRiD, advanced disease is under-graded: 53 of 93 Severe images are predicted Moderate.

**Literature context (referable DR, Messidor-2).**
- Gulshan et al. (JAMA 2016) report AUC 0.990, with a much larger private training set graded several times per image.
- Voets et al. (PLoS ONE 2019) replicated that work on public EyePACS data and reported AUC 0.853.

v4 lies between the two. The definitions of referable DR and the Messidor-2 distributions differ slightly between studies, so these figures give an order of magnitude, not a ranking.

### IDRiD site adaptation

The B3 model was fine-tuned on the 413 IDRiD training images: 330 to train, 83 to choose the epoch. It was then tested once on the 103 test images (`src/adapt_idrid.py`).

| IDRiD test (103) | v3 | v4 | **v4 site-adapted** (95% CI) |
|---|---:|---:|---:|
| QWK | 0.569 | 0.711 | **0.841** (0.751–0.912) |
| Accuracy | 0.379 | 0.544 | **0.738** (0.651–0.816) |
| Referable AUC | 0.878 | 0.927 | **0.972** (0.938–0.994) |

A few hundred local images are enough to align v4 with IDRiD's grading convention. The winning team of the IDRiD 2018 challenge reached about 0.75 exact-grade accuracy. That challenge also scored macular oedema, and 103 images give a wide interval, so the two results are comparable only roughly.

## What changed in v4, and why

1. **EyePACS in training.** It adds 88,702 images from a US screening network with many cameras, using the 512-px resized Kaggle copy. The split is 90/5/5 **by patient**, so both eyes of a patient stay in the same set, stratified by the patient's worst grade.
   - Each epoch samples 20,000 images: 25% come from APTOS, and within each dataset grades are weighted by count^−0.5.
   - A cross-dataset check (ImageNet embeddings, then SIFT + RANSAC, ≥ 20 inliers, as in v3) found **0 matches** between EyePACS and APTOS val/test, IDRiD or Messidor-2.
2. **Fixed crop.** Every image, in training and at test time, is cut to the same centred shape: the circle cut at |x|, |y| ≤ 0.38 of the image side, which covers 57% of the image. The shape lies inside the field of view of 98.5% of the training images. The outline of the retina can no longer identify the camera. The price is that the retinal periphery is discarded.
3. **Random background.** During training, 80% of images get a grey, coloured or noise background outside the shape, so the background carries no information about the grade.
4. **Label cleaning.** The 8 APTOS same-eye groups with conflicting grades (17 images) are removed from training.
5. **Validation-only choices.**
   - Two candidates: EfficientNet-B0 and B3, 20 epochs each.
   - Selection score: the mean of APTOS-val and EyePACS-val QWK.
   - The ensemble is kept only if it gains ≥ 0.005; it gains 0.005. The grade cut-offs are kept only if they gain ≥ 0.005; they gain 0.019.
   - The referral threshold is the highest that keeps pooled validation sensitivity ≥ 0.90.
6. **One sealed test.** Messidor-2 grades (Krause et al. 2018, adjudicated by three retina specialists) were read for the first time in the single run of `src/evaluate_v4.py`, and that script refuses to run twice.

| Candidate (validation) | Best epoch | APTOS QWK | EyePACS QWK | Score |
|---|---:|---:|---:|---:|
| `v4_b0` (EfficientNet-B0) | 16 | 0.903 | 0.805 | 0.854 |
| `v4_b3` (EfficientNet-B3) | 18 | 0.905 | 0.807 | 0.856 |
| **ensemble + cut-offs** | | | | **0.880** |

## Explainability and robustness ([notebook 09](notebooks/09_gradcam_v4.ipynb))

- **v4 looks at the retina.** Heat density outside the retina, relative to inside, falls as follows; the hottest pixel then lies outside the retina in only 4–8% of v4 maps:

  | | v3 | v4 |
  |---|---:|---:|
  | APTOS val | 1.04 | 0.60 |
  | Messidor-2 | 1.05 | 0.77 |
  | Messidor-2, hottest pixel outside the retina | 33.5% of maps | 8% of maps |

  On correct predictions, v4's heat covers compact retinal regions such as haemorrhage-like spots and pale areas.
- **Background stress test.** The background is replaced by grey, bright or noise, without retraining:

  | Messidor-2, background replaced with | v3 QWK (from 0.522) | v3 newly missed | v4 QWK (from 0.846) | v4 newly missed / caught |
  |---|---:|---:|---:|---:|
  | Mid-grey | 0.359 | 85 | 0.849 | 0 / 9 |
  | Bright grey | 0.352 | 69 | 0.849 | 0 / 10 |
  | Noise | 0.317 | 104 | 0.841 | 3 / 8 |

  v4's QWK moves by at most 0.01 on both test sets. **But the pre-registered test fails.** It required no significant McNemar test in either direction, and on Messidor-2 grey backgrounds make v4 catch 9–10 *more* referable eyes (p ≤ 0.004). The remaining effect is small and goes in the safe direction.
- **What remains.**
  - A small hot spot in the top-left corner appears in every v4 map, probably a border effect of the network.
  - Some Moderate eyes are missed with high confidence. Their lesions are either faint or lie in the periphery that the crop removes.

## Limitations

- **Specificity.** 0.805 on Messidor-2, against 0.995 for v3, partly because of the low screening threshold.
- **Background test.** It fails by the pre-registered rule, in the safe direction (see above).
- **Margins.** The Messidor-2 AUC clears 0.95 only narrowly.
- **Hard boundaries.** Mild against No DR is still the weakest boundary, and IDRiD's advanced grades are under-graded without adaptation.
- **Fixed crop.** The retinal periphery (43% of the image) is not seen.
- **Clean tests.** APTOS test was read once by v3, and IDRiD informed earlier versions. Only Messidor-2 is a first-time test. Several changes were made at once, so the gain cannot be attributed to any single one.
- **Explanations.** Grad-CAM is coarse (16×16), and no clinician reviewed the hard cases.
- This is not a clinical tool.

## Version history

| Version | Where | What |
|---|---|---|
| v1 | `archive/v1/` (local only, not in git) | First model on a random split that put exact duplicates on both sides. Preliminary; not comparable. |
| v2 | git tag `v2`, `archive/v2/` | Exact duplicates removed, random 80/20 split, Grad-CAM, IDRiD validation (decision: RETRAIN). |
| v3 | git tag `v3`, [`archive/v3/README_v3.md`](archive/v3/README_v3.md), notebooks 03–06 | Same-eye leakage fixed, held-out APTOS test (QWK 0.910), masked background, five candidates (decision on IDRiD: INCONCLUSIVE). Its weights are kept in `models/` for the v4 comparison. |
| **v4** | `main` | EyePACS, fixed crop, random backgrounds, ensemble; Messidor-2 decision: **KEEP**. |

## Repository structure

    dr-project/
    ├── README.md
    ├── LICENSE, requirements.txt, .gitignore
    ├── docs/PROTOCOL_v4.md          # v4 protocol, written before training
    ├── src/
    │   ├── clean_data.py            # exact duplicates, unusable images
    │   ├── preprocess.py            # crop, resize, CLAHE, background mask
    │   ├── find_near_duplicates.py  # same-eye detection and grouping
    │   ├── make_split.py            # v3 grouped split (and v2 legacy split)
    │   ├── verify_data.py           # file integrity check
    │   ├── dataset.py, model.py, engine.py, gradcam.py
    │   ├── prepare_external.py      # IDRiD preparation
    │   ├── train.py, evaluate_final.py                      # v3
    │   ├── prepare_v4.py            # EyePACS + Messidor-2 preprocessing, patient split, cross-dataset check
    │   ├── train_v4.py              # fixed crop, random background, mixed sampling
    │   ├── evaluate_v4.py           # the single final v4 evaluation
    │   └── adapt_idrid.py           # IDRiD site adaptation
    ├── notebooks/
    │   ├── 00_exploration, 01_data_cleaning, 02_preprocessing
    │   ├── 03_training_v3, 04_gradcam_v3, 05_external_validation_v3, 06_leakage_analysis
    │   └── 07_training_v4, 08_evaluation_v4, 09_gradcam_v4
    ├── models/
    │   ├── v4/                      # v4 configs, histories, selection, final results, IDRiD adaptation
    │   └── (v3 winner)              # config, history, final results
    └── archive/
        ├── v1/                      # local only
        ├── v2/                      # README_v2.md, notebooks, history
        ├── v3/                      # README_v3.md
        └── v3_candidates/           # the other v3 candidates

Data, model weights and probability files are not in the repository (see `.gitignore`).

## How to reproduce

Use Python 3.13. Install a CUDA build of torch and torchvision from pytorch.org, then `pip install -r requirements.txt`.

1. **v3 data pipeline** (APTOS in `data/`, IDRiD "B. Disease Grading" in `data/external/idrid/raw/`): see [`archive/v3/README_v3.md`](archive/v3/README_v3.md). It produces `data/processed_512_masked`, `data/splits_v3` and the masked IDRiD images.
2. **EyePACS and Messidor-2.**
   - Sources on Kaggle: `benjaminwarner/resized-2015-2019-blindness-detection-images` and `xyaustin/messidor2`.
   - Run `python -m src.prepare_v4`. It preprocesses both datasets, writes the EyePACS patient split, and runs the cross-dataset same-eye check.
   - Messidor-2 grades (`google-brain/messidor2-dr-grades`) are needed only by the final evaluation.
3. **Train and evaluate.**

       python -m src.train_v4 --name v4_b0 --arch efficientnet_b0 --root <v4 root> --out models/v4
       python -m src.train_v4 --name v4_b3 --arch efficientnet_b3 --root <v4 root> --out models/v4
       python -m src.evaluate_v4 --models models/v4 --root <v4 root> --v3 models/v3_ce_strong_best.pth \
           --messidor-grades messidor_data.csv --out models/v4
       python -m src.adapt_idrid --models models/v4 --selection models/v4/selection_v4.json \
           --idrid data/external/idrid --out models/v4

   The `<v4 root>` folder holds `aptos/`, `eyepacs_512/`, `messidor2_512/`, `idrid/`, `prep/` and `splits_v3/`.

All reported v4 runs used these scripts on Kaggle (CPU for preparation, Tesla T4 GPU for the rest): about 8.6 h of training for both models, and a few minutes for evaluation. Sampling and augmentation are random, so retraining gives slightly different numbers.

## Next steps (v5)

- **A larger crop,** or a crop that keeps the periphery, to test whether the confident Moderate misses are lesions outside the fixed shape.
- **Specificity.** Report and tune the operating point for a real screening programme, for example a second threshold for high-specificity use.
- **Background neutrality.** Close the remaining stress-test effect, for example with test-time background randomisation or a different mix of fills during training.
- **The corner artefact** in the Grad-CAM maps: check padding, or use higher-resolution explanations.
- **Clinician review** of the hard cases from notebooks 04 and 09.

## Data sources, citations and license notes

- **APTOS 2019:** [Kaggle competition](https://www.kaggle.com/c/aptos2019-blindness-detection). EyePACS: [Kaggle Diabetic Retinopathy Detection (2015)](https://www.kaggle.com/c/diabetic-retinopathy-detection), using the resized copy by B. Warner. Follow each competition's terms; no data is redistributed here.
- **IDRiD:** Porwal P. et al., Data 2018, 3(3), 25 ([DOI](https://doi.org/10.3390/data3030025)), CC BY 4.0.
- **Messidor-2:**
  - Decencière E. et al., Image Analysis & Stereology 2014; Abràmoff M.D. et al., JAMA Ophthalmology 2013. Images are courtesy of the Messidor program partners (see [ADCIS](https://www.adcis.net/en/third-party/messidor2/)).
  - Adjudicated grades: Krause J. et al., Ophthalmology 2018.
- **Literature comparison:** Gulshan V. et al., JAMA 2016;316(22):2402–2410. Voets M., Møllersen K., Bongo L.A., PLoS ONE 2019;14(6):e0217541.
- **Methods:** Tan and Le (2019), EfficientNet; Selvaraju et al. (2017), Grad-CAM; Lowe (2004), SIFT; Ross Wightman, PyTorch Image Models (timm).

Project code license: MIT (see `LICENSE`). The datasets and dependencies have their own terms.

## Disclaimer

This is a research prototype, not a medical device, and is not for clinical use.
