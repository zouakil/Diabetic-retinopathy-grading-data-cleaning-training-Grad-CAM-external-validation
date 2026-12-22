# v4 protocol (fixed before training)

This file is committed **before any v4 model is trained**. Its git timestamp is the proof. Any later change is a new commit with its reason, and it is reported in the README.

## Goals
v3 left two problems:
1. **External generalization.** IDRiD QWK was 0.735, with systematic under-grading of Severe and Proliferative.
2. **The background shortcut.** Filling the area outside the retina with grey changed predictions (12 vs 1 newly missed referable eyes, p = 0.003).

v4 must improve the first and remove the second, under the same discipline: every choice is made on validation data, and each test set is used once.

## Data
| Role | Data | Notes |
|---|---|---|
| Train | APTOS v3 train (2,502) **minus same-eye groups whose images carry different grades** | the v3 val and test sets are unchanged |
| Train | EyePACS 2015 train + test (≈88.7k graded images), **90 %** of patients | resized copy: Kaggle `benjaminwarner/resized-2015-2019-blindness-detection-images` |
| Validation | APTOS v3 val (502) **and** EyePACS val (5 % of patients) | model selection, threshold, cut-offs, ensemble choice |
| Test, internal | APTOS v3 test (500) and EyePACS test (5 % of patients) | APTOS test was already used once by v3: it is used here **only** for the v3 vs v4 comparison |
| Test, external, **primary** | **Messidor-2** (1,748 images, France, Topcon camera), adjudicated grades by 3 retina specialists (Krause et al. 2018, Kaggle `google-brain/messidor2-dr-grades`), gradable images only | **sealed**: grades are not read before the final evaluation |
| Test, external, secondary | IDRiD (516) | not zero-shot (it informed v3 and v4), comparison with v2/v3 only |
| Adaptation | IDRiD 413 train images → fine-tune; IDRiD 103 test images | reported separately as "site-adapted" |

- The EyePACS split is **grouped by patient** (both eyes together) and stratified by the patient's worst grade.
- **Cross-dataset leakage check:** the v3 method (ImageNet embeddings, then SIFT + RANSAC ≥ 20 inliers) is run between EyePACS and APTOS, IDRiD and Messidor-2. Any EyePACS image matching an APTOS val/test, IDRiD or Messidor-2 image is **removed from EyePACS (all of its splits)**. Matches with APTOS train images are kept.

## Preprocessing
- **Unchanged from v3:** crop, 512 × 512, CLAHE, field-of-view mask.
- **New: fixed crop.** Every image (train and test) is cut to the same shape: a centred circle intersected with horizontal and vertical bands. The bands are chosen on **training images only**, as the largest shape contained in the field of view of ≥ 95 % of them. The outline then no longer identifies the camera.
- **New: random background (training only).** Outside the retina, each training image is filled with probability 0.8 by one of: a random grey level, a random colour, or Gaussian noise. With probability 0.2 it stays black. At test time the background is black, as in v3.

## Candidates
Common settings:
- 512 px, cross-entropy with label smoothing 0.1, strong augmentation (v3), AdamW (lr 3e-4, weight decay 1e-2);
- 1 warm-up epoch, then cosine decay; mixed precision; seed 42;
- **an epoch is 20,000 sampled images**: 20 epochs, patience 6; a run also stops before an epoch that would pass Kaggle's 12-hour session limit (best epoch kept, reported);
- sampling: APTOS makes up 25 % of each epoch, and within each dataset grades are balanced with power 0.5.

| Name | Backbone |
|---|---|
| `v4_b0` | EfficientNet-B0 |
| `v4_b3` | EfficientNet-B3 |

## Selection (on validation only)
- **Selection score:** the mean of APTOS-val QWK and EyePACS-val QWK. It is computed with horizontal-flip TTA.
- **Epoch:** each candidate keeps its epoch with the best selection score.
- **Winner:** the candidate with the higher score. If the **ensemble** (mean probabilities of both) beats the best single model by ≥ 0.005, the ensemble is the final model.
- **Grade cut-offs:** they are optimised on the expected grade over the pooled validation sets, and kept only if they raise the selection score by ≥ 0.005. Otherwise the prediction is the argmax.
- **Referable threshold:** the highest threshold with sensitivity ≥ 0.90 on the pooled validation sets (as in v3).

## Final evaluation (once, on the final model only)
- APTOS test, EyePACS test, IDRiD 516 and IDRiD 103, then Messidor-2, opened last.
- Metrics: QWK, accuracy, referable AUC, sensitivity and specificity at the validation threshold, all with bootstrap 95 % CIs (2,000 resamples). Paired v3 vs v4 comparisons use the same images.
- **Pre-specified rule, applied to Messidor-2:**
  - **KEEP** if referable AUC ≥ 0.95, sensitivity ≥ 0.85 and QWK ≥ 0.80;
  - **RETRAIN** if any is below 0.90, 0.75 or 0.70 respectively;
  - otherwise **INCONCLUSIVE** (unchanged from v2 and v3).
- **Background stress test** (APTOS val, as in v3, plus Messidor-2): fill with mid-grey, bright, noise. **Success** if no McNemar test on newly missed vs newly caught referable eyes is significant at p < 0.05, and QWK changes by less than 0.01.
- **IDRiD site adaptation**, after the above:
  - fine-tune the final single model on the 413 IDRiD train images, using 20 % of them to choose the epoch;
  - test once on the 103 IDRiD test images;
  - report as "site-adapted", next to the IDRiD 2018 challenge.

## What would count as v4 failing
- If Messidor-2 gives RETRAIN, or the background test fails, it is reported as such.
- Nothing is retuned on Messidor-2.
