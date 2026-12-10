# Reproducibility notes

This repository rebuilds the MSc project *BreastDetectNet* (Hossain, 2025) from the written report.
The original training notebook was not available when the repository was made, so this page records
what comes straight from the report, what had to be assumed, and two problems in the original evaluation.

## 1. What is taken directly from the report

| Item | Value | Source |
|---|---|---|
| Input | 224 × 224 × 3, pixels scaled to [0, 1] | Sec. 3.3, 3.8 |
| Stem | Conv 7×7/2 (32) → LeakyReLU → BN → MaxPool 3×3/2 → Conv 3×3 (64) → LeakyReLU → BN → MaxPool 5×5/2 | Sec. 3.8, Fig. 3.4 |
| Inception blocks | 1a, 1b, pool, 2a, 2b, pool, 3a with filter counts of Fig. 3.4 | Fig. 3.4 |
| Head | Conv 1×1 (320) and Conv 3×3 (320), each clipped ReLU → BN; GAP; Dense 512 ReLU; Dropout 0.5; Dense 3 softmax | Sec. 3.8 |
| Parameters | 2,832,403 total, 1,472 non-trainable | Sec. 3.8 |
| Augmentation | rotation ±30°, shifts 30 px, zoom 0.9–1.1, horizontal flip | Sec. 3.3 |
| Split | 10% stratified test, remaining 80/20 train/val | Sec. 3.3 |
| Training | batch 16, 30 epochs, ReduceLROnPlateau, early stopping | Sec. 3.10 |

**Check:** the rebuilt network has exactly 2,832,403 parameters, 1,472 of them non-trainable, the
same as the report (`tests/test_model.py`). This confirms the layer layout and filter counts.

Note: the "output size" column of Fig. 3.4 lists 512, 640 and 1024 channels after blocks 2a, 2b and 3a.
The filter counts in the same table add up to 384, 480 and 768, and only those values give the
reported parameter count, so the output-size column was a typo.

## 2. Assumptions (not stated in the report)

| Item | Choice here | Where to change |
|---|---|---|
| Optimizer and learning rate | Adam, 1e-3 (BreastDetectNet), 1e-4 (baselines) | `configs/*.yaml` |
| LeakyReLU slope | 0.3 (Keras default) | `build_breastdetectnet(leaky_relu_slope=…)` |
| Clipped ReLU cap | 6.0 | `build_breastdetectnet(clipped_relu_max=…)` |
| Activation inside inception branches | ReLU, no BatchNorm | `inception_module` |
| ReduceLROnPlateau / EarlyStopping patience | 3 / 10 epochs on val loss | `configs/*.yaml` |
| Baseline heads | ImageNet weights, GAP → Dropout 0.5 → softmax, full fine-tuning | `baselines.py` |
| Baseline input preprocessing | each backbone's ImageNet preprocessing | `baselines.py` |

If the original notebook turns up, update these values and record the change here.

## 3. Problems found in the original evaluation

### 3.1 Segmentation masks were used as training and test images

BUSI ships each ultrasound image together with its tumour mask(s) in the same class folder
(`benign (1).png`, `benign (1)_mask.png`, …). The report's counts show the masks were loaded as images:

| | Ultrasound images | Mask files | Total = count used in report |
|---|---:|---:|---:|
| benign | 437 | 454 | **891** |
| malignant | 210 | 211 | **421** |
| normal | 133 | 133 | **266** |
| all | 780 | 798 | **1,578** |

The test set size (154 ≈ 10% of 1,578) and its class counts (88 / 42 / 24) match this as well.

Why it matters: about half of the test "images" were masks, which are binary shapes rather than
ultrasound scans. A mask of a normal case is entirely black, so it is trivial to classify, and the shape
of a mask carries strong class information. The reported 90% accuracy therefore does not measure
performance on real ultrasound images.

**Fix:** the default `clean` protocol in `breastdetectnet/data.py` drops every `*_mask*` file and removes
exact duplicate images before splitting. The `thesis` protocol is kept only so the two can be compared.

### 3.2 One figure in the report is duplicated

Fig. 4.2(iii) (EfficientNetB0) is the same image as Fig. 4.2(i) (ResNet50), although the text and
Table 04 give different numbers for EfficientNetB0. Its confusion matrix cannot be recovered from the report.

### 3.3 Other limits of the original setup

* One random split and one training run per model: no error bars, so differences of 2–4 points between
  models are within noise for a 154-image test set. `scripts/run_experiments.sh` uses 5 seeds.
* Precision, recall and F1 in the report are support-weighted averages, which favour the large benign
  class. Malignant sensitivity, the clinically important number, was 73.8% for BreastDetectNet.
  `metrics.py` reports macro averages and per-class sensitivity and specificity.
* BUSI is reported to contain near-duplicate images (e.g. [arXiv:2508.17768](https://arxiv.org/abs/2508.17768)).
  Only exact duplicates are removed here; perceptual-hash deduplication is a possible next step.
* No external test set. Testing on a second ultrasound dataset (e.g. BUS-BRA or UDIAT) would show
  whether the model generalises beyond one hospital and one scanner.

## 4. Status of results

| Result | Status |
|---|---|
| Thesis numbers (`results/thesis_v1.json`) | From the report. Thesis protocol, affected by 3.1. |
| Clean-protocol benchmark (`results/benchmark.md`) | **To be produced** by running `scripts/run_experiments.sh` (e.g. in the Kaggle notebook). |
