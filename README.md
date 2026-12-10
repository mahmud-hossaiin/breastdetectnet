# BreastDetectNet

**An Inception-module CNN for breast cancer classification from ultrasound images, with a leakage-free benchmark on BUSI.**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras%203-orange)
<!-- Add once published:
[![Hugging Face Model](https://img.shields.io/badge/🤗%20Model-breastdetectnet-yellow)](https://huggingface.co/YOUR_HF_USERNAME/breastdetectnet)
[![Hugging Face Space](https://img.shields.io/badge/🤗%20Demo-Space-yellow)](https://huggingface.co/spaces/YOUR_HF_USERNAME/breastdetectnet)
[![Kaggle](https://img.shields.io/badge/Kaggle-notebook-20BEFF)](https://www.kaggle.com/code/YOUR_KAGGLE_USERNAME/breastdetectnet-busi-benchmark)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.XXXXXXX.svg)](https://doi.org/10.5281/zenodo.XXXXXXX)
-->

> Research code. Not a medical device and not for diagnosis.

BreastDetectNet is a compact (2.8M parameter) convolutional network that sorts breast ultrasound images
into **benign**, **malignant** and **normal**. It was developed as my MSc Data Science project at
Middlesex University London and is compared here with fine-tuned ResNet50, VGG16 and EfficientNetB0.

This repository is a clean, reproducible rebuild of that project. While rebuilding it I found that the
original evaluation loaded BUSI's segmentation masks as if they were ultrasound images. The default
pipeline here fixes that, and the [reproducibility notes](docs/REPRODUCIBILITY.md) document the issue and
every assumption made.

## Highlights

- **Exact architecture reconstruction:** 2,832,403 parameters, matching the original report to the last parameter (checked by a unit test).
- **Leakage-free data protocol:** masks excluded, exact duplicates removed, stratified splits saved to CSV.
- **Fair comparison:** all four models trained on identical splits over 5 seeds, reported as mean ± std.
- **Clinically meaningful metrics:** per-class sensitivity and specificity (especially for malignant cases), macro F1 and ROC-AUC, not just accuracy.

## Method

![Architecture table from the report](docs/figures/thesis_architecture_table.png)

| Stage | Layers |
|---|---|
| Stem | Conv 7×7/2 (32) → LeakyReLU → BatchNorm → MaxPool · Conv 3×3 (64) → LeakyReLU → BatchNorm → MaxPool |
| Feature extraction | Inception 1a, 1b → MaxPool → Inception 2a, 2b → MaxPool → Inception 3a (each with 1×1 reductions) |
| Refinement | Conv 1×1 (320) and Conv 3×3 (320), clipped ReLU + BatchNorm |
| Classifier | Global average pooling → Dense 512 (ReLU) → Dropout 0.5 → Dense 3 (softmax) |

Training: 224 × 224 inputs scaled to [0, 1]; augmentation by rotation (±30°), shifts (30 px), zoom (0.9–1.1)
and horizontal flips; batch size 16; up to 30 epochs with ReduceLROnPlateau and early stopping.

## Results

### Clean protocol (this repository)

Run `scripts/run_experiments.sh` or the Kaggle notebook to produce `results/benchmark.md`.

| Model | Params | Accuracy | Macro F1 | Malignant sensitivity | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| BreastDetectNet | 2.8M | _pending_ | _pending_ | _pending_ | _pending_ |
| ResNet50 | 23.6M | _pending_ | _pending_ | _pending_ | _pending_ |
| VGG16 | 14.7M | _pending_ | _pending_ | _pending_ | _pending_ |
| EfficientNetB0 | 4.0M | _pending_ | _pending_ | _pending_ | _pending_ |

### Original MSc report (for reference only)

Single split, test set of 154 files that included segmentation masks. Weighted averages.

| Model | Accuracy | Precision | Recall | F1 | Malignant sensitivity |
|---|---:|---:|---:|---:|---:|
| BreastDetectNet | 90 | 91 | 90 | 90 | 73.8 |
| VGG16 | 88 | 89 | 88 | 88 | 73.8 |
| ResNet50 | 86 | 87 | 86 | 86 | 71.4 |
| EfficientNetB0 | 82 | 83 | 82 | 81 | n/a |

<p float="left">
  <img src="docs/figures/thesis_cm_breastdetectnet.png" width="45%" alt="Confusion matrix, BreastDetectNet, original report"/>
  <img src="docs/figures/thesis_training_accuracy.png" width="45%" alt="Training curves, original report"/>
</p>

Even in the original setting, about 1 in 4 malignant cases was classified as benign. Malignant
sensitivity is the number to improve.

## Quick start

```bash
git clone https://github.com/YOUR_GITHUB_USERNAME/breastdetectnet.git
cd breastdetectnet
pip install -e ".[dev]"
pytest -q                                  # checks the architecture matches the report
```

Get BUSI from the [original source](https://doi.org/10.1016/j.dib.2019.104863) or
[Kaggle](https://www.kaggle.com/datasets/aryashah2k/breast-ultrasound-images-dataset) and point
`--data-dir` at the folder holding `benign/`, `malignant/` and `normal/`. The images are not redistributed here.

```bash
# Train and evaluate one model
python -m breastdetectnet.train --config configs/breastdetectnet.yaml \
    --data-dir data/Dataset_BUSI_with_GT --output-dir runs/clean/breastdetectnet/seed0 --seed 0

# Full benchmark: 4 models x 5 seeds + the original protocol (GPU recommended)
bash scripts/run_experiments.sh data/Dataset_BUSI_with_GT

# Predict
python -m breastdetectnet.predict --model runs/clean/breastdetectnet/seed0/best.keras path/to/image.png
```

Each run folder holds `best.keras`, `metrics.json`, `confusion_matrix.png`, `training_curves.png`,
`history.csv`, `splits.csv` and `config_used.json`.

## Repository layout

```
src/breastdetectnet/   model.py (BreastDetectNet) · baselines.py · data.py · metrics.py · train.py · predict.py
configs/               one YAML per model; ASSUMPTION marks values not in the original report
scripts/               run_experiments.sh · summarize.py · push_to_hub.py
notebooks/             kaggle_busi_benchmark.ipynb
hf_space/              Gradio demo for a Hugging Face Space
results/               thesis_v1.json (original numbers) · benchmark.md (after running)
docs/                  REPRODUCIBILITY.md · PUBLISHING.md · figures/
tests/                 architecture and metric checks
```

## Limitations

BUSI is small (780 images), single-centre and benign-heavy, and has near-duplicate images. No external
test set has been used yet. See [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md).

## Roadmap

- [ ] Clean-protocol benchmark over 5 seeds
- [ ] Class-weighted / focal loss to raise malignant sensitivity
- [ ] Grad-CAM explanations
- [ ] External validation on a second ultrasound dataset (e.g. BUS-BRA)
- [ ] Vision Transformer and segmentation-guided variants (future work in the report)

## Citation

If this code helps your work, please cite it (GitHub's "Cite this repository" button uses [CITATION.cff](CITATION.cff)):

```bibtex
@software{hossain_breastdetectnet_2025,
  author = {Hossain, Mahmud},
  title  = {BreastDetectNet: An Inception-Module CNN for Breast Cancer Classification from Ultrasound Images},
  year   = {2025},
  url    = {https://github.com/YOUR_GITHUB_USERNAME/breastdetectnet}
}
```

and the dataset: Al-Dhabyani W., Gomaa M., Khaled H., Fahmy A. *Dataset of breast ultrasound images.* Data in Brief 28 (2020) 104863.

## Acknowledgements

Supervised by Dr Ali Khoshkholghi, Faculty of Science and Technology, Middlesex University London.

## Licence

Code: [MIT](LICENSE). BUSI images remain under their original terms.
