---
license: mit
library_name: keras
tags:
  - image-classification
  - medical-imaging
  - ultrasound
  - breast-cancer
  - tensorflow
datasets:
  - BUSI
pipeline_tag: image-classification
---

# BreastDetectNet

An Inception-style convolutional network (2.8M parameters) that classifies breast ultrasound images
as **benign**, **malignant** or **normal**. Trained on the public BUSI dataset.

> **Research use only.** This model is not a medical device, has not been clinically validated and must
> not be used to diagnose, screen or treat anyone.

- **Developer:** Mahmud Hossain (MSc Data Science project, Middlesex University London, supervised by Dr Ali Khoshkholghi)
- **Code:** https://github.com/YOUR_GITHUB_USERNAME/breastdetectnet
- **Demo:** https://huggingface.co/spaces/YOUR_HF_USERNAME/breastdetectnet
- **Licence:** MIT (code and weights). The BUSI images keep their own terms.

## Model details

| | |
|---|---|
| Architecture | Conv stem (7×7, 3×3) → 5 Inception blocks with 1×1 reduction → two 320-filter convs → GAP → Dense 512 → softmax(3) |
| Parameters | 2,832,403 |
| Input | RGB 224 × 224, pixels in [0, 1] |
| Output | Probabilities for (benign, malignant, normal) |
| Framework | TensorFlow / Keras 3 |

## Intended use

Benchmarking and teaching: comparing small custom CNNs with ImageNet transfer learning on breast
ultrasound. Out of scope: any clinical or patient-facing use, other imaging modalities, images from
scanners or populations unlike BUSI.

## Training data

BUSI ([Al-Dhabyani et al., 2020](https://doi.org/10.1016/j.dib.2019.104863)): 780 ultrasound images from
600 women aged 25–75, collected in 2018 at one hospital in Cairo, Egypt (437 benign, 210 malignant,
133 normal). Masks are excluded and exact duplicates removed. Split: stratified 10% test, then 80/20
train/validation. The exact split for these weights is in `splits.csv`.

## Evaluation

<!-- Fill in from metrics.json / results/benchmark.md after training on the clean protocol. -->

| Metric (clean protocol, test set) | Value |
|---|---|
| Accuracy | _to fill_ |
| Macro F1 | _to fill_ |
| Malignant sensitivity | _to fill_ |
| Malignant specificity | _to fill_ |
| ROC-AUC (macro, one-vs-rest) | _to fill_ |

The original MSc report gave 90% accuracy, but on a protocol that mixed segmentation masks with
ultrasound images. Those numbers are not comparable; see `docs/REPRODUCIBILITY.md` in the code repository.

## Limitations and risks

- Small, single-centre dataset; performance on other hospitals or scanners is unknown.
- Classes are imbalanced (benign-heavy); malignant cases are the ones most often missed.
- BUSI contains near-duplicate images, which can make test scores optimistic.
- No calibration or uncertainty estimate; probabilities should not be read as clinical risk.

## How to use

```python
import keras, numpy as np
from huggingface_hub import hf_hub_download
from PIL import Image

model = keras.saving.load_model(hf_hub_download("YOUR_HF_USERNAME/breastdetectnet", "breastdetectnet.keras"))
x = np.asarray(Image.open("scan.png").convert("RGB").resize((224, 224)), dtype="float32")[None] / 255.0
print(dict(zip(["benign", "malignant", "normal"], model.predict(x)[0])))
```

## Citation

```bibtex
@software{hossain_breastdetectnet_2025,
  author  = {Hossain, Mahmud},
  title   = {BreastDetectNet: An Inception-Module CNN for Breast Cancer Classification from Ultrasound Images},
  year    = {2025},
  url     = {https://github.com/YOUR_GITHUB_USERNAME/breastdetectnet}
}
```
