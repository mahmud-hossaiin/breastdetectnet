"""Classify one ultrasound image with a trained model.

    python -m breastdetectnet.predict --model runs/bdn_clean_seed42/best.keras image.png

Research use only. Not a medical device and not for diagnosis.
"""

from __future__ import annotations

import argparse

import keras
import numpy as np

from . import baselines  # noqa: F401  (registers custom layers for loading)
from .data import load_image
from .model import CLASS_NAMES


def predict(model: keras.Model, image_path: str, image_size: int = 224) -> dict:
    x = load_image(image_path, image_size)[None, ...]
    probs = np.asarray(model.predict(x, verbose=0))[0]
    return {c: float(p) for c, p in zip(CLASS_NAMES, probs)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("images", nargs="+")
    args = ap.parse_args(argv)
    model = keras.saving.load_model(args.model)
    for path in args.images:
        probs = predict(model, path)
        top = max(probs, key=probs.get)
        print(f"{path}: {top} ({probs[top]:.1%})  " + "  ".join(f"{k}={v:.3f}" for k, v in probs.items()))


if __name__ == "__main__":
    main()
