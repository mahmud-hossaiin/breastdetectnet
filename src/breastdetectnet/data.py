"""Data handling for the BUSI breast ultrasound dataset.

Two split protocols are supported:

* ``clean`` (default, recommended): uses only the 780 original ultrasound images.
  Segmentation masks (``*_mask*.png``) are excluded and exact duplicate images
  are removed before splitting, so no image or mask can appear in two splits.
* ``thesis``: reproduces the original MSc protocol, which treated every PNG in the
  class folders (780 images + 798 masks = 1,578 files) as a training example.
  Kept only so the thesis numbers can be compared. See docs/REPRODUCIBILITY.md.

Both protocols hold out 10% of the data as a stratified test set and split the
rest 80/20 into train and validation, as in Sec. 3.3 of the thesis.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
import tensorflow as tf
from keras import layers
from sklearn.model_selection import train_test_split

from .model import CLASS_NAMES

AUTOTUNE = tf.data.AUTOTUNE


def _md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def scan_busi(data_dir: str | Path, protocol: str = "clean") -> pd.DataFrame:
    """List the images of a BUSI folder laid out as ``<data_dir>/<class>/*.png``."""
    if protocol not in {"clean", "thesis"}:
        raise ValueError("protocol must be 'clean' or 'thesis'")
    data_dir = Path(data_dir)
    rows = []
    for label in CLASS_NAMES:
        class_dir = data_dir / label
        if not class_dir.is_dir():
            raise FileNotFoundError(f"Missing class folder: {class_dir}")
        for path in sorted(class_dir.glob("*.png")):
            is_mask = "_mask" in path.stem
            if protocol == "clean" and is_mask:
                continue
            rows.append({"filepath": str(path), "label": label, "is_mask": is_mask})
    df = pd.DataFrame(rows)
    if protocol == "clean":
        df["md5"] = [_md5(Path(p)) for p in df.filepath]
        n_before = len(df)
        df = df.drop_duplicates("md5").drop(columns="md5")
        if len(df) < n_before:
            print(f"Removed {n_before - len(df)} exact duplicate image(s).")
    return df.reset_index(drop=True)


def make_splits(
    df: pd.DataFrame, test_size: float = 0.10, val_size: float = 0.20, seed: int = 42
) -> pd.DataFrame:
    """Stratified test / train / val split. Returns ``df`` with a ``split`` column."""
    trainval, test = train_test_split(df, test_size=test_size, stratify=df.label, random_state=seed)
    train, val = train_test_split(trainval, test_size=val_size, stratify=trainval.label, random_state=seed)
    out = pd.concat([train.assign(split="train"), val.assign(split="val"), test.assign(split="test")])
    return out.reset_index(drop=True)


def augmentation(seed: int = 42, image_size: int = 224) -> tf.keras.Sequential:
    """Augmentations from Sec. 3.3: rotation +-30 deg, shift 30 px, zoom 0.9-1.1, h-flip."""
    shift = 30 / image_size
    return tf.keras.Sequential(
        [
            layers.RandomRotation(30 / 360, fill_mode="nearest", seed=seed),
            layers.RandomTranslation(shift, shift, fill_mode="nearest", seed=seed),
            layers.RandomZoom(0.1, fill_mode="nearest", seed=seed),
            layers.RandomFlip("horizontal", seed=seed),
        ],
        name="augmentation",
    )


def load_image(path, image_size: int = 224):
    img = tf.io.decode_png(tf.io.read_file(path), channels=3)
    img = tf.image.resize(img, (image_size, image_size))
    return img / 255.0  # pixels scaled to [0, 1]


def make_dataset(
    split_df: pd.DataFrame,
    image_size: int = 224,
    batch_size: int = 16,
    training: bool = False,
    seed: int = 42,
) -> tf.data.Dataset:
    labels = split_df.label.map({c: i for i, c in enumerate(CLASS_NAMES)}).values
    ds = tf.data.Dataset.from_tensor_slices((split_df.filepath.values, labels))
    if training:
        ds = ds.shuffle(len(split_df), seed=seed, reshuffle_each_iteration=True)
    ds = ds.map(
        lambda p, y: (load_image(p, image_size), tf.one_hot(y, len(CLASS_NAMES))),
        num_parallel_calls=AUTOTUNE,
    )
    ds = ds.batch(batch_size)
    if training:
        aug = augmentation(seed, image_size)
        ds = ds.map(lambda x, y: (aug(x, training=True), y), num_parallel_calls=AUTOTUNE)
    return ds.prefetch(AUTOTUNE)
