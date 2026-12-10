"""Train and evaluate a model on BUSI.

Example:
    python -m breastdetectnet.train --config configs/breastdetectnet.yaml \
        --data-dir data/Dataset_BUSI_with_GT --output-dir runs/bdn_clean_seed42
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import keras
import numpy as np
import pandas as pd
import yaml
from sklearn.utils.class_weight import compute_class_weight

from .baselines import build_transfer_model
from .data import make_dataset, make_splits, scan_busi
from .metrics import compute_metrics, plot_confusion_matrix, plot_history, save_json
from .model import CLASS_NAMES, build_breastdetectnet


def build_model(cfg: dict) -> keras.Model:
    size = cfg["image_size"]
    if cfg["model"] == "breastdetectnet":
        return build_breastdetectnet(input_shape=(size, size, 3), **cfg.get("model_kwargs", {}))
    return build_transfer_model(cfg["model"], input_shape=(size, size, 3), **cfg.get("model_kwargs", {}))


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--data-dir", required=True, help="Folder holding benign/ malignant/ normal/")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--splits", help="Reuse an existing splits.csv instead of making one")
    ap.add_argument("--protocol", choices=["clean", "thesis"], help="Overrides the config")
    ap.add_argument("--seed", type=int, help="Overrides the config")
    ap.add_argument("--epochs", type=int, help="Overrides the config")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    cfg = yaml.safe_load(Path(args.config).read_text())
    for key in ("protocol", "seed", "epochs"):
        if getattr(args, key) is not None:
            cfg[key] = getattr(args, key)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    keras.utils.set_random_seed(cfg["seed"])

    if args.splits:
        splits = pd.read_csv(args.splits)
    else:
        splits = make_splits(scan_busi(args.data_dir, cfg["protocol"]), seed=cfg["seed"])
    splits.to_csv(out / "splits.csv", index=False)
    print(splits.groupby(["split", "label"]).size().unstack(fill_value=0))

    kw = dict(image_size=cfg["image_size"], batch_size=cfg["batch_size"], seed=cfg["seed"])
    train_df, val_df, test_df = (splits[splits.split == s] for s in ("train", "val", "test"))
    train_ds = make_dataset(train_df, training=True, **kw)
    val_ds = make_dataset(val_df, **kw)
    test_ds = make_dataset(test_df, **kw)

    class_weight = None
    if cfg.get("class_weighting"):
        y = train_df.label.map({c: i for i, c in enumerate(CLASS_NAMES)}).values
        w = compute_class_weight("balanced", classes=np.arange(len(CLASS_NAMES)), y=y)
        class_weight = dict(enumerate(w))

    model = build_model(cfg)
    model.compile(
        optimizer=keras.optimizers.Adam(cfg["learning_rate"]),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    callbacks = [
        keras.callbacks.ModelCheckpoint(out / "best.keras", monitor="val_loss", save_best_only=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=cfg["lr_patience"], min_lr=1e-6),
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=cfg["early_stop_patience"], restore_best_weights=True),
        keras.callbacks.CSVLogger(out / "history.csv"),
    ]
    history = model.fit(train_ds, validation_data=val_ds, epochs=cfg["epochs"],
                        callbacks=callbacks, class_weight=class_weight)
    plot_history(history.history, out / "training_curves.png")

    y_prob = model.predict(test_ds)
    y_true = test_df.label.map({c: i for i, c in enumerate(CLASS_NAMES)}).values
    metrics = compute_metrics(y_true, y_prob)
    metrics.update(model=cfg["model"], protocol=cfg["protocol"], seed=cfg["seed"],
                   params=int(model.count_params()))
    save_json(metrics, out / "metrics.json")
    save_json(cfg, out / "config_used.json")
    plot_confusion_matrix(metrics["confusion_matrix"], out / "confusion_matrix.png",
                          title=f"{cfg['model']} ({cfg['protocol']} split)")
    print(json.dumps({k: metrics[k] for k in ("accuracy", "macro", "per_class")}, indent=2))


if __name__ == "__main__":
    main()
