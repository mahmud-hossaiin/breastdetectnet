"""Aggregate runs/<protocol>/<model>/seed*/metrics.json into a mean +- std table."""

import argparse
import json
from pathlib import Path

import numpy as np

COLS = [
    ("Accuracy", lambda m: m["accuracy"]),
    ("Macro F1", lambda m: m["macro"]["f1"]),
    ("Malignant sensitivity", lambda m: m["per_class"]["malignant"]["sensitivity"]),
    ("Malignant specificity", lambda m: m["per_class"]["malignant"]["specificity"]),
    ("ROC-AUC (macro OvR)", lambda m: m["roc_auc_ovr_macro"] or float("nan")),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs_dir")
    ap.add_argument("--out", default="results/benchmark.md")
    args = ap.parse_args()

    groups = {}
    for f in sorted(Path(args.runs_dir).glob("*/*/seed*/metrics.json")):
        m = json.loads(f.read_text())
        groups.setdefault((m["protocol"], m["model"], m["params"]), []).append(m)

    lines = ["| Protocol | Model | Params | Seeds | " + " | ".join(c for c, _ in COLS) + " |",
             "|---|---|---:|---:|" + "---:|" * len(COLS)]
    for (protocol, model, params), ms in sorted(groups.items()):
        cells = []
        for _, get in COLS:
            v = np.array([get(m) for m in ms]) * 100
            cells.append(f"{v.mean():.1f} ± {v.std(ddof=1) if len(v) > 1 else 0:.1f}")
        lines.append(f"| {protocol} | {model} | {params/1e6:.1f}M | {len(ms)} | " + " | ".join(cells) + " |")
    table = "\n".join(lines)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(table + "\n")
    print(table)


if __name__ == "__main__":
    main()
