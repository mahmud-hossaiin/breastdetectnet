#!/usr/bin/env bash
# Full benchmark: 4 models x 5 seeds on the clean protocol, plus BreastDetectNet on
# the original thesis protocol for comparison. Needs a GPU (a free Kaggle GPU is enough).
# Usage: bash scripts/run_experiments.sh /path/to/Dataset_BUSI_with_GT
set -euo pipefail
DATA=${1:?path to BUSI folder with benign/ malignant/ normal/}
SEEDS="${SEEDS:-0 1 2 3 4}"

for seed in $SEEDS; do
  # One split per seed, shared by all models so the comparison is paired.
  python -m breastdetectnet.train --config configs/breastdetectnet.yaml --data-dir "$DATA" \
    --seed "$seed" --output-dir "runs/clean/breastdetectnet/seed$seed"
  for m in resnet50 vgg16 efficientnetb0; do
    python -m breastdetectnet.train --config "configs/$m.yaml" --data-dir "$DATA" --seed "$seed" \
      --splits "runs/clean/breastdetectnet/seed$seed/splits.csv" --output-dir "runs/clean/$m/seed$seed"
  done
  python -m breastdetectnet.train --config configs/breastdetectnet.yaml --data-dir "$DATA" \
    --seed "$seed" --protocol thesis --output-dir "runs/thesis/breastdetectnet/seed$seed"
done

python scripts/summarize.py runs --out results/benchmark.md
