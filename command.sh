#!/usr/bin/env bash
set -euo pipefail

# Best 1D config: sector-level hierarchical d + per-climber Goldilocks,
# neg_ratio=5, long ADVI. Matches website/notebook 1D schema.
uv run python train_bayesian.py \
  --method advi \
  --n-iter 2000000 \
  --batch-size 4096 \
  --draws 3000 \
  --lr 0.003 \
  --neg-ratio 5.0 \
  --eval-every 50000 \
  --seed 42 \
  --hierarchy sector \
  --per-climber-try \
  --n-dims 1 \
  "$@"
