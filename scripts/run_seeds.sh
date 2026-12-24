#!/usr/bin/env bash
# The whole study for seeds 42, 43 and 44, then the combined file. The timings only count on an idle machine.
# usage: scripts/run_seeds.sh   (a GPU is used for training if there is one)
set -euo pipefail
cd "$(dirname "$0")/.."
for seed in 43 44; do
  config="$(mktemp)"
  sed "s/^seed: .*/seed: $seed/" configs/default.yaml >"$config"
  python scripts/run_all.py --config "$config" --results-dir "results/seeds/$seed" --skip-jax
done
# Seed 42 comes last, so its checkpoints are the ones that stay in artifacts/ckpt for run_gpu.py.
python scripts/run_all.py
python scripts/summarize_seeds.py results results/seeds/43 results/seeds/44
