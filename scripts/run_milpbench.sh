#!/usr/bin/env bash
# Frozen-model transfer on the six medium/hard settings.
set -euo pipefail
root="$(cd "${1:?Pass the MILPBench data directory}" && pwd)"
cd "$(dirname "$0")/../src"
python ../scripts/check_milpbench.py "$root"
for family in sc mvc is; do
  for scale in medium hard; do
    python milpbench_run.py --mode test --family "$family" --scale "$scale" \
      --root "$root" --out-dir "runs/$family/$scale" \
      --model "figs/milpbench_$family/gbdt_easy.joblib" \
      --fallback-nolp-model "figs/milpbench_$family/gbdt_easy_nolp.joblib" \
      --tau-a 60 --lp-timelimit 120 --lp-method auto --lp-collapse-gate \
      --half-tau 0.5 --half-eps 1e-6 --rho 0.96 --rho-nolp 0.825 \
      --threads 8 --seed 0 --mip-gap 0.005
  done
done
