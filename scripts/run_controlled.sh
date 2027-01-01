#!/usr/bin/env bash
# Serial evaluation keeps one feature cache for each split.
set -euo pipefail
cd "$(dirname "$0")/../src"
python hard_frozen_transfer.py --tau 0.5 --mass-frac 0.875 --eval-seeds 0,1,2 \
  --from-list gold_final_blacklist.csv --from-list gold_facility_final_blacklist.csv \
  --feat-parquet data/medium_features.parquet --fref-parquet data/medium_ref.parquet \
  --out-csv figs/medium_frozen_ours.csv
python run_hard_sealed.py --step ours --workers 1
