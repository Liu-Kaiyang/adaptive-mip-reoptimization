#!/usr/bin/env python3
"""
run_hard_sealed.py — Full frozen hard transfer: Ours + baselines (3×5×3)

All models/hyperparameters frozen before hard eval; no retrain/retune.

Usage:
    python run_hard_sealed.py --step ours --workers 4
    python run_hard_sealed.py --step baselines --workers 4
    python run_hard_sealed.py --step all --workers 4
    python run_hard_sealed.py --step table
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
PY = os.environ.get("HARD_EVAL_PYTHON", sys.executable)

OURS_CSV = "figs/hard_frozen_ours.csv"
OURS_SUMMARY = "figs/hard_frozen_ours_summary.csv"
FREF = "data/hard_fref_cache.parquet"
FEAT = "data/correction_features_hard_infer.parquet"
SEALED = "hard_sealed_blacklist.csv"
MASS = "0.875"
FAMILY_RADII = "setcover:0.02,auction:0.40,facility:0.70"


def run(cmd: list[str], log_path: str) -> int:
    os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
    print(f"\n>>> {' '.join(cmd)}", flush=True)
    with open(log_path, "w") as logf:
        proc = subprocess.Popen(
            cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="", flush=True)
            logf.write(line)
        return proc.wait()


def step_ours(workers: int, eval_seeds: str) -> int:
    return run([
        PY, "hard_frozen_transfer.py",
        "--method", "ours", "--tau", "1.0",
        "--from-list", SEALED,
        "--eval-seeds", eval_seeds,
        "--workers", "1",  # keep a single feature file for Value Fixing
        "--feat-parquet", FEAT,
        "--fref-parquet", FREF,
        "--out-csv", OURS_CSV,
        "--out-summary-csv", OURS_SUMMARY,
    ], "figs/hard_sealed_ours.log")


def step_baselines(workers: int) -> int:
    if not os.path.isfile(OURS_CSV):
        raise SystemExit(f"missing {OURS_CSV}; run --step ours first")
    common = [
        "--mass-frac", MASS,
        "--ours-csv", OURS_CSV,
        "--fref-parquet", FREF,
        "--workers", str(workers),
    ]
    steps = [
        ([PY, "baseline_unrestricted_matched.py", *common,
          "--out-csv", "figs/hard_baseline_unrestricted.csv",
          "--out-summary-csv", "figs/hard_baseline_unrestricted_summary.csv"],
         "figs/hard_baseline_unrestricted.log"),
        ([PY, "baseline_local_branching.py", *common, "--anchor-tau", "1.0",
          "--family-radii", FAMILY_RADII,
          "--out-csv", "figs/hard_baseline_lb.csv",
          "--out-summary-csv", "figs/hard_baseline_lb_summary.csv"],
         "figs/hard_baseline_lb.log"),
        ([PY, "baseline_value_fixing.py", *common, "--anchor-tau", "1.0",
          "--value-model", "models/correction_gbdt_value.joblib",
          "--feat-parquet", FEAT,
          "--out-csv", "figs/hard_baseline_vf.csv",
          "--out-summary-csv", "figs/hard_baseline_vf_summary.csv"],
         "figs/hard_baseline_vf.log"),
    ]
    rc = 0
    for cmd, log in steps:
        rc = run(cmd, log) or rc
    return rc


def step_table() -> int:
    return run([PY, "hard_aggregate_table.py"], "figs/hard_table.log")


def main():
    p = argparse.ArgumentParser(description="Run full hard sealed frozen transfer")
    p.add_argument("--step", default="all",
                   choices=["ours", "baselines", "table", "all"])
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--eval-seeds", default="0,1,2")
    a = p.parse_args()

    if a.step in ("ours", "all"):
        rc = step_ours(a.workers, a.eval_seeds)
        if rc != 0:
            raise SystemExit(rc)
    if a.step in ("baselines", "all"):
        rc = step_baselines(a.workers)
        if rc != 0:
            raise SystemExit(rc)
    if a.step in ("table", "all"):
        rc = step_table()
        if rc != 0:
            raise SystemExit(rc)


if __name__ == "__main__":
    main()
