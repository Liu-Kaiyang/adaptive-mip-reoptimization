#!/usr/bin/env python3
"""Compute diagnostic medians for the hard frozen-transfer runs."""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

OURS = "figs/hard_frozen_ours.csv"
UNREST = "figs/hard_baseline_unrestricted.csv"
LB = "figs/hard_baseline_lb.csv"
VF = "figs/hard_baseline_vf.csv"
OUT = "figs/hard_frozen_table.csv"
OUT_TXT = "figs/hard_frozen_table.txt"

FAM_ORDER = ["setcover", "auction", "facility"]
FAM_LABEL = {"setcover": "SC", "auction": "Auction", "facility": "Facility"}


def inst_median(df: pd.DataFrame, gap_col: str, time_col: str, free_col: str | None):
  """Median over seeds per instance, then median over instances per family."""
  keys = ["family", "idx"]
  g = df.groupby(keys, as_index=False).agg(
      gap=(gap_col, "median"),
      time_e2e=(time_col, "median"),
      free_frac=(free_col, "median") if free_col and free_col in df.columns else ("gap", "count"),
  )
  if free_col is None or free_col not in df.columns:
      g = g.drop(columns=["free_frac"], errors="ignore")
  return g.groupby("family").agg(
      gap_med=("gap", "median"),
      time_med=("time_e2e", "median"),
      free_frac_med=("free_frac", "median") if "free_frac" in g.columns else ("gap", "count"),
      n_inst=("idx", "nunique"),
  )


def ours_better_rate(ours: pd.DataFrame, base: pd.DataFrame) -> dict[str, float]:
    m = ours.merge(
        base, on=["family", "size", "idx", "seed"],
        suffixes=("_ours", "_base"),
    )
    out = {}
    for fam, g in m.groupby("family"):
        out[str(fam)] = float((g["gap_ours"] < g["gap_base"] - 1e-12).mean())
    return out


def main():
    if not os.path.isfile(OURS):
        raise SystemExit(f"missing {OURS}")

    ours = pd.read_csv(OURS)
    ours = ours[ours.condition == "reopen"].copy()

    rows_gap = []
    rows_time = []
    rows_free = []

    ours_med = inst_median(ours, "gap", "time_e2e", "free_frac")
    rows_gap.append(("Ours (frozen)", ours_med["gap_med"]))
    rows_time.append(("Ours (frozen)", ours_med["time_med"]))
    rows_free.append(("Median free vars (%)", 100 * ours_med["free_frac_med"]))

    for label, path, tcol in [
        ("Unrestricted", UNREST, "time_wall"),
        ("Local Branching", LB, "time_e2e_lb"),
        ("Value-Fixing", VF, "time_e2e"),
    ]:
        if not os.path.isfile(path):
            print(f"[skip] {path} not found")
            continue
        df = pd.read_csv(path)
        med = inst_median(df, "gap", tcol, None)
        rows_gap.append((label, med["gap_med"]))
        rows_time.append((label, med["time_med"]))
        better = ours_better_rate(ours, df)
        print(f"Ours better vs {label}: {better}")

    gap_tbl = pd.DataFrame({name: s for name, s in rows_gap}).T
    gap_tbl.columns = [FAM_LABEL.get(c, c) for c in gap_tbl.columns]
    time_tbl = pd.DataFrame({name: s for name, s in rows_time}).T
    time_tbl.columns = [FAM_LABEL.get(c, c) for c in time_tbl.columns]
    free_tbl = pd.DataFrame({name: s for name, s in rows_free}).T
    free_tbl.columns = [FAM_LABEL.get(c, c) for c in free_tbl.columns]

    os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
    with open(OUT_TXT, "w") as f:
        f.write("Hard frozen transfer — instance-level medians\n")
        f.write("All models/hyperparameters frozen; no retrain/retune on hard.\n\n")
        f.write("Gap (median)\n")
        f.write(gap_tbl.to_string())
        f.write("\n\nT_E2E (median, s)\n")
        f.write(time_tbl.to_string())
        f.write("\n\n")
        f.write(free_tbl.to_string())
        f.write("\n")

    pd.concat({"gap": gap_tbl, "time_e2e": time_tbl, "free_pct": free_tbl}).to_csv(OUT)
    print(f"Wrote {OUT_TXT}")
    print(open(OUT_TXT).read())


if __name__ == "__main__":
    main()
