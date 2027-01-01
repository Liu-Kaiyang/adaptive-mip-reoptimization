"""Shared helpers for hard frozen-transfer evaluation."""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from oracle_actionability import solve_once

FROZEN_LB_R = {"setcover": 0.02, "auction": 0.40, "facility": 0.70}


def load_ours_rows(csv_path: str, mass_frac: float) -> pd.DataFrame:
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"ours CSV not found: {csv_path}")
    df = pd.read_csv(csv_path)
    m = df[
        (df["policy"] == "gbdt_mass")
        & (df["condition"] == "reopen")
        & (np.isclose(df["mass_frac"].astype(float), float(mass_frac)))
    ].copy()
    if len(m) == 0:
        raise SystemExit(
            f"no gbdt_mass@{mass_frac} reopen rows in {csv_path}"
        )
    return m.sort_values(["family", "idx", "seed"]).reset_index(drop=True)


def load_fref_map(path: str) -> dict[tuple[str, str, int, int], dict]:
    if not path or not os.path.isfile(path):
        return {}
    df = pd.read_parquet(path)
    out: dict[tuple[str, str, int, int], dict] = {}
    for r in df.itertuples(index=False):
        k = (str(r.family), str(r.size), int(r.idx), int(r.seed))
        out[k] = dict(
            f_ref=float(r.f_ref),
            sense=str(getattr(r, "sense", "minimize")),
            status=str(getattr(r, "status", "")),
            proven=bool(getattr(r, "proven", getattr(r, "status", "") == "optimal")),
            wall=float(getattr(r, "f_ref_wall", float("nan"))),
        )
    return out


def resolve_fstar(
    family: str,
    size: str,
    idx: int,
    seed: int,
    backend: str,
    fstar_timelimit: float,
    fref_map: dict[tuple[str, str, int, int], dict] | None,
) -> dict | None:
    key = (str(family), str(size), int(idx), int(seed))
    if fref_map and key in fref_map:
        ref = fref_map[key]
        if np.isfinite(ref["f_ref"]):
            return dict(
                status="optimal" if ref.get("proven") else ref.get("status", "optimal"),
                primal=ref["f_ref"],
                sense=ref["sense"],
                sol=None,
                wall_total=ref.get("wall", float("nan")),
            )
    base = solve_once(family, int(idx), size, int(seed), float(fstar_timelimit), backend)
    if base["status"] != "optimal" or base.get("primal") is None:
        return None
    return base
