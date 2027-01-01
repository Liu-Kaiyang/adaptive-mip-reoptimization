#!/usr/bin/env python3
"""
baseline_local_branching.py — Strong baseline: Local Branching @ matched E2E budget

Given the same feasible anchor x^A (τ_A=0.5 s) as our method, add

    Δ(x, x^A) ≤ h

on binary variables I, where

    Δ = Σ_{i: x^A_i=0} x_i + Σ_{i: x^A_i=1} (1 - x_i)

and sweep normalized radius

    r = h / |I| ∈ {0.01, 0.02, 0.05, 0.10, 0.20, 0.40, 0.70}
    h = max(1, ⌊r |I|⌋)

Fair timing (same per-instance E2E budget as ours at mass τ=0.875):

    T_LBsolve = max(ε, T_ours − T_anchor − T_LBsetup)

LB does NOT pay root-LP / GBDT cost — that residual budget goes to the solver.

Facility: Hamming only over the 100 binary open vars; continuous recourse stays free.

Usage:
    python baseline_local_branching.py --mass-frac 0.875 --workers 4 \\
      --out-csv figs/baseline_local_branching.csv \\
      --out-summary-csv figs/baseline_local_branching_summary.csv
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
from pyscipopt import quicksum

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from anchor_reopening import quality_gap  # noqa: E402
from collect import build_model  # noqa: E402
from hard_eval_common import (  # noqa: E402
    FROZEN_LB_R,
    load_fref_map,
    load_ours_rows,
    resolve_fstar,
)
from nearest_optimal import hamming_distance  # noqa: E402
from oracle_actionability import objective_sense, solve_once  # noqa: E402

MASS_CSV = {
    "setcover": "figs/e2e_gbdt_mass_setcover.csv",
    "auction": "figs/e2e_gbdt_mass_auction.csv",
    "facility": "figs/e2e_gbdt_mass_facility.csv",
}

DEFAULT_RADII = (0.01, 0.02, 0.05, 0.10, 0.20, 0.40, 0.70)
ANCHOR_TAU = 0.5


def load_method_rows(
    mass_frac: float,
    families: list[str],
    ours_csv: str = "",
) -> pd.DataFrame:
    if ours_csv:
        df = load_ours_rows(ours_csv, mass_frac)
        if families:
            df = df[df.family.isin(families)].copy()
        return df.reset_index(drop=True)
    parts = []
    for fam in families:
        parts.append(load_ours_rows(MASS_CSV[fam], mass_frac))
    return pd.concat(parts, ignore_index=True).sort_values(
        ["family", "idx", "seed"]
    ).reset_index(drop=True)


def parse_family_radii(spec: str) -> dict[str, float]:
    out: dict[str, float] = {}
    if not spec.strip():
        return out
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        fam, val = part.split(":", 1)
        out[fam.strip()] = float(val.strip())
    return out


def binary_core_names(name_to_var: dict) -> list[str]:
    """Strict BINARY vars only (Facility continuous excluded)."""
    out = []
    for n, v in name_to_var.items():
        if str(v.vtype()).upper() == "BINARY":
            out.append(n)
    return out


def add_local_branching_cons(
    m,
    name_to_var: dict,
    x_anchor: dict[str, float],
    bin_core: list[str],
    h: int,
) -> int:
    """Add Δ(x, x^A) ≤ h. Returns number of binary vars in the constraint."""
    terms = []
    n_used = 0
    for n in bin_core:
        v = name_to_var.get(n)
        if v is None or n not in x_anchor:
            continue
        xa = float(x_anchor[n])
        if xa >= 0.5:
            terms.append(1.0 - v)
        else:
            terms.append(v)
        n_used += 1
    if not terms:
        raise RuntimeError("empty Local Branching support")
    m.addCons(quicksum(terms) <= float(h), name="local_branching")
    return n_used


def solve_local_branching(
    family: str,
    idx: int,
    size: str,
    seed: int,
    backend: str,
    x_anchor: dict[str, float],
    h: int,
    solve_timelimit: float,
) -> dict:
    """Build MIP + LB cons + MIP-start from x^A; optimize under solve_timelimit."""
    t_all0 = time.perf_counter()
    m = build_model(family, gen_seed=idx, backend=backend, size=size)
    m.hideOutput()
    m.setParam("randomization/randomseedshift", int(seed))
    m.setParam("randomization/permutevars", True)
    m.setParam("randomization/permutationseed", int(seed))

    name_to_var = {v.name: v for v in m.getVars(transformed=False)}
    bin_core = binary_core_names(name_to_var)
    n_I = len(bin_core)
    h_use = max(1, min(int(h), max(1, n_I)))

    n_lb = add_local_branching_cons(m, name_to_var, x_anchor, bin_core, h_use)

    # Standard LB: inject anchor as feasible incumbent
    try:
        s0 = m.createSol()
        for n, val in x_anchor.items():
            v = name_to_var.get(n)
            if v is None:
                continue
            m.setSolVal(s0, v, float(val))
        m.addSol(s0)
    except Exception:
        pass

    t_setup = time.perf_counter() - t_all0
    # remaining budget after setup (caller already subtracted T_anchor)
    t_lim = max(0.05, float(solve_timelimit) - t_setup)
    m.setParam("limits/time", t_lim)

    t_opt0 = time.perf_counter()
    m.optimize()
    wall_opt = time.perf_counter() - t_opt0
    wall_total = time.perf_counter() - t_all0

    status = m.getStatus()
    sol: dict[str, float] = {}
    try:
        nsols = int(m.getNSols())
    except Exception:
        nsols = 1 if status == "optimal" else 0
    if status == "optimal" or nsols > 0:
        for v in m.getVars(transformed=False):
            try:
                sol[v.name] = float(m.getVal(v))
            except Exception:
                pass

    sense = objective_sense(m)
    primal = None
    if status != "infeasible":
        try:
            primal = float(m.getPrimalbound())
        except Exception:
            primal = None

    ham = hamming_distance(sol, x_anchor, bin_core) if sol else None

    return dict(
        status=status,
        primal=primal,
        sense=sense,
        sol=sol,
        wall_setup=t_setup,
        wall_opt=wall_opt,
        wall_total=wall_total,
        scip_time=float(m.getSolvingTime()),
        solve_timelimit_set=t_lim,
        nnodes=int(m.getNNodes()),
        n_I=n_I,
        n_lb=n_lb,
        h=h_use,
        hamming=ham,
    )


def _worker(payload: tuple) -> list[dict]:
    (
        family, size, idx, seed,
        t_e2e, t_anchor, gap_method, gap_anchor,
        free_frac, n_free, mass_frac,
        radii, fstar_timelimit, backend, anchor_tau, fref_parquet,
    ) = payload
    tag = f"{family}/{size}/{idx:04d}/seed{seed}"

    fref_map = load_fref_map(fref_parquet) if fref_parquet else {}
    base = resolve_fstar(
        family, size, int(idx), int(seed), backend, fstar_timelimit, fref_map,
    )
    if base is None:
        print(f"[skip] {tag} no reference objective", flush=True)
        return []

    anc = solve_once(family, int(idx), size, int(seed), float(anchor_tau), backend)
    if not anc.get("sol") or anc.get("primal") is None:
        print(f"[skip] {tag} no anchor", flush=True)
        return []

    f_star = float(base["primal"])
    sense = str(base.get("sense") or "minimize")
    xA = anc["sol"]
    # Prefer method CSV timings for the matched budget (same Table-2 protocol)
    T_ours = float(t_e2e)
    T_anc = float(t_anchor)
    residual0 = max(0.05, T_ours - T_anc)

    rows: list[dict] = []

    # Peek |I| once (BINARY only)
    m_peek = build_model(family, gen_seed=int(idx), backend=backend, size=size)
    m_peek.hideOutput()
    n_to_v = {v.name: v for v in m_peek.getVars(transformed=False)}
    bin_core = binary_core_names(n_to_v)
    n_I = len(bin_core)
    del m_peek

    for r in radii:
        h = max(1, int(np.floor(float(r) * n_I)))
        # residual already excludes T_anchor; setup carved from residual inside solver
        lb = solve_local_branching(
            family, int(idx), size, int(seed), backend, xA, h, residual0,
        )
        obj = lb["primal"]
        gap_lb = quality_gap(
            float(obj) if obj is not None else None, f_star, sense,
        )
        t_e2e_lb = T_anc + float(lb["wall_total"])
        print(
            f"[{tag}] r={r:.3f} h={lb['h']}/{n_I}  "
            f"gap_method={float(gap_method):.4f} gap_LB={gap_lb:.4f}  "
            f"Tlim_solve={lb['solve_timelimit_set']:.3f}s  "
            f"wall_LB={lb['wall_total']:.3f}s  status={lb['status']}",
            flush=True,
        )
        rows.append(dict(
            family=family, size=size, idx=int(idx), seed=int(seed),
            condition="local_branching",
            mass_frac=float(mass_frac),
            radius_frac=float(r),
            h=int(lb["h"]),
            n_I=int(n_I),
            free_frac_method=float(free_frac),
            n_free_method=int(n_free),
            h_vs_n_free=int(lb["h"]) - int(n_free),
            t_e2e_method=T_ours,
            time_anchor_method=T_anc,
            t_residual_budget=float(residual0),
            time_lb_setup=float(lb["wall_setup"]),
            time_lb_opt=float(lb["wall_opt"]),
            time_lb_wall=float(lb["wall_total"]),
            time_e2e_lb=float(t_e2e_lb),
            gap_method=float(gap_method),
            gap_anchor=float(gap_anchor),
            gap=float(gap_lb) if gap_lb == gap_lb else float("nan"),
            recovery_vs_anchor=(
                float(gap_anchor) - float(gap_lb)
                if gap_lb == gap_lb else float("nan")
            ),
            hamming=lb["hamming"],
            status=str(lb["status"]),
            nnodes=int(lb["nnodes"]),
            f_star=f_star,
            sense=sense,
        ))
    return rows


def build_summary(df: pd.DataFrame) -> pd.DataFrame:
    if len(df) == 0:
        return df
    df = df.copy()
    df["method_better"] = df["gap_method"] < df["gap"] - 1e-12
    df["lb_better"] = df["gap"] < df["gap_method"] - 1e-12
    df["method_opt"] = df["gap_method"] <= 1e-9
    df["lb_opt"] = df["gap"] <= 1e-9
    return (
        df.groupby(["family", "radius_frac"], as_index=False)
        .agg(
            n=("gap", "count"),
            h_med=("h", "median"),
            n_I_med=("n_I", "median"),
            gap_method_med=("gap_method", "median"),
            gap_lb_med=("gap", "median"),
            gap_anchor_med=("gap_anchor", "median"),
            t_e2e_method_med=("t_e2e_method", "median"),
            time_e2e_lb_med=("time_e2e_lb", "median"),
            time_lb_wall_med=("time_lb_wall", "median"),
            n_free_method_med=("n_free_method", "median"),
            frac_method_better=("method_better", "mean"),
            frac_lb_better=("lb_better", "mean"),
            frac_method_optimal=("method_opt", "mean"),
            frac_lb_optimal=("lb_opt", "mean"),
        )
        .sort_values(["family", "radius_frac"])
    )


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--mass-frac", type=float, default=0.875)
    p.add_argument("--families", default="setcover,auction,facility")
    p.add_argument(
        "--radii",
        default=",".join(str(x) for x in DEFAULT_RADII),
        help="normalized LB radii r=h/|I|",
    )
    p.add_argument("--backend", default="ecole")
    p.add_argument("--fstar-timelimit", type=float, default=3600.0)
    p.add_argument("--fref-parquet", default="")
    p.add_argument("--ours-csv", default="")
    p.add_argument(
        "--family-radii",
        default="",
        help="frozen LB radii per family, e.g. setcover:0.02,auction:0.40,facility:0.70",
    )
    p.add_argument("--anchor-tau", type=float, default=ANCHOR_TAU)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit", type=int, default=0, help="debug: first N instance-seeds")
    p.add_argument("--out-csv", default="figs/baseline_local_branching.csv")
    p.add_argument(
        "--out-summary-csv",
        default="figs/baseline_local_branching_summary.csv",
    )
    a = p.parse_args()

    families = [x.strip() for x in a.families.split(",") if x.strip()]
    family_radii = parse_family_radii(a.family_radii)
    radii = [float(x) for x in a.radii.split(",") if x.strip()]
    method = load_method_rows(a.mass_frac, families, ours_csv=a.ours_csv)
    # unique (family,size,idx,seed) — one method row each
    keys = method.groupby(["family", "size", "idx", "seed"], as_index=False).first()

    print(
        f"Local Branching baseline | mass_τ={a.mass_frac} | "
        f"radii={radii} | n_inst_seed={len(keys)} | workers={a.workers}",
        flush=True,
    )

    payloads = []
    for r in keys.itertuples(index=False):
        fam = str(r.family)
        use_radii = radii
        if family_radii:
            use_radii = [family_radii.get(fam, FROZEN_LB_R.get(fam, radii[0]))]
        payloads.append((
            fam, str(r.size), int(r.idx), int(r.seed),
            float(r.time_e2e), float(r.time_anchor), float(r.gap), float(r.gap_anchor),
            float(r.free_frac), int(r.n_free), float(r.mass_frac),
            use_radii, float(a.fstar_timelimit), a.backend, float(a.anchor_tau),
            a.fref_parquet,
        ))
    if a.limit:
        payloads = payloads[: a.limit]

    parts: list[pd.DataFrame] = []
    if a.workers <= 1:
        for pl in payloads:
            parts.append(pd.DataFrame(_worker(pl)))
    else:
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            futs = [ex.submit(_worker, pl) for pl in payloads]
            for fut in as_completed(futs):
                parts.append(pd.DataFrame(fut.result()))

    df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    summ = build_summary(df)

    os.makedirs(os.path.dirname(a.out_csv) or ".", exist_ok=True)
    df.to_csv(a.out_csv, index=False)
    summ.to_csv(a.out_summary_csv, index=False)

    print(f"\nWrote detail  → {a.out_csv} ({len(df)} rows)")
    print(f"Wrote summary → {a.out_summary_csv}")
    if len(summ):
        print("\n======== LB summary (median gap) ========")
        cols = [
            "family", "radius_frac", "h_med", "gap_method_med", "gap_lb_med",
            "frac_method_better", "frac_lb_better",
        ]
        print(summ[cols].to_string(index=False))


if __name__ == "__main__":
    main()
