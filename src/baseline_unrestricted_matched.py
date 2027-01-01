#!/usr/bin/env python3
"""
baseline_unrestricted_matched.py — Strong baseline: Unrestricted MIP @ matched wall

For each gold-dev (instance, seed) where our method (gbdt_mass, τ_mass) ran with
end-to-end time T_E2E ≡ B_j, solve the original MIP with no fixing under a
strict per-instance matched wall-clock:

    t0 = perf_counter()
    model = build_model(...)
    build_time = perf_counter() - t0
    remaining = max(ε, B_j − build_time)
    limits/time = remaining
    optimize()
    wall_total ≈ B_j

Previous protocol set limits/time = B_j directly, so wall = build + solve > B_j
(favoring the baseline by ~30–90 ms). This version carves build out of the
budget so reported wall clocks approximately match ours.

Our method settings (already computed; do not re-run):
  Anchor τ_A = 0.5 s, correction-mass τ = 0.875
  Detail CSVs: figs/e2e_gbdt_mass_{family}.csv

Usage:
    python baseline_unrestricted_matched.py \\
      --mass-frac 0.875 --workers 4 \\
      --out-csv figs/baseline_unrestricted_matched.csv \\
      --out-summary-csv figs/baseline_unrestricted_matched_summary.csv
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from anchor_reopening import quality_gap  # noqa: E402
from collect import build_model  # noqa: E402
from hard_eval_common import load_fref_map, load_ours_rows, resolve_fstar  # noqa: E402
from oracle_actionability import objective_sense, solve_once  # noqa: E402

MASS_CSV = {
    "setcover": "figs/e2e_gbdt_mass_setcover.csv",
    "auction": "figs/e2e_gbdt_mass_auction.csv",
    "facility": "figs/e2e_gbdt_mass_facility.csv",
}

MIN_SOLVE_BUDGET = 0.05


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
        path = MASS_CSV[fam]
        df = load_ours_rows(path, mass_frac)
        parts.append(df)
    out = pd.concat(parts, ignore_index=True)
    return out.sort_values(["family", "idx", "seed"]).reset_index(drop=True)


def solve_unrestricted_matched_wall(
    family: str,
    idx: int,
    size: str,
    seed: int,
    backend: str,
    budget_wall: float,
) -> dict:
    """Solve unrestricted MIP with wall clock targeted at budget_wall = B_j."""
    t0 = time.perf_counter()
    m = build_model(family, gen_seed=int(idx), backend=backend, size=size)
    m.hideOutput()
    m.setParam("randomization/randomseedshift", int(seed))
    m.setParam("randomization/permutevars", True)
    m.setParam("randomization/permutationseed", int(seed))
    t_build = time.perf_counter() - t0

    remaining = max(MIN_SOLVE_BUDGET, float(budget_wall) - t_build)
    m.setParam("limits/time", remaining)

    t_opt0 = time.perf_counter()
    m.optimize()
    wall_opt = time.perf_counter() - t_opt0
    wall_total = time.perf_counter() - t0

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

    return dict(
        status=status,
        primal=primal,
        sense=sense,
        sol=sol,
        wall_build=t_build,
        wall_opt=wall_opt,
        wall_total=wall_total,
        scip_time=float(m.getSolvingTime()),
        solve_timelimit_set=remaining,
        nnodes=int(m.getNNodes()),
    )


def _worker(payload: tuple) -> dict:
    (
        family, size, idx, seed, t_e2e, gap_method, gap_anchor,
        free_frac, n_free, mass_frac, fstar_timelimit, backend, fref_parquet,
    ) = payload
    tag = f"{family}/{size}/{idx:04d}/seed{seed}"
    B_j = float(t_e2e)

    fref_map = load_fref_map(fref_parquet) if fref_parquet else {}
    base = resolve_fstar(
        family, size, int(idx), int(seed), backend, fstar_timelimit, fref_map,
    )
    if base is None:
        print(f"[skip] {tag} no reference objective", flush=True)
        return dict(
            family=family, size=size, idx=int(idx), seed=int(seed),
            status="no_fstar", gap=float("nan"), time_wall=float("nan"),
            t_budget=B_j, gap_method=float(gap_method),
            gap_anchor=float(gap_anchor), mass_frac=float(mass_frac),
            free_frac=float(free_frac), n_free=int(n_free),
            f_star=float("nan"), sense="", nnodes=-1,
            status_method="ok", time_e2e_method=B_j,
        )

    f_star = float(base["primal"])
    sense = str(base.get("sense") or "minimize")

    r = solve_unrestricted_matched_wall(
        family, int(idx), size, int(seed), backend, B_j,
    )
    obj = r["primal"] if r.get("primal") is not None else None
    gap_u = quality_gap(
        float(obj) if obj is not None else None, f_star, sense,
    )
    t_wall = float(r["wall_total"])

    print(
        f"[{tag}] B={B_j:.3f}s build={r['wall_build']:.3f}s "
        f"Tlim={r['solve_timelimit_set']:.3f}s  "
        f"gap_method={float(gap_method):.4f} gap_unrest={gap_u:.4f}  "
        f"wall={t_wall:.3f}s (Δ={t_wall - B_j:+.3f}s) status={r['status']}",
        flush=True,
    )
    return dict(
        family=family, size=size, idx=int(idx), seed=int(seed),
        condition="unrestricted_matched",
        mass_frac=float(mass_frac),
        free_frac_method=float(free_frac),
        n_free_method=int(n_free),
        t_budget=B_j,
        t_limit=float(r["solve_timelimit_set"]),  # SCIP limits/time after build carve-out
        time_e2e_method=B_j,
        gap_method=float(gap_method),
        gap_anchor=float(gap_anchor),
        gap=float(gap_u) if gap_u == gap_u else float("nan"),
        recovery_vs_anchor=(
            float(gap_anchor) - float(gap_u)
            if gap_u == gap_u else float("nan")
        ),
        time_build=float(r["wall_build"]),
        time_opt=float(r["wall_opt"]),
        time_wall=t_wall,
        wall_minus_budget=t_wall - B_j,
        status=str(r["status"]),
        nnodes=int(r.get("nnodes") or -1),
        f_star=f_star,
        sense=sense,
        fstar_wall=float(base.get("wall_total", base.get("time", float("nan")))),
    )


def build_summary(df: pd.DataFrame) -> pd.DataFrame:
    if len(df) == 0:
        return df
    rows = []
    for fam, g in df.groupby("family"):
        rows.append(dict(
            family=fam,
            n=len(g),
            gap_method_med=float(g["gap_method"].median()),
            gap_unrestricted_med=float(g["gap"].median()),
            gap_anchor_med=float(g["gap_anchor"].median()),
            t_budget_med=float(g["t_budget"].median()),
            time_wall_unrest_med=float(g["time_wall"].median()),
            time_build_med=float(g["time_build"].median()),
            wall_minus_budget_med=float(g["wall_minus_budget"].median()),
            frac_method_better=float(
                (g["gap_method"] < g["gap"] - 1e-12).mean()
            ),
            frac_unrest_better=float(
                (g["gap"] < g["gap_method"] - 1e-12).mean()
            ),
            frac_tie=float(
                (np.abs(g["gap_method"] - g["gap"]) <= 1e-12).mean()
            ),
            frac_unrest_optimal=float((g["gap"] <= 1e-9).mean()),
            frac_method_optimal=float((g["gap_method"] <= 1e-9).mean()),
            frac_timelimit=float((g["status"] == "timelimit").mean()),
        ))
    return pd.DataFrame(rows).sort_values("family")


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--mass-frac", type=float, default=0.875)
    p.add_argument("--families", default="setcover,auction,facility")
    p.add_argument("--backend", default="ecole")
    p.add_argument("--fstar-timelimit", type=float, default=3600.0)
    p.add_argument("--fref-parquet", default="",
                   help="cached offline f* (hard eval); skips full solve when present")
    p.add_argument("--ours-csv", default="",
                   help="Ours gbdt_mass detail CSV (hard frozen transfer)")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit", type=int, default=0, help="debug: first N jobs")
    p.add_argument("--out-csv", default="figs/baseline_unrestricted_matched.csv")
    p.add_argument(
        "--out-summary-csv",
        default="figs/baseline_unrestricted_matched_summary.csv",
    )
    a = p.parse_args()

    families = [x.strip() for x in a.families.split(",") if x.strip()]
    method = load_method_rows(a.mass_frac, families, ours_csv=a.ours_csv)
    print(
        f"Unrestricted matched-wall baseline | mass_τ={a.mass_frac} | "
        f"n={len(method)} | workers={a.workers} | "
        f"protocol=B_j−build → limits/time",
        flush=True,
    )

    payloads = []
    for r in method.itertuples(index=False):
        payloads.append((
            str(r.family), str(r.size), int(r.idx), int(r.seed),
            float(r.time_e2e), float(r.gap), float(r.gap_anchor),
            float(r.free_frac), int(r.n_free), float(r.mass_frac),
            float(a.fstar_timelimit), a.backend, a.fref_parquet,
        ))
    if a.limit:
        payloads = payloads[: a.limit]

    rows: list[dict] = []
    if a.workers <= 1:
        for pl in payloads:
            rows.append(_worker(pl))
    else:
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            futs = [ex.submit(_worker, pl) for pl in payloads]
            for fut in as_completed(futs):
                rows.append(fut.result())

    df = pd.DataFrame(rows)
    ok = df[df["status"] != "no_fstar"].copy()
    summ = build_summary(ok)

    os.makedirs(os.path.dirname(a.out_csv) or ".", exist_ok=True)
    df.to_csv(a.out_csv, index=False)
    summ.to_csv(a.out_summary_csv, index=False)

    print(f"\nWrote detail  → {a.out_csv} ({len(df)} rows)")
    print(f"Wrote summary → {a.out_summary_csv}")
    if len(summ):
        print("\n======== matched-wall summary (medians) ========")
        print(
            summ.to_string(
                index=False,
                columns=[
                    "family", "n", "gap_method_med", "gap_unrestricted_med",
                    "t_budget_med", "time_wall_unrest_med",
                    "wall_minus_budget_med", "frac_method_better",
                ],
            )
        )


if __name__ == "__main__":
    main()
