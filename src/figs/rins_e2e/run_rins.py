"""One-shot root RINS on the same integer core and wall budget as Ours.

Free i in I when |x^A_i - x^LP_i| > eps. Fix the rest to the anchor and solve
one restricted MIP. No minimum fixing rate. Time is
T_anchor + T_LP + T_subMIP, with the sub-MIP limited by Ours T_E2E minus the
first two terms.

Medium budgets are Ours at tau_A=0.5 s. Hard budgets are Ours at tau_A=1.0 s.
"""
from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from anchor_reopening import quality_gap  # noqa: E402
from correction_common import reopen_with_free  # noqa: E402
from oracle_actionability import resolve_universe_mode, solve_once  # noqa: E402
from resolvability_audit import lp_rounding  # noqa: E402

OUT = ROOT / "figs" / "rins_e2e"
EPS = 1e-6
LP_LIMIT = 60.0


def _jobs(hard_tau1: bool = False) -> pd.DataFrame:
    paths = ["figs/hard_frozen_ours.csv"]
    if not hard_tau1:
        paths.append("figs/medium_frozen_ours.csv")
    return pd.concat([pd.read_csv(ROOT / p) for p in paths], ignore_index=True)


def _warmup() -> None:
    import ecole
    g = ecole.instance.CombinatorialAuctionGenerator(n_items=20, n_bids=40)
    g.seed(0)
    next(g)
    g = ecole.instance.IndependentSetGenerator(n_nodes=30, graph_type="erdos_renyi", affinity=4)
    g.seed(0)
    next(g)


def _better(obj: float, other: float, sense: str) -> bool:
    if sense == "maximize":
        return float(obj) > float(other) + 1e-9
    return float(obj) < float(other) - 1e-9


def run_one(job: dict) -> dict:
    family = str(job["family"])
    size = str(job["size"])
    idx = int(job["idx"])
    seed = int(job["seed"])
    budget = float(job["time_e2e"])
    f_star = float(job["f_ref"])
    tau = float(job["tau"])
    if family == "facility":
        _warmup()

    anc = solve_once(family, idx, size, seed, tau, "ecole")
    t_anchor = float(anc.get("wall_total", anc.get("time", 0.0)))
    base = dict(
        family=family, size=size, idx=idx, seed=seed, tau=tau,
        budget=budget, f_ref=f_star, time_anchor=t_anchor,
    )
    if not anc.get("sol") or anc.get("primal") is None:
        base.update(status="no_anchor", gap=float("nan"), time_e2e=t_anchor, free_frac=float("nan"))
        return base

    xA = anc["sol"]
    sense = str(anc.get("sense") or "minimize")
    anchor_obj = float(anc["primal"])
    t_lp0 = time.perf_counter()
    x_lp, _q, _meta = lp_rounding(family, idx, size, "ecole", LP_LIMIT)
    t_lp = time.perf_counter() - t_lp0

    univ = resolve_universe_mode(family, "auto")
    binary = list(anc.get("binary_vars") or [])
    if univ == "binary":
        core = [n for n in binary if n in xA] or [n for n in xA if str(n).startswith("f_")]
    else:
        core = [n for n in binary if n in xA] or list(xA.keys())

    free = []
    for n in core:
        xa = float(xA[n])
        xlp = float(x_lp[n]) if n in x_lp else float("nan")
        if not np.isfinite(xlp) or abs(xa - xlp) > EPS:
            free.append(n)
    free_set = set(free)
    n_core = len(core)
    free_frac = (len(free_set) / n_core) if n_core else float("nan")
    remain = budget - t_anchor - t_lp

    kept_anchor = True
    status = "anchor"
    nnodes = int(anc.get("nnodes") or 0)
    obj = anchor_obj
    t_reduced = 0.0
    if remain >= 0.05 and free_set:
        r = reopen_with_free(
            family, idx, size, seed, float(remain), "ecole", core, xA, free_set,
        )
        t_reduced = float(r.get("wall_total", r.get("time", 0.0)))
        status = str(r.get("status"))
        nnodes = int(r.get("nnodes") or 0)
        primal = r.get("primal")
        if primal is not None and np.isfinite(float(primal)) and _better(float(primal), anchor_obj, sense):
            obj = float(primal)
            kept_anchor = False
    elif remain >= 0.05 and not free_set:
        status = "fully_fixed"

    wall = t_anchor + t_lp + t_reduced
    return dict(
        family=family, size=size, idx=idx, seed=seed, tau=tau,
        budget=budget, f_ref=f_star, sense=sense,
        gap=quality_gap(obj, f_star, sense),
        gap_anchor=quality_gap(anchor_obj, f_star, sense),
        final_obj=obj, n_core=n_core, n_free=len(free_set), free_frac=free_frac,
        time_anchor=t_anchor, time_lp=t_lp, time_reduced=t_reduced, time_e2e=wall,
        status=status, nnodes=nnodes, kept_anchor=kept_anchor,
    )


def main() -> None:
    jobs_df = _jobs()
    jobs = jobs_df.to_dict("records")
    print(f"jobs={len(jobs)}", jobs_df.groupby(["size", "family"]).size().to_dict(), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    done = 0
    with ProcessPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(run_one, j): j for j in jobs}
        for fut in as_completed(futs):
            j = futs[fut]
            try:
                row = fut.result()
            except Exception as e:
                row = dict(
                    family=j["family"], size=j["size"], idx=int(j["idx"]), seed=int(j["seed"]),
                    status=f"error:{type(e).__name__}:{e}", gap=float("nan"),
                    time_e2e=float("nan"), budget=float(j["time_e2e"]),
                )
                print(f"[error] {j['family']}/{j['size']}/{j['idx']}/s{j['seed']}: {e}", flush=True)
            rows.append(row)
            done += 1
            print(
                f"[{done}/{len(jobs)}] {row['family']}/{row['size']}/{int(row['idx']):04d}/s{int(row['seed'])} "
                f"gap={row.get('gap', float('nan'))} free={row.get('free_frac', float('nan'))} "
                f"T={row.get('time_e2e', float('nan'))} {row.get('status')}",
                flush=True,
            )
            pd.DataFrame(rows).to_csv(OUT / "detail.csv", index=False)
    df = pd.DataFrame(rows)
    summ = (
        df.groupby(["size", "family"], as_index=False)
        .agg(
            n=("gap", "count"),
            gap_mean=("gap", "mean"),
            gap_med=("gap", "median"),
            free_frac_mean=("free_frac", "mean"),
            time_mean=("time_e2e", "mean"),
            budget_mean=("budget", "mean"),
            kept_anchor=("kept_anchor", "sum"),
        )
        .sort_values(["size", "family"])
    )
    summ.to_csv(OUT / "summary.csv", index=False)
    print("\n======== SUMMARY ========", flush=True)
    print(summ.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
