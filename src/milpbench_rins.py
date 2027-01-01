#!/usr/bin/env python3
"""
One-shot root RINS on MILPBench SC / MVC / IS (Gurobi).

Same official test split and per-instance wall as Ours:
  B_j = time_e2e from the collapse-gate Ours CSV.
  Anchor TimeLimit = that run's tau_a (60 s).
  Root LP uses that run's lp_method (barrier on medium, PDHG on hard).

Free set (no minimum fixing rate):
  S = { i integer : |x^A_i - x^LP_i| > eps }
Fix the complement to x^A and solve one restricted MIP on the remaining wall.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from milpbench_gurobi import (  # noqa: E402
    gurobi_version_str,
    root_lp_state,
    solve_anchor,
    solve_restricted,
)
from milpbench_io import (  # noqa: E402
    default_out_dir,
    discover_scale,
    load_reference,
    normalize_family,
    objective_from_lp_text,
    train_test_split,
)
from milpbench_run import gap_vs_ref  # noqa: E402

EPS = 1e-6
MIN_REMAIN = 0.5

OURS = {
    ("SC", "medium"): "figs/milpbench_sc/ours_test_medium_frozeasy_rho0p96_nolp0p825_collapsegate.csv",
    ("SC", "hard"): "figs/milpbench_sc/ours_test_hard_frozeasy_rho0p96_nolp0p825_collapsegate.csv",
    ("MVC", "medium"): "figs/milpbench_mvc/ours_test_medium_frozeasy_rho0p96_nolp0p825_collapsegate.csv",
    ("MVC", "hard"): "figs/milpbench_mvc/ours_test_hard_frozeasy_rho0p96_nolp0p825_collapsegate.csv",
    ("IS", "medium"): "figs/milpbench_is/ours_test_medium_frozeasy_rho0p96_nolp0p825_collapsegate.csv",
    ("IS", "hard"): "figs/milpbench_is/ours_test_hard_frozeasy_rho0p96_nolp0p825_collapsegate.csv",
}


def _better(new: float, old: float, sense: str) -> bool:
    if not np.isfinite(new):
        return False
    if sense == "maximize":
        return float(new) > float(old) + 1e-9
    return float(new) < float(old) - 1e-9


def run_rins(
    lp_path: Path | str,
    *,
    budget: float,
    tau_a: float,
    lp_method: str,
    scale: str,
    seed: int = 0,
    threads: int = 8,
) -> dict:
    B = float(budget)
    t0 = time.perf_counter()

    def remaining() -> float:
        return B - (time.perf_counter() - t0)

    anc_tl = min(float(tau_a), max(remaining(), MIN_REMAIN))
    anc = solve_anchor(lp_path, tau_a=anc_tl, seed=seed, threads=threads)
    xA = anc["x_anchor"]
    sense = str(anc["sense"])
    anchor_obj = float(anc["anchor_obj"])

    lp_tl = max(remaining(), 0.0)
    lp_map, lp_meta = root_lp_state(
        lp_path, timelimit=lp_tl, threads=threads, method=lp_method, scale=scale,
    )
    t_lp = time.perf_counter() - t0 - float(anc["time_anchor"])

    free: list[str] = []
    n_int = 0
    n_agree = 0
    for name, xa in xA.items():
        n_int += 1
        feats = lp_map.get(name)
        xlp = float(feats["x_lp"]) if feats is not None and "x_lp" in feats else float("nan")
        if np.isfinite(xlp) and abs(float(xa) - xlp) <= EPS:
            n_agree += 1
        else:
            free.append(name)

    rem = remaining()
    t_reopt = 0.0
    status = int(anc["status"])
    nnodes = 0
    obj = anchor_obj
    kept_anchor = True
    if rem >= MIN_REMAIN:
        sub = solve_restricted(
            lp_path,
            x_anchor=xA,
            free=set(free),
            timelimit=float(rem),
            seed=seed,
            threads=threads,
            warm_start=True,
        )
        t_reopt = float(sub["time_reopt"])
        status = int(sub["status"])
        nnodes = int(sub["nnodes"])
        if _better(float(sub["final_obj"]), anchor_obj, sense):
            obj = float(sub["final_obj"])
            kept_anchor = False

    wall = time.perf_counter() - t0
    return dict(
        final_obj=float(obj),
        anchor_obj=anchor_obj,
        sense=sense,
        time_e2e=float(wall),
        time_anchor=float(anc["time_anchor"]),
        time_lp=float(max(t_lp, 0.0)),
        time_reopt=float(t_reopt),
        budget=B,
        n_int=int(n_int),
        n_free=int(len(free)),
        free_frac=float(len(free) / n_int) if n_int else float("nan"),
        n_agree=int(n_agree),
        lp_ok=int(bool(lp_meta.get("lp_ok"))),
        lp_method=str(lp_meta.get("lp_method") or lp_method),
        kept_anchor=int(kept_anchor),
        status=status,
        nnodes=nnodes,
        tau_a=float(anc_tl),
    )


def run_setting(family: str, scale: str, *, threads: int, seed: int, limit: int) -> pd.DataFrame:
    fam = normalize_family(family)
    match_path = ROOT / OURS[(fam, scale)]
    ours = pd.read_csv(match_path)
    by_name = {str(r.instance): r for r in ours.itertuples(index=False)}
    out = Path(default_out_dir(fam))
    out.mkdir(parents=True, exist_ok=True)
    refs = discover_scale(str(ROOT / "MILPBench"), scale, fam)
    _, test = train_test_split(refs)
    if limit:
        test = test[:limit]
    rows = []
    for i, ref in enumerate(test, 1):
        src = by_name.get(ref.name)
        if src is None:
            print(f"[rins {i}/{len(test)}] {ref.name} SKIP no Ours row", flush=True)
            continue
        B = float(src.time_e2e)
        tau = float(src.tau_a) if np.isfinite(float(src.tau_a)) else 60.0
        lp_method = str(getattr(src, "lp_method", "auto") or "auto")
        print(
            f"[rins {fam}/{scale} {i}/{len(test)}] {ref.name} "
            f"B={B:.1f}s tau={tau:.1f}s lp={lp_method}",
            flush=True,
        )
        try:
            x_ref, g_ref_MB = load_reference(ref.pickle_path)
            sense, f_ref = objective_from_lp_text(ref.lp_path, x_ref)
            res = run_rins(
                ref.lp_path,
                budget=B,
                tau_a=tau,
                lp_method=lp_method,
                scale=scale,
                seed=seed,
                threads=threads,
            )
            row = dict(
                instance=ref.name,
                scale=scale,
                family=fam,
                method="rins",
                budget=B,
                seed=seed,
                threads=threads,
                gurobi=gurobi_version_str(),
                f_ref=f_ref,
                g_ref_MB=g_ref_MB,
                sense=sense,
                final_obj=res["final_obj"],
                anchor_obj=res["anchor_obj"],
                gap_vs_ref=gap_vs_ref(res["final_obj"], f_ref, sense=sense),
                gap_vs_ref_anchor=gap_vs_ref(res["anchor_obj"], f_ref, sense=sense),
                time_e2e=res["time_e2e"],
                time_anchor=res["time_anchor"],
                time_lp=res["time_lp"],
                time_reopt=res["time_reopt"],
                n_int=res["n_int"],
                n_free=res["n_free"],
                free_frac=res["free_frac"],
                n_agree=res["n_agree"],
                lp_ok=res["lp_ok"],
                lp_method=res["lp_method"],
                kept_anchor=res["kept_anchor"],
                status=res["status"],
                nnodes=res["nnodes"],
                tau_a=res["tau_a"],
                matched_ours_T=B,
                ours_obj=float(src.final_obj),
            )
            rows.append(row)
            print(
                f"  RINS obj={row['final_obj']:.4f} |g|_ref={row['gap_vs_ref']:.4f} "
                f"free={row['free_frac']:.3f} T={row['time_e2e']:.1f}s "
                f"kept_anchor={row['kept_anchor']}",
                flush=True,
            )
        except Exception as exc:
            print(f"  RINS SKIP {ref.name}: {exc}", flush=True)
            rows.append(dict(
                instance=ref.name, scale=scale, family=fam, method="rins",
                budget=B, status=f"error:{type(exc).__name__}:{exc}",
                final_obj=float("nan"), gap_vs_ref=float("nan"), time_e2e=float("nan"),
            ))
        pd.DataFrame(rows).to_csv(out / f"rins_test_{scale}_matched.csv", index=False)
    df = pd.DataFrame(rows)
    meta = {
        "family": fam, "scale": scale, "method": "rins", "eps": EPS,
        "match_ours_csv": str(match_path), "seed": seed, "threads": threads,
        "gurobi": gurobi_version_str(), "n": int(len(df)),
    }
    (out / f"rins_meta_{scale}_matched.json").write_text(json.dumps(meta, indent=2))
    if len(df) and "gap_vs_ref" in df:
        print(
            f"=== RINS {fam} {scale} mean obj={df.final_obj.mean():.4f} "
            f"|g|={df.gap_vs_ref.mean():.4f} free={df.free_frac.mean():.3f} "
            f"T={df.time_e2e.mean():.1f} ===",
            flush=True,
        )
    return df


def main() -> None:
    p = argparse.ArgumentParser(description="Root-RINS @ matched Ours wall")
    p.add_argument("--family", default="SC", choices=("SC", "IS", "MVC", "sc", "is", "mvc"))
    p.add_argument("--scale", default="medium", choices=("medium", "hard"))
    p.add_argument("--all", action="store_true", help="SC/MVC/IS × medium/hard")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args()
    settings = list(OURS) if a.all else [(normalize_family(a.family), a.scale)]
    for fam, scale in settings:
        run_setting(fam, scale, threads=a.threads, seed=a.seed, limit=a.limit)


if __name__ == "__main__":
    main()
