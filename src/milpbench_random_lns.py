#!/usr/bin/env python3
"""
milpbench_random_lns.py — NeurIPS'20 Song et al. Random-LNS @ matched Ours wall

Decomposition-based LNS (Alg. 1) with random equal-size partitions:
  1) Gurobi init feasible under a capped slice of the budget
  2) Repeat until wall budget is exhausted:
       random partition of integer vars into k blocks
       for each block: FIX others to incumbent, optimize free block (TimeLimit t_sub)

Wall-clock alignment (same protocol as --mode unr --match-ours-csv):
  per-instance TimeLimit / wall B_j = Ours time_e2e from --match-ours-csv.

Examples:
  python milpbench_random_lns.py --family SC --scale medium --threads 8 \\
    --match-ours-csv figs/milpbench_sc/ours_test_medium_frozeasy_rho0p96_nolp0p825_collapsegate.csv
  python milpbench_random_lns.py --family MVC --scale medium --threads 8 \\
    --match-ours-csv figs/milpbench_mvc/ours_test_medium_frozeasy_rho0p96_nolp0p825_collapsegate.csv
  python milpbench_random_lns.py --family IS --scale medium --threads 8 \\
    --match-ours-csv figs/milpbench_is/ours_test_medium_frozeasy_rho0p96_nolp0p825_collapsegate.csv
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
    configure_model,
    extract_solution,
    gurobi_version_str,
    mip_gap_estimate,
    read_lp,
    sense_str,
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

try:
    import gurobipy as gp
except ImportError as exc:  # pragma: no cover
    raise SystemExit(f"gurobipy required: {exc}") from exc

MIN_REMAIN = 0.5


def _better(obj_new: float, obj_old: float, sense: str) -> bool:
    if not np.isfinite(obj_new):
        return False
    if not np.isfinite(obj_old):
        return True
    if sense == "maximize":
        return float(obj_new) > float(obj_old) + 1e-12
    return float(obj_new) < float(obj_old) - 1e-12


def random_equal_parts(
    names: list[str], k: int, rng: np.random.Generator
) -> list[list[str]]:
    """Partition names into k nearly equal disjoint subsets (NeurIPS'20)."""
    k = max(int(k), 1)
    order = list(names)
    rng.shuffle(order)
    parts: list[list[str]] = [[] for _ in range(k)]
    for i, n in enumerate(order):
        parts[i % k].append(n)
    return [p for p in parts if p]


def run_random_lns(
    lp_path: Path | str,
    *,
    budget: float,
    k: int = 3,
    t_sub: float = 2.0,
    seed: int = 0,
    threads: int = 1,
    tau_init: float | None = 60.0,
) -> dict:
    """
    Random-LNS under hard wall-clock budget (includes model read + init + LNS).
    """
    B = float(budget)
    t0 = time.perf_counter()
    rng = np.random.default_rng(int(seed))

    m = read_lp(lp_path)
    configure_model(m, timelimit=B, seed=seed, threads=threads)
    sense = sense_str(m)

    orig_lb = {v.VarName: float(v.LB) for v in m.getVars()}
    orig_ub = {v.VarName: float(v.UB) for v in m.getVars()}
    int_names = [
        v.VarName
        for v in m.getVars()
        if v.VType in (gp.GRB.BINARY, gp.GRB.INTEGER)
    ]
    if not int_names:
        raise RuntimeError(f"no integer vars in {lp_path}")

    def remaining() -> float:
        return B - (time.perf_counter() - t0)

    # --- init feasible (counts toward B) ---
    rem = remaining()
    if rem < MIN_REMAIN:
        raise RuntimeError(f"budget too small after read: rem={rem:.3f}s B={B:g}")
    if tau_init is None:
        init_tl = rem
    else:
        init_tl = min(float(tau_init), 0.5 * rem, rem)
    init_tl = max(init_tl, MIN_REMAIN)
    m.setParam("TimeLimit", init_tl)
    m.optimize()
    t_init = time.perf_counter() - t0
    sol = extract_solution(m)
    if sol is None:
        raise RuntimeError(
            f"no feasible init within {init_tl:.1f}s (status={m.Status})"
        )
    best_obj = float(m.ObjVal)
    best_sol = dict(sol)
    n_accept = 0
    n_passes = 0
    n_sub = 0

    # --- LNS until wall exhausted ---
    while remaining() >= MIN_REMAIN:
        parts = random_equal_parts(int_names, k, rng)
        n_passes += 1
        for free_names in parts:
            rem = remaining()
            if rem < MIN_REMAIN:
                break
            free = set(free_names)
            # restore bounds, then fix non-free integers to incumbent
            for v in m.getVars():
                v.LB = orig_lb[v.VarName]
                v.UB = orig_ub[v.VarName]
            for v in m.getVars():
                if v.VType not in (gp.GRB.BINARY, gp.GRB.INTEGER):
                    continue
                if v.VarName in free:
                    continue
                val = float(round(best_sol.get(v.VarName, 0.0)))
                v.LB = val
                v.UB = val
            for v in m.getVars():
                if v.VarName in best_sol:
                    v.Start = float(best_sol[v.VarName])
            m.setParam("TimeLimit", float(min(t_sub, rem)))
            m.optimize()
            n_sub += 1
            cand = extract_solution(m)
            if cand is None:
                continue
            # evaluate full objective with fixed+free assignment
            obj = float(m.ObjVal)
            if _better(obj, best_obj, sense):
                best_obj = obj
                best_sol = dict(cand)
                n_accept += 1
        else:
            continue
        break  # inner broke on time

    # restore model bounds (not required for reporting)
    wall = time.perf_counter() - t0
    return dict(
        final_obj=float(best_obj),
        gap_mb=float("nan"),  # full-model MIPGap not defined after neighborhood search
        time_e2e=float(wall),
        time_init=float(t_init),
        budget=float(B),
        n_passes=int(n_passes),
        n_sub=int(n_sub),
        n_accept=int(n_accept),
        k=int(k),
        t_sub=float(t_sub),
        n_int=len(int_names),
        sense=sense,
        status=int(m.Status),
        sol=best_sol,
    )


def _ensure_dir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p


def main() -> None:
    p = argparse.ArgumentParser(description="Random-LNS @ matched Ours wall (Medium)")
    p.add_argument("--root", default="MILPBench")
    p.add_argument("--family", default="SC", choices=("SC", "IS", "MVC", "sc", "is", "mvc"))
    p.add_argument("--scale", default="medium", choices=("easy", "medium", "hard"))
    p.add_argument(
        "--match-ours-csv",
        required=True,
        help="Ours CSV with columns instance,time_e2e (collapse-gate recommended)",
    )
    p.add_argument("--out-dir", default="")
    p.add_argument("--k", type=int, default=3, help="number of equal subsets (paper: 2–5)")
    p.add_argument(
        "--t-sub",
        type=float,
        default=2.0,
        help="per-neighborhood Gurobi TimeLimit seconds (paper: 1–3)",
    )
    p.add_argument(
        "--tau-init",
        type=float,
        default=60.0,
        help="cap on init Gurobi TimeLimit (also ≤ 0.5·remaining); paper-style",
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--only", default="", help="substring filter on instance name")
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args()

    fam = normalize_family(a.family)
    scale = a.scale
    out = _ensure_dir(Path(a.out_dir) if a.out_dir else Path(default_out_dir(fam)))
    match_path = Path(a.match_ours_csv)
    if not match_path.is_file():
        raise SystemExit(f"missing --match-ours-csv: {match_path}")

    mdf = pd.read_csv(match_path)
    if "instance" not in mdf.columns or "time_e2e" not in mdf.columns:
        raise SystemExit("--match-ours-csv needs columns instance,time_e2e")
    budgets = {
        str(r.instance): float(r.time_e2e) for r in mdf.itertuples(index=False)
    }
    print(
        f"Matched Random-LNS wall to Ours T_E2E from {match_path} (n={len(budgets)})",
        flush=True,
    )

    refs = discover_scale(a.root, scale, fam)
    _, test = train_test_split(refs)
    only = str(a.only or "").strip()
    if only:
        test = [r for r in test if only in r.name]
        if not test:
            raise SystemExit(f"--only={only!r} matched no test instances")
    if a.limit:
        test = test[: a.limit]

    rows = []
    for i, ref in enumerate(test, 1):
        if ref.name not in budgets:
            print(f"[lns {i}/{len(test)}] {ref.name} SKIP no matched T", flush=True)
            continue
        B = budgets[ref.name]
        print(
            f"[lns {i}/{len(test)}] {ref.name} Random-LNS "
            f"B={B:.1f}s k={a.k} t_sub={a.t_sub:g} ...",
            flush=True,
        )
        try:
            x_ref, g_ref_MB = load_reference(ref.pickle_path)
            sense, f_ref = objective_from_lp_text(ref.lp_path, x_ref)
            res = run_random_lns(
                ref.lp_path,
                budget=B,
                k=a.k,
                t_sub=a.t_sub,
                seed=a.seed,
                threads=a.threads,
                tau_init=a.tau_init,
            )
            row = dict(
                instance=ref.name,
                scale=scale,
                family=fam,
                method="random_lns",
                budget=B,
                seed=a.seed,
                threads=a.threads,
                gurobi=gurobi_version_str(),
                f_ref=f_ref,
                g_ref_MB=g_ref_MB,
                sense=sense,
                final_obj=res["final_obj"],
                gap_mb=res["gap_mb"],
                gap_vs_ref=gap_vs_ref(res["final_obj"], f_ref, sense=sense),
                time_e2e=res["time_e2e"],
                time_init=res["time_init"],
                n_passes=res["n_passes"],
                n_sub=res["n_sub"],
                n_accept=res["n_accept"],
                k=res["k"],
                t_sub=res["t_sub"],
                n_int=res["n_int"],
                status=res["status"],
                matched_ours_T=B,
            )
            rows.append(row)
            print(
                f"  LNS obj={row['final_obj']:.4f} |g|_ref={row['gap_vs_ref']:.4f} "
                f"T={row['time_e2e']:.1f}s passes={row['n_passes']} "
                f"subs={row['n_sub']} accept={row['n_accept']}",
                flush=True,
            )
        except Exception as exc:
            print(f"  LNS SKIP: {exc}", flush=True)

    df = pd.DataFrame(rows)
    csv_path = out / f"random_lns_test_{scale}_matched.csv"
    if len(df):
        df.to_csv(csv_path, index=False)
        print(f"Wrote {csv_path}", flush=True)
        print(f"\n=== Random-LNS {fam}_{scale} (matched Ours T) ===")
        print(
            f"{'instance':<28} {'f_ref':>12} {'LNS':>12} {'|g|':>10} "
            f"{'T_lim':>8} {'T':>8} {'pass':>5}"
        )
        for r in df.itertuples(index=False):
            print(
                f"{r.instance:<28} {float(r.f_ref):12.4f} {float(r.final_obj):12.4f} "
                f"{float(r.gap_vs_ref):10.4f} {float(r.budget):8.1f} "
                f"{float(r.time_e2e):8.1f} {int(r.n_passes):5d}"
            )
        print(
            f"{'MEAN':<28} {df.f_ref.mean():12.4f} {df.final_obj.mean():12.4f} "
            f"{df.gap_vs_ref.mean():10.4f} {df.budget.mean():8.1f} "
            f"{df.time_e2e.mean():8.1f} {df.n_passes.mean():5.1f}"
        )
        # side-by-side vs Ours
        ours = pd.read_csv(match_path)
        m = ours[["instance", "final_obj", "time_e2e", "gap_vs_ref"]].merge(
            df[["instance", "final_obj", "time_e2e", "budget", "gap_vs_ref"]],
            on="instance",
            suffixes=("_ours", "_lns"),
        )
        if len(m):
            print(f"\n=== Ours vs Random-LNS @ matched T ({fam}_{scale}) ===")
            print(
                f"{'instance':<28} {'Ours':>12} {'LNS':>12} {'Δ(LNS-Ours)':>12} "
                f"{'T_ours':>8}"
            )
            for r in m.itertuples(index=False):
                d = float(r.final_obj_lns) - float(r.final_obj_ours)
                print(
                    f"{r.instance:<28} {float(r.final_obj_ours):12.4f} "
                    f"{float(r.final_obj_lns):12.4f} {d:12.4f} "
                    f"{float(r.time_e2e_ours):8.1f}"
                )
            dmean = (m.final_obj_lns - m.final_obj_ours).mean()
            print(
                f"{'MEAN':<28} {m.final_obj_ours.mean():12.4f} "
                f"{m.final_obj_lns.mean():12.4f} {dmean:12.4f} "
                f"{m.time_e2e_ours.mean():8.1f}"
            )

    meta = out / f"random_lns_meta_{scale}_matched.json"
    meta.write_text(
        json.dumps(
            dict(
                family=fam,
                scale=scale,
                method="random_lns",
                match_ours_csv=str(match_path),
                k=a.k,
                t_sub=a.t_sub,
                tau_init=a.tau_init,
                seed=a.seed,
                threads=a.threads,
                gurobi=gurobi_version_str(),
                n=len(df),
                csv=str(csv_path),
                paper="Song et al. NeurIPS 2020 Random-LNS (Alg.1 random decomp)",
            ),
            indent=2,
        )
    )
    print(f"Wrote {meta}", flush=True)


if __name__ == "__main__":
    main()
