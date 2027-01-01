#!/usr/bin/env python3
"""
milpbench_acp.py — MILPBench Adaptive Constraint Partitioning (ACP) @ matched Ours wall

Modified for matched wall time. See ../third_party/MILPBench-LICENSE.txt.
Ports Baseline Library/ACP/Code/ACP_the_benchmark.py run_ACP onto the same
matched-wall protocol as Unrestricted / Random-LNS:

  per-instance wall B_j = Ours time_e2e from --match-ours-csv

Algorithm (ACP):
  1) Gurobi init feasible (capped τ_init, counts toward B)
  2) Until wall exhausted:
       randomly partition constraints into KK blocks
       free vars = those in block-1 constraints (PP=1), or outside block-1 (PP>1)
       FIX_AND_OPTIMIZE free set with TimeLimit = min(max_turn_ratio·B, remaining)
       adaptively update KK / PP from improvement & MIPGap (MILPBench rules)

Defaults match get_ACP_params fallback: block=4, max_turn_ratio=0.01.

Examples:
  python milpbench_acp.py --family SC --scale medium --threads 8 \\
    --match-ours-csv figs/milpbench_sc/ours_test_medium_frozeasy_rho0p96_nolp0p825_collapsegate.csv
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


def _constraint_var_lists(m: gp.Model) -> list[list[str]]:
    """For each constraint, list of variable names appearing in it."""
    out: list[list[str]] = []
    for cnstr in m.getConstrs():
        row = m.getRow(cnstr)
        names = [row.getVar(i).VarName for i in range(row.size())]
        out.append(names)
    return out


def acp_free_names(
    cons_vars: list[list[str]],
    *,
    KK: int,
    PP: int,
    rng: np.random.Generator,
) -> list[str]:
    """
    MILPBench ACP free-set rule:
      random color constraints into {1..KK};
      PP==1 → vars in constraints colored 1;
      PP>1  → vars in constraints not colored 1.
    """
    m = len(cons_vars)
    if m == 0:
        return []
    KK = max(int(KK), 2)
    colors = rng.integers(1, KK + 1, size=m)
    free: set[str] = set()
    for i, names in enumerate(cons_vars):
        c = int(colors[i])
        take = (PP == 1 and c == 1) or (PP > 1 and c != 1)
        if take:
            free.update(names)
    return list(free)


def adapt_KK_PP(
    *,
    KK: int,
    PP: int,
    turn: int,
    improved_enough: bool,
    mip_gap: float,
    max_turn: int,
) -> tuple[int, int, int]:
    """MILPBench ACP adaptive block update (maximize/minimize share same KK/PP rules)."""
    if not improved_enough:
        turn += 1
        if turn == max_turn:
            if KK > 2 and PP == 1:
                KK -= 1
            else:
                KK += 1
                PP += 1
            turn = 1
    else:
        turn = 0

    # gap != 0 → enlarge search (MILPBench: if MIPGap != 0)
    if np.isfinite(mip_gap) and abs(float(mip_gap)) > 1e-12:
        if KK == 2 and PP > 1:
            KK -= 1
            PP -= 1
        else:
            KK += 1
        turn = 0
    return max(KK, 2), max(PP, 1), turn


def run_acp(
    lp_path: Path | str,
    *,
    budget: float,
    block: int = 4,
    max_turn_ratio: float = 0.01,
    seed: int = 0,
    threads: int = 1,
    tau_init: float | None = 60.0,
    max_turn: int = 5,
    epsilon: float = 0.01,
) -> dict:
    """
    ACP under hard wall-clock budget (read + init + adaptive neighborhoods).
    Uses single-model FIX_AND_OPTIMIZE (faster than MILPBench rebuild-per-turn).
    """
    B = float(budget)
    t0 = time.perf_counter()
    rng = np.random.default_rng(int(seed))

    m = read_lp(lp_path)
    configure_model(m, timelimit=B, seed=seed, threads=threads)
    sense = sense_str(m)
    cons_vars = _constraint_var_lists(m)

    orig_lb = {v.VarName: float(v.LB) for v in m.getVars()}
    orig_ub = {v.VarName: float(v.UB) for v in m.getVars()}
    int_name_set = {
        v.VarName
        for v in m.getVars()
        if v.VType in (gp.GRB.BINARY, gp.GRB.INTEGER)
    }

    def remaining() -> float:
        return B - (time.perf_counter() - t0)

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
    last = best_obj

    KK = max(int(block), 2)
    PP = 1
    turn = 1
    n_sub = 0
    n_accept = 0
    max_turn_time = float(max_turn_ratio) * B

    while remaining() >= MIN_REMAIN:
        rem = remaining()
        free_all = acp_free_names(cons_vars, KK=KK, PP=PP, rng=rng)
        # only free integers that exist; keep continuous free always? MILPBench
        # rebuilds only selected vars — continuous not in color stay fixed via objtemp.
        # Mirror: free = selected ∩ integers; continuous keep original bounds.
        free = {n for n in free_all if n in int_name_set}
        if not free:
            # empty neighborhood — nudge KK and continue
            KK += 1
            continue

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

        m.setParam("TimeLimit", float(min(max_turn_time, rem)))
        m.optimize()
        n_sub += 1

        cand = extract_solution(m)
        mip_gap = float("nan")
        try:
            mip_gap = float(m.MIPGap)
        except Exception:
            pass

        improved = False
        if cand is not None:
            obj = float(m.ObjVal)
            if _better(obj, best_obj, sense):
                best_obj = obj
                best_sol = dict(cand)
                n_accept += 1
                improved = True

        # relative improvement vs previous accepted objective (MILPBench epsilon rule)
        if sense == "maximize":
            improved_enough = improved and (
                best_obj - last > epsilon * abs(best_obj) + 1e-12
            )
        else:
            improved_enough = improved and (
                last - best_obj > epsilon * abs(best_obj) + 1e-12
            )

        KK, PP, turn = adapt_KK_PP(
            KK=KK,
            PP=PP,
            turn=turn,
            improved_enough=improved_enough,
            mip_gap=mip_gap,
            max_turn=max_turn,
        )
        last = best_obj

    wall = time.perf_counter() - t0
    return dict(
        final_obj=float(best_obj),
        gap_mb=float("nan"),
        time_e2e=float(wall),
        time_init=float(t_init),
        budget=float(B),
        n_sub=int(n_sub),
        n_accept=int(n_accept),
        block0=int(block),
        max_turn_ratio=float(max_turn_ratio),
        KK_final=int(KK),
        PP_final=int(PP),
        sense=sense,
        status=int(m.Status),
        sol=best_sol,
    )


def _ensure_dir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p


def main() -> None:
    p = argparse.ArgumentParser(description="ACP @ matched Ours wall")
    p.add_argument("--root", default="MILPBench")
    p.add_argument("--family", default="SC", choices=("SC", "IS", "MVC", "sc", "is", "mvc"))
    p.add_argument("--scale", default="medium", choices=("easy", "medium", "hard"))
    p.add_argument("--match-ours-csv", required=True)
    p.add_argument("--out-dir", default="")
    p.add_argument("--block", type=int, default=4, help="initial KK (MILPBench default 4)")
    p.add_argument(
        "--max-turn-ratio",
        type=float,
        default=0.01,
        help="per-turn TimeLimit = ratio * B (MILPBench default 0.01)",
    )
    p.add_argument("--tau-init", type=float, default=60.0)
    p.add_argument("--max-turn", type=int, default=5)
    p.add_argument("--epsilon", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--only", default="")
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
        f"Matched ACP wall to Ours T_E2E from {match_path} (n={len(budgets)})",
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
            print(f"[acp {i}/{len(test)}] {ref.name} SKIP no matched T", flush=True)
            continue
        B = budgets[ref.name]
        print(
            f"[acp {i}/{len(test)}] {ref.name} ACP "
            f"B={B:.1f}s block={a.block} turn_ratio={a.max_turn_ratio:g} ...",
            flush=True,
        )
        try:
            x_ref, g_ref_MB = load_reference(ref.pickle_path)
            sense, f_ref = objective_from_lp_text(ref.lp_path, x_ref)
            res = run_acp(
                ref.lp_path,
                budget=B,
                block=a.block,
                max_turn_ratio=a.max_turn_ratio,
                seed=a.seed,
                threads=a.threads,
                tau_init=a.tau_init,
                max_turn=a.max_turn,
                epsilon=a.epsilon,
            )
            row = dict(
                instance=ref.name,
                scale=scale,
                family=fam,
                method="acp",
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
                n_sub=res["n_sub"],
                n_accept=res["n_accept"],
                block=a.block,
                max_turn_ratio=a.max_turn_ratio,
                KK_final=res["KK_final"],
                PP_final=res["PP_final"],
                status=res["status"],
                matched_ours_T=B,
            )
            rows.append(row)
            print(
                f"  ACP obj={row['final_obj']:.4f} |g|_ref={row['gap_vs_ref']:.4f} "
                f"T={row['time_e2e']:.1f}s subs={row['n_sub']} "
                f"accept={row['n_accept']} KK={row['KK_final']} PP={row['PP_final']}",
                flush=True,
            )
        except Exception as exc:
            print(f"  ACP SKIP: {exc}", flush=True)

    df = pd.DataFrame(rows)
    csv_path = out / f"acp_test_{scale}_matched.csv"
    if len(df):
        df.to_csv(csv_path, index=False)
        print(f"Wrote {csv_path}", flush=True)
        print(f"\n=== ACP {fam}_{scale} (matched Ours T) ===")
        print(
            f"{'instance':<28} {'f_ref':>12} {'ACP':>12} {'|g|':>10} "
            f"{'T_lim':>8} {'T':>8} {'sub':>5}"
        )
        for r in df.itertuples(index=False):
            print(
                f"{r.instance:<28} {float(r.f_ref):12.4f} {float(r.final_obj):12.4f} "
                f"{float(r.gap_vs_ref):10.4f} {float(r.budget):8.1f} "
                f"{float(r.time_e2e):8.1f} {int(r.n_sub):5d}"
            )
        print(
            f"{'MEAN':<28} {df.f_ref.mean():12.4f} {df.final_obj.mean():12.4f} "
            f"{df.gap_vs_ref.mean():10.4f} {df.budget.mean():8.1f} "
            f"{df.time_e2e.mean():8.1f} {df.n_sub.mean():5.1f}"
        )
        ours = pd.read_csv(match_path)
        mrg = ours[["instance", "final_obj", "time_e2e", "gap_vs_ref"]].merge(
            df[["instance", "final_obj", "time_e2e", "budget", "gap_vs_ref"]],
            on="instance",
            suffixes=("_ours", "_acp"),
        )
        if len(mrg):
            print(f"\n=== Ours vs ACP @ matched T ({fam}_{scale}) ===")
            print(
                f"{'instance':<28} {'Ours':>12} {'ACP':>12} {'Δ(ACP-Ours)':>12} "
                f"{'T_ours':>8}"
            )
            for r in mrg.itertuples(index=False):
                d = float(r.final_obj_acp) - float(r.final_obj_ours)
                print(
                    f"{r.instance:<28} {float(r.final_obj_ours):12.4f} "
                    f"{float(r.final_obj_acp):12.4f} {d:12.4f} "
                    f"{float(r.time_e2e_ours):8.1f}"
                )
            dmean = (mrg.final_obj_acp - mrg.final_obj_ours).mean()
            print(
                f"{'MEAN':<28} {mrg.final_obj_ours.mean():12.4f} "
                f"{mrg.final_obj_acp.mean():12.4f} {dmean:12.4f} "
                f"{mrg.time_e2e_ours.mean():8.1f}"
            )

    meta = out / f"acp_meta_{scale}_matched.json"
    meta.write_text(
        json.dumps(
            dict(
                family=fam,
                scale=scale,
                method="acp",
                match_ours_csv=str(match_path),
                block=a.block,
                max_turn_ratio=a.max_turn_ratio,
                tau_init=a.tau_init,
                max_turn=a.max_turn,
                epsilon=a.epsilon,
                seed=a.seed,
                threads=a.threads,
                gurobi=gurobi_version_str(),
                n=len(df),
                csv=str(csv_path),
                source="MILPBench Baseline Library/ACP (adaptive constraint partition)",
            ),
            indent=2,
        )
    )
    print(f"Wrote {meta}", flush=True)


if __name__ == "__main__":
    main()
