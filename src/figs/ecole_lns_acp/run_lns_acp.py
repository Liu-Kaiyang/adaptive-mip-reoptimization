"""Random-LNS and ACP on Ecole setcover / auction / facility (SCIP).

Wall clock per (instance, seed) is Ours time_e2e. Neighborhood search only
fixes integer variables; continuous variables keep their bounds. On facility
the integers are the binary open/close variables.
"""
from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from anchor_reopening import quality_gap  # noqa: E402
from collect import build_model  # noqa: E402
from oracle_actionability import objective_sense  # noqa: E402

OUT = ROOT / "figs" / "ecole_lns_acp"
MIN_REMAIN = 0.05


def _better(new: float, old: float, sense: str) -> bool:
    if not np.isfinite(new):
        return False
    if not np.isfinite(old):
        return True
    if sense == "maximize":
        return float(new) > float(old) + 1e-12
    return float(new) < float(old) - 1e-12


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


def _prep(family: str, idx: int, size: str, seed: int):
    if family == "facility":
        _warmup()
    m = build_model(family, gen_seed=idx, backend="ecole", size=size)
    m.hideOutput()
    m.setParam("randomization/randomseedshift", int(seed))
    m.setParam("randomization/permutevars", True)
    m.setParam("randomization/permutationseed", int(seed))
    m.setParam("display/verblevel", 0)
    vars_ = list(m.getVars(transformed=False))
    name_to = {v.name: v for v in vars_}
    orig_lb = {v.name: float(v.getLbOriginal()) for v in vars_}
    orig_ub = {v.name: float(v.getUbOriginal()) for v in vars_}
    int_names = [
        v.name for v in vars_
        if str(v.vtype()).upper() in ("BINARY", "INTEGER")
    ]
    cons_vars: list[list[str]] = []
    for c in m.getConss(transformed=False):
        try:
            lin = m.getValsLinear(c)
        except Exception:
            continue
        if isinstance(lin, dict):
            names = []
            for v in lin:
                names.append(v if isinstance(v, str) else v.name)
            cons_vars.append(names)
        else:
            _coef, vs, _cst = lin
            cons_vars.append([v.name for v in vs])
    sense = objective_sense(m)
    return m, name_to, orig_lb, orig_ub, int_names, cons_vars, sense


def _restore(m, name_to, orig_lb, orig_ub, int_names, free: set[str], sol: dict) -> None:
    try:
        m.freeTransform()
    except Exception:
        pass
    for n, v in name_to.items():
        m.chgVarLb(v, orig_lb[n])
        m.chgVarUb(v, orig_ub[n])
    for n in int_names:
        if n in free:
            continue
        val = float(round(sol.get(n, orig_lb[n])))
        v = name_to[n]
        m.chgVarLb(v, val)
        m.chgVarUb(v, val)


def _optimize(m, timelimit: float) -> tuple[str, dict, float | None]:
    m.setParam("limits/time", float(max(timelimit, 0.0)))
    m.optimize()
    status = str(m.getStatus())
    sol: dict = {}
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
    primal = None
    if sol:
        try:
            primal = float(m.getPrimalbound())
        except Exception:
            primal = None
    return status, sol, primal


def _random_parts(names: list[str], k: int, rng: np.random.Generator) -> list[list[str]]:
    k = max(int(k), 1)
    order = list(names)
    rng.shuffle(order)
    parts: list[list[str]] = [[] for _ in range(k)]
    for i, n in enumerate(order):
        parts[i % k].append(n)
    return [p for p in parts if p]


def _acp_free(cons_vars, int_names, KK, PP, rng) -> set[str]:
    if not cons_vars:
        return set()
    KK = max(int(KK), 2)
    colors = rng.integers(1, KK + 1, size=len(cons_vars))
    int_set = set(int_names)
    free: set[str] = set()
    for i, names in enumerate(cons_vars):
        c = int(colors[i])
        take = (PP == 1 and c == 1) or (PP > 1 and c != 1)
        if take:
            free.update(n for n in names if n in int_set)
    return free


def _adapt(KK, PP, turn, improved_enough, mip_gap, max_turn):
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
    if np.isfinite(mip_gap) and abs(float(mip_gap)) > 1e-12:
        if KK == 2 and PP > 1:
            KK -= 1
            PP -= 1
        else:
            KK += 1
        turn = 0
    return max(KK, 2), max(PP, 1), turn


def run_method(job: dict) -> dict:
    family, size, idx, seed = job["family"], job["size"], int(job["idx"]), int(job["seed"])
    method = job["method"]
    B = float(job["time_e2e"])
    f_star = float(job["f_ref"])
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed * 10007 + idx * 17 + (0 if method == "random_lns" else 91))
    m, name_to, orig_lb, orig_ub, int_names, cons_vars, sense = _prep(family, idx, size, seed)
    if not int_names:
        return dict(family=family, size=size, idx=idx, seed=seed, method=method,
                    status="no_integer", gap=float("nan"), time_e2e=0.0, budget=B)

    def remaining() -> float:
        return B - (time.perf_counter() - t0)

    rem = remaining()
    init_tl = min(0.5 * max(rem, 0.0), max(rem, 0.0))
    status, sol, primal = _optimize(m, max(init_tl, MIN_REMAIN) if rem > MIN_REMAIN else 0.0)
    if not sol or primal is None:
        wall = time.perf_counter() - t0
        return dict(
            family=family, size=size, idx=idx, seed=seed, method=method,
            status="no_init", gap=float("nan"), time_e2e=wall, budget=B,
            f_ref=f_star, n_sub=0, n_accept=0, n_int=len(int_names), sense=sense,
        )
    best_obj = float(primal)
    best_sol = dict(sol)
    n_sub = 0
    n_accept = 0
    KK, PP, turn = 4, 1, 1
    t_turn = max(0.01 * B, min(2.0, 0.25 * B))

    while remaining() >= MIN_REMAIN:
        rem = remaining()
        if method == "random_lns":
            parts = _random_parts(int_names, 3, rng)
            for block in parts:
                rem = remaining()
                if rem < MIN_REMAIN:
                    break
                _restore(m, name_to, orig_lb, orig_ub, int_names, set(block), best_sol)
                st, cand, obj = _optimize(m, min(t_turn, rem))
                n_sub += 1
                status = st
                if cand and obj is not None and _better(float(obj), best_obj, sense):
                    best_obj = float(obj)
                    best_sol = dict(cand)
                    n_accept += 1
            else:
                continue
            break
        free = _acp_free(cons_vars, int_names, KK, PP, rng)
        if not free:
            KK += 1
            continue
        _restore(m, name_to, orig_lb, orig_ub, int_names, free, best_sol)
        st, cand, obj = _optimize(m, min(t_turn, rem))
        n_sub += 1
        status = st
        try:
            mip_gap = float(m.getGap())
        except Exception:
            mip_gap = float("nan")
        improved = False
        if cand and obj is not None and _better(float(obj), best_obj, sense):
            last = best_obj
            best_obj = float(obj)
            best_sol = dict(cand)
            n_accept += 1
            improved = True
        else:
            last = best_obj
        if sense == "maximize":
            enough = improved and (best_obj - last > 0.01 * abs(best_obj) + 1e-12)
        else:
            enough = improved and (last - best_obj > 0.01 * abs(best_obj) + 1e-12)
        KK, PP, turn = _adapt(KK, PP, turn, enough, mip_gap, 5)

    wall = time.perf_counter() - t0
    return dict(
        family=family, size=size, idx=idx, seed=seed, method=method,
        status=status, gap=quality_gap(best_obj, f_star, sense),
        final_obj=best_obj, f_ref=f_star, time_e2e=wall, budget=B,
        n_sub=n_sub, n_accept=n_accept, n_int=len(int_names),
        sense=sense, t_turn=t_turn,
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--hard-tau1", action="store_true")
    args = p.parse_args()
    jobs_df = _jobs(hard_tau1=args.hard_tau1)
    if args.hard_tau1:
        jobs_df = jobs_df[jobs_df["size"] == "hard"].copy()
    detail_name = "hard_tau1_detail.csv" if args.hard_tau1 else "detail.csv"
    summary_name = "hard_tau1_summary.csv" if args.hard_tau1 else "summary.csv"
    jobs = []
    for rec in jobs_df.to_dict("records"):
        base = dict(
            family=str(rec["family"]), size=str(rec["size"]), idx=int(rec["idx"]),
            seed=int(rec["seed"]), time_e2e=float(rec["time_e2e"]), f_ref=float(rec["f_ref"]),
        )
        for method in ("random_lns", "acp"):
            jobs.append({**base, "method": method})
    print(f"jobs={len(jobs)}", jobs_df.groupby(["size", "family"]).size().to_dict(), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    done = 0
    with ProcessPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(run_method, j): j for j in jobs}
        for fut in as_completed(futs):
            j = futs[fut]
            try:
                row = fut.result()
            except Exception as e:
                row = dict(
                    family=j["family"], size=j["size"], idx=j["idx"], seed=j["seed"],
                    method=j["method"], status=f"error:{type(e).__name__}",
                    gap=float("nan"), time_e2e=float("nan"), budget=j["time_e2e"],
                )
                print(f"[error] {j['method']} {j['family']}/{j['size']}/{j['idx']}/s{j['seed']}: {e}", flush=True)
            rows.append(row)
            done += 1
            print(
                f"[{done}/{len(jobs)}] {row['method']} {row['family']}/{row['size']}/{row['idx']:04d}/s{row['seed']} "
                f"gap={row.get('gap', float('nan'))} T={row.get('time_e2e', float('nan'))} "
                f"status={row.get('status')}",
                flush=True,
            )
            pd.DataFrame(rows).to_csv(OUT / detail_name, index=False)
    df = pd.DataFrame(rows)
    summ = (
        df.groupby(["size", "family", "method"], as_index=False)
        .agg(n=("gap", "count"), gap_mean=("gap", "mean"), gap_med=("gap", "median"),
             time_mean=("time_e2e", "mean"), budget_mean=("budget", "mean"))
        .sort_values(["size", "family", "method"])
    )
    summ.to_csv(OUT / summary_name, index=False)
    print("\n======== SUMMARY ========", flush=True)
    print(summ.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
