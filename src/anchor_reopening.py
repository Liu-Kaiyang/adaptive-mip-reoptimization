#!/usr/bin/env python3
"""
anchor_reopening.py — Cheap feasible anchor + selective reopening

Protocol:
  1) Full solve → f* (reference optimal)
  2) Cheap solve (timelimit τ ∈ {0.1,0.5,1.0}s) → feasible anchor x^A with gap_A > 0
  3) Free budget α ∈ {5%,10%,15%} of combinatorial core; compare free sets:
       C_effort  — top-effort variables
       C_random  — random variables
       C_LP      — lowest LP confidence (most uncertain)
     Fix all other core vars to x^A_i; continuous (Facility) always free.
  4) Re-solve restricted MIP; metric = objective quality vs f*, NOT speedup:
       gap = relative suboptimality to f*
       recovery = gap_A − gap_reopen

Question: under the same free budget, who recovers the most quality from the anchor?

用法：
    # 冒烟
    python anchor_reopening.py --family setcover --size medium --idx 11 \\
        --labels gold_out/var_labels.parquet --anchor-times 0.5 \\
        --free-fracs 0.05,0.10 --eval-seeds 0 --dry-run

    python anchor_reopening.py --family setcover --size medium --idx 11 \\
        --labels gold_out/var_labels.parquet --anchor-times 0.5 \\
        --free-fracs 0.05,0.10 --eval-seeds 0

    # gold-dev
    python anchor_reopening.py --from-list gold_dev_blacklist.csv --family-filter setcover \\
        --labels gold_out/var_labels.parquet \\
        --anchor-times 0.1,0.5,1.0 --free-fracs 0.05,0.10,0.15 \\
        --eval-seeds 0,1,2 --workers 4 \\
        --out-csv figs/anchor_reopen_setcover_gold_dev.csv

    python anchor_reopening.py --from-list facility_gold_dev_blacklist.csv \\
        --labels gold_out_facility/var_labels.parquet --universe binary \\
        --anchor-times 0.1,0.5,1.0 --free-fracs 0.05,0.10,0.15 \\
        --eval-seeds 0,1,2 --workers 4 \\
        --out-csv figs/anchor_reopen_facility_gold_dev.csv
"""
from __future__ import annotations

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from oracle_actionability import (  # noqa: E402
    intervention_effort,
    mean_effort_rank,
    pick_topk,
    resolve_universe_mode,
    solve_once,
)
from resolvability_audit import lp_rounding  # noqa: E402

FREE_POLICIES = ("effort", "random", "lp_uncertain")


def quality_gap(obj: float | None, f_star: float | None, sense: str) -> float:
    """相对 f* 的次优性（≥0 表示差于最优；0=最优）。"""
    if obj is None or f_star is None or not np.isfinite(obj) or not np.isfinite(f_star):
        return float("nan")
    denom = max(abs(float(f_star)), 1e-9)
    if sense == "maximize":
        return (float(f_star) - float(obj)) / denom
    return (float(obj) - float(f_star)) / denom


def pick_lowest_conf(q: pd.Series, n: int) -> list[str]:
    """LP confidence 最低（最不确定）的 n 个变量。"""
    n = max(1, min(int(n), len(q)))
    return list(q.sort_values(ascending=True).head(n).index)


def run_instance(
    family: str,
    size: str,
    idx: int,
    labels: pd.DataFrame,
    anchor_times: list[float],
    free_fracs: list[float],
    eval_seeds: list[int],
    timelimit: float,
    lp_timelimit: float,
    backend: str,
    universe: str,
) -> pd.DataFrame:
    effort = mean_effort_rank(labels, family, size, idx)
    # LP confidence（与 seed 无关，每实例一次）
    _, q_map, _ = lp_rounding(family, idx, size, backend, lp_timelimit)
    q_ser = pd.Series(q_map, dtype=float)

    rows: list[dict] = []
    tag = f"{family}/{size}/{idx:04d}"

    for seed in eval_seeds:
        # --- reference optimal ---
        base = solve_once(family, idx, size, seed, timelimit, backend)
        if base["status"] != "optimal" or not base["sol"]:
            print(f"[skip] {tag}/seed{seed} no f* status={base['status']}", flush=True)
            continue
        f_star = float(base["primal"])
        sense = str(base.get("sense") or "minimize")
        univ = resolve_universe_mode(family, universe)
        eff_core, n_core, univ = intervention_effort(
            effort, list(base["sol"].keys()), list(base.get("binary_vars") or []), univ,
        )
        q_core = q_ser.reindex(eff_core.index).fillna(0.5)

        print(
            f"[{tag}/seed{seed}] f*={f_star:.4g} univ={univ} n_core={n_core}",
            flush=True,
        )

        for tau in anchor_times:
            anc = solve_once(family, idx, size, seed, float(tau), backend)
            if not anc["sol"] or anc["primal"] is None:
                print(
                    f"[{tag}/seed{seed}] anchor τ={tau}s NO feasible — skip",
                    flush=True,
                )
                rows.append(dict(
                    family=family, size=size, idx=idx, seed=seed,
                    condition="anchor", free_policy="", free_frac=0.0,
                    anchor_time=tau, n_free=0, n_core=n_core, universe=univ,
                    status=anc["status"], time=float(anc.get("wall_total", anc["time"])),
                    f_star=f_star, primal=anc["primal"],
                    gap=float("nan"), gap_anchor=float("nan"), recovery=float("nan"),
                    nnodes=anc["nnodes"],
                ))
                continue

            gap_a = quality_gap(float(anc["primal"]), f_star, sense)
            xA = anc["sol"]
            # 要求严格次优；若已最优则该 τ 无 reopen 信息
            if not np.isfinite(gap_a) or gap_a <= 1e-9:
                print(
                    f"[{tag}/seed{seed}] anchor τ={tau}s already optimal "
                    f"(gap={gap_a:.2e}) — skip reopen",
                    flush=True,
                )
                rows.append(dict(
                    family=family, size=size, idx=idx, seed=seed,
                    condition="anchor", free_policy="", free_frac=0.0,
                    anchor_time=tau, n_free=0, n_core=n_core, universe=univ,
                    status=anc["status"], time=float(anc.get("wall_total", anc["time"])),
                    f_star=f_star, primal=float(anc["primal"]),
                    gap=gap_a, gap_anchor=gap_a, recovery=0.0,
                    nnodes=anc["nnodes"],
                ))
                continue

            print(
                f"[{tag}/seed{seed}] anchor τ={tau}s "
                f"obj={anc['primal']:.4g} gap_A={gap_a:.4f} status={anc['status']}",
                flush=True,
            )
            rows.append(dict(
                family=family, size=size, idx=idx, seed=seed,
                condition="anchor", free_policy="", free_frac=0.0,
                anchor_time=tau, n_free=0, n_core=n_core, universe=univ,
                status=anc["status"], time=float(anc.get("wall_total", anc["time"])),
                f_star=f_star, primal=float(anc["primal"]),
                gap=gap_a, gap_anchor=gap_a, recovery=0.0,
                nnodes=anc["nnodes"],
            ))

            rng = np.random.default_rng(seed * 10007 + int(round(tau * 1000)))
            core_keys = list(eff_core.index)

            for alpha in free_fracs:
                n_free = max(1, int(round(n_core * alpha)))
                n_free = min(n_free, n_core)

                free_sets = {
                    "effort": pick_topk(eff_core, alpha, n_universe=n_core),
                    "random": list(rng.choice(core_keys, size=n_free, replace=False)),
                    "lp_uncertain": pick_lowest_conf(q_core, n_free),
                }
                # 统一 n_free（pick_topk 用 round，可能与 random 差 0）
                for pol in FREE_POLICIES:
                    free_sets[pol] = free_sets[pol][:n_free]
                    if len(free_sets[pol]) < n_free:
                        # pad from remaining
                        have = set(free_sets[pol])
                        extra = [k for k in core_keys if k not in have]
                        free_sets[pol] = free_sets[pol] + extra[: n_free - len(free_sets[pol])]

                for pol in FREE_POLICIES:
                    free = set(free_sets[pol])
                    # 外围固定为 anchor；core 外（如 facility continuous）保持 free
                    fix = {
                        n: float(xA[n])
                        for n in core_keys
                        if n not in free and n in xA
                    }
                    r = solve_once(
                        family, idx, size, seed, timelimit, backend, fix=fix,
                    )
                    obj = r["primal"] if r["status"] != "infeasible" else None
                    gap_r = quality_gap(
                        float(obj) if obj is not None else None, f_star, sense,
                    )
                    rec = gap_a - gap_r if np.isfinite(gap_r) else float("nan")
                    Tt = float(r.get("wall_total", r["time"]))
                    rows.append(dict(
                        family=family, size=size, idx=idx, seed=seed,
                        condition="reopen", free_policy=pol, free_frac=alpha,
                        anchor_time=tau, n_free=len(free), n_core=n_core, universe=univ,
                        status=r["status"], time=Tt,
                        f_star=f_star, primal=obj,
                        gap=gap_r, gap_anchor=gap_a, recovery=rec,
                        nnodes=r["nnodes"],
                    ))
                    print(
                        f"[{tag}/seed{seed}] reopen τ={tau} α={alpha} {pol} "
                        f"n_free={len(free)} gap={gap_r:.4f} "
                        f"(A={gap_a:.4f} Δ={rec:+.4f}) "
                        f"Twall={Tt:.2f}s status={r['status']}",
                        flush=True,
                    )

    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    sub = df[df.condition == "reopen"].copy()
    if len(sub) == 0:
        return sub
    g = (
        sub.groupby(
            ["family", "anchor_time", "free_frac", "free_policy"], as_index=False,
        )
        .agg(
            n=("gap", "count"),
            gap_med=("gap", "median"),
            gap_mean=("gap", "mean"),
            gap_anchor_med=("gap_anchor", "median"),
            recovery_med=("recovery", "median"),
            recovery_mean=("recovery", "mean"),
            frac_optimal=("gap", lambda s: float((s <= 1e-9).mean())),
            frac_feasible=("status", lambda s: float((s != "infeasible").mean())),
            n_free_med=("n_free", "median"),
            time_med=("time", "median"),
        )
    )
    return g.sort_values(["family", "anchor_time", "free_frac", "free_policy"])


def print_verdict(summ: pd.DataFrame) -> None:
    print("\n======== Anchor reopening verdict (median gap) ========")
    if len(summ) == 0:
        print("  (no reopen rows)")
        return
    for (fam, tau, alpha), sub in summ.groupby(["family", "anchor_time", "free_frac"]):
        ga = float(sub["gap_anchor_med"].median())
        parts = []
        for pol in FREE_POLICIES:
            r = sub[sub.free_policy == pol]
            if len(r) == 0:
                continue
            parts.append(f"{pol}={float(r.gap_med.iloc[0]):.4f}")
        print(f"  {fam} τ={tau}s free={alpha:.0%}  gap_A≈{ga:.4f}  →  " + "  ".join(parts))
        # ranking by gap (lower better)
        ranked = sub.sort_values("gap_med")
        if len(ranked):
            best = ranked.iloc[0]
            print(
                f"      best={best.free_policy} "
                f"(recovery_med={float(best.recovery_med):+.4f})",
            )


def _worker(payload: tuple) -> pd.DataFrame:
    (fam, size, idx, labels_path, anchor_times, free_fracs, eval_seeds,
     timelimit, lp_timelimit, backend, universe) = payload
    labels = pd.read_parquet(labels_path)
    return run_instance(
        fam, size, idx, labels, anchor_times, free_fracs, eval_seeds,
        timelimit, lp_timelimit, backend, universe,
    )


def main():
    p = argparse.ArgumentParser(description="Cheap anchor + selective reopening")
    p.add_argument("--family", default="")
    p.add_argument("--size", default="medium")
    p.add_argument("--idx", type=int, default=-1)
    p.add_argument("--from-list", default="")
    p.add_argument("--family-filter", default="")
    p.add_argument("--labels", default="gold_out/var_labels.parquet")
    p.add_argument("--anchor-times", default="0.1,0.5,1.0",
                   help="cheap solve timelimits (s)")
    p.add_argument("--free-fracs", default="0.05,0.10,0.15",
                   help="fraction of combinatorial core left free")
    p.add_argument("--eval-seeds", default="0,1,2")
    p.add_argument("--backend", default="ecole")
    p.add_argument("--timelimit", type=float, default=3600,
                   help="full / reopen solve limit")
    p.add_argument("--lp-timelimit", type=float, default=600)
    p.add_argument("--universe", default="auto",
                   choices=["auto", "all", "binary"])
    p.add_argument("--out-csv", default="figs/anchor_reopening.csv")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args()

    anchor_times = [float(x) for x in a.anchor_times.split(",") if x.strip()]
    free_fracs = [float(x) for x in a.free_fracs.split(",") if x.strip()]
    eval_seeds = [int(x) for x in a.eval_seeds.split(",") if x.strip()]
    labels = pd.read_parquet(a.labels)

    jobs: list[tuple[str, str, int]] = []
    if a.from_list:
        lst = pd.read_csv(a.from_list)
        if a.family_filter:
            lst = lst[lst.family == a.family_filter]
        for r in lst.itertuples(index=False):
            jobs.append((str(r.family), str(r.size), int(r.idx)))
    else:
        if not a.family or a.idx < 0:
            raise SystemExit("需要 --family/--idx 或 --from-list")
        jobs.append((a.family, a.size, a.idx))
    if a.limit:
        jobs = jobs[: a.limit]

    # 每 seed: 1 f* + |τ| anchors + |τ|×|α|×3 reopens
    n_per = 1 + len(anchor_times) * (1 + len(free_fracs) * len(FREE_POLICIES))
    print(
        f"Anchor reopening | {len(jobs)} inst | τ={anchor_times} | "
        f"free={free_fracs} | policies={list(FREE_POLICIES)} | "
        f"universe={a.universe} | seeds={eval_seeds} | "
        f"≈{len(eval_seeds) * n_per} MIPs/inst",
    )

    if a.dry_run:
        for fam, size, idx in jobs[:8]:
            try:
                univ = resolve_universe_mode(fam, a.universe)
                eff = mean_effort_rank(labels, fam, size, idx)
                # rough n_core
                n_core = len(eff) if univ == "all" else max(
                    1, int((eff.index.astype(str).str.startswith("f_")).sum())
                    if fam == "facility" else len(eff),
                )
                if fam == "facility" and univ == "binary":
                    n_core = 100  # expected
                for alpha in free_fracs:
                    n_free = max(1, int(round(n_core * alpha)))
                    print(
                        f"  {fam}/{size}/{idx}: univ={univ} n_core≈{n_core} "
                        f"free={alpha:.0%} → n_free≈{n_free}",
                    )
            except Exception as e:
                print(f"  {fam}/{size}/{idx}: FAIL {e}")
        return

    os.makedirs(os.path.dirname(a.out_csv) or ".", exist_ok=True)
    payloads = [
        (fam, size, idx, a.labels, anchor_times, free_fracs, eval_seeds,
         a.timelimit, a.lp_timelimit, a.backend, a.universe)
        for fam, size, idx in jobs
    ]
    parts: list[pd.DataFrame] = []
    if a.workers <= 1:
        for payload in payloads:
            parts.append(_worker(payload))
    else:
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            futs = {ex.submit(_worker, p): p for p in payloads}
            for fut in as_completed(futs):
                parts.append(fut.result())

    df = pd.concat([p for p in parts if len(p)], ignore_index=True) if parts else pd.DataFrame()
    if len(df) == 0:
        print("无结果")
        return
    df.to_csv(a.out_csv, index=False)
    summ = summarize(df)
    summ_path = a.out_csv.replace(".csv", "_summary.csv")
    summ.to_csv(summ_path, index=False)
    print("\n======== Summary (median gap / recovery) ========")
    print(summ.to_string(index=False) if len(summ) else "(empty)")
    print_verdict(summ)
    print(f"\n明细: {a.out_csv}")
    print(f"摘要: {summ_path}")


if __name__ == "__main__":
    main()
