#!/usr/bin/env python3
"""
collect_correction_features.py — Per-variable correction training rows

One row per integer variable × (instance, anchor seed) with:
  labels: in_D_ref, in_D_min (optional), y_train
  static + LP + anchor + effort features

Training protocol (default):
  - Auction / Facility: y_train = in_D_ref  (D_ref ≡ D_min on gold-dev)
  - SetCover (--d-min-families setcover): y_train = in_D_min when computed

用法：
    # Smoke
    python collect_correction_features.py --family setcover --size medium --idx 1 \\
        --eval-seeds 0 --limit 1

    # Non-gold train pool (D_ref all families; D_min SetCover only)
    python collect_correction_features.py --train-only \\
        --labels var_labels.parquet \\
        --features static_features_all.parquet \\
        --d-min-families setcover --eval-seeds 0,1,2 --workers 4 \\
        --xstar-cache cache/xstar --allow-solve \\
        --out-parquet data/correction_features_train.parquet

    # Gold-dev eval features (strict D_min for all families)
    python collect_correction_features.py \\
        --from-list gold_dev_blacklist.csv \\
        --from-list facility_gold_dev_blacklist.csv \\
        --labels-map setcover:gold_out/var_labels.parquet,auction:gold_out/var_labels.parquet,facility:gold_out_facility/var_labels.parquet \\
        --d-min-families setcover,auction,facility --eval-seeds 0,1,2 --workers 4 \\
        --out-parquet data/correction_features_gold_dev.parquet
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
from correction_common import (  # noqa: E402
    correction_set,
    default_labels_map,
    integer_core_vars,
    parse_labels_map,
)
from data_splits import assert_no_gold, filter_train, load_blacklist  # noqa: E402
from lp_state import lp_relax_state  # noqa: E402
from nearest_optimal import find_nearest_optimal  # noqa: E402
from oracle_actionability import (  # noqa: E402
    _strip_t,
    intervention_effort,
    mean_effort_rank,
    resolve_universe_mode,
    solve_once,
)
from resolvability_audit import (  # noqa: E402
    feats_for_instances,
    get_xstar_cached,
)
from static_features import FEATURE_COLS  # noqa: E402

TAU_DEFAULT = 0.5


def effort_for_seed(labels: pd.DataFrame, family: str, size: str, idx: int, seed: int) -> pd.Series:
    if labels.empty:
        return pd.Series(dtype=float)
    m = labels[
        (labels.family == family) & (labels["size"] == size) & (labels.idx == idx) & (labels.seed == seed)
    ]
    if len(m) > 0:
        return m.groupby(m["var_name"].map(_strip_t))["effort_share"].first()
    m2 = labels[(labels.family == family) & (labels["size"] == size) & (labels.idx == idx)]
    if len(m2) > 0:
        return m2.groupby(m2["var_name"].map(_strip_t))["effort_share"].mean()
    return pd.Series(dtype=float)


def effort_rank_series(effort: pd.Series, core_keys: list[str]) -> pd.Series:
    sub = effort.reindex(core_keys).fillna(0.0)
    order = sub.sort_values(ascending=False)
    ranks = pd.Series(np.arange(len(order), dtype=float), index=order.index)
    denom = max(len(order) - 1, 1)
    return (ranks / denom).reindex(core_keys).fillna(1.0)


def get_xstar(
    family: str,
    size: str,
    idx: int,
    seed: int,
    timelimit: float,
    backend: str,
    cache_dir: str,
    allow_solve: bool,
) -> tuple[dict[str, float], float | None, str, str, list[str]]:
    """Returns (sol, f_star, sense, source, binary_vars)."""
    sol = get_xstar_cached(family, size, idx, cache_dir, seed, timelimit, backend, allow_solve)
    if sol:
        return sol, None, "minimize", "cache", []
    if not allow_solve:
        return {}, None, "minimize", "missing", []
    base = solve_once(family, idx, size, seed, timelimit, backend)
    if base["status"] == "optimal" and base["sol"]:
        return (
            base["sol"],
            float(base["primal"]),
            str(base.get("sense") or "minimize"),
            "solve",
            list(base.get("binary_vars") or []),
        )
    return {}, None, "minimize", base["status"], []


def run_instance(
    family: str,
    size: str,
    idx: int,
    labels: pd.DataFrame,
    static_feats: pd.DataFrame,
    tau: float,
    eval_seeds: list[int],
    timelimit: float,
    lp_timelimit: float,
    backend: str,
    universe: str,
    d_min_families: set[str],
    xstar_cache: str,
    allow_solve: bool,
    eps_abs: float,
    eps_rel: float,
    feature_cache: str = "",
) -> pd.DataFrame:
    t_lp0 = time.perf_counter()
    lp_map = lp_relax_state(family, idx, size, backend, lp_timelimit)
    t_lp = time.perf_counter() - t_lp0

    stat_sub = static_feats[
        (static_feats.family == family) & (static_feats["size"] == size) & (static_feats.idx == idx)
    ]
    if len(stat_sub) == 0 and feature_cache:
        inst = pd.DataFrame([dict(family=family, size=size, idx=idx)])
        stat_sub = feats_for_instances(inst, static_feats, backend, feature_cache)
    if len(stat_sub) == 0:
        print(f"[skip] {family}/{size}/{idx}: no static features", flush=True)
        return pd.DataFrame()

    rows: list[dict] = []
    tag = f"{family}/{size}/{idx:04d}"
    use_d_min = family in d_min_families

    for seed in eval_seeds:
        xstar, f_star, sense, xsrc, bin_vars = get_xstar(
            family, size, idx, seed, timelimit, backend, xstar_cache, allow_solve,
        )
        if not xstar:
            print(f"[skip] {tag}/seed{seed} no x* ({xsrc})", flush=True)
            continue

        anc = solve_once(family, idx, size, seed, float(tau), backend)
        if not anc["sol"] or anc["primal"] is None:
            print(f"[skip] {tag}/seed{seed} anchor infeasible", flush=True)
            continue

        if f_star is None:
            base_chk = solve_once(family, idx, size, seed, timelimit, backend)
            if base_chk["status"] == "optimal" and base_chk["primal"] is not None:
                f_star = float(base_chk["primal"])
                sense = str(base_chk.get("sense") or sense)
                bin_vars = list(base_chk.get("binary_vars") or bin_vars)

        effort = effort_for_seed(labels, family, size, idx, seed)
        univ = resolve_universe_mode(family, universe)
        eff_core, n_core, univ = intervention_effort(
            effort if len(effort) else pd.Series(0.0, index=list(xstar.keys())),
            list(xstar.keys()),
            list(anc.get("binary_vars") or bin_vars),
            univ,
        )
        core_keys = list(eff_core.index)
        int_core = integer_core_vars(core_keys, list(anc.get("binary_vars") or []))
        xA = anc["sol"]
        d_ref_set = set(correction_set(int_core, xA, xstar))

        d_min_set: set[str] = set()
        nearest_status = ""
        nearest_time = float("nan")
        if use_d_min and f_star is None:
            raise RuntimeError(f"Missing certified reference at {tag}/seed{seed}")
        if use_d_min:
            t_n0 = time.perf_counter()
            near = find_nearest_optimal(
                family, idx, size, seed, backend,
                xA, int_core, f_star, sense, eps_abs, eps_rel, timelimit,
            )
            nearest_time = time.perf_counter() - t_n0
            nearest_status = str(near.get("status", ""))
            if near.get("sol"):
                d_min_set = set(correction_set(int_core, xA, near["sol"]))

        if use_d_min and (nearest_status != "optimal" or not near.get("sol")):
            raise RuntimeError(f"Uncertified correction label at {tag}/seed{seed}")
        if use_d_min:
            y_label = "D_min"
            label_set = d_min_set
        else:
            y_label = "D_ref"
            label_set = d_ref_set

        eff_rank = effort_rank_series(effort, int_core)
        gap_anchor = float("nan")
        if f_star is not None:
            from anchor_reopening import quality_gap  # noqa: WPS433
            gap_anchor = quality_gap(float(anc["primal"]), f_star, sense)

        print(
            f"[{tag}/seed{seed}] x*={xsrc} |D_ref|={len(d_ref_set)} "
            f"|D_min|={len(d_min_set)} y={y_label} gap_A={gap_anchor:.4f} "
            f"T_lp={t_lp:.2f}s nearest={nearest_status} ({nearest_time:.1f}s)",
            flush=True,
        )

        stat_idx = stat_sub.set_index("var_key")
        for vn in int_core:
            vk = _strip_t(vn)
            if vk not in stat_idx.index:
                continue
            sr = stat_idx.loc[vk]
            lp = lp_map.get(vn, lp_map.get(vk, {}))
            xa = float(xA.get(vn, xA.get(vk, 0.0)))
            xlp = float(lp.get("x_lp", 0.5))
            rows.append(dict(
                family=family, size=size, idx=idx, seed=seed, var_key=vk,
                tau=tau, universe=univ, n_core=n_core, n_int_core=len(int_core),
                anchor_obj=float(anc["primal"]),
                anchor_gap=gap_anchor,
                time_anchor=float(anc.get("wall_total", anc["time"])),
                time_lp=t_lp,
                nearest_time=nearest_time,
                nearest_status=nearest_status,
                label_source=y_label,
                in_D_ref=int(vk in d_ref_set or vn in d_ref_set),
                in_D_min=int(vk in d_min_set or vn in d_min_set) if d_min_set else 0,
                y_train=int(vk in label_set or vn in label_set),
                x_anchor=xa,
                x_lp=xlp,
                anchor_lp_absdiff=abs(xa - xlp),
                lp_fractionality=float(lp.get("lp_fractionality", 0.0)),
                lp_confidence=float(lp.get("lp_confidence", 0.5)),
                lp_reduced_cost=float(lp.get("lp_reduced_cost", 0.0)),
                lp_at_lb=float(lp.get("lp_at_lb", 0.0)),
                lp_at_ub=float(lp.get("lp_at_ub", 0.0)),
                effort_share=float(effort.get(vk, effort.get(vn, 0.0))),
                effort_rank=float(eff_rank.get(vk, eff_rank.get(vn, 1.0))),
                **{c: float(sr[c]) for c in FEATURE_COLS if c in sr.index},
            ))

    return pd.DataFrame(rows)


def build_jobs(
    args: argparse.Namespace,
    lmap: dict[str, str],
) -> list[tuple]:
    jobs: list[tuple[str, str, int]] = []
    if args.from_list:
        for path in args.from_list:
            lst = pd.read_csv(path)
            if args.family_filter:
                lst = lst[lst.family == args.family_filter]
            for r in lst.itertuples(index=False):
                jobs.append((str(r.family), str(r.size), int(r.idx)))
    elif args.train_only:
        vl = pd.read_parquet(args.labels)
        inst = vl[["family", "size", "idx"]].drop_duplicates()
        bl = load_blacklist(args.blacklist)
        inst = filter_train(inst, bl)
        if args.family_filter:
            inst = inst[inst.family == args.family_filter]
        for r in inst.itertuples(index=False):
            jobs.append((str(r.family), str(r.size), int(r.idx)))
    else:
        if not args.family or args.idx < 0:
            raise SystemExit("需要 --family/--idx、--from-list 或 --train-only")
        jobs.append((args.family, args.size, args.idx))

    if args.limit:
        jobs = jobs[: args.limit]
    if args.limit_per_family:
        kept: list[tuple[str, str, int]] = []
        counts: dict[str, int] = {}
        for j in jobs:
            fam = j[0]
            if counts.get(fam, 0) >= args.limit_per_family:
                continue
            kept.append(j)
            counts[fam] = counts.get(fam, 0) + 1
        jobs = kept

    payloads = []
    for fam, size, idx in jobs:
        lp = lmap.get(fam, args.labels)
        payloads.append((
            fam, size, idx, lp, args.features, args.feature_cache,
            args.tau, args.eval_seeds, args.timelimit, args.lp_timelimit,
            args.backend, args.universe, args.d_min_families,
            args.xstar_cache, args.allow_solve, args.opt_eps_abs, args.opt_eps_rel,
        ))
    return payloads


def _worker(payload: tuple) -> pd.DataFrame:
    (fam, size, idx, labels_path, features_path, feature_cache, tau, eval_seeds,
     timelimit, lp_timelimit, backend, universe, d_min_families,
     xstar_cache, allow_solve, eps_abs, eps_rel) = payload
    labels = pd.read_parquet(labels_path) if os.path.isfile(labels_path) else pd.DataFrame()
    feats = pd.read_parquet(features_path) if os.path.isfile(features_path) else pd.DataFrame(columns=["family", "size", "idx"])
    seeds = [int(s) for s in eval_seeds.split(",") if s.strip()]
    dmin_set = {f.strip() for f in d_min_families.split(",") if f.strip()}
    return run_instance(
        fam, size, idx, labels, feats, tau, seeds,
        timelimit, lp_timelimit, backend, universe, dmin_set,
        xstar_cache, allow_solve, eps_abs, eps_rel, feature_cache,
    )


def main():
    p = argparse.ArgumentParser(description="Collect per-variable correction features")
    p.add_argument("--family", default="")
    p.add_argument("--size", default="medium")
    p.add_argument("--idx", type=int, default=-1)
    p.add_argument("--from-list", action="append", default=[])
    p.add_argument("--train-only", action="store_true",
                   help="all non-gold instances from --labels")
    p.add_argument("--family-filter", default="")
    p.add_argument("--labels", default="var_labels.parquet")
    p.add_argument("--labels-map", default="")
    p.add_argument("--features", default="static_features_all.parquet")
    p.add_argument("--feature-cache", default="cache/static_features")
    p.add_argument("--blacklist", default="gold_blacklist.csv")
    p.add_argument("--tau", type=float, default=TAU_DEFAULT)
    p.add_argument("--eval-seeds", default="0,1,2")
    p.add_argument("--backend", default="ecole")
    p.add_argument("--timelimit", type=float, default=3600)
    p.add_argument("--lp-timelimit", type=float, default=600)
    p.add_argument("--universe", default="auto", choices=["auto", "all", "binary"])
    p.add_argument("--d-min-families", default="setcover,auction,facility",
                   help="comma families where nearest-opt D_min is computed")
    p.add_argument("--xstar-cache", default="cache/xstar")
    p.add_argument("--allow-solve", action="store_true",
                   help="solve/cache x* when missing (non-gold train)")
    p.add_argument("--opt-eps-abs", type=float, default=1e-6)
    p.add_argument("--opt-eps-rel", type=float, default=1e-9)
    p.add_argument("--out-parquet", default="data/correction_features.parquet")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--limit-per-family", type=int, default=0)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()

    lmap = parse_labels_map(a.labels_map) or {}
    if a.train_only:
        lmap = {
            "setcover": a.labels,
            "auction": a.labels,
            "facility": a.labels,
        }
    elif a.from_list and not a.labels_map:
        lmap = default_labels_map()

    payloads = build_jobs(a, lmap)
    seeds = [int(x) for x in a.eval_seeds.split(",") if x.strip()]
    print(
        f"Collect correction features | jobs={len(payloads)} | τ={a.tau}s | "
        f"seeds={seeds} | D_min families={a.d_min_families} | "
        f"train_only={a.train_only} | workers={a.workers}",
        flush=True,
    )

    if a.dry_run:
        for pl in payloads[:10]:
            print(f"  {pl[0]}/{pl[1]}/{pl[2]} labels={pl[3]}", flush=True)
        return

    if a.train_only:
        keys = pd.DataFrame(
            [(pl[0], pl[1], pl[2]) for pl in payloads],
            columns=["family", "size", "idx"],
        )
        assert_no_gold(keys, load_blacklist(a.blacklist), context="correction feature collect")

    os.makedirs(os.path.dirname(a.out_parquet) or ".", exist_ok=True)
    parts: list[pd.DataFrame] = []
    if a.workers <= 1:
        for pl in payloads:
            parts.append(_worker(pl))
    else:
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            futs = {ex.submit(_worker, pl): pl for pl in payloads}
            for fut in as_completed(futs):
                parts.append(fut.result())

    df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    if len(df) == 0:
        raise SystemExit("No rows collected")
    df.to_parquet(a.out_parquet, index=False)
    n_inst = df[["family", "size", "idx"]].drop_duplicates().shape[0]
    pos = float(df["y_train"].mean())
    print(
        f"\nWrote {a.out_parquet}: {len(df):,} rows, {n_inst} instances, "
        f"y_train positive rate={pos:.3f}",
        flush=True,
    )
    if "label_source" in df.columns:
        print(df.groupby(["family", "label_source"]).size().to_string(), flush=True)


if __name__ == "__main__":
    main()
