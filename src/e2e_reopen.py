#!/usr/bin/env python3
"""
e2e_reopen.py — End-to-end correction reopening (τ=0.5 s frozen)

Online protocol per (instance, seed):
  1) Cheap anchor solve (τ)           → x^A,  T_anchor
  2) Root LP + score variables        → T_prediction
  3) Top-k free by policy; fix rest   → restricted MIP, T_reduced

Metrics:
  T_e2e = T_anchor + T_prediction + T_reduced
  gap recovery vs f* (full solve reference, offline)
  Primary: (gap_reopen, T_e2e) Pareto — not Recall

Policies: effort | lp_uncertain | random | anchor_lp | gbdt | gbdt_mass
  gbdt       + --free-fracs  → TopK(p, k)  [fixed budget, unchanged]
  gbdt_mass  + --mass-fracs  → pick_by_mass(p, τ)  [adaptive region]
Optional ceiling: oracle free all D_min (--oracle-d-min)

Adaptive mass sweep (additive; does not overwrite fixed-k CSVs):
    python e2e_reopen.py --family-filter setcover \\
      --from-list gold_dev_blacklist.csv \\
      --policies gbdt_mass \\
      --mass-fracs 0.5,0.7,0.8,0.9,0.95,0.975,0.99 \\
      --free-fracs '' \\
      --gbdt-model models/correction_gbdt_sla.joblib \\
      --feat-parquet data/correction_features_gold_dev_merged.parquet \\
      --skip-d-min --eval-seeds 0,1,2 --workers 4 \\
      --out-csv figs/e2e_gbdt_mass_setcover.csv \\
      --out-summary-csv figs/e2e_gbdt_mass_setcover_summary.csv
    # 1) dump model
    python correction_gbdt.py \\
      --train-parquet data/correction_features_train_merged.parquet \\
      --eval-parquet data/correction_features_gold_dev_merged.parquet \\
      --groups static_lp_anchor --save-group static_lp_anchor \\
      --out-model models/correction_gbdt_sla.joblib \\
      --out-json figs/correction_gbdt_sla_dump.json

    # 2) SetCover
    python e2e_reopen.py --family-filter setcover \\
      --from-list gold_dev_blacklist.csv \\
      --policies gbdt,lp_uncertain,random --free-fracs 0.05,0.10,0.15 \\
      --gbdt-model models/correction_gbdt_sla.joblib \\
      --feat-parquet data/correction_features_gold_dev_merged.parquet \\
      --skip-d-min --eval-seeds 0,1,2 --workers 4 \\
      --out-csv figs/e2e_gbdt_setcover.csv --out-summary-csv figs/e2e_gbdt_setcover_summary.csv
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
from correction_common import (  # noqa: E402
    FREE_POLICIES,
    correction_set,
    default_labels_map,
    integer_core_vars,
    parse_labels_map,
    parse_policies,
    recall_at,
    reopen_with_free,
    select_free_set,
)
from nearest_optimal import find_nearest_optimal  # noqa: E402
from oracle_actionability import (  # noqa: E402
    _strip_t,
    intervention_effort,
    mean_effort_rank,
    resolve_universe_mode,
    solve_once,
)
from resolvability_audit import lp_rounding  # noqa: E402

TAU_DEFAULT = 0.5


def load_gbdt_bundle(path: str) -> dict | None:
    if not path:
        return None
    import joblib
    return joblib.load(path)


def score_gbdt_from_feats(
    feat_rows: pd.DataFrame,
    bundle: dict,
    core_keys: list[str],
) -> tuple[pd.Series, float]:
    """Score integer core vars; returns Series indexed by core var names + predict time."""
    cols = bundle["feature_cols"]
    model = bundle["model"]
    t0 = time.perf_counter()
    X = feat_rows[cols].to_numpy()
    proba = model.predict_proba(X)[:, 1]
    t_pred = time.perf_counter() - t0

    # Map var_key → score, then reindex to core_keys (which may be original names)
    key_scores = pd.Series(proba, index=feat_rows["var_key"].astype(str).to_numpy())
    out = {}
    for n in core_keys:
        vk = _strip_t(n)
        if vk in key_scores.index:
            val = key_scores.loc[vk]
            out[n] = float(val.iloc[0] if isinstance(val, pd.Series) else val)
        elif n in key_scores.index:
            val = key_scores.loc[n]
            out[n] = float(val.iloc[0] if isinstance(val, pd.Series) else val)
        else:
            out[n] = 0.0
    return pd.Series(out, dtype=float), t_pred


def d_min_from_feats(feat_rows: pd.DataFrame, core_keys: list[str]) -> set[str]:
    if "in_D_min" not in feat_rows.columns:
        return set()
    pos = feat_rows[feat_rows["in_D_min"].astype(int) == 1]["var_key"].astype(str)
    pos_set = set(pos)
    out = set()
    for n in core_keys:
        if _strip_t(n) in pos_set or n in pos_set:
            out.add(n)
    return out


def run_instance(
    family: str,
    size: str,
    idx: int,
    labels: pd.DataFrame,
    tau: float,
    free_fracs: list[float],
    mass_fracs: list[float],
    policies: list[str],
    eval_seeds: list[int],
    timelimit: float,
    lp_timelimit: float,
    backend: str,
    universe: str,
    oracle_d_min: bool,
    skip_d_min: bool,
    eps_abs: float,
    eps_rel: float,
    gbdt_bundle: dict | None,
    feat_table: pd.DataFrame | None,
    f_ref_override: dict[tuple[str, str, int, int], dict] | None = None,
) -> pd.DataFrame:
    effort = mean_effort_rank(labels, family, size, idx)
    t_lp0 = time.perf_counter()
    x_lp, q_map, _ = lp_rounding(family, idx, size, backend, lp_timelimit)
    t_lp = time.perf_counter() - t_lp0
    q_ser = pd.Series(q_map, dtype=float)

    rows: list[dict] = []
    tag = f"{family}/{size}/{idx:04d}"
    need_gbdt = "gbdt" in policies or "gbdt_mass" in policies
    fixed_policies = [p for p in policies if p != "gbdt_mass"]
    use_mass = "gbdt_mass" in policies

    for seed in eval_seeds:
        ref_key = (family, size, idx, seed)
        base: dict | None = None
        if f_ref_override is not None and ref_key in f_ref_override:
            ref = f_ref_override[ref_key]
            f_star = float(ref["f_ref"])
            sense = str(ref.get("sense") or "minimize")
            ref_proven = bool(ref.get("proven", ref.get("status") == "optimal"))
            if not np.isfinite(f_star):
                print(f"[skip] {tag}/seed{seed} invalid f_ref override", flush=True)
                continue
        else:
            base = solve_once(family, idx, size, seed, timelimit, backend)
            if base["status"] != "optimal" or not base["sol"]:
                print(f"[skip] {tag}/seed{seed} no f* status={base['status']}", flush=True)
                continue
            f_star = float(base["primal"])
            sense = str(base.get("sense") or "minimize")
            ref_proven = True

        anc = solve_once(family, idx, size, seed, float(tau), backend)
        if not anc["sol"] or anc["primal"] is None:
            print(f"[skip] {tag}/seed{seed} anchor infeasible", flush=True)
            continue

        univ = resolve_universe_mode(family, universe)
        if base is not None:
            sol_keys = list(base["sol"].keys())
            binary_vars = list(base.get("binary_vars") or [])
        else:
            sol_keys = list(anc["sol"].keys())
            binary_vars = list(anc.get("binary_vars") or [])
        eff_core, n_core, univ = intervention_effort(
            effort,
            sol_keys,
            binary_vars,
            univ,
        )
        core_keys = list(eff_core.index)
        int_core = integer_core_vars(core_keys, binary_vars)
        # Facility: free/fix universe = binary core only
        score_universe = int_core if univ == "binary" else core_keys
        n_univ = len(score_universe)
        xA = anc["sol"]
        gap_a = quality_gap(float(anc["primal"]), f_star, sense)
        t_anchor = float(anc.get("wall_total", anc["time"]))

        q_core = q_ser.reindex(score_universe).fillna(0.5)
        anchor_lp = pd.Series(
            {
                n: abs(float(xA.get(n, 0.0)) - float(x_lp.get(n, 0.5)))
                for n in score_universe
            },
            dtype=float,
        )
        eff_univ = eff_core.reindex(score_universe).fillna(0.0)
        rng = np.random.default_rng(seed * 10007 + idx)

        # Features for GBDT + D_min (prefer precomputed parquet)
        feat_rows = pd.DataFrame()
        if feat_table is not None and len(feat_table):
            feat_rows = feat_table[
                (feat_table.family == family)
                & (feat_table["size"] == size)
                & (feat_table.idx == idx)
                & (feat_table.seed == seed)
            ].copy()

        t_gbdt = 0.0
        gbdt_scores = None
        if need_gbdt:
            if gbdt_bundle is None:
                raise RuntimeError("policy gbdt requires --gbdt-model")
            if len(feat_rows) == 0:
                raise RuntimeError(
                    f"no feat rows for {tag}/seed{seed}; pass --feat-parquet"
                )
            gbdt_scores, t_gbdt = score_gbdt_from_feats(
                feat_rows, gbdt_bundle, score_universe,
            )

        t_pred = t_lp + t_gbdt

        d_min_set: set[str] = set()
        n_d_min = 0
        if len(feat_rows) and "in_D_min" in feat_rows.columns:
            d_min_set = d_min_from_feats(feat_rows, score_universe)
            n_d_min = len(d_min_set)
        elif not skip_d_min:
            near = find_nearest_optimal(
                family, idx, size, seed, backend,
                xA, int_core, f_star, sense, eps_abs, eps_rel, timelimit,
            )
            if near.get("sol"):
                d_min_set = set(correction_set(int_core, xA, near["sol"]))
                n_d_min = len(d_min_set)
            else:
                print(
                    f"[warn] {tag}/seed{seed} nearest-opt status={near['status']}",
                    flush=True,
                )

        print(
            f"[{tag}/seed{seed}] τ={tau}s gap_A={gap_a:.4f} "
            f"T_anc={t_anchor:.3f}s T_lp={t_lp:.3f}s T_gbdt={t_gbdt:.4f}s "
            f"|D_min|={n_d_min} n_univ={n_univ}",
            flush=True,
        )

        rows.append(dict(
            family=family, size=size, idx=idx, seed=seed,
            condition="anchor", policy="", free_frac=0.0, mass_frac=float("nan"),
            tau=tau, universe=univ, n_core=n_univ, n_free=0,
            n_D_min=n_d_min, gap_anchor=gap_a, gap=gap_a, recovery=0.0,
            recall=float("nan"), overlap_D_min=0,
            time_anchor=t_anchor, time_prediction=t_pred,
            time_reduced=0.0, time_e2e=t_anchor + t_pred,
            status=anc["status"], nnodes=anc["nnodes"],
            f_ref=f_star, f_ref_proven=ref_proven,
        ))

        def _append_reopen_row(
            policy: str,
            budget_frac: float,
            mass_tau: float,
            sel: list[str],
        ) -> None:
            free = set(sel)
            rec = recall_at(sel, d_min_set) if d_min_set else float("nan")
            actual_frac = len(free) / n_univ if n_univ else 0.0

            r = reopen_with_free(
                family, idx, size, seed, timelimit, backend,
                score_universe, xA, free,
            )
            obj = r["primal"] if r["status"] != "infeasible" else None
            gap_r = quality_gap(
                float(obj) if obj is not None else None, f_star, sense,
            )
            recovery = gap_a - gap_r if np.isfinite(gap_r) else float("nan")
            t_reduced = float(r.get("wall_total", r["time"]))
            t_e2e = t_anchor + t_pred + t_reduced

            rows.append(dict(
                family=family, size=size, idx=idx, seed=seed,
                condition="reopen", policy=policy,
                free_frac=actual_frac if policy == "gbdt_mass" else budget_frac,
                mass_frac=mass_tau if policy == "gbdt_mass" else float("nan"),
                tau=tau, universe=univ, n_core=n_univ, n_free=len(free),
                n_D_min=n_d_min, gap_anchor=gap_a, gap=gap_r,
                recovery=recovery, recall=rec,
                overlap_D_min=len(free & d_min_set) if d_min_set else 0,
                time_anchor=t_anchor, time_prediction=t_pred,
                time_reduced=t_reduced, time_e2e=t_e2e,
                status=r["status"], nnodes=r["nnodes"],
                f_ref=f_star, f_ref_proven=ref_proven,
            ))
            if policy == "gbdt_mass":
                tag_b = f"τ={mass_tau:.3f}"
            else:
                tag_b = f"{budget_frac:.0%}"
            print(
                f"  {policy}@{tag_b} n_free={len(free)} ({actual_frac:.1%}) "
                f"gap={gap_r:.4f} Δ={recovery:+.4f} "
                f"recall={rec:.3f} T_e2e={t_e2e:.3f}s nodes={r['nnodes']}",
                flush=True,
            )

        for k_frac in free_fracs:
            for policy in fixed_policies:
                sel = select_free_set(
                    policy, k_frac, n_univ, score_universe,
                    eff_univ, q_core, anchor_lp, rng,
                    gbdt_scores=gbdt_scores,
                )
                _append_reopen_row(policy, k_frac, float("nan"), sel)

        if use_mass:
            for mass_tau in mass_fracs:
                sel = select_free_set(
                    "gbdt_mass", mass_tau, n_univ, score_universe,
                    eff_univ, q_core, anchor_lp, rng,
                    gbdt_scores=gbdt_scores,
                )
                _append_reopen_row("gbdt_mass", mass_tau, mass_tau, sel)

        if oracle_d_min and d_min_set:
            r = reopen_with_free(
                family, idx, size, seed, timelimit, backend,
                score_universe, xA, d_min_set,
            )
            obj = r["primal"] if r["status"] != "infeasible" else None
            gap_r = quality_gap(
                float(obj) if obj is not None else None, f_star, sense,
            )
            recovery = gap_a - gap_r if np.isfinite(gap_r) else float("nan")
            t_reduced = float(r.get("wall_total", r["time"]))
            t_e2e = t_anchor + t_pred + t_reduced
            rows.append(dict(
                family=family, size=size, idx=idx, seed=seed,
                condition="reopen", policy="oracle_D_min", free_frac=1.0,
                mass_frac=float("nan"),
                tau=tau, universe=univ, n_core=n_univ, n_free=len(d_min_set),
                n_D_min=n_d_min, gap_anchor=gap_a, gap=gap_r,
                recovery=recovery, recall=1.0,
                overlap_D_min=len(d_min_set),
                time_anchor=t_anchor, time_prediction=t_pred,
                time_reduced=t_reduced, time_e2e=t_e2e,
                status=r["status"], nnodes=r["nnodes"],
                f_ref=f_star, f_ref_proven=ref_proven,
            ))
            print(
                f"  oracle_D_min n_free={len(d_min_set)} "
                f"gap={gap_r:.4f} Δ={recovery:+.4f} T_e2e={t_e2e:.3f}s",
                flush=True,
            )

    return pd.DataFrame(rows)


def build_summary(df: pd.DataFrame) -> pd.DataFrame:
    sub = df[df.condition == "reopen"].copy()
    if len(sub) == 0:
        return sub
    sub = sub.copy()
    sub["budget"] = np.where(
        sub["policy"] == "gbdt_mass",
        sub["mass_frac"],
        sub["free_frac"],
    )
    return (
        sub.groupby(["family", "policy", "budget"], as_index=False)
        .agg(
            n=("gap", "count"),
            gap_med=("gap", "median"),
            gap_anchor_med=("gap_anchor", "median"),
            recovery_med=("recovery", "median"),
            recall_med=("recall", "median"),
            time_e2e_med=("time_e2e", "median"),
            time_reduced_med=("time_reduced", "median"),
            time_anchor_med=("time_anchor", "median"),
            time_prediction_med=("time_prediction", "median"),
            frac_optimal=("gap", lambda s: float((s <= 1e-9).mean())),
            n_free_med=("n_free", "median"),
            free_frac_med=("free_frac", "median"),
            mass_frac_med=("mass_frac", "median"),
            nnodes_med=("nnodes", "median"),
        )
        .rename(columns={"budget": "budget_key"})
        .sort_values(["family", "policy", "budget_key"])
    )


def _worker(payload: tuple) -> pd.DataFrame:
    (fam, size, idx, labels_path, tau, free_fracs, mass_fracs, policies, eval_seeds,
     timelimit, lp_timelimit, backend, universe, oracle_d_min,
     skip_d_min, eps_abs, eps_rel, gbdt_model_path, feat_parquet) = payload
    labels = pd.read_parquet(labels_path) if os.path.isfile(labels_path) else pd.DataFrame()
    bundle = load_gbdt_bundle(gbdt_model_path) if gbdt_model_path else None
    feat_table = pd.read_parquet(feat_parquet) if feat_parquet else None
    return run_instance(
        fam, size, idx, labels, tau, free_fracs, mass_fracs, policies, eval_seeds,
        timelimit, lp_timelimit, backend, universe,
        oracle_d_min, skip_d_min, eps_abs, eps_rel,
        bundle, feat_table,
    )


def main():
    p = argparse.ArgumentParser(description="E2E correction reopening")
    p.add_argument("--family", default="")
    p.add_argument("--size", default="medium")
    p.add_argument("--idx", type=int, default=-1)
    p.add_argument("--from-list", action="append", default=[])
    p.add_argument("--family-filter", default="")
    p.add_argument("--labels", default="gold_out/var_labels.parquet")
    p.add_argument("--labels-map", default="")
    p.add_argument("--tau", type=float, default=TAU_DEFAULT)
    p.add_argument("--free-fracs", default="0.05,0.10,0.15,0.20",
                   help="fixed budget k for gbdt / baselines (empty to skip)")
    p.add_argument("--mass-fracs", default="",
                   help="correction-mass thresholds τ for gbdt_mass (comma list)")
    p.add_argument("--policies", default=",".join(FREE_POLICIES),
                   help="effort,lp_uncertain,random,anchor_lp,gbdt,gbdt_mass")
    p.add_argument("--gbdt-model", default="",
                   help="joblib from correction_gbdt.py --out-model")
    p.add_argument("--feat-parquet", default="",
                   help="correction_features parquet for GBDT scores + D_min")
    p.add_argument("--eval-seeds", default="0,1,2")
    p.add_argument("--backend", default="ecole")
    p.add_argument("--timelimit", type=float, default=3600)
    p.add_argument("--lp-timelimit", type=float, default=600)
    p.add_argument("--universe", default="auto", choices=["auto", "all", "binary"])
    p.add_argument("--oracle-d-min", action="store_true",
                   help="add oracle free-all-D_min reopen row")
    p.add_argument("--skip-d-min", action="store_true",
                   help="skip nearest-opt if D_min not in feat-parquet")
    p.add_argument("--opt-eps-abs", type=float, default=1e-6)
    p.add_argument("--opt-eps-rel", type=float, default=1e-9)
    p.add_argument("--out-csv", default="figs/e2e_reopen.csv")
    p.add_argument("--out-summary-csv", default="figs/e2e_reopen_summary.csv")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args()

    free_fracs = [float(x) for x in a.free_fracs.split(",") if x.strip()]
    mass_fracs = [float(x) for x in a.mass_fracs.split(",") if x.strip()]
    policies = parse_policies(a.policies)
    eval_seeds = [int(x) for x in a.eval_seeds.split(",") if x.strip()]
    lmap = parse_labels_map(a.labels_map) or default_labels_map()

    need_gbdt = "gbdt" in policies or "gbdt_mass" in policies
    if need_gbdt and not a.gbdt_model:
        raise SystemExit("policy gbdt/gbdt_mass requires --gbdt-model")
    if need_gbdt and not a.feat_parquet:
        raise SystemExit("policy gbdt/gbdt_mass requires --feat-parquet")
    if "gbdt_mass" in policies and not mass_fracs:
        raise SystemExit("policy gbdt_mass requires --mass-fracs")
    if not free_fracs and not any(p in policies for p in ("gbdt_mass",)):
        fixed_only = [p for p in policies if p != "gbdt_mass"]
        if fixed_only:
            raise SystemExit("fixed-k policies require --free-fracs")

    jobs: list[tuple[str, str, int]] = []
    if a.from_list:
        for path in a.from_list:
            lst = pd.read_csv(path)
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

    print(
        f"E2E reopen | {len(jobs)} inst | τ={a.tau}s | free={free_fracs} | "
        f"mass={mass_fracs} | policies={policies} | oracle_ceiling={a.oracle_d_min} | "
        f"gbdt={bool(a.gbdt_model)} | seeds={eval_seeds} | workers={a.workers}",
        flush=True,
    )

    if a.dry_run:
        for fam, size, idx in jobs[:8]:
            print(f"  {fam}/{size}/{idx}: labels={lmap.get(fam, a.labels)}")
        return

    payloads = []
    for fam, size, idx in jobs:
        lp = lmap.get(fam, a.labels)
        payloads.append((
            fam, size, idx, lp, a.tau, free_fracs, mass_fracs, policies, eval_seeds,
            a.timelimit, a.lp_timelimit, a.backend, a.universe,
            a.oracle_d_min, a.skip_d_min, a.opt_eps_abs, a.opt_eps_rel,
            a.gbdt_model, a.feat_parquet,
        ))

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
    summ = build_summary(df)

    os.makedirs(os.path.dirname(a.out_csv) or ".", exist_ok=True)
    df.to_csv(a.out_csv, index=False)
    summ.to_csv(a.out_summary_csv, index=False)

    print(f"\nWrote detail  → {a.out_csv} ({len(df)} rows)")
    print(f"Wrote summary → {a.out_summary_csv}")
    if len(summ):
        print("\n======== E2E summary (median gap / recovery / T_e2e) ========")
        cols = [
            "family", "policy", "budget_key", "gap_med", "recovery_med",
            "recall_med", "time_e2e_med", "n_free_med", "free_frac_med",
        ]
        print(summ[cols].to_string(index=False))


if __name__ == "__main__":
    main()
