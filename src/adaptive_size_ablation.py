#!/usr/bin/env python3
"""
adaptive_size_ablation.py — Adaptive correction-mass vs fixed free-ratio ablation

Question: does cumulative correction-mass (ρ) beat a family-wise fixed release
ratio tuned on the development set?

Protocol (controlled Gasse medium; reuse frozen SLA GBDT):
  1) Development (gold_dev + facility-dev):
       Sweep GBDT top-k free fractions; pick per-family k* by mean gap
       (tie-break: lower mean T_E2E, then smaller k).
  2) Held-out test (gold_final + facility-final):
       Same (instance, seed) anchor and restricted TimeLimit for:
         - gbdt_mass @ ρ=0.875   (current method)
         - gbdt_fixed @ k*_family (dev-tuned fixed ratio)
         - random_matched        (same |S| as mass on that run)

Online prepare once per (instance, seed): f*, anchor τ, root-LP, GBDT scores;
then three (or tune-grid) restricted reopens share that prepare.

Examples:
  python adaptive_size_ablation.py --mode tune --workers 4
  python adaptive_size_ablation.py --mode eval --workers 4
  python adaptive_size_ablation.py --mode all --workers 4
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from anchor_reopening import quality_gap  # noqa: E402
from correction_common import (  # noqa: E402
    default_labels_map,
    integer_core_vars,
    parse_labels_map,
    pick_by_mass,
    pick_top_by_score,
    reopen_with_free,
)
from e2e_reopen import load_gbdt_bundle, score_gbdt_from_feats  # noqa: E402
from hard_frozen_transfer import ensure_inference_parquet  # noqa: E402
from oracle_actionability import (  # noqa: E402
    intervention_effort,
    mean_effort_rank,
    resolve_universe_mode,
    solve_once,
)
from resolvability_audit import lp_rounding  # noqa: E402

TAU_DEFAULT = 0.5
MASS_RHO = 0.875
GBDT_MODEL = "models/correction_gbdt_sla.joblib"

TUNE_GRIDS: dict[str, list[float]] = {
    "setcover": [0.05, 0.075, 0.10, 0.125, 0.15, 0.20, 0.25, 0.30],
    "auction": [0.25, 0.30, 0.35, 0.40, 0.425, 0.45, 0.50, 0.55, 0.60],
    "facility": [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90],
}

DEV_LISTS = [
    "gold_dev_blacklist.csv",
    "gold_facility_dev_blacklist.csv",
]
TEST_LISTS = [
    "gold_final_blacklist.csv",
    "gold_facility_final_blacklist.csv",
]


def load_jobs(paths: list[str], family_filter: str = "") -> list[tuple[str, str, int]]:
    jobs: list[tuple[str, str, int]] = []
    for path in paths:
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(path)
        lst = pd.read_csv(p)
        if family_filter:
            lst = lst[lst.family == family_filter]
        for r in lst.itertuples(index=False):
            jobs.append((str(r.family), str(r.size), int(r.idx)))
    seen: set[tuple[str, str, int]] = set()
    out: list[tuple[str, str, int]] = []
    for j in jobs:
        if j not in seen:
            seen.add(j)
            out.append(j)
    return out


def append_ledger(note: str) -> None:
    path = ROOT / "figs" / "gold_final_open_ledger.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_text(
            "# gold-final open ledger (append on successful eval)\n# date\tnote\n",
            encoding="utf-8",
        )
    with path.open("a", encoding="utf-8") as f:
        f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')}\t{note}\n")


def run_ablation_instance(
    family: str,
    size: str,
    idx: int,
    labels: pd.DataFrame,
    feat_table: pd.DataFrame,
    gbdt_bundle: dict,
    tau: float,
    rho: float,
    fixed_frac: float | None,
    tune_fracs: list[float],
    eval_seeds: list[int],
    reopt_timelimit: float,
    fstar_timelimit: float,
    lp_timelimit: float,
    backend: str,
    do_mass: bool,
    do_fixed: bool,
    do_random_matched: bool,
    phase: str,
    f_ref_map: dict | None = None,
) -> pd.DataFrame:
    effort = mean_effort_rank(labels, family, size, idx)
    t_lp0 = time.perf_counter()
    _x_lp, q_map, _ = lp_rounding(family, idx, size, backend, lp_timelimit)
    t_lp = time.perf_counter() - t_lp0
    del _x_lp, q_map

    rows: list[dict] = []
    tag = f"{family}/{size}/{idx:04d}"
    f_ref_map = f_ref_map or {}

    for seed in eval_seeds:
        base = None
        key = (family, size, int(idx), int(seed))
        if key in f_ref_map:
            ref = f_ref_map[key]
            f_star = float(ref["f_ref"])
            sense = str(ref.get("sense") or "minimize")
            if not np.isfinite(f_star):
                print(f"[skip] {tag}/seed{seed} invalid cached f_ref", flush=True)
                continue
        else:
            base = solve_once(family, idx, size, seed, fstar_timelimit, backend)
            if base["status"] != "optimal" or not base["sol"]:
                print(f"[skip] {tag}/seed{seed} no f* status={base['status']}", flush=True)
                continue
            f_star = float(base["primal"])
            sense = str(base.get("sense") or "minimize")

        anc = solve_once(family, idx, size, seed, float(tau), backend)
        if not anc["sol"] or anc["primal"] is None:
            print(f"[skip] {tag}/seed{seed} anchor infeasible", flush=True)
            continue
        xA = anc["sol"]
        t_anchor = float(anc.get("wall_total", anc["time"]))
        gap_a = quality_gap(float(anc["primal"]), f_star, sense)

        univ = resolve_universe_mode(family, "auto")
        if base is not None:
            sol_keys = list(base["sol"].keys())
            binary_vars = list(base.get("binary_vars") or [])
        else:
            sol_keys = list(anc["sol"].keys())
            binary_vars = list(anc.get("binary_vars") or [])
        eff_core, _n_core, univ = intervention_effort(
            effort, sol_keys, binary_vars, univ,
        )
        core_keys = list(eff_core.index)
        int_core = integer_core_vars(core_keys, binary_vars)
        score_universe = int_core if univ == "binary" else core_keys
        n_univ = len(score_universe)

        feat_rows = feat_table[
            (feat_table.family == family)
            & (feat_table["size"] == size)
            & (feat_table.idx == idx)
            & (feat_table.seed == seed)
        ].copy()
        if len(feat_rows) == 0:
            print(f"[skip] {tag}/seed{seed} no feat rows", flush=True)
            continue

        gbdt_scores, t_gbdt = score_gbdt_from_feats(
            feat_rows, gbdt_bundle, score_universe,
        )
        t_pred = t_lp + t_gbdt

        def _reopen(policy: str, sel: list[str], *, free_frac_key: float,
                    mass_frac: float) -> dict:
            free = set(sel)
            r = reopen_with_free(
                family, idx, size, seed, reopt_timelimit, backend,
                score_universe, xA, free,
            )
            obj = r["primal"] if r["status"] != "infeasible" else None
            gap_r = quality_gap(
                float(obj) if obj is not None else None, f_star, sense,
            )
            t_reduced = float(r.get("wall_total", r["time"]))
            return dict(
                family=family, size=size, idx=idx, seed=seed,
                phase=phase, condition="reopen", policy=policy,
                free_frac=len(free) / n_univ if n_univ else 0.0,
                free_frac_key=float(free_frac_key),
                mass_frac=float(mass_frac),
                tau=tau, universe=univ, n_core=n_univ, n_free=len(free),
                gap_anchor=gap_a, gap=gap_r,
                recovery=(gap_a - gap_r) if np.isfinite(gap_r) else float("nan"),
                time_anchor=t_anchor, time_prediction=t_pred,
                time_reduced=t_reduced,
                time_e2e=t_anchor + t_pred + t_reduced,
                status=r["status"], nnodes=r["nnodes"],
                f_ref=f_star, f_ref_proven=True,
            )

        n_mass = None
        if do_mass:
            sel_m = pick_by_mass(gbdt_scores, rho)
            rec = _reopen("gbdt_mass", sel_m, free_frac_key=rho, mass_frac=rho)
            n_mass = int(rec["n_free"])
            rows.append(rec)
            print(
                f"[{tag}/seed{seed}] mass@{rho:g} n_free={n_mass} "
                f"gap={rec['gap']:.4f} T={rec['time_e2e']:.2f}s",
                flush=True,
            )

        if do_fixed and fixed_frac is not None and fixed_frac > 0:
            sel_f = pick_top_by_score(gbdt_scores, fixed_frac, n_univ)
            rec = _reopen(
                "gbdt_fixed", sel_f, free_frac_key=fixed_frac, mass_frac=float("nan"),
            )
            rows.append(rec)
            print(
                f"[{tag}/seed{seed}] fixed@{fixed_frac:g} n_free={rec['n_free']} "
                f"gap={rec['gap']:.4f} T={rec['time_e2e']:.2f}s",
                flush=True,
            )

        for kf in tune_fracs:
            sel_t = pick_top_by_score(gbdt_scores, kf, n_univ)
            rec = _reopen(
                "gbdt_tune", sel_t, free_frac_key=kf, mass_frac=float("nan"),
            )
            rows.append(rec)

        if do_random_matched:
            if n_mass is None:
                n_mass = len(pick_by_mass(gbdt_scores, rho))
            k = max(1, min(int(n_mass), n_univ))
            rng = np.random.default_rng(seed * 10007 + idx * 17 + 91)
            sel_r = list(rng.choice(score_universe, size=k, replace=False))
            rec = _reopen(
                "random_matched", sel_r,
                free_frac_key=k / n_univ if n_univ else 0.0,
                mass_frac=rho,
            )
            rows.append(rec)
            print(
                f"[{tag}/seed{seed}] random_matched k={k} "
                f"gap={rec['gap']:.4f} T={rec['time_e2e']:.2f}s",
                flush=True,
            )

        if tune_fracs:
            print(
                f"[{tag}/seed{seed}] tune grid done ({len(tune_fracs)} fracs) "
                f"gap_A={gap_a:.4f}",
                flush=True,
            )

    return pd.DataFrame(rows)


def _worker(payload: tuple) -> pd.DataFrame:
    (
        fam, size, idx, labels_path, feat_parquet, gbdt_model,
        tau, rho, fixed_frac, tune_fracs, eval_seeds, reopt_timelimit,
        fstar_timelimit, lp_timelimit, backend, do_mass, do_fixed,
        do_random_matched, phase, f_ref_map,
    ) = payload
    labels = pd.read_parquet(labels_path) if Path(labels_path).is_file() else pd.DataFrame()
    feat_table = pd.read_parquet(feat_parquet)
    bundle = load_gbdt_bundle(gbdt_model)
    return run_ablation_instance(
        fam, size, idx, labels, feat_table, bundle,
        tau, rho, fixed_frac, list(tune_fracs), list(eval_seeds),
        reopt_timelimit, fstar_timelimit, lp_timelimit, backend,
        do_mass, do_fixed, do_random_matched, phase, f_ref_map=f_ref_map,
    )


def select_fixed_targets(
    tune_df: pd.DataFrame,
) -> tuple[dict[str, float], pd.DataFrame]:
    if tune_df is None or len(tune_df) == 0 or "policy" not in tune_df.columns:
        raise RuntimeError("no gbdt_tune rows to select fixed ratios (empty tune)")
    sub = tune_df[tune_df.policy == "gbdt_tune"].copy()
    if len(sub) == 0:
        raise RuntimeError("no gbdt_tune rows to select fixed ratios")
    chosen: dict[str, float] = {}
    rows_out: list[dict] = []
    for fam, g in sub.groupby("family"):
        score = (
            g.groupby("free_frac_key", as_index=False)
            .agg(
                gap_mean=("gap", "mean"),
                time_e2e_mean=("time_e2e", "mean"),
                free_frac_mean=("free_frac", "mean"),
                n=("gap", "count"),
            )
            .sort_values(
                ["gap_mean", "time_e2e_mean", "free_frac_key"],
                ascending=[True, True, True],
            )
        )
        best = score.iloc[0]
        k_star = float(best["free_frac_key"])
        chosen[str(fam)] = k_star
        for r in score.itertuples(index=False):
            rows_out.append(dict(
                family=fam,
                free_frac_key=float(r.free_frac_key),
                gap_mean=float(r.gap_mean),
                time_e2e_mean=float(r.time_e2e_mean),
                free_frac_mean=float(r.free_frac_mean),
                n=int(r.n),
                selected=int(abs(float(r.free_frac_key) - k_star) < 1e-12),
            ))
        print(
            f"[select] {fam}: k*={k_star:g} "
            f"mean_gap={best['gap_mean']:.4f} mean_T={best['time_e2e_mean']:.2f}s "
            f"(n={int(best['n'])})",
            flush=True,
        )
    return chosen, pd.DataFrame(rows_out)


def summarize_eval(df: pd.DataFrame) -> pd.DataFrame:
    sub = df[df.condition == "reopen"].copy()
    return (
        sub.groupby(["family", "policy"], as_index=False)
        .agg(
            n=("gap", "count"),
            gap_mean=("gap", "mean"),
            gap_med=("gap", "median"),
            gap_std=("gap", "std"),
            time_e2e_mean=("time_e2e", "mean"),
            time_e2e_med=("time_e2e", "median"),
            n_free_mean=("n_free", "mean"),
            free_frac_mean=("free_frac", "mean"),
            recovery_mean=("recovery", "mean"),
        )
        .sort_values(["family", "policy"])
    )


def paired_delta(df: pd.DataFrame) -> pd.DataFrame:
    keys = ["family", "size", "idx", "seed"]
    mass = df[df.policy == "gbdt_mass"][keys + ["gap", "time_e2e", "n_free"]].rename(
        columns={"gap": "gap_mass", "time_e2e": "T_mass", "n_free": "k_mass"},
    )
    rows: list[dict] = []
    for pol in ("gbdt_fixed", "random_matched"):
        other = df[df.policy == pol][keys + ["gap", "time_e2e", "n_free"]].rename(
            columns={
                "gap": f"gap_{pol}",
                "time_e2e": f"T_{pol}",
                "n_free": f"k_{pol}",
            },
        )
        m = mass.merge(other, on=keys, how="inner")
        if len(m) == 0:
            continue
        for fam, g in m.groupby("family"):
            rows.append(dict(
                family=fam,
                vs=pol,
                n=len(g),
                gap_mass_mean=float(g.gap_mass.mean()),
                gap_other_mean=float(g[f"gap_{pol}"].mean()),
                delta_gap_mean=float((g[f"gap_{pol}"] - g.gap_mass).mean()),
                T_mass_mean=float(g.T_mass.mean()),
                T_other_mean=float(g[f"T_{pol}"].mean()),
                win_mass=int((g.gap_mass < g[f"gap_{pol}"] - 1e-12).sum()),
                win_other=int((g[f"gap_{pol}"] < g.gap_mass - 1e-12).sum()),
                tie=int((np.abs(g.gap_mass - g[f"gap_{pol}"]) <= 1e-12).sum()),
            ))
    return pd.DataFrame(rows)


def run_phase(
    *,
    phase: str,
    jobs: list[tuple[str, str, int]],
    eval_seeds: list[int],
    labels_map: dict[str, str],
    gbdt_model: str,
    feat_parquet: str,
    static_path: str,
    feature_cache: str,
    tau: float,
    rho: float,
    fixed_targets: dict[str, float],
    tune_grids: dict[str, list[float]],
    reopt_timelimit: float,
    fstar_timelimit: float,
    lp_timelimit: float,
    backend: str,
    workers: int,
    rebuild_feats: bool,
    do_mass: bool,
    do_fixed: bool,
    do_random_matched: bool,
    do_tune_grid: bool,
    f_ref_map: dict | None = None,
) -> pd.DataFrame:
    print(
        f"\n======== phase={phase} | jobs={len(jobs)} | seeds={eval_seeds} ========",
        flush=True,
    )
    feat = ensure_inference_parquet(
        jobs, eval_seeds, labels_map, static_path, feature_cache,
        backend, lp_timelimit, feat_parquet, rebuild=rebuild_feats, tau=tau,
    )
    print(f"inference features: {len(feat):,} rows → {feat_parquet}", flush=True)

    payloads = []
    for fam, size, idx in jobs:
        labels_path = labels_map.get(fam) or default_labels_map()[fam]
        fixed = fixed_targets.get(fam) if do_fixed else None
        tune_fracs = tune_grids.get(fam, []) if do_tune_grid else []
        payloads.append((
            fam, size, idx, labels_path, feat_parquet, gbdt_model,
            tau, rho, fixed, tune_fracs, eval_seeds, reopt_timelimit,
            fstar_timelimit, lp_timelimit, backend, do_mass,
            do_fixed and fixed is not None, do_random_matched, phase, f_ref_map,
        ))

    parts: list[pd.DataFrame] = []
    n_jobs = len(payloads)
    if workers <= 1:
        for i, pl in enumerate(payloads, 1):
            parts.append(_worker(pl))
            fam, size, idx = pl[0:3]
            print(
                f"[{phase} {i}/{n_jobs}] done {fam}/{size}/{idx:04d}",
                flush=True,
            )
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(_worker, pl): pl[0:3] for pl in payloads}
            done = 0
            for fut in as_completed(futs):
                tag = futs[fut]
                try:
                    parts.append(fut.result())
                except Exception as e:
                    print(f"[error] {tag}: {e}", flush=True)
                    raise
                done += 1
                fam, size, idx = tag
                print(
                    f"[{phase} {done}/{n_jobs}] done {fam}/{size}/{idx:04d}",
                    flush=True,
                )
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Adaptive size ablation (mass vs fixed-k)")
    p.add_argument("--mode", choices=["tune", "eval", "all", "report"], default="all")
    p.add_argument("--gbdt-model", default=GBDT_MODEL)
    p.add_argument("--rho", type=float, default=MASS_RHO)
    p.add_argument("--tau", type=float, default=TAU_DEFAULT)
    p.add_argument("--eval-seeds", default="0,1,2")
    p.add_argument("--timelimit", type=float, default=3600.0,
                   help="shared restricted-MIP TimeLimit for all methods")
    p.add_argument("--fstar-timelimit", type=float, default=3600.0,
                   help="offline f* solve limit (not part of online T_E2E)")
    p.add_argument("--lp-timelimit", type=float, default=600.0)
    p.add_argument("--backend", default="ecole")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--family-filter", default="")
    p.add_argument("--labels-map", default="")
    p.add_argument("--static-features", default="static_features_all.parquet")
    p.add_argument("--feature-cache", default="cache/static_features")
    p.add_argument("--feat-parquet-dev",
                   default="data/correction_features_adaptive_size_dev.parquet")
    p.add_argument("--feat-parquet-test",
                   default="data/correction_features_adaptive_size_test.parquet")
    p.add_argument("--rebuild-feats", action="store_true")
    p.add_argument("--fixed-targets", default="figs/adaptive_size_fixed_targets.json")
    p.add_argument("--out-dir", default="figs")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--skip-ledger", action="store_true")
    a = p.parse_args()

    eval_seeds = [int(x) for x in a.eval_seeds.split(",") if x.strip()]
    labels_map = parse_labels_map(a.labels_map) or default_labels_map()
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    fixed_targets: dict[str, float] = {}
    if Path(a.fixed_targets).is_file() and a.mode in ("eval", "report", "all"):
        fixed_targets = {
            str(k): float(v)
            for k, v in json.loads(Path(a.fixed_targets).read_text()).items()
        }
        print(f"loaded fixed ratios: {fixed_targets}", flush=True)

    if a.mode in ("tune", "all"):
        jobs = load_jobs(DEV_LISTS, a.family_filter)
        if a.limit:
            jobs = jobs[: a.limit]
        tune_df = run_phase(
            phase="dev_tune",
            jobs=jobs,
            eval_seeds=eval_seeds,
            labels_map=labels_map,
            gbdt_model=a.gbdt_model,
            feat_parquet=a.feat_parquet_dev,
            static_path=a.static_features,
            feature_cache=a.feature_cache,
            tau=a.tau,
            rho=a.rho,
            fixed_targets={},
            tune_grids=TUNE_GRIDS,
            reopt_timelimit=a.timelimit,
            fstar_timelimit=a.fstar_timelimit,
            lp_timelimit=a.lp_timelimit,
            backend=a.backend,
            workers=a.workers,
            rebuild_feats=a.rebuild_feats,
            do_mass=True,
            do_fixed=False,
            do_random_matched=False,
            do_tune_grid=True,
            f_ref_map=None,
        )
        tune_csv = out_dir / "adaptive_size_tune_detail.csv"
        tune_df.to_csv(tune_csv, index=False)
        print(f"wrote {tune_csv} ({len(tune_df)} rows)", flush=True)

        fixed_targets, score_df = select_fixed_targets(tune_df)
        score_csv = out_dir / "adaptive_size_tune_scores.csv"
        score_df.to_csv(score_csv, index=False)
        Path(a.fixed_targets).write_text(
            json.dumps(fixed_targets, indent=2) + "\n", encoding="utf-8",
        )
        print(f"wrote {a.fixed_targets}: {fixed_targets}", flush=True)

        ref_rows = []
        mass = tune_df[tune_df.policy == "gbdt_mass"]
        for fam, k_star in fixed_targets.items():
            m = mass[mass.family == fam]
            f = tune_df[
                (tune_df.policy == "gbdt_tune")
                & (tune_df.family == fam)
                & (np.isclose(tune_df.free_frac_key, k_star))
            ]
            ref_rows.append(dict(
                family=fam,
                k_star=k_star,
                gap_mass_mean=float(m.gap.mean()) if len(m) else float("nan"),
                gap_fixed_mean=float(f.gap.mean()) if len(f) else float("nan"),
                T_mass_mean=float(m.time_e2e.mean()) if len(m) else float("nan"),
                T_fixed_mean=float(f.time_e2e.mean()) if len(f) else float("nan"),
                free_frac_mass_mean=float(m.free_frac.mean()) if len(m) else float("nan"),
            ))
        pd.DataFrame(ref_rows).to_csv(
            out_dir / "adaptive_size_dev_mass_vs_fixed.csv", index=False,
        )

    if a.mode in ("eval", "all"):
        if not fixed_targets:
            raise SystemExit(
                f"need fixed ratios at {a.fixed_targets} (run --mode tune first)"
            )
        jobs = load_jobs(TEST_LISTS, a.family_filter)
        if a.limit:
            jobs = jobs[: a.limit]
        if not a.skip_ledger:
            append_ledger(
                f"adaptive_size_ablation eval n_jobs={len(jobs)} "
                f"rho={a.rho} fixed={fixed_targets}"
            )
        eval_df = run_phase(
            phase="test_eval",
            jobs=jobs,
            eval_seeds=eval_seeds,
            labels_map=labels_map,
            gbdt_model=a.gbdt_model,
            feat_parquet=a.feat_parquet_test,
            static_path=a.static_features,
            feature_cache=a.feature_cache,
            tau=a.tau,
            rho=a.rho,
            fixed_targets=fixed_targets,
            tune_grids={},
            reopt_timelimit=a.timelimit,
            fstar_timelimit=a.fstar_timelimit,
            lp_timelimit=a.lp_timelimit,
            backend=a.backend,
            workers=a.workers,
            rebuild_feats=a.rebuild_feats,
            do_mass=True,
            do_fixed=True,
            do_random_matched=True,
            do_tune_grid=False,
            f_ref_map=None,
        )
        eval_csv = out_dir / "adaptive_size_eval_detail.csv"
        eval_df.to_csv(eval_csv, index=False)
        print(f"wrote {eval_csv} ({len(eval_df)} rows)", flush=True)

        summ = summarize_eval(eval_df)
        summ.to_csv(out_dir / "adaptive_size_eval_summary.csv", index=False)
        paired = paired_delta(eval_df)
        paired.to_csv(out_dir / "adaptive_size_eval_paired.csv", index=False)
        print("\n======== EVAL SUMMARY ========", flush=True)
        print(summ.to_string(index=False), flush=True)
        print("\n======== PAIRED Δ (other − mass; <0 ⇒ mass better gap) ========", flush=True)
        print(paired.to_string(index=False), flush=True)

    if a.mode == "report":
        summ_path = out_dir / "adaptive_size_eval_summary.csv"
        paired_path = out_dir / "adaptive_size_eval_paired.csv"
        if not summ_path.exists():
            raise SystemExit("missing eval summary; run --mode eval first")
        print(pd.read_csv(summ_path).to_string(index=False))
        if paired_path.exists():
            print(pd.read_csv(paired_path).to_string(index=False))


if __name__ == "__main__":
    main()
