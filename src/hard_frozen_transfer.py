#!/usr/bin/env python3
"""
hard_frozen_transfer.py — Frozen scale/difficulty transfer (easy+medium train → hard test)

All models and hyperparameters are frozen before evaluating hard instances.
No retraining or retuning on hard.

Pilot (Ours-only sanity check):
    python hard_frozen_transfer.py --method ours --from-list hard_sealed_blacklist.csv \\
      --eval-seeds 0 --workers 1 \\
      --out-csv figs/hard_frozen_pilot_ours.csv

Full Ours (15 inst × 3 seeds):
    python hard_frozen_transfer.py --method ours --from-list hard_sealed_blacklist.csv \\
      --eval-seeds 0,1,2 --workers 4 \\
      --out-csv figs/hard_frozen_ours.csv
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
    default_labels_map,
    integer_core_vars,
    parse_labels_map,
)
from e2e_reopen import load_gbdt_bundle, run_instance  # noqa: E402
from lp_state import lp_relax_state  # noqa: E402
from oracle_actionability import (  # noqa: E402
    _strip_t,
    intervention_effort,
    mean_effort_rank,
    resolve_universe_mode,
    solve_once,
)
from resolvability_audit import feats_for_instances  # noqa: E402
from static_features import FEATURE_COLS  # noqa: E402

# ── Frozen protocol (do not retune on hard) ───────────────────────────────────
TAU_ANCHOR = 1.0
MASS_FRAC = 0.875
GBDT_MODEL = "models/correction_gbdt_sla.joblib"
VALUE_MODEL = "models/correction_gbdt_value.joblib"
LB_R_BY_FAMILY = {"setcover": 0.02, "auction": 0.40, "facility": 0.70}
MEDIUM_E2E_CSV = {
    "setcover": "figs/e2e_gbdt_mass_setcover.csv",
    "auction": "figs/e2e_gbdt_mass_auction.csv",
    "facility": "figs/e2e_gbdt_mass_facility.csv",
}


def ref_key(family: str, size: str, idx: int, seed: int) -> tuple[str, str, int, int]:
    return (str(family), str(size), int(idx), int(seed))


def build_inference_feat_rows(
    family: str,
    size: str,
    idx: int,
    seed: int,
    tau: float,
    backend: str,
    lp_timelimit: float,
    labels: pd.DataFrame,
    static_feats: pd.DataFrame,
    feature_cache: str,
) -> pd.DataFrame:
    """Online 23-D rows for GBDT inference (no D_min / nearest-opt)."""
    t_lp0 = time.perf_counter()
    lp_map = lp_relax_state(family, idx, size, backend, lp_timelimit)
    t_lp = time.perf_counter() - t_lp0

    if static_feats is None or len(static_feats) == 0 or "family" not in static_feats.columns:
        stat_sub = pd.DataFrame()
    else:
        stat_sub = static_feats[
            (static_feats.family == family)
            & (static_feats["size"] == size)
            & (static_feats.idx == idx)
        ]
    if len(stat_sub) == 0:
        inst = pd.DataFrame([dict(family=family, size=size, idx=idx)])
        stat_sub = feats_for_instances(inst, static_feats, backend, feature_cache)

    anc = solve_once(family, idx, size, seed, float(tau), backend)
    if not anc.get("sol"):
        raise RuntimeError(f"anchor infeasible {family}/{size}/{idx}/seed{seed}")

    effort = mean_effort_rank(labels, family, size, idx)
    univ = resolve_universe_mode(family, "auto")
    eff_core, n_core, univ = intervention_effort(
        effort if len(effort) else pd.Series(0.0, index=list(anc["sol"].keys())),
        list(anc["sol"].keys()),
        list(anc.get("binary_vars") or []),
        univ,
    )
    int_core = integer_core_vars(
        list(eff_core.index), list(anc.get("binary_vars") or []),
    )
    xA = anc["sol"]

    stat_idx = stat_sub.set_index("var_key")
    rows: list[dict] = []
    for vn in int_core:
        vk = _strip_t(vn)
        if vk not in stat_idx.index:
            continue
        sr = stat_idx.loc[vk]
        if isinstance(sr, pd.DataFrame):
            sr = sr.iloc[0]
        lp = lp_map.get(vn, lp_map.get(vk, {}))
        xa = float(xA.get(vn, xA.get(vk, 0.0)))
        xlp = float(lp.get("x_lp", 0.5))
        rows.append(dict(
            family=family, size=size, idx=idx, seed=seed, var_key=vk,
            tau=tau, universe=univ, n_core=n_core, n_int_core=len(int_core),
            time_anchor=float(anc.get("wall_total", anc["time"])),
            time_lp=t_lp,
            has_correction_label=False,
            x_anchor=xa,
            x_lp=xlp,
            anchor_lp_absdiff=abs(xa - xlp),
            lp_fractionality=float(lp.get("lp_fractionality", 0.0)),
            lp_confidence=float(lp.get("lp_confidence", 0.5)),
            lp_reduced_cost=float(lp.get("lp_reduced_cost", 0.0)),
            lp_at_lb=float(lp.get("lp_at_lb", 0.0)),
            lp_at_ub=float(lp.get("lp_at_ub", 0.0)),
            effort_share=float(effort.get(vk, effort.get(vn, 0.0))),
            **{c: float(sr[c]) for c in FEATURE_COLS if c in sr.index},
        ))
    return pd.DataFrame(rows)


def ensure_inference_parquet(
    jobs: list[tuple[str, str, int]],
    eval_seeds: list[int],
    labels_map: dict[str, str],
    static_path: str,
    feature_cache: str,
    backend: str,
    lp_timelimit: float,
    out_parquet: str,
    rebuild: bool,
    tau: float = TAU_ANCHOR,
) -> pd.DataFrame:
    needed = {
        (fam, size, idx, seed)
        for fam, size, idx in jobs for seed in eval_seeds
    }
    existing = pd.DataFrame()
    if not rebuild and os.path.isfile(out_parquet):
        existing = pd.read_parquet(out_parquet)
        have = set(
            zip(
                existing.family.astype(str),
                existing["size"].astype(str),
                existing.idx.astype(int),
                existing.seed.astype(int),
            )
        )
        missing_jobs = sorted({(f, s, i) for f, s, i, _ in needed - have})
    else:
        missing_jobs = list(jobs)

    if missing_jobs:
        fresh = cache_inference_parquet(
            missing_jobs, eval_seeds, labels_map, static_path, feature_cache,
            backend, lp_timelimit, out_parquet + ".tmp", tau=tau,
        )
        if len(fresh) == 0 and len(existing) == 0:
            raise RuntimeError(
                f"no inference features at {out_parquet}; check static feat extract"
            )
        out = pd.concat([existing, fresh], ignore_index=True) if len(existing) else fresh
        out = out.drop_duplicates(
            subset=["family", "size", "idx", "seed", "var_key"], keep="last",
        )
        os.makedirs(os.path.dirname(out_parquet) or ".", exist_ok=True)
        out.to_parquet(out_parquet, index=False)
        return out
    return existing


def cache_inference_parquet(
    jobs: list[tuple[str, str, int]],
    eval_seeds: list[int],
    labels_map: dict[str, str],
    static_path: str,
    feature_cache: str,
    backend: str,
    lp_timelimit: float,
    out_parquet: str,
    tau: float = TAU_ANCHOR,
) -> pd.DataFrame:
    static_feats = (
        pd.read_parquet(static_path) if os.path.isfile(static_path) else pd.DataFrame()
    )
    parts: list[pd.DataFrame] = []
    for fam, size, idx in jobs:
        lp = labels_map.get(fam, "gold_out/var_labels.parquet")
        labels = pd.read_parquet(lp) if os.path.isfile(lp) else pd.DataFrame()
        for seed in eval_seeds:
            try:
                df = build_inference_feat_rows(
                    fam, size, idx, seed, tau, backend, lp_timelimit,
                    labels, static_feats, feature_cache,
                )
                parts.append(df)
                print(
                    f"[feats] {fam}/{size}/{idx}/seed{seed} rows={len(df)}",
                    flush=True,
                )
            except Exception as exc:
                print(
                    f"[skip-feats] {fam}/{size}/{idx}/seed{seed}: {exc}",
                    flush=True,
                )
    if not parts:
        return pd.DataFrame()
    out = pd.concat(parts, ignore_index=True)
    os.makedirs(os.path.dirname(out_parquet) or ".", exist_ok=True)
    out.to_parquet(out_parquet, index=False)
    return out


def load_f_ref_parquet(path: str) -> dict[tuple[str, str, int, int], dict]:
    if not path or not os.path.isfile(path):
        return {}
    df = pd.read_parquet(path)
    out: dict[tuple[str, str, int, int], dict] = {}
    for r in df.itertuples(index=False):
        k = ref_key(r.family, r.size, int(r.idx), int(r.seed))
        out[k] = dict(
            f_ref=float(r.f_ref),
            sense=str(getattr(r, "sense", "minimize")),
            status=str(getattr(r, "status", "")),
            proven=bool(getattr(r, "proven", getattr(r, "status", "") == "optimal")),
            wall=float(getattr(r, "f_ref_wall", float("nan"))),
        )
    return out


def ensure_f_ref_cache(
    jobs: list[tuple[str, str, int]],
    eval_seeds: list[int],
    backend: str,
    fref_timelimit: float,
    cache_path: str,
) -> dict[tuple[str, str, int, int], dict]:
    """Offline reference solves (not counted in online E2E)."""
    cached = load_f_ref_parquet(cache_path)
    rows: list[dict] = []
    for fam, size, idx in jobs:
        for seed in eval_seeds:
            k = ref_key(fam, size, idx, seed)
            if k in cached and np.isfinite(cached[k]["f_ref"]):
                rows.append(dict(
                    family=fam, size=size, idx=idx, seed=seed,
                    f_ref=cached[k]["f_ref"],
                    sense=cached[k]["sense"],
                    status=cached[k]["status"],
                    proven=cached[k]["proven"],
                    f_ref_wall=cached[k].get("wall", float("nan")),
                ))
                continue
            tag = f"{fam}/{size}/{idx:04d}/seed{seed}"
            print(f"[f_ref] solving {tag} budget={fref_timelimit}s ...", flush=True)
            base = solve_once(fam, idx, size, seed, float(fref_timelimit), backend)
            status = str(base.get("status", ""))
            primal = base.get("primal")
            f_ref = float(primal) if primal is not None else float("nan")
            proven = status == "optimal"
            wall = float(base.get("wall_total", base.get("time", float("nan"))))
            print(
                f"[f_ref] {tag} status={status} f_ref={f_ref:.6g} wall={wall:.1f}s",
                flush=True,
            )
            rows.append(dict(
                family=fam, size=size, idx=idx, seed=seed,
                f_ref=f_ref,
                sense=str(base.get("sense") or "minimize"),
                status=status,
                proven=proven,
                f_ref_wall=wall,
            ))
    df = pd.DataFrame(rows)
    if os.path.isfile(cache_path):
        prev = pd.read_parquet(cache_path)
        df = pd.concat([prev, df], ignore_index=True)
    df = df.drop_duplicates(
        subset=["family", "size", "idx", "seed"], keep="last",
    )
    os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
    df.to_parquet(cache_path, index=False)
    return load_f_ref_parquet(cache_path)


def medium_free_frac_medians(mass_frac: float) -> dict[str, float]:
    out: dict[str, float] = {}
    for fam, path in MEDIUM_E2E_CSV.items():
        if not os.path.isfile(path):
            continue
        df = pd.read_csv(path)
        m = df[
            (df["policy"] == "gbdt_mass")
            & (df["condition"] == "reopen")
            & (np.isclose(df["mass_frac"].astype(float), float(mass_frac)))
        ]
        if len(m):
            out[fam] = float(m["free_frac"].median())
    return out


def run_ours_hard(
    jobs: list[tuple[str, str, int]],
    eval_seeds: list[int],
    labels_map: dict[str, str],
    feat_parquet: str,
    reopt_timelimit: float,
    backend: str,
    lp_timelimit: float,
    static_path: str,
    feature_cache: str,
    gbdt_model: str,
    mass_frac: float,
    f_ref_override: dict[tuple[str, str, int, int], dict],
    rebuild_feats: bool,
    tau: float = TAU_ANCHOR,
) -> pd.DataFrame:
    ensure_inference_parquet(
        jobs, eval_seeds, labels_map, static_path, feature_cache,
        backend, lp_timelimit, feat_parquet, rebuild_feats, tau=tau,
    )
    feat_all = pd.read_parquet(feat_parquet)
    bundle = load_gbdt_bundle(gbdt_model)

    parts: list[pd.DataFrame] = []
    for fam, size, idx in jobs:
        lp = labels_map.get(fam, "gold_out/var_labels.parquet")
        labels = pd.read_parquet(lp) if os.path.isfile(lp) else pd.DataFrame()
        df = run_instance(
            fam, size, idx, labels, tau,
            free_fracs=[], mass_fracs=[mass_frac],
            policies=["gbdt_mass"],
            eval_seeds=eval_seeds,
            timelimit=reopt_timelimit,
            lp_timelimit=lp_timelimit,
            backend=backend,
            universe="auto",
            oracle_d_min=False,
            skip_d_min=True,
            eps_abs=1e-6,
            eps_rel=1e-9,
            gbdt_bundle=bundle,
            feat_table=feat_all,
            f_ref_override=f_ref_override,
        )
        if len(df):
            parts.append(df)
    if not parts:
        return pd.DataFrame()

    out = pd.concat(parts, ignore_index=True)
    reopen = out[out.condition == "reopen"].copy()
    reopen["protocol"] = "hard_frozen_transfer"
    reopen["mass_frac_frozen"] = mass_frac
    return reopen


def summarize_hard(df: pd.DataFrame, mass_frac: float) -> pd.DataFrame:
    if len(df) == 0:
        return pd.DataFrame()
    med_free = medium_free_frac_medians(mass_frac)
    rows = []
    for fam, g in df.groupby("family"):
        n_inst = g.groupby(["idx"]).ngroups
        hard_ff = float(g["free_frac"].median())
        medium_ff = med_free.get(str(fam), float("nan"))
        rows.append(dict(
            family=fam,
            n_runs=len(g),
            n_instances=n_inst,
            gap_med=float(g["gap"].median()),
            gap_anchor_med=float(g["gap_anchor"].median()),
            time_e2e_med=float(g["time_e2e"].median()),
            n_free_med=float(g["n_free"].median()),
            free_frac_med=hard_ff,
            free_frac_med_medium=medium_ff,
            delta_free_frac=hard_ff - medium_ff if np.isfinite(medium_ff) else float("nan"),
            time_anchor_med=float(g["time_anchor"].median()),
            time_prediction_med=float(g["time_prediction"].median()),
            time_reduced_med=float(g["time_reduced"].median()),
            f_ref_proven_rate=float(g["f_ref_proven"].mean()) if "f_ref_proven" in g else float("nan"),
        ))
    return pd.DataFrame(rows).sort_values("family")


def load_jobs(from_list: list[str], family_filter: str, limit: int) -> list[tuple[str, str, int]]:
    jobs: list[tuple[str, str, int]] = []
    seen: set[tuple[str, str, int]] = set()
    for path in from_list:
        lst = pd.read_csv(path)
        if family_filter:
            lst = lst[lst.family == family_filter]
        for r in lst.itertuples(index=False):
            key = (str(r.family), str(r.size), int(r.idx))
            if key not in seen:
                seen.add(key)
                jobs.append(key)
    if limit:
        jobs = jobs[:limit]
    return jobs


def main():
    p = argparse.ArgumentParser(description="Hard frozen-transfer evaluation")
    p.add_argument("--method", default="ours", choices=["ours"],
                   help="pilot: ours only; baselines in follow-up")
    p.add_argument("--from-list", action="append", default=None)
    p.add_argument("--family-filter", default="")
    p.add_argument("--eval-seeds", default="0")
    p.add_argument("--tau", type=float, default=TAU_ANCHOR,
                   help="anchor budget τ_A (seconds)")
    p.add_argument("--mass-frac", type=float, default=MASS_FRAC)
    p.add_argument("--gbdt-model", default=GBDT_MODEL)
    p.add_argument("--labels-map", default="")
    p.add_argument("--static-features", default="static_features_all.parquet")
    p.add_argument("--feature-cache", default="cache/static_features")
    p.add_argument("--feat-parquet", default="data/correction_features_hard_infer.parquet")
    p.add_argument("--fref-parquet", default="data/hard_fref_cache.parquet")
    p.add_argument("--fref-timelimit", type=float, default=3600.0,
                   help="offline reference budget (not in E2E)")
    p.add_argument("--skip-fref", action="store_true",
                   help="use cached f_ref only; fail if missing")
    p.add_argument("--rebuild-feats", action="store_true")
    p.add_argument("--backend", default="ecole")
    p.add_argument("--reopt-timelimit", type=float, default=3600.0)
    p.add_argument("--lp-timelimit", type=float, default=600.0)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--out-csv", default="figs/hard_frozen_pilot_ours.csv")
    p.add_argument("--out-summary-csv", default="")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    if not a.from_list:
        a.from_list = ["hard_sealed_blacklist.csv"]

    eval_seeds = [int(x) for x in a.eval_seeds.split(",") if x.strip()]
    lmap = parse_labels_map(a.labels_map) or default_labels_map()
    jobs = load_jobs(a.from_list, a.family_filter, a.limit)

    print(
        f"Hard frozen transfer | method={a.method} | jobs={len(jobs)} | "
        f"seeds={eval_seeds} | τ_A={a.tau} | mass={a.mass_frac}\n"
        f"Frozen: GBDT={a.gbdt_model} | LB radii={LB_R_BY_FAMILY}\n"
        f"Caption: All models/hyperparams frozen before hard eval; no retrain/retune.",
        flush=True,
    )
    if a.dry_run:
        for j in jobs:
            print(f"  {j[0]}/{j[1]}/{j[2]}", flush=True)
        return

    if a.skip_fref:
        f_ref_override = load_f_ref_parquet(a.fref_parquet)
        needed = {
            ref_key(fam, size, idx, seed)
            for fam, size, idx in jobs for seed in eval_seeds
        }
        missing = sorted(needed - set(f_ref_override))
        if missing:
            raise SystemExit(f"missing f_ref for {len(missing)} keys; run without --skip-fref")
    else:
        f_ref_override = ensure_f_ref_cache(
            jobs, eval_seeds, a.backend, a.fref_timelimit, a.fref_parquet,
        )

    if a.method == "ours":
        if a.workers <= 1:
            df = run_ours_hard(
                jobs, eval_seeds, lmap, a.feat_parquet,
                a.reopt_timelimit, a.backend,
                a.lp_timelimit, a.static_features, a.feature_cache,
                a.gbdt_model, a.mass_frac, f_ref_override, a.rebuild_feats,
                tau=a.tau,
            )
        else:
            parts = []
            chunk = max(1, (len(jobs) + a.workers - 1) // a.workers)
            with ProcessPoolExecutor(max_workers=a.workers) as ex:
                futs = []
                for i in range(0, len(jobs), chunk):
                    sub = jobs[i:i + chunk]
                    fp = a.feat_parquet.replace(".parquet", f"_{i}.parquet")
                    fref_sub = {
                        k: v for k, v in f_ref_override.items()
                        if (k[0], k[1], k[2]) in {(s[0], s[1], s[2]) for s in sub}
                    }
                    futs.append(ex.submit(
                        run_ours_hard, sub, eval_seeds, lmap, fp,
                        a.reopt_timelimit, a.backend,
                        a.lp_timelimit, a.static_features, a.feature_cache,
                        a.gbdt_model, a.mass_frac, fref_sub, a.rebuild_feats,
                        a.tau,
                    ))
                for fut in as_completed(futs):
                    parts.append(fut.result())
            df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    else:
        raise SystemExit(f"method {a.method} not implemented yet")

    summ = summarize_hard(df, a.mass_frac)
    os.makedirs(os.path.dirname(a.out_csv) or ".", exist_ok=True)
    if len(df) != len(jobs) * len(eval_seeds):
        raise SystemExit(f"Incomplete evaluation: {len(df)} of {len(jobs)*len(eval_seeds)} runs")
    df.to_csv(a.out_csv, index=False)
    summary_path = a.out_summary_csv or a.out_csv.replace(".csv", "_summary.csv")
    summ.to_csv(summary_path, index=False)

    print(f"\nWrote detail  → {a.out_csv} ({len(df)} rows)")
    print(f"Wrote summary → {summary_path}")
    if len(summ):
        print(summ.to_string(index=False))
        print(
            "\nKey metrics: Gap, T_E2E, |S_τ|/|I| (free_frac); "
            "compare delta_free_frac vs medium for adaptive-generalization.",
            flush=True,
        )


if __name__ == "__main__":
    main()
