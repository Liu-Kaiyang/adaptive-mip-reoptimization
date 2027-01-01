#!/usr/bin/env python3
"""
milpbench_run.py — MILPBench SC / IS / MVC protocol (all-Gurobi)

Frozen protocol:
  - Official split: 25 train + 5 test per scale (easy/medium/hard)
  - Labels: D_ref from Pickle x_ref (not D_min)
  - Per-family GBDT on Easy train (single-family; no joint SC+IS+MVC)
  - Default τ_A=60s, root LP TimeLimit=120s
  - Root LP: auto → Barrier (Easy/Medium) / PDHG (Hard)
  - Gap vs ref is sense-aware (IS = maximize)

Scoring paths (test):
  LEGACY (default): primary model always scores; if root LP unusable and
    primary needs LP features → NoLP companion (--fallback-nolp-model).
    Exact half-integral X is accepted as a usable primal (not timeout poison).
  COLLAPSE-GATE (--lp-collapse-gate): after usable root LP, compute
    r_half = mean(|x_lp-0.5|<=eps). If r_half > tau → entire instance uses
    NoLP companion (no φ↦wφ on the LP-aware GBDT). Else keep LP-aware.
    Dual-ρ: --rho for LP-aware mass, --rho-nolp for any NoLP score path
    (do not force a single compromise ρ). Rollback: omit --lp-collapse-gate.

Examples:
  # Check splits for IS
  python milpbench_run.py --mode check --family IS --root MILPBench

  # Train Easy GBDT on 25 official train instances (IS / MVC / SC)
  python milpbench_run.py --mode train --family IS --scale easy \\
      --root MILPBench --threads 8
  python milpbench_run.py --mode train --family MVC --scale easy \\
      --root MILPBench --threads 8

  # Test Easy/Medium/Hard (model defaults to figs/milpbench_{family}/gbdt_easy.joblib)
  python milpbench_run.py --mode test --family IS --scale easy \\
      --lp-collapse-gate --rho 0.96 --rho-nolp 0.825 --threads 8 --skip-unrestricted
  python milpbench_run.py --mode test --family IS --scale medium \\
      --model figs/milpbench_is/gbdt_easy.joblib \\
      --lp-collapse-gate --rho 0.96 --rho-nolp 0.825 --threads 8 --skip-unrestricted

  # NEW (opt-in): exact-half collapse → NoLP companion; dual-ρ by score path
  python milpbench_run.py --mode test --family IS --scale hard \\
      --model figs/milpbench_is/gbdt_easy.joblib \\
      --lp-collapse-gate --rho 0.96 --rho-nolp 0.825 \\
      --threads 8 --skip-unrestricted
  # Rollback: omit --lp-collapse-gate (legacy scoring unchanged)

  # Optional: self-teachers then retrain
  python milpbench_run.py --mode teach --family IS --scale easy \\
      --root MILPBench --threads 8

  # SC (unchanged defaults; out-dir figs/milpbench_sc)
  python milpbench_run.py --mode train --family SC --scale easy --threads 8
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from correction_common import pick_by_mass, pick_top_by_score, recall_at  # noqa: E402
from milpbench_features import (  # noqa: E402
    FEATURE_COLS, NOLP_COLS,
    add_lp_rank_features,
    build_instance_features,
    exact_half_ratio,
    feature_cols_need_lp,
)
from milpbench_gurobi import (  # noqa: E402
    gurobi_version_str,
    objective_value,
    read_lp,
    resolve_lp_method,
    solve_anchor,
    solve_restricted,
    solve_teacher,
    solve_unrestricted,
    verify_reference_objective,
)
from milpbench_io import (  # noqa: E402
    ALPHA_ANCHOR,
    BUDGETS,
    FAMILIES,
    PUBLISHED_GAP,
    RHO_FROZEN,
    SCALES,
    assert_official_counts,
    default_out_dir,
    discover_scale,
    family_sense,
    load_reference,
    normalize_family,
    objective_from_lp_text,
    save_reference,
    teach_dir,
    train_test_split,
)

# Same GBDT hyperparameters as correction_gbdt.py / three-family experiments.
GBDT_PARAMS = dict(
    max_depth=6,
    learning_rate=0.08,
    max_iter=300,
    l2_regularization=0.1,
)


def gap_vs_ref(obj: float, f_ref: float, sense: str = "minimize") -> float:
    """
    Signed relative gap vs reference objective:
      minimize: (f - f_ref) / |f_ref|   (negative = better than ref)
      maximize: (f_ref - f) / |f_ref|   (negative = better than ref)
    """
    if obj is None or f_ref is None:
        return float("nan")
    obj = float(obj)
    f_ref = float(f_ref)
    if not np.isfinite(obj) or not np.isfinite(f_ref):
        return float("nan")
    denom = max(abs(f_ref), 1e-9)
    if str(sense).lower().startswith("max"):
        return (f_ref - obj) / denom
    return (obj - f_ref) / denom


def _ensure_dir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p


def _jsonable(x):
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items() if k != "sol" and k != "x_anchor"}
    if isinstance(x, (np.floating, float)):
        return float(x)
    if isinstance(x, (np.integer, int)):
        return int(x)
    return x


def fit_gbdt(
    train_df: pd.DataFrame,
    seed: int = 0,
    *,
    feature_cols: list[str] | None = None,
):
    df = train_df
    want = list(feature_cols) if feature_cols is not None else list(FEATURE_COLS)
    if any(c.startswith("r_") for c in want) and not all(
        c in df.columns for c in want if c.startswith("r_")
    ):
        df = add_lp_rank_features(df, group_col="instance" if "instance" in df.columns else None)
    cols = [c for c in want if c in df.columns]
    missing = [c for c in want if c not in df.columns]
    if missing:
        raise ValueError(f"missing feature columns for GBDT: {missing}")
    y = df["in_D_ref"].to_numpy(dtype=int)
    pos = float(y.mean()) if len(y) else 0.0
    spw = (1.0 - pos) / max(pos, 1e-9)
    model = HistGradientBoostingClassifier(
        **GBDT_PARAMS,
        class_weight={0: 1.0, 1: spw},
        random_state=seed,
    )
    model.fit(df[cols].to_numpy(), y)
    return model, cols


def _fam(a) -> str:
    return normalize_family(getattr(a, "family", "SC"))


def _resolve_out_dir(a) -> Path:
    raw = str(getattr(a, "out_dir", "") or "").strip()
    if raw:
        return Path(raw)
    return Path(default_out_dir(_fam(a)))


def collect_train_rows(
    refs,
    *,
    alpha: float,
    seed: int,
    threads: int,
    lp_timelimit: float,
    limit: int = 0,
    teach_root: Path | str | None = None,
    tau_a: float | None = None,
    family: str = "SC",
    bar_conv_tol: float = 1e-3,
    lp_method: str = "auto",
) -> tuple[pd.DataFrame, list[dict]]:
    rows = []
    meta = []
    fam = normalize_family(family)
    work = list(refs)[:limit] if limit else list(refs)
    for i, ref in enumerate(work, 1):
        B = BUDGETS[ref.scale]
        tau = float(tau_a) if tau_a is not None else float(alpha) * B
        if teach_root is not None:
            pk = Path(teach_root) / f"{ref.name}.pickle"
            if not pk.is_file():
                meta.append(
                    dict(
                        instance=ref.name,
                        status="skip",
                        error=f"missing teach pickle: {pk}",
                    )
                )
                print(f"[train {i}/{len(work)}] {ref.name} SKIP missing teach", flush=True)
                continue
        else:
            pk = Path(ref.pickle_path)
        print(
            f"[train {i}/{len(work)}] {ref.name} τ_A={tau:.1f}s B={B}s "
            f"family={fam} ref={pk.name} ...",
            flush=True,
        )
        t0 = time.perf_counter()
        try:
            x_ref, g_ref_MB = load_reference(pk)
            sense, f_ref = objective_from_lp_text(ref.lp_path, x_ref)
            anc = solve_anchor(
                ref.lp_path, tau_a=tau, seed=seed, threads=threads
            )
            x_a = anc["x_anchor"]
            feat, timing = build_instance_features(
                ref.lp_path,
                x_a,
                lp_timelimit=lp_timelimit,
                threads=threads,
                bar_conv_tol=bar_conv_tol,
                lp_method=lp_method,
                scale=ref.scale,
                family=fam,
            )
            # D_ref / D_teach on binary/integer names present in both
            core = list(feat["var_name"])
            d_ref = set()
            for n in core:
                if n not in x_ref or n not in x_a:
                    continue
                if abs(round(x_a[n]) - round(x_ref[n])) > 0.5:
                    d_ref.add(n)
            feat = feat.copy()
            feat["in_D_ref"] = feat["var_name"].map(lambda n: int(n in d_ref))
            feat["scale"] = ref.scale
            feat["instance"] = ref.name
            feat["idx"] = ref.idx
            feat["family"] = fam
            rows.append(feat)
            meta.append(
                dict(
                    instance=ref.name,
                    status="ok",
                    sense=sense,
                    n_rows=len(feat),
                    n_D_ref=len(d_ref),
                    frac_D_ref=len(d_ref) / max(len(core), 1),
                    f_ref=f_ref,
                    g_ref_MB=g_ref_MB,
                    ref_pickle=str(pk),
                    anchor_obj=anc["anchor_obj"],
                    gap_mb_anchor=anc["gap_mb_anchor"],
                    time_anchor=anc["time_anchor"],
                    **timing,
                    wall=time.perf_counter() - t0,
                )
            )
            print(
                f"  ok rows={len(feat)} |D_ref|/n={100*len(d_ref)/max(len(core),1):.1f}% "
                f"f_ref={f_ref:.4g} g_ref_MB={g_ref_MB:.4g} sense={sense} "
                f"wall={time.perf_counter()-t0:.1f}s",
                flush=True,
            )
        except Exception as exc:
            meta.append(
                dict(
                    instance=ref.name,
                    family=fam,
                    status="skip",
                    error=str(exc),
                    wall=time.perf_counter() - t0,
                )
            )
            print(f"  SKIP: {exc}", flush=True)
    if not rows:
        return pd.DataFrame(), meta
    return pd.concat(rows, ignore_index=True), meta


def _fit_and_save_gbdt(
    *,
    out: Path,
    scale: str,
    feat_df: pd.DataFrame,
    meta: list[dict],
    alpha: float,
    seed: int,
    model_name: str,
    extra_bundle: dict | None = None,
) -> Path:
    ok = [m for m in meta if m.get("status") == "ok"]
    if not ok or feat_df.empty:
        raise SystemExit(f"no successful train instances for {scale}")
    tag = "teach" if "teach" in model_name else scale
    feat_path = out / f"train_features_{tag}.parquet"
    feat_df.to_parquet(feat_path, index=False)
    model, cols = fit_gbdt(feat_df, seed=seed)
    bundle = dict(
        model=model,
        feature_cols=cols,
        scale=scale,
        rho=RHO_FROZEN,
        alpha=alpha,
        gbdt_params=GBDT_PARAMS,
        n_train_instances=len(ok),
        n_rows=len(feat_df),
        gurobi=gurobi_version_str(),
    )
    if extra_bundle:
        bundle.update(extra_bundle)
    model_path = out / model_name
    joblib.dump(bundle, model_path)
    print(f"Wrote {feat_path} ({len(feat_df)} rows)")
    print(f"Wrote {model_path} (train instances={len(ok)})")
    return model_path


def generate_teachers(
    train_refs,
    *,
    out: Path,
    scale: str,
    mip_gap: float,
    t_max: float,
    seed: int,
    threads: int,
    limit: int = 0,
    resume: bool = True,
) -> tuple[Path, list[dict]]:
    """
    Solve teachers on official train only.
    Stop: MIPGap <= mip_gap OR TimeLimit >= t_max.
    Saves MILPBench-compatible pickles under teach_pickles_{scale}/.
    """
    tdir = _ensure_dir(teach_dir(out, scale))
    status_path = out / f"teach_status_{scale}.jsonl"

    work = list(train_refs)[:limit] if limit else list(train_refs)
    meta: list[dict] = []
    for i, ref in enumerate(work, 1):
        pk = tdir / f"{ref.name}.pickle"
        if resume and pk.is_file():
            try:
                x, g = load_reference(pk)
                print(
                    f"[teach {i}/{len(work)}] {ref.name} RESUME "
                    f"g_ref_MB={g:.6g} |x|={len(x)}",
                    flush=True,
                )
                meta.append(
                    dict(
                        instance=ref.name,
                        status="ok",
                        resumed=1,
                        path=str(pk),
                        g_ref_MB=g,
                    )
                )
                continue
            except Exception:
                pass
        print(
            f"[teach {i}/{len(work)}] {ref.name} "
            f"MIPGap<={mip_gap} or T<={t_max}s threads={threads} ...",
            flush=True,
        )
        t0 = time.perf_counter()
        try:
            # official pickle for comparison only
            try:
                x_off, g_off = load_reference(ref.pickle_path)
                _, f_off = objective_from_lp_text(ref.lp_path, x_off)
            except Exception:
                g_off, f_off = float("nan"), float("nan")
            te = solve_teacher(
                ref.lp_path,
                mip_gap=mip_gap,
                t_max=t_max,
                seed=seed,
                threads=threads,
            )
            save_reference(pk, te["x_teach"], te["g_ref_MB"])
            _, f_teach = objective_from_lp_text(ref.lp_path, te["x_teach"])
            rec = dict(
                instance=ref.name,
                status="ok",
                resumed=0,
                path=str(pk),
                f_teach=f_teach,
                g_ref_MB=te["g_ref_MB"],
                hit_mipgap=te["hit_mipgap"],
                time_teach=te["time_teach"],
                time_opt=te["time_opt"],
                nnodes=te["nnodes"],
                status_code=te["status"],
                f_official=f_off,
                g_ref_MB_official=g_off,
                mip_gap_target=mip_gap,
                t_max=t_max,
                seed=seed,
                threads=threads,
                gurobi=gurobi_version_str(),
                wall=time.perf_counter() - t0,
            )
            meta.append(rec)
            with open(status_path, "a") as f:
                f.write(json.dumps(rec, default=str) + "\n")
            print(
                f"  ok f_teach={f_teach:.6g} g_ref_MB={te['g_ref_MB']:.6g} "
                f"hit_gap={te['hit_mipgap']} T={te['time_teach']:.1f}s "
                f"(official g≈{g_off})",
                flush=True,
            )
        except Exception as exc:
            rec = dict(
                instance=ref.name,
                status="skip",
                error=str(exc),
                wall=time.perf_counter() - t0,
            )
            meta.append(rec)
            with open(status_path, "a") as f:
                f.write(json.dumps(rec, default=str) + "\n")
            print(f"  SKIP: {exc}", flush=True)
    (out / f"teach_meta_{scale}.json").write_text(json.dumps(meta, indent=2, default=str))
    return tdir, meta


def cmd_teach(a) -> None:
    """
    1) Generate teachers on official 25 train (MIPGap<=ε or T<=T_max)
    2) Retrain GBDT using those teachers as D_ref labels
    """
    fam = _fam(a)
    out = _ensure_dir(_resolve_out_dir(a))
    scale = a.scale
    refs = discover_scale(a.root, scale, fam)
    train, test = train_test_split(refs)
    assert not any(r.is_test for r in train)
    print(
        f"TEACH protocol: family={fam} scale={scale} n_train={len(train)} "
        f"n_test_held_out={len(test)} "
        f"MIPGap<={a.teach_mipgap} or T_max={a.teach_tmax}s",
        flush=True,
    )
    tdir, tmeta = generate_teachers(
        train,
        out=out,
        scale=scale,
        mip_gap=a.teach_mipgap,
        t_max=a.teach_tmax,
        seed=a.seed,
        threads=a.threads,
        limit=a.limit,
        resume=not a.fresh,
    )
    n_ok = sum(1 for m in tmeta if m.get("status") == "ok")
    if n_ok == 0:
        raise SystemExit("no teachers generated")
    print(f"Teachers ready under {tdir} ({n_ok} ok). Retraining GBDT ...", flush=True)

    # Default τ_A for easy teach-retrain: keep α*B unless --tau-a set
    feat_df, meta = collect_train_rows(
        train,
        alpha=a.alpha,
        seed=a.seed,
        threads=a.threads,
        lp_timelimit=a.lp_timelimit,
        limit=a.limit,
        teach_root=tdir,
        tau_a=a.tau_a,
        family=fam,
        bar_conv_tol=float(a.bar_conv_tol),
        lp_method=str(a.lp_method),
    )
    (out / f"train_meta_{scale}_teach.json").write_text(
        json.dumps(meta, indent=2, default=str)
    )
    _fit_and_save_gbdt(
        out=out,
        scale=scale,
        feat_df=feat_df,
        meta=meta,
        alpha=a.alpha,
        seed=a.seed,
        model_name=f"gbdt_{scale}_teach.joblib",
        extra_bundle=dict(
            supervision="self_teacher",
            teach_mipgap=a.teach_mipgap,
            teach_tmax=a.teach_tmax,
            teach_dir=str(tdir),
        ),
    )


def select_free_vars(
    scores: pd.Series,
    *,
    free_mode: str,
    rho: float,
    top_frac: float,
) -> tuple[list[str], dict]:
    """
    free_mode=mass: pick_by_mass(rho)  (three-family protocol)
    free_mode=topk: top floor(top_frac * n) by score  (MILPBench SC recommended)
    """
    mode = str(free_mode).lower().strip()
    n = len(scores)
    if mode in ("topk", "top-k", "top_k"):
        free = pick_top_by_score(scores, top_frac, n_universe=n)
        meta = dict(
            free_mode="topk",
            top_frac=float(top_frac),
            rho=float(rho),
            k=len(free),
        )
        return free, meta
    if mode in ("mass", "gbdt_mass"):
        free = pick_by_mass(scores, rho)
        meta = dict(
            free_mode="mass",
            rho=float(rho),
            top_frac=float(top_frac),
            k=len(free),
        )
        return free, meta
    raise ValueError(f"unknown free_mode={free_mode!r} (use mass|topk)")


def resolve_fallback_nolp_model(
    primary_model: Path,
    *,
    explicit: str = "",
    out_dir: Path | None = None,
    scale: str = "easy",
) -> Path | None:
    """
    Locate a No-LP companion model for LP-timeout fallback.

    Search order:
      1. --fallback-nolp-model explicit path
      2. same directory as primary: gbdt_{scale}_nolp.joblib
      3. same directory as primary: gbdt_easy_nolp.joblib
      4. out_dir / gbdt_easy_nolp.joblib
    """
    if explicit:
        p = Path(explicit)
        return p if p.is_file() else None
    parent = primary_model.parent
    candidates = [
        parent / f"gbdt_{scale}_nolp.joblib",
        parent / "gbdt_easy_nolp.joblib",
    ]
    if out_dir is not None:
        candidates.append(Path(out_dir) / "gbdt_easy_nolp.joblib")
        candidates.append(Path(out_dir) / f"gbdt_{scale}_nolp.joblib")
    for c in candidates:
        if c.is_file():
            return c
    return None


def run_ours_one(
    ref,
    *,
    model,
    cols: list[str],
    alpha: float,
    rho: float,
    seed: int,
    threads: int,
    lp_timelimit: float,
    tau_a: float | None = None,
    free_mode: str = "mass",
    top_frac: float = 0.48,
    fallback_model=None,
    fallback_cols: list[str] | None = None,
    bar_conv_tol: float = 1e-3,
    lp_method: str = "auto",
    mip_gap: float | None = None,
    budget: float | None = None,
    lp_collapse_gate: bool = False,
    half_eps: float = 1e-6,
    half_tau: float = 0.5,
    rho_nolp: float | None = None,
) -> dict:
    B = float(budget) if budget is not None else float(BUDGETS[ref.scale])
    tau = float(tau_a) if tau_a is not None else float(alpha) * B
    method_key = resolve_lp_method(lp_method, scale=ref.scale)
    x_ref, g_ref_MB = load_reference(ref.pickle_path)
    # License-free f_ref (avoid an extra full Gurobi read on 200k–2M models).
    sense, f_ref = objective_from_lp_text(ref.lp_path, x_ref)
    fam = normalize_family(getattr(ref, "family", "SC"))
    rho_lp = float(rho)
    rho_nolp_eff = float(rho if rho_nolp is None else rho_nolp)

    print(
        f"    start Ours {ref.name}: τ_A={tau:.0f}s B={B:.0f}s threads={threads} "
        f"family={fam} free_mode={free_mode} lp_method={method_key}"
        f"{'' if mip_gap is None else f' MIPGap={mip_gap:g}'}"
        f"{' collapse_gate' if lp_collapse_gate else ''}"
        f" ρ_lp={rho_lp:g} ρ_nolp={rho_nolp_eff:g}",
        flush=True,
    )
    t_e2e0 = time.perf_counter()
    anc = solve_anchor(ref.lp_path, tau_a=tau, seed=seed, threads=threads)
    x_a = anc["x_anchor"]
    t_anchor = float(anc["time_anchor"])
    print(
        f"    anchor done T={t_anchor:.1f}s obj={anc['anchor_obj']:.6g}",
        flush=True,
    )

    feat, timing = build_instance_features(
        ref.lp_path,
        x_a,
        lp_timelimit=lp_timelimit,
        threads=threads,
        include_pagerank=("pagerank" in cols),
        bar_conv_tol=bar_conv_tol,
        lp_method=method_key,
        scale=ref.scale,
        family=fam,
    )
    t_state = float(timing["time_feat"])
    lp_ok = bool(int(timing.get("lp_ok", 1)))
    print(
        f"    features done T={t_state:.1f}s "
        f"(static={timing['time_static']:.1f}s lp={timing['time_lp']:.1f}s "
        f"lp_ok={int(lp_ok)} sol_count={timing.get('lp_sol_count', '?')} "
        f"method={timing.get('lp_method', method_key)} "
        f"x_from={timing.get('lp_x_from', '?')} "
        f"BarConvTol={timing.get('bar_conv_tol', bar_conv_tol):g})",
        flush=True,
    )

    # Exact-half ratio (diagnostic always; gate only if --lp-collapse-gate).
    r_half = float("nan")
    if "x_lp" in feat.columns and lp_ok:
        r_half = exact_half_ratio(feat["x_lp"].to_numpy(), eps=half_eps)

    # Score-path selection.
    # LEGACY: primary model; NoLP only if root LP unusable.
    # COLLAPSE-GATE: if r_half > tau, bypass LP-aware path entirely → NoLP.
    score_model = model
    score_cols = list(cols)
    lp_fallback = 0
    lp_collapse = 0
    if feature_cols_need_lp(cols):
        score_path = "lp_aware"
    else:
        score_path = "nolp_primary"

    if (not lp_ok) and feature_cols_need_lp(cols):
        if fallback_model is None or not fallback_cols:
            raise RuntimeError(
                f"root LP failed (method={timing.get('lp_method')}, "
                f"status={timing.get('lp_status')}, "
                f"x_from={timing.get('lp_x_from')}) "
                f"but primary model needs LP features; "
                f"provide --fallback-nolp-model (e.g. gbdt_easy_nolp.joblib)"
            )
        score_model = fallback_model
        score_cols = list(fallback_cols)
        lp_fallback = 1
        score_path = "nolp_timeout"
        print(
            f"    LP FALLBACK → No-LP scoring "
            f"(n_features={len(score_cols)}; root LP unusable)",
            flush=True,
        )
    elif (
        lp_collapse_gate
        and lp_ok
        and feature_cols_need_lp(cols)
        and np.isfinite(r_half)
        and float(r_half) > float(half_tau)
    ):
        if fallback_model is None or not fallback_cols:
            raise RuntimeError(
                f"LP-state collapse r_half={r_half:.4f} > tau={half_tau:g} "
                f"but no No-LP companion; provide --fallback-nolp-model"
            )
        score_model = fallback_model
        score_cols = list(fallback_cols)
        lp_collapse = 1
        score_path = "nolp_collapse"
        print(
            f"    LP COLLAPSE GATE → No-LP scoring "
            f"(r_half={r_half:.4f} > tau={half_tau:g}, eps={half_eps:g}; "
            f"n_features={len(score_cols)})",
            flush=True,
        )
    elif lp_ok and np.isfinite(r_half):
        print(
            f"    r_half={r_half:.4f} (eps={half_eps:g}"
            f"{f', gate_tau={half_tau:g}' if lp_collapse_gate else ''})",
            flush=True,
        )

    t_pred0 = time.perf_counter()
    missing = [c for c in score_cols if c not in feat.columns]
    if missing:
        raise RuntimeError(
            f"model features missing from MILPBench extract: {missing} "
            f"(need include_pagerank for three-family transfer?)"
        )
    X = feat[score_cols].to_numpy()
    scores = pd.Series(
        score_model.predict_proba(X)[:, 1], index=feat["var_name"].to_numpy()
    )
    # Path-conditioned mass: LP-aware keeps --rho; any NoLP path uses --rho-nolp.
    rho_used = rho_nolp_eff if str(score_path).startswith("nolp") else rho_lp
    free, free_meta = select_free_vars(
        scores, free_mode=free_mode, rho=rho_used, top_frac=top_frac
    )
    t_pred = time.perf_counter() - t_pred0

    used = time.perf_counter() - t_e2e0
    reopt_budget = max(B - used, 0.0)
    print(
        f"    reopt start budget={reopt_budget:.1f}s free={len(free)} "
        f"({100*len(free)/max(len(feat),1):.1f}%) mode={free_meta['free_mode']} "
        f"ρ={rho_used:g} path={score_path}"
        f"{' [lp_fallback]' if lp_fallback else ''}"
        f"{' [lp_collapse]' if lp_collapse else ''}",
        flush=True,
    )
    re = solve_restricted(
        ref.lp_path,
        x_anchor=x_a,
        free=set(free),
        timelimit=reopt_budget,
        seed=seed,
        threads=threads,
        mip_gap=mip_gap,
    )
    t_e2e = time.perf_counter() - t_e2e0
    print(
        f"    reopt done T={re['time_reopt']:.1f}s obj={re['final_obj']:.6g} "
        f"e2e={t_e2e:.1f}s",
        flush=True,
    )

    core = list(feat["var_name"])
    d_ref = {
        n
        for n in core
        if n in x_ref
        and n in x_a
        and abs(round(x_a[n]) - round(x_ref[n])) > 0.5
    }
    return dict(
        instance=ref.name,
        scale=ref.scale,
        method="ours",
        free_mode=free_meta["free_mode"],
        rho=float(rho_used),
        rho_lp=float(rho_lp),
        rho_nolp=float(rho_nolp_eff),
        top_frac=float(top_frac),
        alpha=alpha,
        budget=B,
        tau_a=tau,
        tau_a_mode=("fixed" if tau_a is not None else "alpha_B"),
        seed=seed,
        threads=threads,
        gurobi=gurobi_version_str(),
        f_ref=f_ref,
        g_ref_MB=g_ref_MB,
        anchor_obj=anc["anchor_obj"],
        final_obj=re["final_obj"],
        gap_mb=re["gap_mb"],  # Gurobi Model.MIPGap on restricted MIP
        gap_vs_ref=gap_vs_ref(re["final_obj"], f_ref, sense=sense),
        gap_mb_anchor=anc["gap_mb_anchor"],
        gap_vs_ref_anchor=gap_vs_ref(anc["anchor_obj"], f_ref, sense=sense),
        sense=sense,
        family=fam,
        time_anchor=t_anchor,
        time_state=t_state,
        time_predict=t_pred,
        time_reopt=re["time_reopt"],
        time_e2e=t_e2e,
        reopt_budget=reopt_budget,
        n_vars=len(core),
        n_D_ref=len(d_ref),
        free_count=len(free),
        free_frac=len(free) / max(len(core), 1),
        recall_D_ref=recall_at(free, d_ref),
        fallback_anchor=re["fallback_anchor"],
        lp_ok=int(lp_ok),
        lp_fallback=int(lp_fallback),
        lp_collapse=int(lp_collapse),
        r_half=float(r_half),
        half_eps=float(half_eps),
        half_tau=float(half_tau),
        lp_collapse_gate=int(lp_collapse_gate),
        score_path=str(score_path),
        lp_method=str(timing.get("lp_method", method_key)),
        lp_x_from=str(timing.get("lp_x_from", "none")),
        lp_sol_count=int(timing.get("lp_sol_count", 0)),
        pdhg_iter=int(timing.get("pdhg_iter", -1)),
        bar_iter=int(timing.get("bar_iter", -1)),
        status=re["status"],
        nnodes=re["nnodes"],
    )


def run_unrestricted_one(
    ref,
    *,
    seed: int,
    threads: int,
    budget: float | None = None,
) -> dict:
    B = float(budget) if budget is not None else float(BUDGETS[ref.scale])
    x_ref, g_ref_MB = load_reference(ref.pickle_path)
    sense, f_ref = objective_from_lp_text(ref.lp_path, x_ref)
    u = solve_unrestricted(
        ref.lp_path, budget=B, seed=seed, threads=threads
    )
    return dict(
        instance=ref.name,
        scale=ref.scale,
        family=normalize_family(getattr(ref, "family", "SC")),
        method="unrestricted_gurobi",
        budget=B,
        seed=seed,
        threads=threads,
        gurobi=gurobi_version_str(),
        f_ref=f_ref,
        g_ref_MB=g_ref_MB,
        sense=sense,
        final_obj=u["final_obj"],
        gap_mb=u["gap_mb"],
        gap_vs_ref=gap_vs_ref(u["final_obj"], f_ref, sense=sense),
        time_e2e=u["time_e2e"],
        status=u["status"],
        nnodes=u["nnodes"],
    )


def print_unr_obj_table(unr: pd.DataFrame, scale: str) -> None:
    print(f"\n=== Unrestricted Obj SC_{scale} (minimize) ===")
    print(
        f"{'instance':<28} {'f_ref':>14} {'Unr':>14} {'|g|_Unr':>10} "
        f"{'MIPGap':>10} {'T_lim':>8} {'T':>8}"
    )
    for r in unr.itertuples(index=False):
        print(
            f"{r.instance:<28} "
            f"{float(r.f_ref):14.4f} {float(r.final_obj):14.4f} "
            f"{float(r.gap_vs_ref):10.4f} {float(r.gap_mb):10.4f} "
            f"{float(r.budget):8.1f} {float(r.time_e2e):8.1f}"
        )
    if len(unr):
        print(
            f"{'MEAN':<28} "
            f"{unr.f_ref.mean():14.4f} {unr.final_obj.mean():14.4f} "
            f"{unr.gap_vs_ref.mean():10.4f} {unr.gap_mb.mean():10.4f} "
            f"{unr.budget.mean():8.1f} {unr.time_e2e.mean():8.1f}"
        )


def cmd_unrestricted(a) -> None:
    """
    Full-model Gurobi only.
    TimeLimit = --budget, or per-instance Ours time_e2e from --match-ours-csv.
    """
    fam = _fam(a)
    out = _ensure_dir(_resolve_out_dir(a))
    scale = a.scale
    refs = discover_scale(a.root, scale, fam)
    _, test = train_test_split(refs)
    only = str(getattr(a, "only", "") or "").strip()
    if only:
        test = [r for r in test if only in r.name]
        if not test:
            raise SystemExit(f"--only={only!r} matched no test instances")
    if a.limit:
        test = test[: a.limit]

    match: dict[str, float] = {}
    if a.match_ours_csv:
        mdf = pd.read_csv(a.match_ours_csv)
        if "instance" not in mdf.columns or "time_e2e" not in mdf.columns:
            raise SystemExit("--match-ours-csv needs columns instance,time_e2e")
        match = {
            str(r.instance): float(r.time_e2e) for r in mdf.itertuples(index=False)
        }
        print(
            f"Matched Unrestricted TimeLimit to Ours T_E2E from {a.match_ours_csv} "
            f"(n={len(match)})",
            flush=True,
        )

    rows = []
    for i, ref in enumerate(test, 1):
        if match:
            if ref.name not in match:
                print(f"[unr {i}/{len(test)}] {ref.name} SKIP no matched T", flush=True)
                continue
            B = match[ref.name]
        elif a.budget is not None:
            B = float(a.budget)
        else:
            B = float(BUDGETS[scale])
        print(
            f"[unr {i}/{len(test)}] {ref.name} Unrestricted T_lim={B:.1f}s ...",
            flush=True,
        )
        try:
            row = run_unrestricted_one(
                ref, seed=a.seed, threads=a.threads, budget=B
            )
            if match:
                row["matched_ours_T"] = B
            rows.append(row)
            print(
                f"  Unr obj={row['final_obj']:.4f} |g|_ref={row['gap_vs_ref']:.4f} "
                f"gap_mb={row['gap_mb']:.4f} T={row['time_e2e']:.1f}s",
                flush=True,
            )
        except Exception as exc:
            print(f"  Unr SKIP: {exc}", flush=True)

    unr = pd.DataFrame(rows)
    tag = "matched" if match else (f"B{int(a.budget)}" if a.budget is not None else scale)
    if only:
        # Avoid parallel --only jobs clobbering the same CSV.
        only_tag = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in only)
        tag = f"{tag}_{only_tag}"
    csv_path = out / f"unrestricted_test_{scale}_{tag}.csv"
    if len(unr):
        unr.to_csv(csv_path, index=False)
        print(f"Wrote {csv_path}", flush=True)
        print_unr_obj_table(unr, scale)
        # side-by-side vs matched Ours if available
        if a.match_ours_csv:
            ours = pd.read_csv(a.match_ours_csv)
            m = ours[["instance", "final_obj", "time_e2e"]].merge(
                unr[["instance", "final_obj", "time_e2e", "budget"]],
                on="instance",
                suffixes=("_ours", "_unr"),
            )
            print(f"\n=== Ours vs Unr @ matched T (SC_{scale}) ===")
            print(
                f"{'instance':<28} {'Ours':>14} {'Unr':>14} {'Δ(Unr-Ours)':>12} "
                f"{'T_ours':>8} {'T_lim':>8}"
            )
            for r in m.itertuples(index=False):
                d = float(r.final_obj_unr) - float(r.final_obj_ours)
                print(
                    f"{r.instance:<28} {float(r.final_obj_ours):14.4f} "
                    f"{float(r.final_obj_unr):14.4f} {d:12.4f} "
                    f"{float(r.time_e2e_ours):8.1f} {float(r.budget):8.1f}"
                )
            if len(m):
                dmean = (m.final_obj_unr - m.final_obj_ours).mean()
                print(
                    f"{'MEAN':<28} {m.final_obj_ours.mean():14.4f} "
                    f"{m.final_obj_unr.mean():14.4f} {dmean:12.4f} "
                    f"{m.time_e2e_ours.mean():8.1f} {m.budget.mean():8.1f}"
                )
    (out / f"unrestricted_meta_{scale}_{tag}.json").write_text(
        json.dumps(
            dict(
                scale=scale,
                budget=a.budget,
                only=only or None,
                match_ours_csv=a.match_ours_csv or None,
                seed=a.seed,
                threads=a.threads,
                gurobi=gurobi_version_str(),
                n=len(unr),
                csv=str(csv_path),
            ),
            indent=2,
        )
    )


def print_scale_table(ours: pd.DataFrame, unr: pd.DataFrame, scale: str) -> None:
    print(f"\n=== MILPBench SC_{scale} ===")
    print(
        f"{'instance':<28} "
        f"{'|g|_Ours':>10} {'|g|_Unr':>10} "
        f"{'MIP_Ours':>10} {'MIP_Unr':>10} "
        f"{'free%':>7} {'T_Ours':>8} {'T_Unr':>8}"
    )
    u_m = unr.set_index("instance") if len(unr) else None
    for r in ours.itertuples(index=False):
        ug_ref = ug_mip = ut = float("nan")
        if u_m is not None and r.instance in u_m.index:
            row = u_m.loc[r.instance]
            ug_ref = float(row["gap_vs_ref"]) if "gap_vs_ref" in unr.columns else float("nan")
            ug_mip = float(row["gap_mb"])
            ut = float(row["time_e2e"])
        g_ref = float(getattr(r, "gap_vs_ref", float("nan")))
        print(
            f"{r.instance:<28} "
            f"{g_ref:10.4f} {ug_ref:10.4f} "
            f"{r.gap_mb:10.4f} {ug_mip:10.4f} "
            f"{100*r.free_frac:6.1f}% {r.time_e2e:8.1f} {ut:8.1f}"
        )
    if len(ours):
        o_ref = float(ours["gap_vs_ref"].mean()) if "gap_vs_ref" in ours.columns else float("nan")
        u_ref = float(unr["gap_vs_ref"].mean()) if len(unr) and "gap_vs_ref" in unr.columns else float("nan")
        u_mip = float(unr["gap_mb"].mean()) if len(unr) else float("nan")
        u_t = float(unr["time_e2e"].mean()) if len(unr) else float("nan")
        print(
            f"{'MEAN':<28} "
            f"{o_ref:10.4f} {u_ref:10.4f} "
            f"{ours.gap_mb.mean():10.4f} {u_mip:10.4f} "
            f"{100*ours.free_frac.mean():6.1f}% "
            f"{ours.time_e2e.mean():8.1f} {u_t:8.1f}"
        )
    print("|g| signed: (f-f_ref)/|f_ref| for min (negative = better than ref);  MIP_* = Model.MIPGap")
    pub = PUBLISHED_GAP["Gurobi"][scale]
    print(f"Published Gurobi Gap Estimation (MILPBench Table): {pub}")


def cmd_check(a) -> None:
    root = Path(a.root)
    fam = _fam(a)
    summary = assert_official_counts(root, fam)
    print(f"Official splits OK ({fam}):", json.dumps(summary, indent=2))
    print("Gurobi version:", gurobi_version_str())
    for scale in SCALES:
        refs = discover_scale(root, scale, fam)
        train, test = train_test_split(refs)
        r = train[0]
        x_ref, gap_p = load_reference(r.pickle_path)
        sense, f_ref = objective_from_lp_text(r.lp_path, x_ref)
        print(
            f"[{fam}/{scale}] {r.name}: |x|={len(x_ref)} g_ref_MB={gap_p:.6f} "
            f"sense={sense} f_ref=cTx={f_ref:.6g}"
        )
        try:
            v = verify_reference_objective(r.lp_path, x_ref, check_feasible=False)
            print(f"  Gurobi cTx={v['f_ref']:.6g} (license OK)")
        except Exception as exc:
            print(f"  Gurobi unavailable: {exc}")
        print(f"  train={len(train)} test_idx={sorted(t.idx for t in test)}")


def cmd_train(a) -> None:
    fam = _fam(a)
    if not a.out_dir:
        a.out_dir = f"runs/train_{fam.lower()}"
    out = _ensure_dir(_resolve_out_dir(a))
    if out.resolve() == Path(default_out_dir(fam)).resolve():
        raise SystemExit("Use a separate --out-dir to preserve the frozen models.")
    scale = a.scale
    refs = discover_scale(a.root, scale, fam)
    train, _ = train_test_split(refs)
    print(
        f"TRAIN family={fam} scale={scale} n_train={len(train)} "
        f"out={out} τ_A={a.tau_a} lp_tl={a.lp_timelimit}",
        flush=True,
    )
    feat_df, meta = collect_train_rows(
        train,
        alpha=a.alpha,
        seed=a.seed,
        threads=a.threads,
        lp_timelimit=a.lp_timelimit,
        limit=a.limit,
        tau_a=a.tau_a,
        family=fam,
        bar_conv_tol=float(a.bar_conv_tol),
        lp_method=str(a.lp_method),
    )
    meta_path = out / f"train_meta_{scale}.json"
    meta_path.write_text(json.dumps(meta, indent=2, default=str))
    ok = [m for m in meta if m.get("status") == "ok"]
    if not ok or feat_df.empty:
        raise SystemExit(f"no successful train instances for {fam}/{scale}")
    feat_path = out / f"train_features_{scale}.parquet"
    feat_df.to_parquet(feat_path, index=False)
    model, cols = fit_gbdt(feat_df, seed=a.seed)
    bundle = dict(
        model=model,
        feature_cols=cols,
        scale=scale,
        family=fam,
        sense=family_sense(fam),
        rho=RHO_FROZEN,
        alpha=a.alpha,
        gbdt_params=GBDT_PARAMS,
        n_train_instances=len(ok),
        n_rows=len(feat_df),
        gurobi=gurobi_version_str(),
    )
    companion, nolp_cols = fit_gbdt(feat_df, seed=a.seed, feature_cols=NOLP_COLS)
    joblib.dump(dict(bundle, model=companion, feature_cols=nolp_cols, variant="nolp"),
                out / f"gbdt_{scale}_nolp.joblib")
    model_path = out / f"gbdt_{scale}.joblib"
    joblib.dump(bundle, model_path)
    print(f"Wrote {feat_path} ({len(feat_df)} rows)")
    print(f"Wrote {model_path} (train instances={len(ok)})")


def _rho_tag(rho: float) -> str:
    return f"rho{float(rho):g}".replace(".", "p")


def _free_tag(
    free_mode: str,
    rho: float,
    top_frac: float,
    *,
    rho_nolp: float | None = None,
) -> str:
    mode = str(free_mode).lower().strip()
    if mode in ("topk", "top-k", "top_k"):
        return f"topk{float(top_frac):g}".replace(".", "p")
    tag = _rho_tag(rho)
    if rho_nolp is not None and abs(float(rho_nolp) - float(rho)) > 1e-12:
        tag = f"{tag}_nolp{_rho_tag(rho_nolp).removeprefix('rho')}"
    return tag


def _ours_csv_name(
    scale: str,
    model_path: Path,
    rho: float,
    *,
    free_mode: str = "mass",
    top_frac: float = 0.48,
    lp_collapse_gate: bool = False,
    rho_nolp: float | None = None,
) -> str:
    stem = Path(model_path).stem
    tag = _free_tag(free_mode, rho, top_frac, rho_nolp=rho_nolp)
    gate = "_collapsegate" if lp_collapse_gate else ""
    if "teach" in stem:
        return f"ours_test_{scale}_teach_{tag}{gate}.csv"
    if "correction_gbdt" in stem:
        short = stem.replace("correction_gbdt_", "3fam_")
        return f"ours_test_{scale}_{short}_{tag}{gate}.csv"
    if stem.startswith("gbdt_easy") and scale != "easy":
        # gbdt_easy / gbdt_easy_nolp / gbdt_easy_invariant → frozeasy[_suffix]
        suffix = stem[len("gbdt_easy") :].lstrip("_")
        mid = f"frozeasy_{suffix}" if suffix else "frozeasy"
        return f"ours_test_{scale}_{mid}_{tag}{gate}.csv"
    return f"ours_test_{scale}_{tag}{gate}.csv"


def _parse_rhos(a) -> list[float]:
    raw = (getattr(a, "rhos", None) or "").strip()
    if raw:
        return [float(x) for x in raw.split(",") if x.strip()]
    return [float(a.rho)]


def print_obj_table(
    ours: pd.DataFrame,
    scale: str,
    *,
    free_mode: str,
    rho: float,
    top_frac: float,
    family: str = "SC",
) -> None:
    fam = normalize_family(family)
    sense = family_sense(fam)
    if str(free_mode).lower().startswith("top"):
        hdr = f"=== Obj {fam}_{scale} topk={top_frac:g} ({sense}) ==="
    else:
        hdr = f"=== Obj {fam}_{scale} mass ρ={rho:g} ({sense}) ==="
    print(f"\n{hdr}")
    print(f"{'instance':<28} {'f_ref':>12} {'Ours':>12} {'anchor':>12} {'|g|_Ours':>10} {'free%':>7} {'T':>8}")
    for r in ours.itertuples(index=False):
        print(
            f"{r.instance:<28} "
            f"{float(r.f_ref):12.4f} {float(r.final_obj):12.4f} {float(r.anchor_obj):12.4f} "
            f"{float(r.gap_vs_ref):10.4f} {100*float(r.free_frac):6.1f}% {float(r.time_e2e):8.1f}"
        )
    if len(ours):
        print(
            f"{'MEAN':<28} "
            f"{ours.f_ref.mean():12.4f} {ours.final_obj.mean():12.4f} {ours.anchor_obj.mean():12.4f} "
            f"{ours.gap_vs_ref.mean():10.4f} {100*ours.free_frac.mean():6.1f}% "
            f"{ours.time_e2e.mean():8.1f}"
        )


def cmd_test(a) -> None:
    fam = _fam(a)
    out = _ensure_dir(_resolve_out_dir(a))
    scale = a.scale
    model_path = Path(a.model) if a.model else out / f"gbdt_{scale}.joblib"
    if not model_path.is_file():
        raise SystemExit(f"missing model: {model_path} (run --mode train first)")
    bundle = joblib.load(model_path)
    model, cols = bundle["model"], bundle["feature_cols"]

    fallback_model = None
    fallback_cols = None
    fb_path = None
    if feature_cols_need_lp(cols):
        fb_path = resolve_fallback_nolp_model(
            model_path,
            explicit=str(getattr(a, "fallback_nolp_model", "") or ""),
            out_dir=out,
            scale=scale,
        )
        if fb_path is not None:
            fb = joblib.load(fb_path)
            fallback_model, fallback_cols = fb["model"], fb["feature_cols"]
            if feature_cols_need_lp(fallback_cols):
                raise SystemExit(
                    f"fallback model still needs LP features: {fb_path}"
                )
            print(
                f"LP-timeout fallback armed: {fb_path.name} "
                f"(n_features={len(fallback_cols)})",
                flush=True,
            )
            if bool(getattr(a, "lp_collapse_gate", False)):
                print(
                    f"LP-collapse gate ON: r_half>tau={float(a.half_tau):g} "
                    f"(eps={float(a.half_eps):g}) → NoLP companion",
                    flush=True,
                )
        else:
            print(
                "WARNING: primary model needs LP features but no No-LP fallback "
                "found (set --fallback-nolp-model); LP SolCount=0 will error"
                + (
                    "; --lp-collapse-gate also needs this companion"
                    if bool(getattr(a, "lp_collapse_gate", False))
                    else ""
                ),
                flush=True,
            )

    refs = discover_scale(a.root, scale, fam)
    _, test = train_test_split(refs)
    only = str(getattr(a, "only", "") or "").strip()
    if only:
        test = [r for r in test if only in r.name]
        if not test:
            raise SystemExit(f"--only={only!r} matched no test instances")
    if a.limit:
        test = test[: a.limit]

    free_mode = str(a.free_mode)
    top_frac = float(a.top_frac)
    rhos = _parse_rhos(a)
    rho_nolp_arg = getattr(a, "rho_nolp", None)
    # For topk, ρ sweep is irrelevant — run once.
    if free_mode.lower().startswith("top"):
        rhos = [float(a.rho)]
    skip_unr = bool(a.skip_unrestricted) or len(rhos) > 1
    if len(rhos) > 1 and not a.skip_unrestricted:
        print("note: --rhos sweep forces --skip-unrestricted", flush=True)

    for rho in rhos:
        rho_nolp = float(rho if rho_nolp_arg is None else rho_nolp_arg)
        label = (
            f"topk={top_frac:g}"
            if free_mode.lower().startswith("top")
            else (
                f"ρ_lp={rho:g}/ρ_nolp={rho_nolp:g}"
                if abs(rho_nolp - float(rho)) > 1e-12
                else f"ρ={rho:g}"
            )
        )
        print(
            f"\n===== test family={fam} scale={scale} {label} "
            f"free_mode={free_mode} model={model_path.name} =====",
            flush=True,
        )
        ours_rows, unr_rows = [], []
        for i, ref in enumerate(test, 1):
            print(f"[test {i}/{len(test)}] {ref.name} Ours {label} ...", flush=True)
            try:
                row = run_ours_one(
                    ref,
                    model=model,
                    cols=cols,
                    alpha=a.alpha,
                    rho=rho,
                    seed=a.seed,
                    threads=a.threads,
                    lp_timelimit=a.lp_timelimit,
                    tau_a=a.tau_a,
                    free_mode=free_mode,
                    top_frac=top_frac,
                    fallback_model=fallback_model,
                    fallback_cols=fallback_cols,
                    bar_conv_tol=float(a.bar_conv_tol),
                    lp_method=str(getattr(a, "lp_method", "auto")),
                    mip_gap=(
                        float(a.mip_gap)
                        if str(getattr(a, "mip_gap", "") or "").strip()
                        else None
                    ),
                    budget=float(a.budget) if a.budget is not None else None,
                    lp_collapse_gate=bool(getattr(a, "lp_collapse_gate", False)),
                    half_eps=float(getattr(a, "half_eps", 1e-6)),
                    half_tau=float(getattr(a, "half_tau", 0.5)),
                    rho_nolp=rho_nolp_arg,
                )
                ours_rows.append(row)
                print(
                    f"  Ours obj={row['final_obj']:.4f} |g|_ref={row['gap_vs_ref']:.4f} "
                    f"gap_mb={row['gap_mb']:.4f} free%={100*row['free_frac']:.1f} "
                    f"T={row['time_e2e']:.1f}s ρ={row.get('rho', rho):g} "
                    f"path={row.get('score_path', '?')}"
                    f"{' [lp_fallback]' if row.get('lp_fallback') else ''}"
                    f"{' [lp_collapse]' if row.get('lp_collapse') else ''}",
                    flush=True,
                )
            except Exception as exc:
                print(f"  Ours SKIP: {exc}", flush=True)

            if not skip_unr:
                print(f"[test {i}/{len(test)}] {ref.name} Unrestricted ...", flush=True)
                try:
                    urow = run_unrestricted_one(
                        ref,
                        seed=a.seed,
                        threads=a.threads,
                        budget=a.budget,
                    )
                    unr_rows.append(urow)
                    print(
                        f"  Unr  obj={urow['final_obj']:.4f} |g|_ref={urow['gap_vs_ref']:.4f} "
                        f"gap_mb={urow['gap_mb']:.4f} T={urow['time_e2e']:.1f}s",
                        flush=True,
                    )
                except Exception as exc:
                    print(f"  Unr SKIP: {exc}", flush=True)

        ours = pd.DataFrame(ours_rows)
        unr = pd.DataFrame(unr_rows)
        ours_csv = out / _ours_csv_name(
            scale,
            model_path,
            rho,
            free_mode=free_mode,
            top_frac=top_frac,
            lp_collapse_gate=bool(getattr(a, "lp_collapse_gate", False)),
            rho_nolp=rho_nolp if abs(rho_nolp - float(rho)) > 1e-12 else None,
        )
        if len(ours):
            ours.to_csv(ours_csv, index=False)
            print(f"Wrote {ours_csv}", flush=True)
        if len(unr):
            unr.to_csv(out / f"unrestricted_test_{scale}.csv", index=False)
        tag = _free_tag(
            free_mode,
            rho,
            top_frac,
            rho_nolp=rho_nolp if abs(rho_nolp - float(rho)) > 1e-12 else None,
        )
        if bool(getattr(a, "lp_collapse_gate", False)):
            tag = f"{tag}_collapsegate"
        meta_path = out / f"test_meta_{scale}_{tag}.json"
        meta_path.write_text(
            json.dumps(
                dict(
                    scale=scale,
                    free_mode=free_mode,
                    rho=rho,
                    rho_nolp=rho_nolp,
                    top_frac=top_frac,
                    alpha=a.alpha,
                    tau_a=a.tau_a,
                    budget=a.budget,
                    seed=a.seed,
                    threads=a.threads,
                    gurobi=gurobi_version_str(),
                    model=str(model_path),
                    fallback_nolp_model=str(fb_path) if fb_path else "",
                    lp_timelimit=a.lp_timelimit,
                    bar_conv_tol=float(a.bar_conv_tol),
                    lp_method=str(getattr(a, "lp_method", "auto")),
                    lp_collapse_gate=bool(getattr(a, "lp_collapse_gate", False)),
                    half_eps=float(getattr(a, "half_eps", 1e-6)),
                    half_tau=float(getattr(a, "half_tau", 0.5)),
                    family=fam,
                    skip_unrestricted=skip_unr,
                    n_ours=len(ours),
                    n_unrestricted=len(unr),
                    ours_csv=str(ours_csv),
                    n_lp_fallback=int(ours["lp_fallback"].sum())
                    if len(ours) and "lp_fallback" in ours.columns
                    else 0,
                    n_lp_collapse=int(ours["lp_collapse"].sum())
                    if len(ours) and "lp_collapse" in ours.columns
                    else 0,
                ),
                indent=2,
            )
        )
        if not test or len(ours) != len(test) or (not skip_unr and len(unr) != len(test)):
            raise SystemExit("Incomplete MILPBench test. Check skipped instances and solver access.")
        if len(ours):
            print_obj_table(
                ours,
                scale,
                free_mode=free_mode,
                rho=rho,
                top_frac=top_frac,
                family=fam,
            )
            if len(unr):
                print_scale_table(ours, unr, scale)


def cmd_smoke(a) -> None:
    """Tiny end-to-end on easy: 1 train → model → 1 test Ours + Unrestricted."""
    fam = _fam(a)
    out = _ensure_dir(_resolve_out_dir(a) if not str(a.out_dir or "").strip()
                      else Path(a.out_dir))
    # Override budgets for smoke via env-style monkeypatch of module dict
    import milpbench_io as mio

    old = dict(mio.BUDGETS)
    mio.BUDGETS.update(easy=min(30.0, old["easy"]))
    try:
        refs = discover_scale(a.root, "easy", fam)
        train, test = train_test_split(refs)
        feat_df, meta = collect_train_rows(
            train[:1],
            alpha=a.alpha,
            seed=a.seed,
            threads=a.threads,
            lp_timelimit=min(a.lp_timelimit, 10.0),
            tau_a=min(float(a.tau_a), 15.0),
            family=fam,
            bar_conv_tol=float(a.bar_conv_tol),
            lp_method=str(a.lp_method),
        )
        if feat_df.empty:
            raise SystemExit(f"smoke train failed: {meta}")
        model, cols = fit_gbdt(feat_df, seed=a.seed)
        joblib.dump(
            dict(
                model=model,
                feature_cols=cols,
                scale="easy",
                family=fam,
                rho=RHO_FROZEN,
            ),
            out / "gbdt_easy_smoke.joblib",
        )
        row = run_ours_one(
            test[0],
            model=model,
            cols=cols,
            alpha=a.alpha,
            rho=a.rho,
            seed=a.seed,
            threads=a.threads,
            lp_timelimit=min(a.lp_timelimit, 10.0),
            tau_a=min(float(a.tau_a), 15.0),
            free_mode=getattr(a, "free_mode", "mass"),
            top_frac=float(getattr(a, "top_frac", 0.48)),
            bar_conv_tol=float(a.bar_conv_tol),
            lp_method=str(a.lp_method),
            mip_gap=(
                float(a.mip_gap)
                if str(getattr(a, "mip_gap", "") or "").strip()
                else None
            ),
            budget=float(a.budget) if a.budget is not None else None,
        )
        urow = run_unrestricted_one(
            test[0], seed=a.seed, threads=a.threads, budget=a.budget
        )
        print(json.dumps(dict(ours=_jsonable(row), unrestricted=_jsonable(urow)), indent=2))
        pd.DataFrame([row]).to_csv(out / "smoke_ours.csv", index=False)
        pd.DataFrame([urow]).to_csv(out / "smoke_unrestricted.csv", index=False)
    finally:
        mio.BUDGETS.clear()
        mio.BUDGETS.update(old)


def main():
    p = argparse.ArgumentParser(
        description="MILPBench SC/IS/MVC all-Gurobi protocol"
    )
    p.add_argument(
        "--mode",
        choices=("check", "train", "test", "smoke", "teach", "unr"),
        required=True,
    )
    p.add_argument("--root", default="MILPBench")
    p.add_argument(
        "--family",
        default="SC",
        choices=("SC", "IS", "MVC", "sc", "is", "mvc", "MIS", "mis"),
        help="MILPBench family: SC (set cover), IS (independent set), MVC",
    )
    p.add_argument(
        "--out-dir",
        default="",
        help="output dir (default: figs/milpbench_{family})",
    )
    p.add_argument("--scale", choices=SCALES, default="easy")
    p.add_argument("--alpha", type=float, default=ALPHA_ANCHOR)
    p.add_argument(
        "--tau-a",
        type=float,
        default=60.0,
        help="fixed anchor time in seconds (default 60; overrides tau_A=alpha*B)",
    )
    p.add_argument(
        "--budget",
        type=float,
        default=None,
        help="override e2e TimeLimit B for Ours and Unrestricted "
        "(default: easy=600, medium=2000, hard=4000)",
    )
    p.add_argument(
        "--match-ours-csv",
        default="",
        help="for --mode unr: set each Unr TimeLimit to that row's time_e2e",
    )
    p.add_argument("--rho", type=float, default=0.96)
    p.add_argument(
        "--rho-nolp",
        type=float,
        default=None,
        help="mass ρ for NoLP score paths (nolp_collapse / nolp_timeout / "
        "nolp_primary); default=same as --rho. Protocol: --rho 0.96 "
        "--rho-nolp 0.825 with --lp-collapse-gate",
    )
    p.add_argument(
        "--rhos",
        default="",
        help="comma-separated ρ sweep on LP-aware path, e.g. 0.5,0.75,0.875 "
        "(Ours only; skips Unrestricted; --rho-nolp stays fixed)",
    )
    p.add_argument(
        "--free-mode",
        choices=("mass", "topk"),
        default="mass",
        help="free-set rule: mass=pick_by_mass(ρ); topk=top floor(top_frac*n) by score "
        "(MILPBench SC recommended after LP-fix)",
    )
    p.add_argument(
        "--top-frac",
        type=float,
        default=0.48,
        help="with --free-mode topk: free fraction of variables (default 0.48)",
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument(
        "--lp-timelimit",
        type=float,
        default=120.0,
        help="root LP TimeLimit seconds (default 120)",
    )
    p.add_argument(
        "--bar-conv-tol",
        type=float,
        default=1e-3,
        help="Gurobi BarConvTol for Barrier root LP (default 1e-3; ignored for PDHG)",
    )
    p.add_argument(
        "--lp-method",
        default="auto",
        choices=("auto", "barrier", "pdhg", "none"),
        help="root LP: auto=barrier except Hard→pdhg; none skips LP (No-LP path)",
    )
    p.add_argument(
        "--only",
        default="",
        help="substring filter on instance name (e.g. instance_13)",
    )
    p.add_argument("--limit", type=int, default=0, help="limit train/test instances")
    p.add_argument("--model", default="", help="override gbdt joblib path")
    p.add_argument(
        "--fallback-nolp-model",
        default="",
        help="No-LP companion model used when root LP is unusable "
        "(default: auto-discover gbdt_*_nolp.joblib beside --model); "
        "also required for --lp-collapse-gate",
    )
    p.add_argument(
        "--lp-collapse-gate",
        action="store_true",
        help="NEW: if exact-half ratio r_half > --half-tau, score with NoLP "
        "companion (instance-level). Default OFF = legacy path (rollback).",
    )
    p.add_argument(
        "--half-eps",
        type=float,
        default=1e-6,
        help="exact-half tolerance for |x_lp-0.5| (default 1e-6; not 0.05)",
    )
    p.add_argument(
        "--half-tau",
        type=float,
        default=0.5,
        help="collapse gate threshold on r_half (default 0.5; prior fixed)",
    )
    p.add_argument("--skip-unrestricted", action="store_true")
    p.add_argument(
        "--mip-gap",
        default="",
        help="Gurobi MIPGap for restricted reopt (e.g. 1e-3); "
        "empty=leave Gurobi default 1e-4. Teacher uses --teach-mipgap.",
    )
    p.add_argument(
        "--teach-mipgap",
        type=float,
        default=0.005,
        help="teacher stop: Model.MIPGap <= this (default 0.005)",
    )
    p.add_argument(
        "--teach-tmax",
        type=float,
        default=1200.0,
        help="teacher stop: TimeLimit seconds (default 1200)",
    )
    p.add_argument(
        "--fresh",
        action="store_true",
        help="for --mode teach: ignore existing teach pickles and re-solve",
    )
    a = p.parse_args()

    if a.mode == "check":
        cmd_check(a)
    elif a.mode == "train":
        cmd_train(a)
    elif a.mode == "test":
        cmd_test(a)
    elif a.mode == "smoke":
        cmd_smoke(a)
    elif a.mode == "teach":
        cmd_teach(a)
    elif a.mode == "unr":
        cmd_unrestricted(a)


if __name__ == "__main__":
    main()
