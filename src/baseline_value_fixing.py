#!/usr/bin/env python3
"""
baseline_value_fixing.py — GBDT Value-Fixing @ matched free count and E2E budget

Controlled comparison: same 23-D features, same GBDT, same k_j free vars,
same solver — only the learning target differs (x_i^{*,A} vs i ∈ D_min).

Per instance j (ours @ mass τ=0.875):
  k_j = |S_ours^{(j)}| from e2e_gbdt_mass CSV
  B_j = T_E2E,ours^{(j)}

Value-Fixing:
  q_i = P(x_i^{*,A}=1 | s_i);  x_hat_i = 1[q_i ≥ 0.5];  c_i = max(q_i, 1-q_i)
  S_VF = k_j vars with lowest c_i (most uncertain) stay free
  Fix other vars to x_hat_i (not anchor)

Matched budget (VF pays anchor + LP + predict + setup + solve):
  T_solve ≤ max(ε, B_j − T_anchor − T_lp − T_predict − T_setup)

Infeasible / no incumbent → fallback to anchor x^A (report all runs).

Usage:
    # 1) Train value GBDT
    python correction_gbdt.py \\
      --train-parquet data/correction_features_train_merged.parquet \\
      --eval-parquet data/correction_features_gold_dev_merged.parquet \\
      --derive-label xstar_a \\
      --groups static_lp_anchor --save-group static_lp_anchor \\
      --out-model models/correction_gbdt_value.joblib \\
      --out-json figs/correction_gbdt_value_dump.json

    # 2) Run baseline
    python baseline_value_fixing.py --mass-frac 0.875 --workers 4 \\
      --value-model models/correction_gbdt_value.joblib \\
      --feat-parquet data/correction_features_gold_dev_merged.parquet \\
      --out-csv figs/baseline_value_fixing.csv \\
      --out-summary-csv figs/baseline_value_fixing_summary.csv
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
    integer_core_vars,
    pick_least_confident,
    reopen_with_fixed_values,
    xstar_a_value,
)
from e2e_reopen import load_gbdt_bundle, score_gbdt_from_feats  # noqa: E402
from hard_eval_common import load_fref_map, load_ours_rows, resolve_fstar  # noqa: E402
from oracle_actionability import (  # noqa: E402
    _strip_t,
    intervention_effort,
    mean_effort_rank,
    resolve_universe_mode,
    solve_once,
)
from resolvability_audit import lp_rounding  # noqa: E402

MASS_CSV = {
    "setcover": "figs/e2e_gbdt_mass_setcover.csv",
    "auction": "figs/e2e_gbdt_mass_auction.csv",
    "facility": "figs/e2e_gbdt_mass_facility.csv",
}
ANCHOR_TAU = 0.5
MIN_SOLVE_BUDGET = 0.05


def load_method_rows(
    mass_frac: float,
    families: list[str],
    ours_csv: str = "",
) -> pd.DataFrame:
    if ours_csv:
        df = load_ours_rows(ours_csv, mass_frac)
        if families:
            df = df[df.family.isin(families)].copy()
        return df.reset_index(drop=True)
    parts = []
    for fam in families:
        parts.append(load_ours_rows(MASS_CSV[fam], mass_frac))
    return pd.concat(parts, ignore_index=True).sort_values(
        ["family", "idx", "seed"]
    ).reset_index(drop=True)


def score_value_gbdt(
    feat_rows: pd.DataFrame,
    bundle: dict,
    core_keys: list[str],
) -> tuple[pd.Series, pd.Series, pd.Series, float]:
    """Returns q_i, x_hat_i, confidence c_i, predict wall time."""
    cols = bundle["feature_cols"]
    model = bundle["model"]
    t0 = time.perf_counter()
    proba = model.predict_proba(feat_rows[cols].to_numpy())
    t_pred = time.perf_counter() - t0

    key_q = pd.Series(proba[:, 1], index=feat_rows["var_key"].astype(str).to_numpy())
    q_out: dict[str, float] = {}
    for n in core_keys:
        vk = _strip_t(n)
        if vk in key_q.index:
            val = key_q.loc[vk]
            q_out[n] = float(val.iloc[0] if isinstance(val, pd.Series) else val)
        elif n in key_q.index:
            val = key_q.loc[n]
            q_out[n] = float(val.iloc[0] if isinstance(val, pd.Series) else val)
        else:
            q_out[n] = 0.5

    q = pd.Series(q_out, dtype=float)
    x_hat = (q >= 0.5).astype(int)
    conf = np.maximum(q.to_numpy(), 1.0 - q.to_numpy())
    return q, x_hat, pd.Series(conf, index=q.index, dtype=float), t_pred


def ground_truth_xstar_a(
    feat_rows: pd.DataFrame,
    core_keys: list[str],
) -> pd.Series:
    """Offline eval: x_i^{*,A} from in_D_min + x_anchor (same as training label)."""
    key_to_row = feat_rows.set_index(feat_rows["var_key"].astype(str))
    out: dict[str, int] = {}
    for n in core_keys:
        vk = _strip_t(n)
        row = None
        if vk in key_to_row.index:
            row = key_to_row.loc[vk]
            if isinstance(row, pd.DataFrame):
                row = row.iloc[0]
        elif n in key_to_row.index:
            row = key_to_row.loc[n]
            if isinstance(row, pd.DataFrame):
                row = row.iloc[0]
        if row is None:
            out[n] = 0
            continue
        out[n] = xstar_a_value(int(row["in_D_min"]), float(row["x_anchor"]))
    return pd.Series(out, dtype=int)


def solve_with_fallback(
    family: str,
    idx: int,
    size: str,
    seed: int,
    backend: str,
    core_keys: list[str],
    x_anchor: dict[str, float],
    free: set[str],
    fix_values: dict[str, float],
    solve_budget: float,
    f_star: float,
    sense: str,
    gap_anchor: float,
    anchor_obj: float,
) -> dict:
    """Solve reduced MIP; on infeasible / no incumbent return anchor fallback."""
    t0 = time.perf_counter()
    r = reopen_with_fixed_values(
        family, idx, size, seed, solve_budget, backend,
        core_keys, x_anchor, free, fix_values,
    )
    wall_total = float(r.get("wall_total", r["time"]))
    wall_setup = wall_total - float(r.get("wall_opt", r.get("time", 0.0)))
    if wall_setup < 0:
        wall_setup = 0.0
    wall_solve = wall_total - wall_setup

    status = str(r["status"])
    primal_raw = r.get("primal")
    nsols = 0
    try:
        nsols = len(r.get("sol") or {})
    except Exception:
        nsols = 0

    # SCIP returns ~1e20 primal when no feasible solution exists.
    sentinel = (
        primal_raw is None
        or (isinstance(primal_raw, (int, float)) and float(primal_raw) >= 1e19)
    )
    has_incumbent = (
        status not in ("infeasible",)
        and not sentinel
        and (nsols > 0 or (primal_raw is not None and float(primal_raw) < 1e19))
    )

    fallback = False
    if status == "infeasible" or not has_incumbent:
        fallback = True
        gap = float(gap_anchor)
        obj = float(anchor_obj)
        final_status = "fallback_anchor"
    else:
        obj = float(primal_raw)
        gap = quality_gap(obj, f_star, sense)

    t_e2e_component = wall_total  # caller adds anchor + lp + predict

    return dict(
        reduced_status=status,
        has_incumbent=bool(has_incumbent),
        fallback_anchor=fallback,
        gap=float(gap) if gap == gap else float("nan"),
        primal=obj,
        time_setup=wall_setup,
        time_solve=wall_solve,
        time_reduced=wall_total,
        nnodes=int(r.get("nnodes", 0)),
        t_e2e_component=t_e2e_component,
    )


def _worker(payload: tuple) -> dict | None:
    (
        family, size, idx, seed,
        t_e2e_method, gap_method, gap_anchor,
        n_free_method, free_frac_method, mass_frac,
        fstar_timelimit, backend, anchor_tau,
        value_model_path, feat_parquet, labels_path, fref_parquet,
    ) = payload
    tag = f"{family}/{size}/{idx:04d}/seed{seed}"

    labels = pd.read_parquet(labels_path) if os.path.isfile(labels_path) else pd.DataFrame()
    feat_table = pd.read_parquet(feat_parquet)
    bundle = load_gbdt_bundle(value_model_path)
    if bundle is None:
        raise RuntimeError("missing value GBDT model")

    fref_map = load_fref_map(fref_parquet) if fref_parquet else {}
    base = resolve_fstar(
        family, size, int(idx), int(seed), backend, fstar_timelimit, fref_map,
    )
    if base is None:
        print(f"[skip] {tag} no reference objective", flush=True)
        return None

    anc = solve_once(family, int(idx), size, int(seed), float(anchor_tau), backend)
    if not anc.get("sol") or anc.get("primal") is None:
        print(f"[skip] {tag} no anchor", flush=True)
        return None

    f_star = float(base["primal"])
    sense = str(base.get("sense") or "minimize")
    xA = anc["sol"]
    anchor_obj = float(anc["primal"])
    t_anchor = float(anc.get("wall_total", anc["time"]))

    effort = mean_effort_rank(labels, family, size, int(idx))
    univ = resolve_universe_mode(family, "auto")
    eff_core, n_core, univ = intervention_effort(
        effort if len(effort) else pd.Series(0.0, index=list(xA.keys())),
        list(xA.keys()),
        list(anc.get("binary_vars") or []),
        univ,
    )
    core_keys = list(eff_core.index)
    int_core = integer_core_vars(core_keys, list(base.get("binary_vars") or []))
    score_universe = int_core if univ == "binary" else core_keys
    n_integer = len(score_universe)

    t_lp0 = time.perf_counter()
    x_lp, _, _ = lp_rounding(family, int(idx), size, backend, 600.0)
    t_lp = time.perf_counter() - t_lp0
    _ = x_lp  # LP paid; features from parquet

    feat_rows = feat_table[
        (feat_table.family == family)
        & (feat_table["size"] == size)
        & (feat_table.idx == int(idx))
        & (feat_table.seed == int(seed))
    ].copy()
    if len(feat_rows) == 0:
        print(f"[skip] {tag} no feat rows", flush=True)
        return None

    q, x_hat, conf, t_predict = score_value_gbdt(feat_rows, bundle, score_universe)
    y_true = (ground_truth_xstar_a(feat_rows, score_universe)
              if "in_D_min" in feat_rows else pd.Series(dtype=float))

    k_j = max(1, min(int(n_free_method), n_integer))
    free_list = pick_least_confident(conf, k_j)
    free = set(free_list)
    fixed = [n for n in score_universe if n not in free]

    fix_values = {n: float(x_hat[n]) for n in fixed}
    value_accuracy = float((x_hat == y_true).mean()) if len(y_true) else float("nan")
    if fixed and len(y_true):
        fixed_acc = float((x_hat[fixed] == y_true[fixed]).mean())
    else:
        fixed_acc = float("nan")

    B_j = float(t_e2e_method)
    t_pred_total = t_lp + t_predict
    # First pass: budget before setup (setup carved inside solve_once path)
    solve_budget0 = max(MIN_SOLVE_BUDGET, B_j - t_anchor - t_pred_total)

    sol_out = solve_with_fallback(
        family, int(idx), size, int(seed), backend,
        score_universe, xA, free, fix_values, solve_budget0,
        f_star, sense, float(gap_anchor), anchor_obj,
    )

    t_e2e_vf = t_anchor + t_pred_total + sol_out["time_reduced"]
    free_frac = len(free) / n_integer if n_integer else 0.0

    print(
        f"[{tag}] k={k_j}/{n_integer} val_acc={value_accuracy:.3f} "
        f"fixed_acc={fixed_acc:.3f} gap_method={gap_method:.4f} "
        f"gap_VF={sol_out['gap']:.4f} status={sol_out['reduced_status']} "
        f"fallback={sol_out['fallback_anchor']} T_e2e={t_e2e_vf:.3f}s "
        f"(B={B_j:.3f})",
        flush=True,
    )

    return dict(
        family=family,
        size=size,
        idx=int(idx),
        seed=int(seed),
        condition="value_fixing",
        mass_frac=float(mass_frac),
        n_integer=int(n_integer),
        n_free=int(len(free)),
        free_frac=float(free_frac),
        n_free_method=int(n_free_method),
        free_frac_method=float(free_frac_method),
        value_accuracy=value_accuracy,
        fixed_value_accuracy=fixed_acc,
        reduced_status=str(sol_out["reduced_status"]),
        has_incumbent=bool(sol_out["has_incumbent"]),
        fallback_anchor=bool(sol_out["fallback_anchor"]),
        gap_method=float(gap_method),
        gap_anchor=float(gap_anchor),
        gap=float(sol_out["gap"]),
        recovery_vs_anchor=float(gap_anchor) - float(sol_out["gap"]),
        t_e2e_method=B_j,
        time_anchor=t_anchor,
        time_state=t_lp,
        time_predict=t_predict,
        time_setup=sol_out["time_setup"],
        time_solve=sol_out["time_solve"],
        time_reduced=sol_out["time_reduced"],
        time_e2e=t_e2e_vf,
        nnodes=int(sol_out["nnodes"]),
        f_star=f_star,
        sense=sense,
    )


def build_summary(df: pd.DataFrame) -> pd.DataFrame:
    if len(df) == 0:
        return df
    df = df.copy()
    df["method_better"] = df["gap_method"] < df["gap"] - 1e-12
    df["vf_better"] = df["gap"] < df["gap_method"] - 1e-12
    df["method_opt"] = df["gap_method"] <= 1e-9
    df["vf_opt"] = df["gap"] <= 1e-9
    return (
        df.groupby(["family"], as_index=False)
        .agg(
            n=("gap", "count"),
            gap_method_med=("gap_method", "median"),
            gap_vf_med=("gap", "median"),
            gap_anchor_med=("gap_anchor", "median"),
            t_e2e_method_med=("t_e2e_method", "median"),
            time_e2e_med=("time_e2e", "median"),
            value_accuracy_med=("value_accuracy", "median"),
            fixed_value_accuracy_med=("fixed_value_accuracy", "median"),
            frac_fallback=("fallback_anchor", "mean"),
            frac_has_incumbent=("has_incumbent", "mean"),
            frac_reduced_feasible=(
                "reduced_status",
                lambda s: float((s != "infeasible").mean()),
            ),
            frac_method_better=("method_better", "mean"),
            frac_vf_better=("vf_better", "mean"),
            n_free_med=("n_free", "median"),
            free_frac_med=("free_frac", "median"),
        )
        .sort_values("family")
    )


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--mass-frac", type=float, default=0.875)
    p.add_argument("--families", default="setcover,auction,facility")
    p.add_argument("--value-model", default="models/correction_gbdt_value.joblib")
    p.add_argument(
        "--feat-parquet",
        default="data/correction_features_gold_dev_merged.parquet",
    )
    p.add_argument("--labels-map", default="")
    p.add_argument("--backend", default="ecole")
    p.add_argument("--fstar-timelimit", type=float, default=3600.0)
    p.add_argument("--fref-parquet", default="")
    p.add_argument("--ours-csv", default="")
    p.add_argument("--anchor-tau", type=float, default=ANCHOR_TAU)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--out-csv", default="figs/baseline_value_fixing.csv")
    p.add_argument(
        "--out-summary-csv",
        default="figs/baseline_value_fixing_summary.csv",
    )
    a = p.parse_args()

    from correction_common import default_labels_map, parse_labels_map  # noqa: WPS433

    families = [x.strip() for x in a.families.split(",") if x.strip()]
    lmap = parse_labels_map(a.labels_map) or default_labels_map()
    method = load_method_rows(a.mass_frac, families, ours_csv=a.ours_csv)
    keys = method.groupby(["family", "size", "idx", "seed"], as_index=False).first()

    print(
        f"Value-Fixing baseline | mass_τ={a.mass_frac} | "
        f"n_inst_seed={len(keys)} | model={a.value_model} | workers={a.workers}",
        flush=True,
    )

    payloads = []
    for r in keys.itertuples(index=False):
        lp = lmap.get(str(r.family), "gold_out/var_labels.parquet")
        payloads.append((
            str(r.family), str(r.size), int(r.idx), int(r.seed),
            float(r.time_e2e), float(r.gap), float(r.gap_anchor),
            int(r.n_free), float(r.free_frac), float(r.mass_frac),
            float(a.fstar_timelimit), a.backend, float(a.anchor_tau),
            a.value_model, a.feat_parquet, lp, a.fref_parquet,
        ))
    if a.limit:
        payloads = payloads[: a.limit]

    rows: list[dict] = []
    if a.workers <= 1:
        for pl in payloads:
            out = _worker(pl)
            if out:
                rows.append(out)
    else:
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            futs = [ex.submit(_worker, pl) for pl in payloads]
            for fut in as_completed(futs):
                out = fut.result()
                if out:
                    rows.append(out)

    df = pd.DataFrame(rows)
    summ = build_summary(df)

    os.makedirs(os.path.dirname(a.out_csv) or ".", exist_ok=True)
    df.to_csv(a.out_csv, index=False)
    summ.to_csv(a.out_summary_csv, index=False)

    print(f"\nWrote detail  → {a.out_csv} ({len(df)} rows)")
    print(f"Wrote summary → {a.out_summary_csv}")
    if len(summ):
        print("\n======== Value-Fixing summary ========")
        cols = [
            "family", "gap_method_med", "gap_vf_med", "gap_anchor_med",
            "value_accuracy_med", "fixed_value_accuracy_med",
            "frac_fallback", "frac_reduced_feasible", "frac_method_better",
            "time_e2e_med", "t_e2e_method_med",
        ]
        print(summ[cols].to_string(index=False))


if __name__ == "__main__":
    main()
