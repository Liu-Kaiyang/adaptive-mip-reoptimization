#!/usr/bin/env python3
"""
MILPBench SC features: Static + LP + Anchor (Gurobi).

Default (scalable freeze):
  - Drop PageRank (O(|V|+|E|) iterative; heavy at 2M vars).
  - Keep nbr_obj_mean (one pass over constraint matrix).
  - Same semantics as three-family SC Static+LP+Anchor otherwise.
  - fam_* indicators fixed to SetCover for API compatibility.

Optional include_pagerank=True: emit three-family-compatible `pagerank`
for cross-domain transfer of models/correction_gbdt_*.joblib (easy/medium OK;
hard may be slow).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parent

import gurobipy as gp  # noqa: E402

from milpbench_gurobi import read_lp, root_lp_state  # noqa: E402

# Frozen scalable feature set for MILPBench SC (no PageRank).
STATIC_COLS = [
    "obj_norm",
    "degree",
    "deg_cent",
    "frac_eq",
    "frac_leq",
    "frac_geq",
    "bound_width_norm",
    "vartype_code",
    "nbr_obj_mean",
    "n_vars",
    "n_cons",
    "fam_setcover",
    "fam_auction",
    "fam_facility",
]
LP_COLS = [
    "x_lp",
    "lp_fractionality",
    "lp_confidence",
    "lp_reduced_cost",
    "lp_at_lb",
    "lp_at_ub",
]
ANCHOR_COLS = ["x_anchor", "anchor_lp_absdiff"]
FEATURE_COLS = STATIC_COLS + LP_COLS + ANCHOR_COLS

# Instance-constant on a single LP (no within-instance ranking signal).
# On SC freeze Easy→Medium they jump 40k→200k and can OOD-route GBDT splits.
SIZE_COLS = ["n_vars", "n_cons"]
FAM_COLS = ["fam_setcover", "fam_auction", "fam_facility"]
INSTANCE_CONSTANT_COLS = SIZE_COLS + FAM_COLS

# Per-instance percentile ranks in [0, 1] (average ties).
LP_RANK_SPECS: list[tuple[str, str]] = [
    ("x_lp", "r_x_lp"),
    ("lp_fractionality", "r_lp_fractionality"),
    ("anchor_lp_absdiff", "r_anchor_lp_absdiff"),
]
LP_RANK_COLS = [dst for _, dst in LP_RANK_SPECS]

# Variable-local / relative static (drop instance-size + family one-hots).
STATIC_LOCAL_COLS = [c for c in STATIC_COLS if c not in INSTANCE_CONSTANT_COLS]

# Columns that require a usable root-LP solution (SolCount > 0).
LP_DEPENDENT_COLS = list(LP_COLS) + ["anchor_lp_absdiff"] + list(LP_RANK_COLS)
NOLP_COLS = list(STATIC_COLS) + ["x_anchor"]


def exact_half_ratio(x_lp, *, eps: float = 1e-6) -> float:
    """
    Fraction of coordinates with |x_lp - 0.5| <= eps (exact-half collapse rate).

    Use a tiny numerical eps (1e-6 / 1e-8), NOT 0.05: Medium Barrier states are
    often near-half with micro-offsets that LP-aware GBDT still uses.
    """
    xs = np.asarray(x_lp, dtype=float).ravel()
    if xs.size == 0:
        return float("nan")
    return float(np.mean(np.abs(xs - 0.5) <= float(eps)))


def feature_cols_need_lp(cols: list[str] | None) -> bool:
    """True if scoring uses any LP / ΔLP / LP-rank feature."""
    if not cols:
        return False
    dep = set(LP_DEPENDENT_COLS)
    return any(c in dep for c in cols)


def feature_cols_for_variant(variant: str) -> list[str]:
    """
    Scale-transfer ablations (train on Easy, freeze to Medium/Hard):

      nolp     — clean No-LP baseline (static + x_anchor only)
      rawlp    — current FEATURE_COLS (raw LP absolute)
      ranklp   — static + x_anchor + LP percentiles (no raw LP)
      rawrank  — raw LP + LP percentiles
      invariant— STATIC_LOCAL + x_anchor + LP percentiles (no size/fam, no raw LP)
    """
    v = str(variant).lower().strip().replace("-", "").replace("_", "")
    aliases = {
        "nolp": "nolp",
        "nolf": "nolp",
        "rawlp": "rawlp",
        "raw": "rawlp",
        "ranklp": "ranklp",
        "rank": "ranklp",
        "rawrank": "rawrank",
        "rawlpprank": "rawrank",
        "invariant": "invariant",
        "inv": "invariant",
    }
    key = aliases.get(v, v)
    if key == "nolp":
        return list(STATIC_COLS) + ["x_anchor"]
    if key == "rawlp":
        return list(FEATURE_COLS)
    if key == "ranklp":
        return list(STATIC_COLS) + ["x_anchor"] + list(LP_RANK_COLS)
    if key == "rawrank":
        return list(FEATURE_COLS) + list(LP_RANK_COLS)
    if key == "invariant":
        return list(STATIC_LOCAL_COLS) + ["x_anchor"] + list(LP_RANK_COLS)
    raise ValueError(
        f"unknown feature variant={variant!r}; "
        "use nolp|rawlp|ranklp|rawrank|invariant"
    )


VARIANT_NAMES = ("nolp", "rawlp", "ranklp", "rawrank", "invariant")


def add_lp_rank_features(
    df: pd.DataFrame,
    *,
    group_col: str | None = "instance",
) -> pd.DataFrame:
    """
    Add instance-relative percentile ranks for LP / ΔLP columns.
    If group_col is missing or None, treat the whole frame as one instance.
    """
    out = df.copy()
    specs = [(s, d) for s, d in LP_RANK_SPECS if s in out.columns]
    if not specs:
        return out

    def _apply(idx: pd.Index, block: pd.DataFrame) -> None:
        for src, dst in specs:
            out.loc[idx, dst] = block[src].rank(method="average", pct=True).to_numpy()

    if group_col and group_col in out.columns:
        for _, g in out.groupby(group_col, sort=False):
            _apply(g.index, g)
    else:
        _apply(out.index, out)
    return out


# Three-family static order (for transfer scoring).
STATIC_COLS_3FAM = [
    "obj_norm",
    "degree",
    "deg_cent",
    "frac_eq",
    "frac_leq",
    "frac_geq",
    "bound_width_norm",
    "vartype_code",
    "pagerank",
    "nbr_obj_mean",
    "n_vars",
    "n_cons",
    "fam_setcover",
    "fam_auction",
    "fam_facility",
]


def _pagerank_bipartite_idx(
    var_nbrs: list[list[int]],
    cons_nbrs: list[list[int]],
    *,
    damping: float = 0.85,
    iters: int = 40,
) -> np.ndarray:
    """
    Bipartite PageRank on var–constraint graph (same recipe as static_features).
    Returns length-n_vars scores for variable nodes only.
    """
    nv = len(var_nbrs)
    nc = len(cons_nbrs)
    n = nv + nc
    if n == 0:
        return np.zeros(0, dtype=float)
    outdeg = np.empty(n, dtype=float)
    for i in range(nv):
        outdeg[i] = max(len(var_nbrs[i]), 1)
    for j in range(nc):
        outdeg[nv + j] = max(len(cons_nbrs[j]), 1)
    pr = np.full(n, 1.0 / n)
    teleport = (1.0 - damping) / n
    for _ in range(iters):
        nxt = np.full(n, teleport)
        for i in range(nv):
            share = damping * pr[i] / outdeg[i]
            for cj in var_nbrs[i]:
                nxt[nv + cj] += share
        for j in range(nc):
            share = damping * pr[nv + j] / outdeg[nv + j]
            for vi in cons_nbrs[j]:
                nxt[vi] += share
        pr = nxt
    return pr[:nv].astype(float)


def extract_static_gurobi(
    lp_path: Path | str,
    *,
    include_pagerank: bool = False,
) -> pd.DataFrame:
    """Search-free structural features from a Gurobi-readable .lp."""
    m = read_lp(lp_path)
    vars_ = m.getVars()
    cons = m.getConstrs()
    n_vars = len(vars_)
    n_cons = len(cons)
    names = [v.VarName for v in vars_]
    name_to_i = {n: i for i, n in enumerate(names)}

    objs = np.array([float(v.Obj) for v in vars_], dtype=float)
    abs_objs = np.abs(objs)
    obj_scale = float(abs_objs.max()) if abs_objs.max() > 0 else 1.0
    obj_norm = objs / obj_scale

    INF = 1e20
    lbs = np.array([float(v.LB) for v in vars_])
    ubs = np.array([float(v.UB) for v in vars_])
    widths = ubs - lbs
    widths = np.where(np.isfinite(widths) & (np.abs(widths) < INF / 2), widths, np.nan)
    w_med = np.nanmedian(widths) if np.any(np.isfinite(widths)) else 1.0
    if not np.isfinite(w_med) or w_med <= 0:
        w_med = 1.0
    width_norm = np.where(np.isfinite(widths), widths / w_med, -1.0)

    type_codes = np.zeros(n_vars, dtype=float)
    for i, v in enumerate(vars_):
        if v.VType == gp.GRB.BINARY:
            type_codes[i] = 0.0
        elif v.VType == gp.GRB.INTEGER:
            type_codes[i] = 1.0
        else:
            type_codes[i] = 2.0

    degree = np.zeros(n_vars, dtype=float)
    frac_eq = np.zeros(n_vars)
    frac_leq = np.zeros(n_vars)
    frac_geq = np.zeros(n_vars)
    nbr_obj_sum = np.zeros(n_vars)
    nbr_obj_cnt = np.zeros(n_vars)
    var_nbrs: list[list[int]] | None = [[] for _ in range(n_vars)] if include_pagerank else None
    cons_nbrs: list[list[int]] | None = [[] for _ in range(n_cons)] if include_pagerank else None

    for ci, c in enumerate(cons):
        row = m.getRow(c)
        idxs: list[int] = []
        for k in range(row.size()):
            vn = row.getVar(k).VarName
            i = name_to_i.get(vn)
            if i is None:
                continue
            idxs.append(i)
            degree[i] += 1.0
        if not idxs:
            continue
        if include_pagerank and var_nbrs is not None and cons_nbrs is not None:
            for i in idxs:
                var_nbrs[i].append(ci)
                cons_nbrs[ci].append(i)
        sense = c.Sense
        is_eq = sense == "="
        is_leq = sense == "<"
        is_geq = sense == ">"
        for i in idxs:
            if is_eq:
                frac_eq[i] += 1.0
            elif is_leq:
                frac_leq[i] += 1.0
            elif is_geq:
                frac_geq[i] += 1.0
        # O(k) co-appearance neighbor objective (not O(k^2))
        if len(idxs) >= 2:
            s_obj = float(sum(objs[i] for i in idxs))
            k = float(len(idxs))
            for i in idxs:
                nbr_obj_sum[i] += s_obj - objs[i]
                nbr_obj_cnt[i] += k - 1.0

    with np.errstate(divide="ignore", invalid="ignore"):
        deg_safe = np.maximum(degree, 1.0)
        frac_eq = frac_eq / deg_safe
        frac_leq = frac_leq / deg_safe
        frac_geq = frac_geq / deg_safe
        nbr_obj_mean = np.where(nbr_obj_cnt > 0, nbr_obj_sum / nbr_obj_cnt, 0.0)
        deg_cent = degree / max(float(n_cons), 1.0)

    pr = (
        _pagerank_bipartite_idx(var_nbrs, cons_nbrs)
        if include_pagerank and var_nbrs is not None and cons_nbrs is not None
        else None
    )

    rows = []
    for i, name in enumerate(names):
        row = dict(
            var_name=name,
            obj_norm=float(obj_norm[i]),
            degree=float(degree[i]),
            deg_cent=float(deg_cent[i]),
            frac_eq=float(frac_eq[i]),
            frac_leq=float(frac_leq[i]),
            frac_geq=float(frac_geq[i]),
            bound_width_norm=float(width_norm[i]),
            vartype_code=float(type_codes[i]),
            nbr_obj_mean=float(nbr_obj_mean[i]),
            n_vars=float(n_vars),
            n_cons=float(n_cons),
            fam_setcover=1.0,
            fam_auction=0.0,
            fam_facility=0.0,
        )
        if pr is not None:
            row["pagerank"] = float(pr[i])
        rows.append(row)
    return pd.DataFrame(rows)


def build_instance_features(
    lp_path: Path | str,
    x_anchor: dict[str, float],
    *,
    lp_timelimit: float,
    threads: int = 1,
    include_pagerank: bool = False,
    bar_conv_tol: float = 1e-3,
    lp_method: str | int | None = "auto",
    scale: str | None = None,
    family: str | None = None,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """
    Returns (feature table indexed by var_name, timing dict).
    Set include_pagerank=True for three-family GBDT transfer (23-D).
    bar_conv_tol: Barrier convergence tolerance for root LP (default 1e-3,
    looser than 1e-4 — enough for GBDT ranking features).
    lp_method/scale: forwarded to root_lp_state (auto→pdhg on hard).
    family: kept for milpbench_run call-site compatibility (unused at 22-D).
    """
    t_static0 = time.perf_counter()
    static = extract_static_gurobi(lp_path, include_pagerank=include_pagerank)
    t_static = time.perf_counter() - t_static0

    t_lp0 = time.perf_counter()
    lp, lp_meta = root_lp_state(
        lp_path,
        timelimit=lp_timelimit,
        threads=threads,
        bar_conv_tol=bar_conv_tol,
        method=lp_method,
        scale=scale,
    )
    t_lp = time.perf_counter() - t_lp0

    static_cols = (
        [c for c in STATIC_COLS_3FAM if c in static.columns]
        if include_pagerank
        else list(STATIC_COLS)
    )

    rows = []
    for r in static.itertuples(index=False):
        name = r.var_name
        lp_f = lp.get(name, {})
        xa = float(x_anchor.get(name, 0.0))
        xlp = float(lp_f.get("x_lp", 0.5))
        rows.append(
            dict(
                var_name=name,
                **{c: float(getattr(r, c)) for c in static_cols},
                x_lp=xlp,
                lp_fractionality=float(lp_f.get("lp_fractionality", 0.0)),
                lp_confidence=float(lp_f.get("lp_confidence", 0.5)),
                lp_reduced_cost=float(lp_f.get("lp_reduced_cost", 0.0)),
                lp_at_lb=float(lp_f.get("lp_at_lb", 0.0)),
                lp_at_ub=float(lp_f.get("lp_at_ub", 0.0)),
                x_anchor=xa,
                anchor_lp_absdiff=abs(xa - xlp),
            )
        )
    feat = pd.DataFrame(rows)
    feat = add_lp_rank_features(feat, group_col=None)
    timing = dict(
        time_static=t_static,
        time_lp=t_lp,
        time_feat=t_static + t_lp,
        include_pagerank=int(include_pagerank),
        lp_ok=int(bool(lp_meta.get("lp_ok", False))),
        lp_sol_count=int(lp_meta.get("sol_count", 0)),
        lp_status=int(lp_meta.get("status", -1)),
        lp_runtime=float(lp_meta.get("runtime", t_lp)),
        bar_conv_tol=float(lp_meta.get("bar_conv_tol", bar_conv_tol)),
        lp_method=str(lp_meta.get("lp_method", lp_method)),
        lp_x_from=str(lp_meta.get("x_from", "none")),
        pdhg_iter=int(lp_meta.get("pdhg_iter", -1)),
        bar_iter=int(lp_meta.get("bar_iter", -1)),
        max_vio=float(lp_meta.get("max_vio", float("nan"))),
    )
    return feat, timing
