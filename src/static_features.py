#!/usr/bin/env python3
"""
static_features.py — 搜索前静态特征（防泄漏底线）

全部在 optimize() 之前从 MIP 结构计算。严禁：LP 解、分支统计、VBC、任何求解量。
LP 若需对比，另做 LP-aided 变体，不进主模型。
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from collect import build_model  # noqa: E402


def _strip_t(name: str) -> str:
    return name[2:] if isinstance(name, str) and name.startswith("t_") else name


def _pagerank_bipartite(var_deg_nbrs: dict[str, list[str]],
                        cons_deg_nbrs: dict[str, list[str]],
                        damping: float = 0.85, iters: int = 40) -> dict[str, float]:
    """变量–约束二分图上的 PageRank；返回变量得分。"""
    nodes = list(var_deg_nbrs.keys()) + list(cons_deg_nbrs.keys())
    if not nodes:
        return {}
    nbrs = {**var_deg_nbrs, **cons_deg_nbrs}
    n = len(nodes)
    idx = {u: i for i, u in enumerate(nodes)}
    outdeg = np.array([max(len(nbrs[u]), 1) for u in nodes], dtype=float)
    pr = np.full(n, 1.0 / n)
    teleport = (1.0 - damping) / n
    for _ in range(iters):
        nxt = np.full(n, teleport)
        for u in nodes:
            i = idx[u]
            share = damping * pr[i] / outdeg[i]
            for v in nbrs[u]:
                nxt[idx[v]] += share
        pr = nxt
    return {u: float(pr[idx[u]]) for u in var_deg_nbrs}


def extract_static_features(family: str, idx: int, size: str = "medium",
                            backend: str = "ecole",
                            skip_pagerank: bool = False) -> pd.DataFrame:
    """单实例：返回逐变量静态特征表（搜索前）。

    skip_pagerank: if True, fill pagerank with 0.0 (saves bipartite PR time when
    the column will be dropped at train time).
    """
    m = build_model(family, gen_seed=idx, backend=backend, size=size)
    # 不 optimize、不 transform — 仅读原始结构
    vars_ = list(m.getVars(transformed=False))
    cons = list(m.getConss(transformed=False))
    n_vars = len(vars_)
    n_cons = len(cons)

    # 目标系数归一化
    objs = np.array([float(v.getObj()) for v in vars_], dtype=float)
    abs_objs = np.abs(objs)
    obj_scale = abs_objs.max() if abs_objs.max() > 0 else 1.0
    obj_norm = objs / obj_scale

    # 界宽度（有限界）；无穷 → nan → 填大常数标记
    INF = 1e20
    lbs = np.array([float(v.getLbOriginal()) for v in vars_])
    ubs = np.array([float(v.getUbOriginal()) for v in vars_])
    widths = ubs - lbs
    widths = np.where(np.isfinite(widths) & (np.abs(widths) < INF / 2), widths, np.nan)
    w_med = np.nanmedian(widths) if np.any(np.isfinite(widths)) else 1.0
    if not np.isfinite(w_med) or w_med <= 0:
        w_med = 1.0
    width_norm = np.where(np.isfinite(widths), widths / w_med, -1.0)

    # 变量类型（BINARY=0, INTEGER=1, CONTINUOUS=2）
    type_codes = []
    for v in vars_:
        s = str(v.vtype()).upper()
        if s in ("BINARY", "B") or s.startswith("B"):
            type_codes.append(0)
        elif s in ("INTEGER", "I") or s.startswith("I"):
            type_codes.append(1)
        else:
            type_codes.append(2)

    # 二分图 + 约束类型
    var_names = [v.name for v in vars_]
    name_to_i = {n: i for i, n in enumerate(var_names)}
    degree = np.zeros(n_vars, dtype=float)
    frac_eq = np.zeros(n_vars)
    frac_leq = np.zeros(n_vars)
    frac_geq = np.zeros(n_vars)
    nbr_obj_sum = np.zeros(n_vars)
    nbr_obj_cnt = np.zeros(n_vars)
    var_nbrs: dict[str, list[str]] = {n: [] for n in var_names}
    cons_nbrs: dict[str, list[str]] = {}

    for ci, c in enumerate(cons):
        cname = c.name if c.name else f"c{ci}"
        try:
            coeffs = m.getValsLinear(c)  # {Var: coef}
        except Exception:
            continue
        if not coeffs:
            continue
        # 约束方向
        try:
            lhs, rhs = m.getLhs(c), m.getRhs(c)
            is_eq = abs(lhs - rhs) < 1e-9 and abs(lhs) < INF / 2
            is_leq = abs(rhs) < INF / 2 and abs(lhs) >= INF / 2
            is_geq = abs(lhs) < INF / 2 and abs(rhs) >= INF / 2
            if not (is_eq or is_leq or is_geq):
                # 两侧有限但不等 → 当区间；按更紧侧粗分
                is_leq = abs(rhs) < abs(lhs)
                is_geq = not is_leq
        except Exception:
            is_eq, is_leq, is_geq = False, True, False

        members = []
        for key, coef in coeffs.items():
            if abs(float(coef)) < 1e-15:
                continue
            vn = key.name if hasattr(key, "name") else str(key)
            if vn not in name_to_i:
                continue
            members.append(vn)
            i = name_to_i[vn]
            degree[i] += 1
            if is_eq:
                frac_eq[i] += 1
            elif is_leq:
                frac_leq[i] += 1
            else:
                frac_geq[i] += 1
        cons_nbrs[cname] = members
        for vn in members:
            var_nbrs[vn].append(cname)
        # 邻域目标：同约束内其他变量的 |obj|
        abs_local = [abs(obj_norm[name_to_i[vn]]) for vn in members]
        for vn in members:
            i = name_to_i[vn]
            others = [a for vn2, a in zip(members, abs_local) if vn2 != vn]
            if others:
                nbr_obj_sum[i] += float(np.mean(others))
                nbr_obj_cnt[i] += 1

    with np.errstate(divide="ignore", invalid="ignore"):
        den = np.maximum(degree, 1.0)
        frac_eq = frac_eq / den
        frac_leq = frac_leq / den
        frac_geq = frac_geq / den
        nbr_obj_mean = np.where(nbr_obj_cnt > 0, nbr_obj_sum / nbr_obj_cnt, 0.0)

    if skip_pagerank:
        pr_arr = np.zeros(n_vars, dtype=float)
    else:
        pr = _pagerank_bipartite(var_nbrs, cons_nbrs)
        pr_arr = np.array([pr.get(n, 0.0) for n in var_names])
    # 度中心性（归一化）
    deg_cent = degree / max(n_cons, 1)

    fam_setcover = 1.0 if family == "setcover" else 0.0
    fam_auction = 1.0 if family == "auction" else 0.0
    fam_facility = 1.0 if family == "facility" else 0.0

    rows = []
    for i, vn in enumerate(var_names):
        rows.append(dict(
            family=family, size=size, idx=idx,
            var_name=vn, var_key=_strip_t(vn),
            obj_norm=float(obj_norm[i]),
            degree=float(degree[i]),
            deg_cent=float(deg_cent[i]),
            frac_eq=float(frac_eq[i]),
            frac_leq=float(frac_leq[i]),
            frac_geq=float(frac_geq[i]),
            bound_width_norm=float(width_norm[i]),
            vartype_code=int(type_codes[i]),
            pagerank=float(pr_arr[i]),
            nbr_obj_mean=float(nbr_obj_mean[i]),
            n_vars=n_vars,
            n_cons=n_cons,
            fam_setcover=fam_setcover,
            fam_auction=fam_auction,
            fam_facility=fam_facility,
        ))
    return pd.DataFrame(rows)


FEATURE_COLS = [
    "obj_norm", "degree", "deg_cent", "frac_eq", "frac_leq", "frac_geq",
    "bound_width_norm", "vartype_code", "pagerank", "nbr_obj_mean",
    "n_vars", "n_cons", "fam_setcover", "fam_auction", "fam_facility",
]


def build_feature_table(instances: pd.DataFrame, backend: str = "ecole",
                        cache_path: str | None = None) -> pd.DataFrame:
    """instances 需含 family, size, idx。可缓存。"""
    if cache_path and os.path.isfile(cache_path):
        return pd.read_parquet(cache_path)
    parts = []
    keys = instances[["family", "size", "idx"]].drop_duplicates()
    for i, r in enumerate(keys.itertuples(index=False), 1):
        print(f"[{i}/{len(keys)}] features {r.family}/{r.size}/{r.idx}", flush=True)
        parts.append(extract_static_features(r.family, int(r.idx), size=str(r.size),
                                            backend=backend))
    out = pd.concat(parts, ignore_index=True)
    if cache_path:
        out.to_parquet(cache_path, index=False)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--instances", default="instances.parquet",
                   help="或 csv：family,size,idx 列表")
    p.add_argument("--from-labels", default="", help="若给 labels，则从其唯一实例抽特征")
    p.add_argument("--out", default="static_features.parquet")
    p.add_argument("--backend", default="ecole")
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args()
    if a.from_labels:
        vl = pd.read_parquet(a.from_labels)
        inst = vl[["family", "size", "idx"]].drop_duplicates()
    elif a.instances.endswith(".parquet"):
        inst = pd.read_parquet(a.instances)[["family", "size", "idx"]].drop_duplicates()
    else:
        inst = pd.read_csv(a.instances)[["family", "size", "idx"]].drop_duplicates()
    if a.limit:
        inst = inst.head(a.limit)
    feat = build_feature_table(inst, backend=a.backend, cache_path=a.out)
    print(f"写 {a.out}: {len(feat)} 行, {feat[['family','size','idx']].drop_duplicates().shape[0]} 实例")


if __name__ == "__main__":
    main()
