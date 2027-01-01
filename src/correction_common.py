"""Shared helpers for correction-set experiments (D_ref, D_min)."""
from __future__ import annotations

import numpy as np
import pandas as pd

FREE_POLICIES = ("effort", "lp_uncertain", "random", "anchor_lp", "gbdt", "gbdt_mass")


def parse_policies(spec: str) -> list[str]:
    if not spec.strip():
        return list(FREE_POLICIES)
    out = [p.strip() for p in spec.split(",") if p.strip()]
    bad = [p for p in out if p not in FREE_POLICIES and p != "oracle_D_min"]
    if bad:
        raise ValueError(f"unknown policies: {bad}")
    return out


def parse_labels_map(spec: str) -> dict[str, str]:
    out: dict[str, str] = {}
    if not spec.strip():
        return out
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        fam, path = part.split(":", 1)
        out[fam.strip()] = path.strip()
    return out


def default_labels_map() -> dict[str, str]:
    return {
        "setcover": "gold_out/var_labels.parquet",
        "auction": "gold_out/var_labels.parquet",
        "facility": "gold_out_facility/var_labels.parquet",
    }


def correction_set(
    core_keys: list[str],
    x_anchor: dict[str, float],
    x_other: dict[str, float],
) -> list[str]:
    """{i ∈ core : round(x^A_i) ≠ round(x_other_i)}."""
    diff: list[str] = []
    for n in core_keys:
        if n not in x_anchor or n not in x_other:
            continue
        a = float(x_anchor[n])
        s = float(x_other[n])
        if abs(round(a) - round(s)) > 0.5:
            diff.append(n)
    return diff


def integer_core_vars(
    core_keys: list[str],
    binary_vars: list[str] | None,
) -> list[str]:
    """Integer/binary core I (exclude continuous)."""
    if binary_vars:
        bset = set(binary_vars)
        return [n for n in core_keys if n in bset]
    return list(core_keys)


def pick_top_by_score(scores: pd.Series, k_frac: float, n_universe: int) -> list[str]:
    n = max(1, int(round(n_universe * k_frac)))
    n = min(n, len(scores))
    return list(scores.sort_values(ascending=False).head(n).index)


def xstar_a_value(in_d_min: int | bool, x_anchor: float) -> int:
    """Nearest-optimum binary value x_i^{*,A} given anchor and D_min membership."""
    xa = int(round(float(x_anchor)))
    return xa ^ int(in_d_min)


def pick_least_confident(confidence: pd.Series, k: int) -> list[str]:
    """Keep k lowest-confidence vars free (Value-Fixing baseline)."""
    k = max(1, min(int(k), len(confidence)))
    return list(confidence.sort_values(ascending=True).head(k).index)


def pick_by_mass(scores: pd.Series, mass_frac: float) -> list[str]:
    """Smallest top-ranked prefix with cumulative score >= mass_frac * sum(scores)."""
    s = scores.sort_values(ascending=False)
    if len(s) == 0:
        return []
    total = float(s.sum())
    if total <= 0 or not np.isfinite(total):
        return [str(s.index[0])]
    target = float(mass_frac) * total
    csum = s.cumsum()
    n = int((csum < target).sum()) + 1
    n = max(1, min(n, len(s)))
    return list(s.index[:n])


def recall_at(selected: list[str], d_set: set[str]) -> float:
    if not d_set:
        return float("nan")
    return len(set(selected) & d_set) / len(d_set)


def select_free_set(
    method: str,
    k_frac: float,
    n_core: int,
    core_keys: list[str],
    eff_core: pd.Series,
    q_core: pd.Series,
    anchor_lp: pd.Series,
    rng: np.random.Generator,
    gbdt_scores: pd.Series | None = None,
) -> list[str]:
    from anchor_reopening import pick_lowest_conf  # noqa: WPS433
    from oracle_actionability import pick_topk  # noqa: WPS433

    n_k = max(1, min(int(round(n_core * k_frac)), n_core))
    if method == "effort":
        return pick_topk(eff_core, k_frac, n_universe=n_core)[:n_k]
    if method == "lp_uncertain":
        return pick_lowest_conf(q_core, n_k)
    if method == "anchor_lp":
        return pick_top_by_score(anchor_lp, k_frac, n_core)[:n_k]
    if method == "gbdt":
        if gbdt_scores is None or len(gbdt_scores) == 0:
            raise ValueError("gbdt policy requires gbdt_scores")
        return pick_top_by_score(gbdt_scores, k_frac, n_core)[:n_k]
    if method == "gbdt_mass":
        if gbdt_scores is None or len(gbdt_scores) == 0:
            raise ValueError("gbdt_mass policy requires gbdt_scores")
        return pick_by_mass(gbdt_scores, k_frac)
    if method == "random":
        return list(rng.choice(core_keys, size=n_k, replace=False))
    raise ValueError(f"unknown method={method}")


def reopen_with_free(
    family: str,
    idx: int,
    size: str,
    seed: int,
    timelimit: float,
    backend: str,
    core_keys: list[str],
    x_anchor: dict[str, float],
    free: set[str],
) -> dict:
    from oracle_actionability import solve_once  # noqa: WPS433

    fix = {
        n: float(x_anchor[n])
        for n in core_keys
        if n not in free and n in x_anchor
    }
    return solve_once(family, idx, size, seed, timelimit, backend, fix=fix)


def reopen_with_fixed_values(
    family: str,
    idx: int,
    size: str,
    seed: int,
    timelimit: float,
    backend: str,
    core_keys: list[str],
    x_anchor: dict[str, float],
    free: set[str],
    fix_values: dict[str, float],
) -> dict:
    """Restricted MIP: free vars unconstrained; fixed vars locked to predicted values."""
    from oracle_actionability import solve_once  # noqa: WPS433

    fix = {
        n: float(fix_values[n])
        for n in core_keys
        if n not in free and n in fix_values
    }
    return solve_once(family, idx, size, seed, timelimit, backend, fix=fix)
