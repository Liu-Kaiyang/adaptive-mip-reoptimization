"""Minimal resolvability_audit helpers used by e2e / hard transfer."""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from lp_state import lp_relax_state
from oracle_actionability import _strip_t
from static_features import extract_static_features


def lp_rounding(
    family: str,
    idx: int,
    size: str,
    backend: str,
    timelimit: float,
):
    """
    Returns (x_lp dict, confidence dict, meta).
    Confidence for binary ≈ |x-0.5|*2 (higher = more confident).
    """
    lp_map = lp_relax_state(family, idx, size, backend, timelimit)
    x_lp: dict[str, float] = {}
    q_map: dict[str, float] = {}
    for name, feats in lp_map.items():
        key = _strip_t(name)
        x = float(feats.get("x_lp", 0.5))
        q = float(feats.get("lp_confidence", 0.5))
        x_lp[name] = x
        x_lp[key] = x
        q_map[name] = q
        q_map[key] = q
    return x_lp, q_map, dict(n=len(lp_map))


def _cache_path(feature_cache: str, family: str, size: str, idx: int) -> str:
    return os.path.join(feature_cache, f"{family}_{size}_{idx:04d}.parquet")


def _pagerank_is_usable(df: pd.DataFrame) -> bool:
    """True if pagerank exists and is not a constant fill (e.g. all zeros)."""
    if df is None or len(df) == 0 or "pagerank" not in df.columns:
        return False
    pr = df["pagerank"].to_numpy(dtype=float)
    if not np.isfinite(pr).all():
        return False
    return float(np.nanstd(pr)) > 1e-12


def feats_for_instances(
    instances: pd.DataFrame,
    static_feats: pd.DataFrame,
    backend: str,
    feature_cache: str = "",
    skip_pagerank: bool = False,
) -> pd.DataFrame:
    """Return static feature rows for (family, size, idx) in ``instances``.

    Looks up ``static_feats`` first, then per-instance parquet under
    ``feature_cache``, else extracts online via ``extract_static_features``.

    skip_pagerank: default False (needed for SLA / 23-D GBDT). When False,
    cached rows with constant/zero pagerank are treated as stale and re-extracted.
    """
    parts: list[pd.DataFrame] = []
    keys = instances[["family", "size", "idx"]].drop_duplicates()
    for r in keys.itertuples(index=False):
        fam, size, idx = str(r.family), str(r.size), int(r.idx)
        if static_feats is not None and len(static_feats):
            hit = static_feats[
                (static_feats.family == fam)
                & (static_feats["size"] == size)
                & (static_feats.idx == idx)
            ]
            if len(hit) and (skip_pagerank or _pagerank_is_usable(hit)):
                parts.append(hit)
                continue
        cache_file = ""
        if feature_cache:
            os.makedirs(feature_cache, exist_ok=True)
            cache_file = _cache_path(feature_cache, fam, size, idx)
            if os.path.isfile(cache_file):
                cached = pd.read_parquet(cache_file)
                if skip_pagerank or _pagerank_is_usable(cached):
                    parts.append(cached)
                    continue
        df = extract_static_features(
            fam, idx, size=size, backend=backend, skip_pagerank=skip_pagerank,
        )
        if cache_file:
            df.to_parquet(cache_file, index=False)
        parts.append(df)
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True)


def get_xstar_cached(
    family: str,
    size: str,
    idx: int,
    cache_dir: str,
    seed: int,
    timelimit: float,
    backend: str,
    allow_solve: bool = False,
):
    """Load cached x* if present; optionally solve (not needed for hard E2E)."""
    path = os.path.join(cache_dir, f"{family}_{size}_{idx:04d}_seed{seed}.json")
    if os.path.isfile(path):
        import json
        with open(path) as f:
            return json.load(f)
    return None  # The caller handles a cache miss with --allow-solve.
