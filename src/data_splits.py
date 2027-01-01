#!/usr/bin/env python3
"""
data_splits.py — 训练 / 金标隔离

Exclude development and test IDs from training. Tune on development IDs only.

用法：
    from data_splits import load_blacklist, assert_no_gold, filter_train
"""
from __future__ import annotations

import os
from typing import Iterable

import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
DEFAULT_BLACKLIST = os.path.join(ROOT, "gold_blacklist.csv")
KEY = ("family", "size", "idx")


def load_blacklist(path: str = DEFAULT_BLACKLIST) -> pd.DataFrame:
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"缺少金标黑名单 {path}；先跑 python gold_standard.py --dry-run"
        )
    bl = pd.read_csv(path)
    missing = [c for c in KEY if c not in bl.columns]
    if missing:
        raise ValueError(f"blacklist 缺列: {missing}")
    return bl[list(KEY)].drop_duplicates().reset_index(drop=True)


def _key_set(df: pd.DataFrame) -> set[tuple]:
    return set(zip(df["family"].astype(str), df["size"].astype(str), df["idx"].astype(int)))


def filter_train(df: pd.DataFrame, blacklist: pd.DataFrame | None = None) -> pd.DataFrame:
    """剔除金标实例；对任意含 family/size/idx 的表适用。"""
    bl = blacklist if blacklist is not None else load_blacklist()
    bad = _key_set(bl)
    keys = list(zip(df["family"].astype(str), df["size"].astype(str), df["idx"].astype(int)))
    keep = [k not in bad for k in keys]
    return df.loc[keep].copy()


def assert_no_gold(df: pd.DataFrame, blacklist: pd.DataFrame | None = None,
                   context: str = "train") -> None:
    """若 df 含金标实例则抛错——训练管线入口应调用。"""
    bl = blacklist if blacklist is not None else load_blacklist()
    overlap = _key_set(df) & _key_set(bl)
    if overlap:
        sample = sorted(overlap)[:5]
        raise RuntimeError(
            f"测试集污染：{context} 含 {len(overlap)} 个金标实例 "
            f"(e.g. {sample}). 金标只许最终评估，见 gold_blacklist.csv。"
        )


def sync_blacklist_from_sample(
    sample_csv: str = "gold_standard_sample.csv",
    out_csv: str = DEFAULT_BLACKLIST,
) -> pd.DataFrame:
    """用 sample 覆盖写出（旧接口）。新代码请用 merge_blacklist_from_sample。"""
    sample = pd.read_csv(sample_csv)
    bl = sample[list(KEY)].drop_duplicates().sort_values(list(KEY))
    bl.to_csv(out_csv, index=False)
    return bl


def merge_blacklist_from_sample(
    sample_csv: str,
    out_csv: str = DEFAULT_BLACKLIST,
) -> pd.DataFrame:
    """将 sample 中的金标实例并入总黑名单（不覆盖其他族）。"""
    sample = pd.read_csv(sample_csv)[list(KEY)].drop_duplicates()
    if os.path.isfile(out_csv):
        old = pd.read_csv(out_csv)[list(KEY)]
        bl = pd.concat([old, sample], ignore_index=True).drop_duplicates()
    else:
        bl = sample
    bl = bl.sort_values(list(KEY)).reset_index(drop=True)
    bl.to_csv(out_csv, index=False)
    return bl


if __name__ == "__main__":
    bl = load_blacklist()
    print(f"金标黑名单 {len(bl)} 实例 ← {DEFAULT_BLACKLIST}")
    print(bl.groupby(["family", "size"]).size().to_string())
