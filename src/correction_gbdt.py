#!/usr/bin/env python3
"""
correction_gbdt.py — GBDT correction-set classifier with feature ablation

Feature groups (cumulative):
  static → +lp → +anchor → +effort

Metrics: PR-AUC, Recall@5/10/15/30/50% (instance-level), vs anchor_lp baseline.

用法：
    python correction_gbdt.py \\
        --train-parquet data/correction_features_train.parquet \\
        --eval-parquet data/correction_features_gold_dev.parquet \\
        --label-col in_D_min \\
        --out-json figs/correction_gbdt_report.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupShuffleSplit

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from data_splits import assert_no_gold, filter_train, load_blacklist  # noqa: E402
from static_features import FEATURE_COLS  # noqa: E402

LP_COLS = [
    "x_lp", "lp_fractionality", "lp_confidence", "lp_reduced_cost",
    "lp_at_lb", "lp_at_ub",
]
ANCHOR_COLS = ["x_anchor", "anchor_lp_absdiff"]
EFFORT_COLS = ["effort_share", "effort_rank"]

ABLATION_GROUPS = {
    "static": FEATURE_COLS,
    # No-LP / core: static + x_anchor (no LP, no |x^A-x^LP|)
    "static_anchor": FEATURE_COLS + ["x_anchor"],
    "nolp": FEATURE_COLS + ["x_anchor"],
    "static_lp": FEATURE_COLS + LP_COLS,
    "static_lp_anchor": FEATURE_COLS + LP_COLS + ANCHOR_COLS,
    "static_lp_anchor_effort": FEATURE_COLS + LP_COLS + ANCHOR_COLS + EFFORT_COLS,
}


def derive_xstar_a_labels(df: pd.DataFrame) -> pd.Series:
    """y_i = x_i^{*,A} ∈ {0,1} from anchor incumbent and strict D_min membership."""
    if "in_D_min" not in df.columns or "x_anchor" not in df.columns:
        raise ValueError("derive xstar_a requires in_D_min and x_anchor columns")
    xa = df["x_anchor"].round().astype(int)
    dmin = df["in_D_min"].astype(int)
    return (xa ^ dmin).astype(int)


def inst_groups(df: pd.DataFrame) -> np.ndarray:
    return df.apply(
        lambda r: f"{r.family}|{r['size']}|{r.idx}|{r.seed}", axis=1,
    ).to_numpy()


def recall_at_k(y_true: np.ndarray, scores: np.ndarray, frac: float) -> float:
    n = len(y_true)
    if n == 0 or y_true.sum() == 0:
        return float("nan")
    k = max(1, int(round(n * frac)))
    k = min(k, n)
    order = np.argsort(-scores)
    pred = set(order[:k])
    true = set(np.where(y_true > 0)[0])
    return len(pred & true) / len(true)


def eval_instance_recalls(df: pd.DataFrame, pred_col: str, label_col: str,
                          fracs: list[float]) -> dict[str, float]:
    recalls = {f: [] for f in fracs}
    for _, g in df.groupby(["family", "size", "idx", "seed"]):
        y = g[label_col].to_numpy(dtype=int)
        s = g[pred_col].to_numpy(dtype=float)
        for f in fracs:
            recalls[f].append(recall_at_k(y, s, f))
    return {f"recall@{int(f*100)}%": float(np.nanmedian(recalls[f])) for f in fracs}


def anchor_lp_scores(df: pd.DataFrame) -> np.ndarray:
    return df["anchor_lp_absdiff"].to_numpy(dtype=float)


def fit_gbdt(
    train: pd.DataFrame,
    group_name: str,
    train_label: str,
    seed: int,
):
    from sklearn.ensemble import HistGradientBoostingClassifier

    cols = [c for c in ABLATION_GROUPS[group_name] if c in train.columns]
    if not cols:
        raise ValueError(f"No features for group {group_name}")

    pos = float(train[train_label].mean())
    spw = (1.0 - pos) / max(pos, 1e-9)
    model = HistGradientBoostingClassifier(
        max_depth=6,
        learning_rate=0.08,
        max_iter=300,
        l2_regularization=0.1,
        class_weight={0: 1.0, 1: spw},
        random_state=seed,
    )
    model.fit(train[cols].to_numpy(), train[train_label].to_numpy(dtype=int))
    return model, cols


def train_and_eval(
    train: pd.DataFrame,
    val: pd.DataFrame,
    group_name: str,
    train_label: str,
    eval_label: str,
    seed: int,
    recall_fracs: list[float],
) -> tuple[dict, object, list[str]]:
    model, cols = fit_gbdt(train, group_name, train_label, seed)

    val = val.copy()
    val["pred_gbdt"] = model.predict_proba(val[cols].to_numpy())[:, 1]
    val["pred_anchor_lp"] = anchor_lp_scores(val)

    y_va = val[eval_label].to_numpy(dtype=int)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pr_auc = float(average_precision_score(y_va, val["pred_gbdt"].to_numpy()))

    out = dict(
        group=group_name,
        n_features=len(cols),
        feature_cols=cols,
        train_pos_rate=float(train[train_label].mean()),
        eval_pos_rate=float(val[eval_label].mean()),
        pr_auc=pr_auc,
        gbdt=eval_instance_recalls(val, "pred_gbdt", eval_label, recall_fracs),
        anchor_lp=eval_instance_recalls(val, "pred_anchor_lp", eval_label, recall_fracs),
    )
    by_fam = {}
    for fam, g in val.groupby("family"):
        by_fam[fam] = dict(
            gbdt=eval_instance_recalls(g, "pred_gbdt", eval_label, recall_fracs),
            anchor_lp=eval_instance_recalls(g, "pred_anchor_lp", eval_label, recall_fracs),
            pr_auc=float(average_precision_score(
                g[eval_label].to_numpy(dtype=int), g["pred_gbdt"].to_numpy(),
            )) if g[eval_label].sum() > 0 else float("nan"),
        )
    out["by_family"] = by_fam
    return out, model, cols


def main():
    p = argparse.ArgumentParser(description="GBDT correction classifier")
    p.add_argument("--train-parquet", required=True)
    p.add_argument("--eval-parquet", default="",
                   help="gold-dev eval; if empty, hold out from train")
    p.add_argument("--label-col", default="in_D_min",
                   help="eval label (strict D_min on gold-dev)")
    p.add_argument("--train-label-col", default="y_train",
                   help="training label column")
    p.add_argument(
        "--derive-label",
        default="",
        choices=["", "xstar_a"],
        help="derive label column on load (xstar_a → y = x_i^{*,A})",
    )
    p.add_argument("--blacklist", default="gold_blacklist.csv")
    p.add_argument("--val-frac", type=float, default=0.15)
    p.add_argument("--recall-fracs", default="0.05,0.10,0.15,0.30,0.50")
    p.add_argument("--groups", default="static,static_lp,static_lp_anchor,static_lp_anchor_effort")
    p.add_argument("--family-filter", default="")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-json", default="figs/correction_gbdt_report.json")
    p.add_argument("--out-model", default="",
                   help="joblib dump of last group in --groups (use static_lp_anchor)")
    p.add_argument("--save-group", default="static_lp_anchor",
                   help="which ablation group to dump when --out-model is set")
    a = p.parse_args()

    train_all = pd.read_parquet(a.train_parquet)
    train_all = filter_train(train_all, load_blacklist(a.blacklist))
    assert_no_gold(train_all, load_blacklist(a.blacklist), context="GBDT train")
    if a.family_filter:
        train_all = train_all[train_all.family == a.family_filter]

    derived_col = "y_xstar_a"
    if a.derive_label == "xstar_a":
        train_all = train_all.copy()
        train_all[derived_col] = derive_xstar_a_labels(train_all)
        if not a.train_label_col or a.train_label_col == "y_train":
            a.train_label_col = derived_col
        if not a.label_col or a.label_col == "in_D_min":
            a.label_col = derived_col

    recall_fracs = [float(x) for x in a.recall_fracs.split(",") if x.strip()]
    groups = [g.strip() for g in a.groups.split(",") if g.strip()]

    if a.eval_parquet and os.path.isfile(a.eval_parquet):
        eval_df = pd.read_parquet(a.eval_parquet)
        if a.derive_label == "xstar_a":
            eval_df = eval_df.copy()
            eval_df[derived_col] = derive_xstar_a_labels(eval_df)
        if a.label_col not in eval_df.columns and a.label_col == "in_D_min":
            eval_df[a.label_col] = eval_df.get("in_D_min", eval_df.get("y_train", 0))
        train_df = train_all
        val_df = eval_df
        split_note = f"eval={a.eval_parquet}"
    else:
        groups_arr = inst_groups(train_all)
        gss = GroupShuffleSplit(n_splits=1, test_size=a.val_frac, random_state=a.seed)
        tr_i, va_i = next(gss.split(train_all, groups=groups_arr))
        train_df = train_all.iloc[tr_i]
        val_df = train_all.iloc[va_i]
        if a.label_col not in val_df.columns:
            val_df = val_df.copy()
            val_df[a.label_col] = val_df[a.train_label_col]
        split_note = f"holdout val_frac={a.val_frac}"

    if a.train_label_col not in train_df.columns:
        raise SystemExit(f"Missing train label column {a.train_label_col}")

    print(
        f"GBDT correction | train={len(train_df):,} rows | eval={len(val_df):,} | "
        f"train_label={a.train_label_col} eval_label={a.label_col} | {split_note}",
        flush=True,
    )

    report = dict(
        train_rows=len(train_df),
        eval_rows=len(val_df),
        train_label=a.train_label_col,
        eval_label=a.label_col,
        split=split_note,
        ablations={},
    )

    saved_model = None
    saved_cols: list[str] = []
    for gname in groups:
        print(f"\n>>> Ablation: {gname}", flush=True)
        eval_label = a.label_col if a.label_col in val_df.columns else a.train_label_col
        res, model, cols = train_and_eval(
            train_df, val_df, gname, a.train_label_col, eval_label, a.seed, recall_fracs,
        )
        report["ablations"][gname] = res
        if gname == a.save_group or (not a.save_group and gname == groups[-1]):
            saved_model, saved_cols = model, cols
        r15 = res["gbdt"].get("recall@15%", float("nan"))
        b15 = res["anchor_lp"].get("recall@15%", float("nan"))
        print(
            f"    PR-AUC={res['pr_auc']:.4f} | Recall@15% GBDT={r15:.3f} "
            f"anchor_lp={b15:.3f} (eval={eval_label})",
            flush=True,
        )

    os.makedirs(os.path.dirname(a.out_json) or ".", exist_ok=True)
    with open(a.out_json, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nWrote {a.out_json}", flush=True)

    if a.out_model and saved_model is not None:
        import joblib
        os.makedirs(os.path.dirname(a.out_model) or ".", exist_ok=True)
        payload = dict(
            model=saved_model,
            feature_cols=saved_cols,
            group=a.save_group or groups[-1],
            train_label=a.train_label_col,
            seed=a.seed,
        )
        joblib.dump(payload, a.out_model)
        print(f"Wrote model → {a.out_model} (group={payload['group']}, {len(saved_cols)} feats)", flush=True)


if __name__ == "__main__":
    main()
