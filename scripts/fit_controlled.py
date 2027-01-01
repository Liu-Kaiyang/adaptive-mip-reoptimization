"""Fit both predictors on a freshly generated controlled training split."""
from pathlib import Path
import sys

import joblib
import pandas as pd

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))
from correction_gbdt import derive_xstar_a_labels, fit_gbdt


def main():
    df = pd.read_parquet(SRC / "data/train.parquet")
    keys = ["family", "size", "idx", "seed"]
    expected = pd.read_csv(SRC / "controlled_train.csv").merge(
        pd.DataFrame({"seed": [0, 1, 2]}), how="cross")
    if set(df[keys].itertuples(index=False, name=None)) != set(expected.itertuples(index=False, name=None)):
        raise ValueError("Training IDs or seeds do not match the controlled split")
    if len(df) != 978000 or df.duplicated(keys + ["var_key"]).any():
        raise ValueError("Expected 978,000 unique training examples")
    if not df.nearest_status.eq("optimal").all() or not df.label_source.eq("D_min").all():
        raise ValueError("Missing correction labels")
    df["y_xstar_a"] = derive_xstar_a_labels(df)
    out = SRC / "runs" / "controlled"
    out.mkdir(exist_ok=True, parents=True)
    for name, label in [("sla", "in_D_min"), ("value", "y_xstar_a")]:
        model, cols = fit_gbdt(df, "static_lp_anchor", label, 0)
        bundle = dict(model=model, feature_cols=cols, group="static_lp_anchor",
                      train_label=label, seed=0)
        path = out / f"correction_gbdt_{name}.joblib"
        joblib.dump(bundle, path)
        print("Wrote", path)


if __name__ == "__main__":
    main()
