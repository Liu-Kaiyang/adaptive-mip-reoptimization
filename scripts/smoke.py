"""Run one controlled case and three baselines with disposable output."""
import csv
from pathlib import Path
import subprocess
import sys
import tempfile

SRC = Path(__file__).resolve().parents[1] / "src"


def run(script, *args):
    subprocess.run([sys.executable, script, *args], cwd=SRC, check=True)


def main():
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        ours, ref, features = work / "ours.csv", work / "ref.parquet", work / "features.parquet"
        run("hard_frozen_transfer.py", "--from-list", "gold_final_blacklist.csv",
            "--family-filter", "auction", "--limit", "1", "--eval-seeds", "0",
            "--tau", "0.5", "--mass-frac", "0.875", "--fref-timelimit", "3",
            "--reopt-timelimit", "2", "--lp-timelimit", "5", "--feature-cache", work / "cache",
            "--feat-parquet", features, "--fref-parquet", ref, "--out-csv", ours)
        with ours.open() as f:
            row, = csv.DictReader(f)
        if row["policy"] != "gbdt_mass" or not 0 < int(row["n_free"]) <= int(row["n_core"]):
            raise RuntimeError("Invalid GBDT neighborhood")
        for method in ("unrestricted_matched", "local_branching", "value_fixing"):
            extra = ["--feat-parquet", features] if method == "value_fixing" else []
            if method == "local_branching":
                extra = ["--family-radii", "auction:0.40"]
            detail = work / f"{method}.csv"
            run(f"baseline_{method}.py", "--workers", "1", "--ours-csv", ours,
                "--fref-parquet", ref, "--out-csv", detail,
                "--out-summary-csv", work / f"{method}_summary.csv", *extra)
            with detail.open() as f:
                baseline, = csv.DictReader(f)
            for key in ("family", "size", "idx", "seed"):
                if row[key] != baseline[key]:
                    raise RuntimeError(f"Unmatched {method} row")
    print("Smoke test passed. Short budgets are for integration testing only.")


if __name__ == "__main__":
    main()
