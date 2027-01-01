"""Solver-free integrity tests. Only run with trusted model files."""
import csv
import hashlib
from pathlib import Path
import sys
import unittest

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))
from correction_common import pick_by_mass
from milpbench_io import normalize_family


def ids(name):
    with (SRC / name).open() as handle:
        rows = [tuple(r) for r in list(csv.reader(handle))[1:]]
    if len(rows) != len(set(rows)):
        raise ValueError(f"Duplicate IDs in {name}")
    return set(rows)


class ReleaseTests(unittest.TestCase):
    def test_splits(self):
        train = ids("controlled_train.csv")
        dev = ids("gold_dev_blacklist.csv") | ids("gold_facility_dev_blacklist.csv")
        test = ids("gold_final_blacklist.csv") | ids("gold_facility_final_blacklist.csv")
        hard = ids("hard_sealed_blacklist.csv")
        self.assertEqual([len(x) for x in (train, dev, test, hard)], [540, 30, 30, 15])
        self.assertEqual(len(train | dev | test | hard), 615)
        self.assertEqual(dev | test, ids("gold_blacklist.csv"))
        self.assertEqual(normalize_family("MIS"), "IS")

    def test_mass_cutoff(self):
        scores = pd.Series({"a": 1., "b": 5., "c": 2.})
        self.assertEqual(pick_by_mass(scores, 0.875), ["b", "c"])
        self.assertEqual(pick_by_mass(scores, 0.876), ["b", "c", "a"])
        self.assertEqual(pick_by_mass(scores * 2, 0.875), ["b", "c"])

    def test_frozen_models(self):
        lines = (ROOT / "models.sha256").read_text().splitlines()
        self.assertEqual(len(lines), 8)
        for line in lines:
            digest, name = line.split()
            path = ROOT / name
            with self.subTest(model=name):
                self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), digest)
                bundle = joblib.load(path)
                n = len(bundle["feature_cols"])
                if "family" in bundle:
                    self.assertEqual(bundle["n_train_instances"], 25)
                    self.assertEqual(n, 15 if "nolp" in name else 22)
                    self.assertEqual(bundle["family"].lower(), path.parent.name.split("_")[-1])
                else:
                    self.assertEqual(n, 23)
                p = bundle["model"].predict_proba(np.zeros((3, n)))
                self.assertEqual(p.shape, (3, 2))
                self.assertTrue(np.all((p >= 0) & (p <= 1)))
                np.testing.assert_allclose(p.sum(axis=1), 1.0)


if __name__ == "__main__":
    unittest.main()
