"""Optional tests requiring PySCIPOpt."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
try:
    from pyscipopt import Model
except ImportError:
    raise unittest.SkipTest("Install PySCIPOpt to run the correction-label tests")
from nearest_optimal import find_nearest_optimal, hamming_distance


class LabelTests(unittest.TestCase):
    def test_nearest_binary_assignment(self):
        for sense, optimum, anchor, expected in [
            ("minimize", 1, (1, 1), 1),
            ("minimize", 1, (0, 1), 0),
            ("maximize", 2, (0, 0), 2),
        ]:
            model = Model()
            x = model.addVar("x", vtype="B")
            y = model.addVar("y", vtype="B")
            model.addCons(x + y >= 1)
            model.setObjective(x + y, sense)
            a = dict(zip(["x", "y"], anchor))
            with patch("nearest_optimal.build_model", return_value=model):
                result = find_nearest_optimal("test", 0, "small", 0, "test",
                                              a, list(a), optimum, sense, 1e-6, 1e-9, 5)
            self.assertEqual(result["status"], "optimal")
            self.assertEqual(hamming_distance(result["sol"], a, a), expected)
            self.assertAlmostEqual(sum(result["sol"].values()), optimum)
