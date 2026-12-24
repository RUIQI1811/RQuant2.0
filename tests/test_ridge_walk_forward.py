import importlib.util
import unittest
from pathlib import Path

import numpy as np

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "analysis" / "ridge_walk_forward.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("ridge_walk_forward", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class RidgeWalkForwardTests(unittest.TestCase):
    def setUp(self) -> None:
        self.script = _load_script()
        self.script.CHUNK = 700  # several chunks, the last one short
        rng = np.random.default_rng(0)
        self.x = np.asfortranarray(rng.normal(size=(5000, 6)).astype(np.float32))
        self.y = (self.x @ np.array([0.5, -0.3, 0.1, 0, 0, 0]) + rng.normal(size=5000)).astype(np.float32)
        self.y[::17] = np.nan
        self.dates = np.repeat(np.arange(50), 100)

    def test_the_train_segment_is_fitted_with_the_penalty_that_ranks_valid_best(self) -> None:
        # Days 0-29 fit the penalty choice, 30-31 are the gap, 32-39 validate, 40 and later must not matter.
        inner, valid, train = slice(0, 3000), slice(3200, 4000), slice(0, 4000)
        weights, penalty, found = self.script.fit_window(self.x, self.y, self.dates, inner, valid, train)
        self.assertEqual(set(found), set(self.script.PENALTIES))
        self.assertEqual(found[penalty], max(found.values()))
        keep = np.isfinite(self.y[train])
        x, y = self.x[train][keep].astype(float), self.y[train][keep].astype(float)
        direct = np.linalg.solve(x.T @ x + penalty * len(y) * np.eye(6), x.T @ y)
        np.testing.assert_allclose(weights, direct, rtol=1e-8)

        changed = self.y.copy()
        changed[4000:] = 99.0
        again, _, _ = self.script.fit_window(self.x, changed, self.dates, inner, valid, train)
        np.testing.assert_array_equal(weights, again)

    def test_rank_ic_matches_scipy_and_skips_missing_labels(self) -> None:
        from scipy.stats import spearmanr

        score = self.x[:, 0].astype(float)
        expected = []
        for day in range(50):
            rows = (self.dates == day) & np.isfinite(self.y)
            expected.append(spearmanr(score[rows], self.y[rows]).statistic)
        self.assertAlmostEqual(self.script.rank_ic(score, self.y, self.dates), np.mean(expected), places=10)


if __name__ == "__main__":
    unittest.main()
