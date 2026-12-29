import importlib.util
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "analysis" / "bootstrap_metrics.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("bootstrap_metrics", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class BootstrapMetricsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.script = _load_script()
        self.base = np.random.default_rng(1).normal(0.001, 0.02, 1000)

    def test_metrics_on_a_known_path(self) -> None:
        net = np.array([0.1, -0.5, 0.2] + [0.0] * 37)
        annual, sharpe, drawdown, cvar = self.script.metrics(net[:, None])[:, 0]
        self.assertAlmostEqual(annual, (1.1 * 0.5 * 1.2) ** (252 / 40) - 1)
        self.assertAlmostEqual(sharpe, net.mean() / net.std(ddof=1) * np.sqrt(252))
        self.assertAlmostEqual(drawdown, -0.5)
        self.assertAlmostEqual(cvar, (-0.5 + 0.0) / 2)  # the worst 2 of 40 days

    def test_sharpe_interval_matches_theory_and_pairing_cancels_common_noise(self) -> None:
        net = pd.DataFrame({"base": self.base, "better": self.base + 0.0005})
        table = self.script.bootstrap(net, times=1000)
        # Independent normal days: the standard error of an annual Sharpe is about sqrt(252 / days).
        low, high = table.loc[("base", "sharpe"), ["low", "high"]]
        self.assertAlmostEqual((high - low) / (2 * 1.96), np.sqrt(252 / 1000), delta=0.06)
        # The same extra return every day is certain once the days are paired, though the runs' own intervals overlap.
        self.assertGreater(table.loc[("better - base", "annual"), "low"], 0)
        self.assertLess(table.loc[("better", "annual"), "low"], table.loc[("base", "annual"), "high"])

    def test_runs_on_different_days_are_refused(self) -> None:
        net = pd.DataFrame({"base": self.base, "short": self.base})
        net.iloc[:10, 1] = np.nan
        with self.assertRaises(ValueError):
            self.script.bootstrap(net, times=10)


if __name__ == "__main__":
    unittest.main()
