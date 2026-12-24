"""The exposure arithmetic of scripts/analysis/market_timing.py."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "analysis"))

from market_timing import FEE, as_known, hold_between, simulate  # noqa: E402


def test_exit_at_the_open_keeps_the_overnight_move_and_unsellable_shares():
    days = pd.bdate_range("2024-01-01", periods=3)
    d = pd.DataFrame({"strat": [0.01, -0.05, 0.02], "strat_night": [0.0, -0.03, 0.0], "stuck": [0.0, 0.2, 0.0]}, days)
    full, _ = simulate(np.ones((3, 1)), d)
    np.testing.assert_allclose(full[:, 0], d["strat"])
    returns, weights = simulate(np.array([[1.0], [0.0], [0.0]]), d)
    np.testing.assert_allclose(weights[:, 0], [1.0, 0.2, 0.0])
    day = 0.95 / 0.97 - 1
    np.testing.assert_allclose(returns[1, 0], 0.97 * (1 + 0.2 * day) * (1 - FEE - 0.8 * 0.0005) - 1)


def test_signals_use_only_what_was_known():
    days = pd.bdate_range("2024-01-01", periods=10)  # Monday; two full weeks
    weekly = hold_between(pd.DataFrame({"a": np.arange(10.0)}, days), "W")["a"]
    assert weekly.iloc[4:9].eq(4).all() and weekly.iloc[9] == 9
    series = pd.Series([1.0, 2.0], days[:2])
    assert as_known(series, days[1:2], True).item() == 2 and as_known(series, days[1:2], False).item() == 1
