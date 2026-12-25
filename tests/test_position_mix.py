"""The portfolio bookkeeping of scripts/analysis/position_mix.py."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "analysis"))

from market_timing import FEE  # noqa: E402
from position_mix import ASSETS, OTHER_FEE, account, weights  # noqa: E402


def _returns(days: int) -> pd.DataFrame:
    rng = np.random.default_rng(5)
    index = pd.bdate_range("2024-01-01", periods=days)
    return pd.DataFrame(rng.normal(0, 0.01, (days, 5)), index, [*ASSETS, "cash"])


def test_a_decision_trades_at_the_next_close_and_pays_once():
    r = _returns(6)
    target = pd.DataFrame(np.nan, r.index, ASSETS)
    target.iloc[0] = [1.0, 0.0, 0.0, 0.0]
    target.iloc[2] = [0.5, 0.5, 0.0, 0.0]
    net, held = account(target, r)
    np.testing.assert_allclose(net.iloc[:3], r["strat"].iloc[:3])
    cost = 0.5 * (FEE + 0.0005 + OTHER_FEE)
    np.testing.assert_allclose(net.iloc[3], (1 + r["strat"].iloc[3]) * (1 - cost) - 1)
    np.testing.assert_allclose(net.iloc[4], r[["strat", "bond"]].iloc[4].mean())
    a, b = (1 + r[["strat", "bond"]].iloc[4]) / 2
    np.testing.assert_allclose(held.iloc[5, :2], [a / (a + b), b / (a + b)])


def test_idle_money_earns_cash():
    r = _returns(4)
    target = pd.DataFrame(np.nan, r.index, ASSETS)
    target.iloc[0] = [0.4, 0.0, 0.0, 0.0]
    np.testing.assert_allclose(account(target, r)[0].iloc[0], 0.4 * r["strat"].iloc[0] + 0.6 * r["cash"].iloc[0])


def test_weights_use_only_the_past_and_never_borrow():
    r = _returns(600)
    changed = r.copy()
    changed.iloc[500:] = 0.03
    before, after = weights(r), weights(changed)
    for case, w in before.items():
        pd.testing.assert_frame_equal(w.iloc[:500], after[case].iloc[:500])
        assert (w.dropna() >= 0).all().all() and (w.dropna().sum(axis=1) <= 1 + 1e-9).all()
