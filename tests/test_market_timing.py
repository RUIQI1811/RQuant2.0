"""The exposure arithmetic of scripts/analysis/market_timing.py."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "analysis"))

from market_timing import FEE, as_known, hold_between, simulate  # noqa: E402
from market_timing_long import exposure, hmm_probability, hysteresis, low_lag_trend, whole_cases  # noqa: E402


def test_exit_at_the_open_keeps_the_overnight_move_and_unsellable_shares():
    days = pd.bdate_range("2024-01-01", periods=3)
    d = pd.DataFrame({"strat": [0.01, -0.05, 0.02], "strat_night": [0.0, -0.03, 0.0], "stuck": [0.0, 0.2, 0.0]}, days)
    full, _ = simulate(np.ones((3, 1)), d)
    np.testing.assert_allclose(full[:, 0], d["strat"])
    returns, weights = simulate(np.array([[1.0], [0.0], [0.0]]), d)
    np.testing.assert_allclose(weights[:, 0], [1.0, 0.2, 0.0])
    day = 0.95 / 0.97 - 1
    np.testing.assert_allclose(returns[1, 0], 0.97 * (1 + 0.2 * day) * (1 - 0.8 * (FEE + 0.0005)) - 1)


def test_signals_use_only_what_was_known():
    days = pd.bdate_range("2024-01-01", periods=10)  # Monday; two full weeks
    weekly = hold_between(pd.DataFrame({"a": np.arange(10.0)}, days), "W")["a"]
    assert weekly.iloc[4:9].eq(4).all() and weekly.iloc[9] == 9
    series = pd.Series([1.0, 2.0], days[:2])
    assert as_known(series, days[1:2], True).item() == 2 and as_known(series, days[1:2], False).item() == 1


def test_long_rules_use_only_the_past() -> None:
    returns = pd.Series(np.random.default_rng(1).normal(0, 0.01, 900), pd.bdate_range("2017-01-02", periods=900))
    changed = returns.copy()
    changed.iloc[800:] = -0.05
    for rule in (lambda r: low_lag_trend((1 + r).cumprod(), 60), lambda r: hmm_probability(r, 2019)):
        pd.testing.assert_series_equal(rule(returns).iloc[:800], rule(changed).iloc[:800])
    state = hysteresis(pd.Series([0.0, 0.8, 0.1, -0.8, 0.0]), 0.7, -0.7)
    assert state.isna().iloc[0] and state.iloc[1:].tolist() == [1.0, 1.0, 0.0, 0.0]


def test_negative_weight_uses_the_signal_upside_down():
    up = np.linspace(0, 1, 400)
    rank = pd.DataFrame({"a": up, "b": 1 - up}, pd.bdate_range("2020-01-01", periods=400))
    dynamic, switch = exposure(rank, pd.Series({"a": 0.2, "b": -0.1}))
    assert dynamic.iloc[-1] == 1 and switch.iloc[0] == 0 and switch.iloc[-1] == 1


def test_whole_sample_pick_keeps_real_signals_and_trades_the_day_after():
    rng = np.random.default_rng(3)
    days = pd.bdate_range("2015-01-01", periods=1500)
    state = pd.Series(np.repeat(rng.integers(0, 2, 50), 30), days)
    market = (state - 0.5) * 0.01 + rng.normal(0, 0.002, 1500)
    ahead = market.rolling(20).sum().shift(-20).ffill().rank(pct=True)
    rank = pd.DataFrame({"good": ahead, "bad": 1 - ahead.shift(3).bfill()})
    target, picks = whole_cases(rank, market)
    assert list(picks["P"].index) == ["good"] and picks["S"].index.tolist() == ["good"]  # "bad" is a near-copy
    friday = target.index[target.index.weekday == 4][100]
    switch = (rank["good"] > 0.5).astype(float)
    after = target["Pe-B"].loc[friday:].iloc[1:6]
    assert after.eq(switch[friday]).all()
