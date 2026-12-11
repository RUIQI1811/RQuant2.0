from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rquant.data.minutes import SLOTS
from rquant.workflow.t0 import FORCE_EXIT, limit_prices, price_paths
from rquant.workflow.t0_model import (
    DECISION_SLOTS,
    FEATURES,
    HORIZON,
    MODEL_RULES,
    ModelRule,
    add_market_features,
    intraday_features,
    microcap_pool,
    simulate_model,
)


def _grid(rows: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    close = 10.0 * np.exp(np.cumsum(rng.normal(0, 0.002, (rows, SLOTS)), axis=1))
    volume = rng.integers(100, 1000, (rows, SLOTS)).astype(float) * 100
    return close, volume, close * volume


def _features(close, volume, amount):
    bar_vwap, cum_vwap = price_paths(close, volume, amount)
    rows = close.shape[0]
    pre = np.full(rows, 10.0)
    up, down = limit_prices(pre, np.zeros(rows, dtype=bool))
    return intraday_features(close, volume, bar_vwap, cum_vwap, pre, up, down, np.full(rows, 0.03), np.full(rows, 5e6))


def test_features_use_only_bars_up_to_the_decision_minute() -> None:
    close, volume, amount = _grid(3)
    base, _ = _features(close, volume, amount)
    for column, slot in enumerate(DECISION_SLOTS):
        changed_close, changed_volume = close.copy(), volume.copy()
        changed_close[:, slot + 1 :] *= 1.07
        changed_volume[:, slot + 1 :] *= 3.0
        changed, _ = _features(changed_close, changed_volume, changed_close * changed_volume)
        for name, values in base.items():
            np.testing.assert_allclose(changed[name][:, column], values[:, column], rtol=1e-6, err_msg=name)


def test_feature_definitions() -> None:
    close, volume, amount = _grid(2)
    features, _ = _features(close, volume, amount)
    slot, column = int(DECISION_SLOTS[3]), 3
    assert features["r5"][0, column] == pytest.approx(np.log(close[0, slot] / close[0, slot - 5]), rel=1e-5)
    assert features["r_open"][1, column] == pytest.approx(np.log(close[1, slot] / close[1, 0]), rel=1e-5)
    vwap = amount[0, : slot + 1].sum() / volume[0, : slot + 1].sum()
    assert features["dev"][0, column] == pytest.approx(close[0, slot] / vwap - 1.0, rel=1e-4)
    share = volume[0, slot - 4 : slot + 1].sum() / volume[0, : slot + 1].sum()
    assert features["vol5_share"][0, column] == pytest.approx(share, rel=1e-5)
    assert features["vol_pace"][0, column] == pytest.approx(volume[0, : slot + 1].sum() / 5e6, rel=1e-5)
    assert features["time"][0, column] == pytest.approx(slot / 240)


def test_label_is_the_next_minute_fill_to_horizon_fill() -> None:
    close, volume, amount = _grid(1)
    _, label = _features(close, volume, amount)
    first, last = int(DECISION_SLOTS[0]), int(DECISION_SLOTS[-1])
    assert label[0, 0] == pytest.approx(np.log(close[0, first + 1 + HORIZON] / close[0, first + 1]), rel=1e-5)
    # The last decision minute's horizon runs past 14:55, so the label ends at the forced exit.
    assert label[0, -1] == pytest.approx(np.log(close[0, FORCE_EXIT] / close[0, last + 1]), rel=1e-5)


def test_market_features_average_pool_rows_only() -> None:
    frame = pd.DataFrame(
        {
            "datetime": pd.Timestamp("2024-01-02"),
            "slot": 15,
            "in_pool": [True, True, False],
            "r5": [0.01, 0.03, 0.5],
            "r30": [0.0, 0.02, 0.5],
            "r_open": [0.0, 0.0, 0.0],
            "dev": [0.0, 0.0, 0.0],
        }
    )
    out = add_market_features(frame)
    assert out["mkt_r5"].tolist() == pytest.approx([0.02] * 3)
    assert out["rel_r30"].tolist() == pytest.approx([-0.01, 0.01, 0.49])
    assert {f"mkt_{name}" for name in ("r5", "r30", "r_open", "dev")} <= set(FEATURES)


def test_microcap_pool_takes_the_smallest_screened_stocks() -> None:
    days = pd.bdate_range("2024-01-01", periods=12)
    names = ["A", "B", "C", "D"]
    panel = lambda value: pd.DataFrame(value, index=days, columns=names)  # noqa: E731
    panels = {
        "member": panel(True),
        "amount": panel(6e6),
        "raw_close": panel(5.0),
        "total_mv": panel([[1.0, 2.0, 3.0, 4.0]] * 12),
    }
    panels["raw_close"]["A"] = 1.5  # below 2 yuan
    panels["amount"]["B"] = 1e6  # too little turnover
    pool = microcap_pool(panels, size=1)
    assert pool.iloc[-1].tolist() == [False, False, True, False]
    # Fewer than 10 days of turnover: no pool yet.
    assert not pool.iloc[5].any()


def _flat_day(prices: dict[int, float]) -> tuple[np.ndarray, ...]:
    close = pd.Series(np.full(SLOTS, np.nan))
    for slot, price in prices.items():
        close[slot] = price
    close = close.ffill().to_numpy()[None, :]
    volume = np.full((1, SLOTS), 100_000.0)
    return close, volume, close * volume


def test_simulate_model_trades_forecasts_beyond_the_threshold() -> None:
    close, volume, amount = _flat_day({0: 10.0, 21: 9.8})
    bar_vwap, _ = price_paths(close, volume, amount)
    up, down = limit_prices(np.array([10.0]), np.array([False]))
    forecast = np.full((1, len(DECISION_SLOTS)), 0.0)
    forecast[0, 1] = -0.003  # decision at slot 20
    rule = ModelRule("m", 0.0025, "both")
    result = simulate_model(rule, forecast, close, volume, bar_vwap, up, down, np.array([500.0]), np.array([500.0]))
    assert result["side"][0] == -1
    assert result["entry_slot"][0] == 21
    assert result["exit_slot"][0] == 21 + HORIZON
    assert result["entry_price"][0] == pytest.approx(9.8)
    # Below the threshold, or a buy forecast with the sell-first rule: no trade.
    weak = simulate_model(
        ModelRule("w", 0.004, "both"), forecast, close, volume, bar_vwap, up, down, np.array([500.0]), np.array([500.0])
    )
    assert weak["side"][0] == 0
    forecast[0, 1] = 0.003
    sell_only = simulate_model(
        ModelRule("s", 0.0025, "sell_first"),
        forecast,
        close,
        volume,
        bar_vwap,
        up,
        down,
        np.array([500.0]),
        np.array([500.0]),
    )
    assert sell_only["side"][0] == 0


def test_simulate_model_late_trade_closes_from_the_forced_exit() -> None:
    close, volume, amount = _flat_day({0: 10.0})
    bar_vwap, _ = price_paths(close, volume, amount)
    up, down = limit_prices(np.array([10.0]), np.array([False]))
    forecast = np.full((1, len(DECISION_SLOTS)), np.nan)
    forecast[0, -1] = 0.01  # 14:30
    result = simulate_model(
        MODEL_RULES[0], forecast, close, volume, bar_vwap, up, down, np.array([500.0]), np.array([500.0])
    )
    assert result["side"][0] == 1
    assert result["exit_slot"][0] == FORCE_EXIT
