from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rquant.data.minutes import SLOTS
from rquant.workflow.t0 import (
    COSTS,
    ENTRY_FIRST,
    FORCE_EXIT,
    RULES,
    CostSchedule,
    T0Rule,
    cash_per_holding,
    day_grids,
    limit_prices,
    overnight_shares,
    price_paths,
    rv_threshold,
    simulate,
    trade_costs,
)

REVERT = T0Rule("revert", "revert", 0.5, 1.0, "both")


def _day(prices: dict[int, float], volume: float = 10_000.0) -> tuple[np.ndarray, ...]:
    """One stock-day: price steps at the given slots (held until the next step), constant volume each minute."""
    close = np.full(SLOTS, np.nan)
    for slot, price in prices.items():
        close[slot] = price
    close = pd.Series(close).ffill().to_numpy()
    vol = np.full(SLOTS, volume)
    amount = close * vol
    return close[None, :], vol[None, :], amount[None, :]


def _run(rule, close, vol, amount, *, pre=10.0, rv=0.02, sell=1000.0, buy=1000.0):
    bar_vwap, cum_vwap = price_paths(close, vol, amount)
    up, down = limit_prices(np.array([pre]), np.array([False]))
    return simulate(rule, close, vol, bar_vwap, cum_vwap, up, down, np.array([rv]), np.array([sell]), np.array([buy]))


def test_revert_sells_above_vwap_and_buys_back_at_vwap_next_minute() -> None:
    close, vol, amount = _day({0: 10.0, 30: 10.5, 31: 10.6, 40: 9.9})
    result = _run(REVERT, close, vol, amount)
    assert result["side"][0] == -1
    # The signal is the 10.5 close of minute 30; it fills at minute 31's VWAP, not at the signalling minute's price.
    assert result["entry_slot"][0] == 31
    assert result["entry_price"][0] == pytest.approx(10.6)
    # Minute 40 closes below the running VWAP; the buy-back fills at minute 41.
    assert result["exit_slot"][0] == 41
    assert result["exit_price"][0] == pytest.approx(9.9)
    assert not result["stuck"][0]


def test_no_signal_inside_first_quarter_hour_or_without_volatility() -> None:
    close, vol, amount = _day({0: 10.0, 5: 10.5, 10: 10.0})
    # The spike at 09:35 is not traded; the first signal is at the 09:45 close, filled at 09:46.
    assert _run(REVERT, close, vol, amount)["entry_slot"][0] == ENTRY_FIRST + 1
    close, vol, amount = _day({0: 10.0, 30: 10.5, 40: 9.9})
    assert _run(REVERT, close, vol, amount, rv=np.nan)["side"][0] == 0


def test_buy_first_needs_cash_and_sell_first_rule_ignores_it() -> None:
    close, vol, amount = _day({0: 10.0, 30: 9.5, 40: 10.2})
    assert _run(REVERT, close, vol, amount)["side"][0] == 1
    # Without cash (or with the sell-first rule) the dip is skipped; the later rise above VWAP sells first instead.
    assert _run(REVERT, close, vol, amount, buy=0.0)["entry_slot"][0] > 40
    sell_only = T0Rule("s", "revert", 0.5, 1.0, "sell_first")
    assert _run(sell_only, close, vol, amount)["side"][0] == -1
    assert _run(sell_only, close, vol, amount)["entry_slot"][0] > 40


def test_trend_takes_the_other_side() -> None:
    close, vol, amount = _day({0: 10.0, 30: 10.5, 40: 9.9})
    trend = T0Rule("t", "trend", 0.5, 1.0, "both")
    result = _run(trend, close, vol, amount)
    assert result["side"][0] == 1
    assert result["exit_price"][0] == pytest.approx(9.9)


def test_participation_cap_blocks_thin_minutes() -> None:
    close, vol, amount = _day({0: 10.0, 30: 10.5, 40: 9.9}, volume=4_000.0)
    # 1,000 shares need 5,000 shares of minute volume at 20% participation.
    assert _run(REVERT, close, vol, amount)["side"][0] == 0
    assert _run(REVERT, close, vol, amount, sell=800.0)["side"][0] == -1


def test_forced_exit_and_stuck_at_the_up_limit() -> None:
    # Sold first at 10.5, the price never comes back: closed at 14:55.
    close, vol, amount = _day({0: 10.0, 30: 10.5, 31: 10.8})
    result = _run(REVERT, close, vol, amount)
    assert result["exit_slot"][0] == FORCE_EXIT
    assert result["exit_price"][0] == pytest.approx(10.8)
    # Locked at the 11.00 up limit from minute 100: the buy-back cannot fill and is flagged stuck at the last price.
    close, vol, amount = _day({0: 10.0, 30: 10.5, 31: 10.6, 100: 11.0})
    result = _run(REVERT, close, vol, amount)
    assert result["stuck"][0]
    assert result["exit_slot"][0] == SLOTS
    assert result["exit_price"][0] == pytest.approx(11.0)


def test_limit_prices_round_half_up() -> None:
    up, down = limit_prices(np.array([10.05, 3.33]), np.array([False, True]))
    assert up.tolist() == pytest.approx([11.06, 3.50])
    assert down.tolist() == pytest.approx([9.05, 3.16])


def test_overnight_shares_are_the_lots_held_through_both_closes() -> None:
    positions = pd.DataFrame(
        {
            "datetime": ["2024-01-02", "2024-01-02", "2024-01-03", "2024-01-03", "2024-01-04"],
            "instrument": ["sh600000", "SZ000001", "SH600000", "SZ000002", "SH600000"],
            "shares": [1000.0, 500.0, 649.9999, 300.0, 900.0],
        }
    )
    held = overnight_shares(positions)
    assert held.to_dict("records") == [
        {"datetime": pd.Timestamp("2024-01-03"), "instrument": "SH600000", "overnight": 600.0},
        {"datetime": pd.Timestamp("2024-01-04"), "instrument": "SH600000", "overnight": 600.0},
    ]


def test_cash_per_holding_uses_the_previous_close() -> None:
    portfolio = pd.DataFrame({"datetime": ["2024-01-02", "2024-01-03"], "cash": [10_000.0, 4_000.0]})
    positions = pd.DataFrame(
        {"datetime": ["2024-01-02", "2024-01-02", "2024-01-03"], "instrument": ["A", "B", "A"], "shares": [1, 1, 1]}
    )
    cash = cash_per_holding(portfolio, positions)
    assert cash.tolist() == [0.0, 5_000.0]


def test_rv_threshold_uses_only_earlier_days() -> None:
    days = pd.bdate_range("2024-01-01", periods=12)
    frame = pd.DataFrame({"instrument": "SH600000", "datetime": days, "rv": np.arange(12, dtype=float)})
    rv = rv_threshold(frame).set_index("datetime")["rv20"]
    assert np.isnan(rv.iloc[9])
    assert rv.iloc[10] == pytest.approx(np.mean(np.arange(10)))
    assert rv.iloc[11] == pytest.approx(np.mean(np.arange(11)))


def test_trade_costs_minimum_commission_and_stamp_tax_change() -> None:
    trades = pd.DataFrame(
        {
            "datetime": pd.to_datetime(["2023-08-25", "2023-08-28"]),
            "side": [-1, 1],
            "shares": [100.0, 100.0],
            "entry_price": [10.0, 10.0],
            "exit_price": [9.9, 10.1],
        }
    )
    out = trade_costs(trades, COSTS[0])
    assert out["gross"].tolist() == pytest.approx([10.0, 10.0])
    # 1,000-yuan orders pay the 5-yuan minimum twice; stamp tax 0.1% before 2023-08-28, 0.05% from then.
    assert out["cost"].tolist() == pytest.approx([10.0 + 1.0, 10.0 + 1010.0 * 0.0005])
    low = trade_costs(trades, CostSchedule("x", 0.0001, 0.0))
    assert low["cost"].iloc[0] == pytest.approx(1000.0 * 0.0001 + 990.0 * 0.0001 + 1.0)


def test_day_grids_map_tushare_rows_to_slots() -> None:
    rows = pd.DataFrame(
        {
            "ts_code": ["600000.SH"] * 3,
            "trade_time": ["2024-01-02 09:30:00", "2024-01-02 09:31:00", "2024-01-02 15:00:00"],
            "open": [10.0, 10.0, 10.2],
            "close": [10.0, 10.1, 10.2],
            "vol": [100.0, 200.0, 300.0],
            "amount": [1000.0, 2020.0, 3060.0],
        }
    )
    keys, close, volume, amount = day_grids(rows)
    assert keys.to_dict("records") == [{"instrument": "SH600000", "datetime": pd.Timestamp("2024-01-02")}]
    assert close[0, 0] == 10.0 and close[0, 1] == 10.1 and close[0, 120] == 10.1 and close[0, 240] == 10.2
    assert volume[0].sum() == 600.0
    bar_vwap, cum_vwap = price_paths(close, volume, amount)
    assert bar_vwap[0, 1] == pytest.approx(10.1)
    assert np.isnan(bar_vwap[0, 2])
    assert cum_vwap[0, 240] == pytest.approx(6080.0 / 600.0)


def test_rule_grid_is_fixed() -> None:
    names = [rule.name for rule in RULES]
    assert len(names) == len(set(names)) == 15
    assert {rule.mode for rule in RULES} == {"revert", "trend"}
