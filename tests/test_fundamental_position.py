"""Publication dates, ETF creations and causality of scripts/analysis/fundamental_position.py."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "analysis"))

from fundamental_position import (  # noqa: E402
    etf_flow,
    four_quarters,
    market_day,
    monthly,
    on_trading_days,
    rank_ic,
    shares,
)


def test_macro_numbers_count_only_once_public():
    gdp = pd.DataFrame({"quarter": ["2024Q4", "2025Q1", "2024Q1"], "gdp": [100.0, 30.0, 20.0]})
    value = four_quarters(gdp)
    assert value[pd.Timestamp("2025-02-01")] == 100 and value[pd.Timestamp("2025-05-01")] == 100 - 20 + 30
    m2 = monthly(pd.DataFrame({"month": ["202412", "202411"], "m2": [2.0, 1.0]}), "m2")
    assert m2[pd.Timestamp("2025-01-16")] == 2 and m2[pd.Timestamp("2024-12-16")] == 1


def test_a_split_is_not_a_creation():
    days = ["20250102", "20250103", "20250106", "20250107"]
    share = pd.DataFrame({"ts_code": "510300.SH", "trade_date": days, "fd_share": [100.0, 100.0, 200.0, 250.0]})
    nav = pd.DataFrame({"ts_code": "510300.SH", "nav_date": days, "unit_nav": [2.0, 2.2, 1.1, 1.1],
                        "adj_nav": [2.0, 2.2, 2.2, 2.2]})
    value, flow = etf_flow(share, nav)
    np.testing.assert_allclose(value["510300.SH"], [200, 220, 220, 275])
    np.testing.assert_allclose(flow["510300.SH"].iloc[1:], [0, 0, 55], atol=1e-9)


def test_market_day_compares_profits_of_the_same_stocks():
    then = pd.DataFrame({"total_mv": [100.0, 100.0], "pe_ttm": [10.0, 20.0], "pb": 2.0, "dv_ttm": 1.0}, ["a", "b"])
    now = pd.DataFrame({"total_mv": [120.0, 100.0, 500.0], "pe_ttm": [10.0, np.nan, 5.0], "pb": [0.9, 2, np.nan],
                        "dv_ttm": [5.0, np.nan, 0.0]}, ["a", "b", "new"])
    row = market_day(now, then)
    assert row["cap"] == 720 and row["earned"] == 112 and row["dividend"] == 6 and row["below_book"] == 0.5
    np.testing.assert_allclose(row["growth"], 12 / 15 - 1)


def test_weekend_amounts_fall_on_the_next_trading_day():
    index = pd.DatetimeIndex(["2025-01-03", "2025-01-06"])
    amount = pd.Series([1.0, 2.0, 4.0], pd.DatetimeIndex(["2025-01-04", "2025-01-06", "2025-01-07"]))
    assert on_trading_days(amount, index).tolist() == [0.0, 3.0]


def test_shares_use_only_the_past():
    index = pd.bdate_range("2015-01-01", periods=900)
    rng = np.random.default_rng(1)
    names = ["V1 cap/GDP", "V2 x", "G1 x", "I1 x", "N1 x"]
    x = pd.DataFrame(rng.normal(size=(900, 5)).cumsum(axis=0), index, names)
    team = pd.DataFrame({"big": rng.random(900) > 0.98}, index)
    board = pd.Series(rng.normal(0, 0.01, 900), index)
    before = shares(x, team, board)
    late = pd.Series(np.arange(900) >= 600, index)
    after = shares(x.where(~late, 99.0), team.where(~late, True), board.mask(late, -0.05))
    pd.testing.assert_frame_equal(before.iloc[:600], after.iloc[:600])
    assert before.iloc[:249].isna().all().all() and before.iloc[700:].notna().all().all()
    assert before.iloc[700:].stack().between(0, 1).all()


def test_rank_ic_leaves_a_span_without_data_empty():
    index = pd.bdate_range("2010-01-01", periods=800)
    signal = pd.Series(np.random.default_rng(2).normal(size=800), index)
    returns = pd.Series(np.expm1(signal.shift(1).to_numpy() * 0.01), index)
    table = rank_ic(signal.to_frame("a"), returns, 1, {"before": ("2000", "2007"), "after": ("2010", "2013")})
    assert pd.isna(table.loc["a", "before"]) and table.loc["a", "after"].startswith("+1.00")
