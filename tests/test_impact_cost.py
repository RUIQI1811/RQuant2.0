from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rquant.qlib_ext.exchange import SquareRootImpact

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "analysis" / "impact_cost.py"


@pytest.fixture(scope="module")
def module():
    spec = importlib.util.spec_from_file_location("impact_cost", SCRIPT)
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


def _impact(coefficient: float = 1.0) -> SquareRootImpact:
    days = pd.to_datetime(["2026-01-05", "2026-01-06"])
    volatility = pd.DataFrame({"A": [0.03, np.nan], "B": [0.02, 0.02], "C": [np.nan, np.nan]}, index=days)
    turnover = pd.DataFrame({"A": [1e7, np.nan], "B": [4e7, 4e7], "C": [np.nan, 0.0]}, index=days)
    return SquareRootImpact(coefficient, volatility, turnover)


def test_impact_grows_with_the_square_root_of_participation() -> None:
    # 100,000 CNY of a stock that trades 10 million a day: sqrt(1%) = 0.1 of its 3% daily volatility.
    assert _impact().ratio("A", "2026-01-05", 1e5) == pytest.approx(0.003)
    assert _impact().ratio("A", "2026-01-05", 4e5) == pytest.approx(0.006)
    assert _impact(0.5).ratio("A", "2026-01-05", 1e5) == pytest.approx(0.0015)


def test_a_stock_without_recent_trading_uses_its_last_values_then_the_median() -> None:
    assert _impact().ratio("A", "2026-01-06", 1e5) == pytest.approx(0.003)
    # C never had values: the day's median across stocks, B's 2% and 40 million.
    assert _impact().ratio("C", "2026-01-06", 1e5) == pytest.approx(0.02 * np.sqrt(1e5 / 4e7))


def test_capital_losing_interpolates_between_the_tested_accounts(module) -> None:
    capitals = [200_000, 1_000_000, 5_000_000]
    # A loss exactly proportional to the square root of the account: a quarter is lost at 2 million.
    lost = [0.25 * np.sqrt(capital / 2e6) for capital in capitals]
    assert module.capital_losing(0.25, capitals, lost) == "约 200 万"
    assert module.capital_losing(0.25, capitals, [0.3, 0.4, 0.5]) == "不到 20 万"
    assert module.capital_losing(0.25, capitals, [0.01, 0.02, 0.03]) == "超过 500 万"


def test_summarise_counts_only_the_window(module) -> None:
    days = pd.to_datetime(["2021-12-31", "2022-01-04", "2022-01-05"])
    cost = pd.Series([0.5, 0.001, 0.001], index=days)
    net = pd.Series([-0.9, 0.01, 0.01], index=days)
    trades = pd.DataFrame({"datetime": days, "value": [1.0, 1000.0, 3000.0], "cost": [1.0, 1.0, 3.0]})
    row = module.summarise(net, cost, trades, "2022-01-01")
    assert row["max_drawdown"] == 0.0
    assert row["cost_bp"] == pytest.approx(10.0)
    assert row["cost_annual"] == pytest.approx(0.252)
    assert row["median_trade"] == 2000.0
