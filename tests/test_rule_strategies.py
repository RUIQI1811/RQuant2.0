from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rquant.workflow.rule_strategies import (
    RuleParams,
    build_scores,
    dividend_pool,
    equal_weight_benchmark,
    microcap_score,
    return_volatility,
    scores_to_predictions,
    top_n,
    tradable_base,
    window_metrics,
    yearly_returns,
)

DAYS = 520
STOCKS = ["SH600000", "SH600001", "SZ000001", "SZ000002", "SZ000003"]
PARAMS = RuleParams(year_days=200, dividend_pool=2, microcap_pool=2, vol_window=60, vol_min_days=50)


def panel(values) -> pd.DataFrame:
    index = pd.bdate_range("2020-01-01", periods=DAYS)
    frame = pd.DataFrame(np.broadcast_to(np.asarray(values, dtype=float), (DAYS, len(STOCKS))).copy(), index=index)
    frame.columns = STOCKS
    return frame


def make_panels() -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(0)
    vol = np.array([0.01, 0.02, 0.03, 0.04, 0.05])
    returns = rng.normal(0.0, 1.0, (DAYS, len(STOCKS))) * vol
    close = panel(10.0) * np.cumprod(1 + returns, axis=0)
    return {
        "member": panel(1.0).astype(bool),
        "raw_close": panel([10.0, 10.0, 10.0, 10.0, 1.5]),
        "amount": panel([1e8, 1e8, 1e8, 1e7, 1e8]),
        "close": close,
        "total_mv": panel([5e6, 4e6, 3e6, 2e6, 1e6]),
        "dv_ttm": panel([1.0, 2.0, 3.0, 4.0, 5.0]),
        "pe_ttm": panel([10.0, 10.0, 10.0, 10.0, 10.0]),
    }


def test_tradable_base_applies_liquidity_price_and_membership() -> None:
    panels = make_panels()
    panels["member"].iloc[-1, 0] = False
    panels["amount"].iloc[-1, 1] = 0.0  # suspended / not traded today
    base = tradable_base(panels["member"], panels["raw_close"], panels["amount"], RuleParams())
    last = base.iloc[-1]
    assert not last["SH600000"]  # not a member today
    assert not last["SH600001"]  # did not trade today
    assert last["SZ000001"] and last["SZ000002"]  # 10M mean turnover passes the 5M floor
    assert not last["SZ000003"]  # under 2 CNY
    # The 20-day mean needs 10 traded days, so the first rows are never tradable.
    assert not base.iloc[:9].any().any()


def test_microcap_prefers_smaller_total_market_value() -> None:
    panels = make_panels()
    base = panels["member"]
    score = microcap_score(base, panels["total_mv"]).iloc[-1]
    assert list(score.sort_values(ascending=False).index) == STOCKS[::-1]
    panels["total_mv"].iloc[-1, 4] = 0.0
    assert np.isnan(microcap_score(base, panels["total_mv"]).iloc[-1]["SZ000003"])


def test_dividend_pool_needs_a_dividend_in_each_of_the_last_three_years_profits_and_payout() -> None:
    panels = make_panels()
    base = panels["member"]
    dv, pe = panels["dv_ttm"], panels["pe_ttm"]
    dv.iloc[-1 - 200, 0] = 0.0  # missed last year's dividend
    dv.iloc[-1 - 400, 1] = np.nan  # missed the dividend two years ago
    pe.iloc[-1, 2] = -5.0  # loss-making
    pe.iloc[-1, 3] = 30.0  # payout 4% * 30 = 120% of earnings
    pool = dividend_pool(base, dv, pe, PARAMS).iloc[-1]
    assert list(pool[pool].index) == ["SZ000003"]
    # Three yearly checks need two years of history: the first 400 rows are never in the pool.
    assert not dividend_pool(base, make_panels()["dv_ttm"], make_panels()["pe_ttm"], PARAMS).iloc[:400].any().any()


def test_top_n_and_lowvol_pick_within_the_top_yields() -> None:
    panels = make_panels()
    panels["raw_close"].iloc[:, 4] = 10.0
    scores = build_scores(panels, PARAMS, model=panels["dv_ttm"] * 0 + np.arange(len(STOCKS)))
    last = {name: score.iloc[-1] for name, score in scores.items()}
    assert set(last["dividend"].dropna().index) == set(STOCKS)
    # Top two yields are SZ000003 (5%) and SZ000002 (4%); the low-volatility pick ranks the calmer one first.
    assert set(last["dividend_lowvol"].dropna().index) == {"SZ000002", "SZ000003"}
    assert last["dividend_lowvol"]["SZ000002"] > last["dividend_lowvol"]["SZ000003"]
    # Overlays keep the model score only inside the rule pool.
    assert last["dividend_model"].dropna().to_dict() == {"SZ000002": 3.0, "SZ000003": 4.0}
    assert last["microcap_model"].dropna().to_dict() == {"SZ000002": 3.0, "SZ000003": 4.0}
    ranked = top_n(pd.DataFrame([[1.0, np.nan, 3.0, 2.0]]), 2).iloc[0].tolist()
    assert ranked == [False, False, True, True]


def test_return_volatility_skips_suspended_days() -> None:
    close = pd.DataFrame({"a": [10.0, 11.0, np.nan, 12.1, 13.31]})
    vol = return_volatility(close, window=4, min_days=3)
    returns = pd.Series([0.1, np.nan, 0.1, 0.1])
    assert vol.iloc[-1, 0] == pytest.approx(returns.std())


def test_scores_to_predictions_keeps_finite_scores_in_the_window() -> None:
    index = pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-06"])
    score = pd.DataFrame({"a": [1.0, np.nan, 3.0], "b": [np.nan, 2.0, 4.0]}, index=index)
    frame = scores_to_predictions(score, "2020-01-03", "2020-01-06")
    assert frame.to_dict("records") == [
        {"datetime": pd.Timestamp("2020-01-03"), "instrument": "b", "score": 2.0},
        {"datetime": pd.Timestamp("2020-01-06"), "instrument": "a", "score": 3.0},
        {"datetime": pd.Timestamp("2020-01-06"), "instrument": "b", "score": 4.0},
    ]


def test_equal_weight_benchmark_uses_previous_day_members_and_drops_outliers() -> None:
    index = pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-06"])
    close = pd.DataFrame({"a": [10.0, 11.0, 11.0], "b": [10.0, 9.0, 18.0], "c": [10.0, 10.0, 10.5]}, index=index)
    member = pd.DataFrame({"a": [True, True, True], "b": [True, True, True], "c": [False, True, True]}, index=index)
    bench = equal_weight_benchmark(member, close)
    assert bench.iloc[0] == 0.0
    assert bench.iloc[1] == pytest.approx((0.1 - 0.1) / 2)  # c joins only from the next day
    assert bench.iloc[2] == pytest.approx((0.0 + 0.05) / 2)  # b's +100% is dropped


def test_window_metrics_and_yearly_returns() -> None:
    index = pd.bdate_range("2020-12-30", periods=4)
    net = pd.Series([0.01, -0.02, 0.03, 0.0], index=index)
    metrics = window_metrics(net, pd.Series(0.01, index=index))
    nav = np.cumprod(1 + net.to_numpy())
    assert metrics["annual"] == pytest.approx(nav[-1] ** (252 / 4) - 1)
    assert metrics["max_drawdown"] == pytest.approx(nav[1] / nav[0] - 1)
    assert metrics["excess_annual"] == pytest.approx((net.mean() - 0.01) * 252)
    years = yearly_returns(net)
    assert years.loc[2020] == pytest.approx(1.01 * 0.98 - 1)
    assert years.loc[2021] == pytest.approx(1.03 - 1)
