"""Rule-based A-share strategies (micro-cap and dividend) as daily scores for the regular TopkDropout backtest.

Each strategy turns point-in-time data known at the close of day ``t`` into a score on ``t``; the scores are saved as a
run's ``predictions.parquet`` and backtested by ``PortfolioBacktestRunner`` exactly like model predictions (trade at the
next open, 100-share lots, T+1, suspension and price-limit rules, commission and stamp tax). A stock without a score
on a day is outside the strategy's pool that day, so TopkDropout sells it first.

The rules and every threshold in ``RuleParams`` were fixed before any backtest from common practice and economic
reasoning, not tuned on the test period:

* ``microcap`` (small-cap premium; the A-share shell value and retail-driven liquidity premium): the smallest total
  market values. Screens: traded today, 20-day mean turnover at least ``min_amount`` CNY and an unadjusted close of at
  least ``min_price`` CNY (the 1 CNY face-value delisting rule).
* ``dividend`` (high, sustained cash payout): the highest trailing-twelve-month dividend yield (Tushare ``dv_ttm``)
  among stocks that paid a dividend in each of the last ``dividend_years`` years (``dv_ttm`` > 0 today, one and two
  years ago), are profitable (``pe_ttm`` > 0) and pay out no more than ``max_payout`` of earnings
  (``dv_ttm * pe_ttm``), with the same liquidity and price screens.
* ``dividend_lowvol`` (the CSI dividend low-volatility construction): of the ``dividend_pool`` highest yields in the
  dividend pool, the lowest ``vol_window``-day daily-return volatility.
* ``*_model`` overlays: a pool from a rule (the ``microcap_pool`` smallest, or the ``dividend_pool`` highest yields)
  ranked by an existing model score, so the model only picks within the rule's pool.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class RuleParams:
    # Liquidity: mean daily turnover (CNY) over `amount_window` trading days, at least `amount_min_days` of them traded.
    min_amount: float = 5_000_000.0
    amount_window: int = 20
    amount_min_days: int = 10
    # Unadjusted close; stocks under 1 CNY for 20 days are delisted, so 2 CNY keeps a margin.
    min_price: float = 2.0
    # A dividend in each of the last `dividend_years` years: dv_ttm > 0 today and `year_days`, 2 * `year_days` ... ago.
    dividend_years: int = 3
    year_days: int = 242
    # Payout ratio dv_ttm (%) * pe_ttm / 100 = dividends / earnings.
    max_payout: float = 1.0
    # The overlays and the low-volatility variant pick within this many top-yield names.
    dividend_pool: int = 100
    vol_window: int = 242
    vol_min_days: int = 200
    # The micro-cap overlay picks within this many smallest names.
    microcap_pool: int = 300


SIGNALS = ("microcap", "microcap_model", "dividend", "dividend_lowvol", "dividend_model")
MODEL_SIGNALS = ("microcap_model", "dividend_model")


def tradable_base(member: Any, raw_close: Any, amount: Any, params: RuleParams) -> Any:
    """Universe members that traded today, with enough mean turnover and a price above ``min_price``."""
    mean_amount = amount.rolling(params.amount_window, min_periods=params.amount_min_days).mean()
    traded = amount.gt(0)
    return member.fillna(False).astype(bool) & traded & mean_amount.ge(params.min_amount) & raw_close.ge(
        params.min_price
    )


def microcap_score(base: Any, total_mv: Any) -> Any:
    """Higher for smaller total market value; NaN outside ``base``."""
    valid = base & total_mv.gt(0)
    return (-np.log(total_mv.where(valid))).where(valid)


def dividend_pool(base: Any, dv_ttm: Any, pe_ttm: Any, params: RuleParams) -> Any:
    """Stocks in ``base`` with a dividend in each of the last ``dividend_years`` years, profits and a payout of at most
    ``max_payout``."""
    paid = dv_ttm.gt(0)
    for year in range(1, params.dividend_years):
        paid &= dv_ttm.shift(year * params.year_days).gt(0)
    payout = dv_ttm * pe_ttm / 100.0
    return base & paid & pe_ttm.gt(0) & payout.le(params.max_payout)


def top_n(score: Any, n: int) -> Any:
    """True for the ``n`` highest finite scores of each row (ties by instrument order)."""
    ranks = score.rank(axis=1, ascending=False, method="first")
    return ranks.le(n) & score.notna()


def return_volatility(close: Any, window: int, min_days: int) -> Any:
    """Rolling standard deviation of daily close-to-close returns of adjusted prices (suspended days skipped)."""
    returns = close / close.ffill().shift(1) - 1.0
    return returns.rolling(window, min_periods=min_days).std()


def build_scores(panels: dict[str, Any], params: RuleParams, model: Any = None) -> dict[str, Any]:
    """Score panels (date x instrument, NaN outside the pool) of every signal.

    ``panels`` holds ``member``, ``raw_close``, ``amount`` (CNY), ``close`` (adjusted), ``total_mv``, ``dv_ttm`` and
    ``pe_ttm`` on one shared index and columns; ``model`` (same shape, optional) is the score the overlays rank by.
    """
    base = tradable_base(panels["member"], panels["raw_close"], panels["amount"], params)
    small = microcap_score(base, panels["total_mv"])
    pool = dividend_pool(base, panels["dv_ttm"], panels["pe_ttm"], params)
    yield_score = panels["dv_ttm"].where(pool)
    top_yield = top_n(yield_score, params.dividend_pool)
    volatility = return_volatility(panels["close"], params.vol_window, params.vol_min_days)
    scores = {
        "microcap": small,
        "dividend": yield_score,
        "dividend_lowvol": (-volatility).where(top_yield),
    }
    if model is not None:
        model = model.reindex(index=base.index, columns=base.columns)
        scores["microcap_model"] = model.where(top_n(small, params.microcap_pool))
        scores["dividend_model"] = model.where(top_yield)
    return scores


def scores_to_predictions(score: Any, start: Any, end: Any) -> Any:
    """Long ``datetime, instrument, score`` rows of the finite scores between ``start`` and ``end`` inclusive."""
    window = score.loc[(score.index >= pd.Timestamp(start)) & (score.index <= pd.Timestamp(end))]
    stacked = window.stack(future_stack=True).dropna()
    frame = stacked.rename("score").reset_index()
    frame.columns = ["datetime", "instrument", "score"]
    return frame.sort_values(["datetime", "instrument"], ignore_index=True)


def equal_weight_benchmark(member: Any, close: Any, max_abs_return: float = 0.25) -> Any:
    """Daily close-to-close return of the previous day's universe members, equally weighted, no cost.

    Members without a bar on either day are left out, and so are moves beyond ``max_abs_return`` (data errors and
    the first days after long suspensions), as in the earlier main-board benchmark.
    """
    returns = close / close.shift(1) - 1.0
    held = member.shift(1, fill_value=False).astype(bool) & returns.notna() & returns.abs().le(max_abs_return)
    return returns.where(held).mean(axis=1).fillna(0.0)


def window_metrics(net: Any, benchmark: Any | None = None, days_per_year: int = 252) -> dict[str, float]:
    """Compounded annual return, Sharpe, max drawdown, and (given ``benchmark``) arithmetic annual excess and IR."""
    net = net.dropna()
    nav = (1.0 + net).cumprod()
    annual = float(nav.iloc[-1] ** (days_per_year / len(net)) - 1.0)
    std = float(net.std(ddof=1))
    result = {
        "annual": annual,
        "sharpe": float(net.mean() / std * np.sqrt(days_per_year)) if std > 0 else float("nan"),
        "max_drawdown": float((nav / nav.cummax() - 1.0).min()),
        "days": float(len(net)),
    }
    if benchmark is not None:
        excess = net - benchmark.reindex(net.index).fillna(0.0)
        excess_std = float(excess.std(ddof=1))
        result["excess_annual"] = float(excess.mean() * days_per_year)
        result["information_ratio"] = (
            float(excess.mean() / excess_std * np.sqrt(days_per_year)) if excess_std > 0 else float("nan")
        )
    return result


def yearly_returns(net: Any) -> Any:
    """Compounded return of each calendar year."""
    return (1.0 + net).groupby(net.index.year).prod() - 1.0
