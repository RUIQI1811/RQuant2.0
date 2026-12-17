"""Intraday T0 overlay ("底仓做 T") on the overnight shares of a daily book, simulated on Tushare one-minute bars.

A-share stocks settle T+1: shares bought today cannot be sold today, but shares held overnight can. A T0 trade uses
them: on day D the shares held at D-1's close and still held after D's opening trades (``overnight_shares``) are
traded in a round trip inside the day, so the book is the same at D's close and the overlay adds
``(sell price - buy price) x shares - costs`` to that day's P&L.

The rules are fixed before any backtest (``RULES``); nothing is fitted:

* Signal: at each minute's close from 09:45 to 14:30 the deviation ``dev = close / VWAP - 1``, where VWAP is the
  day's cumulative volume-weighted price through that minute (opening auction included), is compared with
  ``k x rv20``; ``rv20`` is the stock's mean daily realised volatility (``minute_daily`` ``rv``) over the 20 trading
  days before D, so a day's threshold uses no information from that day.
* ``revert`` (classic 做 T): ``dev > threshold`` sells first (反 T) and buys back once ``dev <= 0``; ``dev <
  -threshold`` buys first (正 T, needs cash) and sells the overnight shares once ``dev >= 0``. ``trend`` takes the
  opposite side (diagnostic: it shows whether the deviation continues rather than reverts).
* One round trip per stock per day. Whatever is open at 14:55 is closed from that minute on; the 15:00 bar is the
  closing auction. A position that still cannot be closed (no prints, or locked at the limit) is closed at the day's
  last price and flagged ``stuck``.
* Fills: a signal at minute ``t``'s close fills at minute ``t + 1``'s VWAP (its amount over its volume), only when
  the order is at most ``PARTICIPATION`` of that minute's volume (except the closing auction), a buy only when the
  minute did not close at the up limit and a sell only when it did not close at the down limit.
* Size: ``size`` of the overnight shares in whole lots of 100; buy-first trades are further capped by the book's
  cash at D-1's close split evenly over its holdings.

Costs (``CostSchedule``) are charged per order: commission with a minimum per order and the sell-side stamp tax
(0.1% before 2023-08-28, 0.05% after), as in the daily backtests.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from rquant.data.minutes import SLOTS, _first_valid, _forward_fill, minute_slots
from rquant.qlib_ext.exchange import STAMP_TAX_CHANGE_DATE

ENTRY_FIRST = 15  # 09:45 bar: no signals during the first quarter hour
ENTRY_LAST = 210  # 14:30 bar
FORCE_EXIT = 235  # 14:55 bar
PARTICIPATION = 0.2
LOT = 100
RV_WINDOW = 20
RV_MIN_DAYS = 10
PRICE_SANITY = 0.05  # a minute VWAP further than this from the minute close is replaced by the close
EPS = 1e-9


@dataclass(frozen=True)
class T0Rule:
    name: str
    mode: str  # "revert" | "trend"
    k: float  # threshold in units of rv20
    size: float  # share of the overnight shares traded
    sides: str  # "both" | "sell_first"


def _rules() -> tuple[T0Rule, ...]:
    rules = []
    for k in (0.25, 0.5, 1.0):
        for size in (0.5, 1.0):
            for sides in ("both", "sell_first"):
                tag = "both" if sides == "both" else "sell"
                rules.append(T0Rule(f"revert_k{k:g}_s{size:g}_{tag}", "revert", k, size, sides))
    for k in (0.25, 0.5, 1.0):
        rules.append(T0Rule(f"trend_k{k:g}_s1_both", "trend", k, 1.0, "both"))
    return tuple(rules)


RULES = _rules()


@dataclass(frozen=True)
class CostSchedule:
    name: str
    commission_rate: float
    minimum_commission: float
    stamp_tax_before: float = 0.001
    stamp_tax_after: float = 0.0005


COSTS = (
    # The daily backtests' schedule (config/default.yaml): 0.03% commission, 5 yuan minimum.
    CostSchedule("default", 0.0003, 5.0),
    # A low-commission account (0.01%, no minimum), for comparison.
    CostSchedule("low", 0.0001, 0.0),
    # The user's account (Guojin, 2026-12-10): 0.01% commission, 5 yuan minimum.
    CostSchedule("user", 0.0001, 5.0),
)


def lots(shares: Any) -> Any:
    """Whole lots of 100 shares (shares from adjusted amounts are rounded to the nearest share first)."""
    return np.floor(np.round(np.asarray(shares, dtype=float)) / LOT) * LOT


def overnight_shares(positions: pd.DataFrame) -> pd.DataFrame:
    """Shares held at the previous day's close and still held at this day's close, per (datetime, instrument).

    ``positions`` is a backtest's ``positions.parquet`` (end-of-day ``shares`` per ``datetime`` and ``instrument``);
    the daily book trades at the open, so these shares are free to trade intraday after the opening trades and must
    be held again at the close. The first day of the book has none.
    """
    frame = positions[["datetime", "instrument", "shares"]].copy()
    frame["datetime"] = pd.to_datetime(frame["datetime"])
    frame["instrument"] = frame["instrument"].astype(str).str.upper()
    frame = frame[frame["shares"] > 0]
    wide = frame.pivot_table(index="datetime", columns="instrument", values="shares", aggfunc="sum").sort_index()
    wide = wide.fillna(0.0)
    held = np.minimum(wide.to_numpy(), wide.shift(1).fillna(0.0).to_numpy())
    result = pd.DataFrame(held, index=wide.index, columns=wide.columns).stack()
    result = result[result > 0].rename("overnight").reset_index()
    result["overnight"] = lots(result["overnight"])
    return result[result["overnight"] > 0].reset_index(drop=True)


def cash_per_holding(portfolio: pd.DataFrame, positions: pd.DataFrame) -> pd.Series:
    """The book's cash at the previous close split evenly over its holdings then, indexed by day."""
    port = portfolio.copy()
    port["datetime"] = pd.to_datetime(port["datetime"])
    port = port.set_index("datetime").sort_index()
    cash = port["cash"] if "cash" in port.columns else pd.Series(0.0, index=port.index)
    counts = positions[positions["shares"] > 0].groupby(pd.to_datetime(positions["datetime"]))["instrument"].nunique()
    counts = counts.reindex(port.index).fillna(0.0)
    per = (cash.clip(lower=0.0) / counts.where(counts > 0)).fillna(0.0)
    return per.shift(1).fillna(0.0)


def rv_threshold(minute_daily: pd.DataFrame) -> pd.DataFrame:
    """``rv20``: mean ``rv`` over the 20 trading days before each day (at least 10), per (datetime, instrument)."""
    frame = minute_daily[["instrument", "datetime", "rv"]].copy()
    frame["datetime"] = pd.to_datetime(frame["datetime"])
    frame["instrument"] = frame["instrument"].astype(str).str.upper()
    frame = frame.sort_values(["instrument", "datetime"])
    frame["rv20"] = frame.groupby("instrument", sort=False)["rv"].transform(
        lambda values: values.shift(1).rolling(RV_WINDOW, min_periods=RV_MIN_DAYS).mean()
    )
    return frame[["datetime", "instrument", "rv20"]].reset_index(drop=True)


def limit_prices(pre_close: Any, is_st: Any) -> tuple[Any, Any]:
    """Main-board up and down limits from the previous raw close: 10%, 5% under ST, rounded half up to the fen."""
    pre = np.asarray(pre_close, dtype=float)
    pct = np.where(np.asarray(is_st, dtype=bool), 0.05, 0.10)
    up = np.floor(pre * (1.0 + pct) * 100.0 + 0.5) / 100.0
    down = np.floor(pre * (1.0 - pct) * 100.0 + 0.5) / 100.0
    return up, down


def day_grids(frame: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """``(keys, close, volume, amount)`` of raw ``stk_mins`` rows: one row per (``instrument``, ``datetime``).

    241 slot columns as in ``rquant.data.minutes``: ``close`` carries the last close through minutes without a
    print (before the first print, its open); ``volume`` (shares) and ``amount`` (yuan) are zero without a print.
    """
    from rquant.data.canonical import ts_code_to_qlib

    stamps = pd.to_datetime(frame["trade_time"])
    work = pd.DataFrame(
        {
            "ts_code": frame["ts_code"].astype(str).to_numpy(),
            "day": stamps.dt.normalize().to_numpy(),
            "slot": minute_slots(stamps),
            "stamp": stamps.to_numpy(),
            "open": (frame["open"] if "open" in frame.columns else frame["close"]).astype(float).to_numpy(),
            "close": frame["close"].astype(float).to_numpy(),
            "vol": frame["vol"].astype(float).fillna(0.0).to_numpy(),
            "amount": frame["amount"].astype(float).fillna(0.0).to_numpy(),
        }
    ).sort_values(["ts_code", "day", "stamp"], kind="stable")
    bars = (
        work.groupby(["ts_code", "day", "slot"], sort=True)
        .agg(open=("open", "first"), close=("close", "last"), vol=("vol", "sum"), amount=("amount", "sum"))
        .reset_index()
    )
    keys = bars[["ts_code", "day"]].drop_duplicates().reset_index(drop=True)
    row_of = pd.MultiIndex.from_frame(keys).get_indexer(pd.MultiIndex.from_frame(bars[["ts_code", "day"]]))
    n = len(keys)
    slot = bars["slot"].to_numpy()
    close = np.full((n, SLOTS), np.nan)
    first_open = np.full((n, SLOTS), np.nan)
    volume = np.zeros((n, SLOTS))
    amount = np.zeros((n, SLOTS))
    close[row_of, slot] = bars["close"].to_numpy()
    first_open[row_of, slot] = bars["open"].to_numpy()
    volume[row_of, slot] = bars["vol"].to_numpy()
    amount[row_of, slot] = bars["amount"].to_numpy()
    close = _forward_fill(np, close)
    close = np.where(np.isnan(close), _first_valid(np, first_open)[:, None], close)
    close = np.where(close > 0, close, np.nan)
    out = pd.DataFrame(
        {"instrument": [ts_code_to_qlib(code) for code in keys["ts_code"]], "datetime": pd.to_datetime(keys["day"])}
    )
    return out, close, volume, amount


def price_paths(close: np.ndarray, volume: np.ndarray, amount: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(bar_vwap, cum_vwap)``: each minute's own VWAP (missing without a print) and the day's VWAP through it."""
    with np.errstate(divide="ignore", invalid="ignore"):
        bar_vwap = np.where(volume > 0, amount / volume, np.nan)
        odd = ~(np.abs(bar_vwap / close - 1.0) <= PRICE_SANITY)
        bar_vwap = np.where(odd & (volume > 0), close, bar_vwap)
        cum_volume = np.cumsum(volume, axis=1)
        cum_amount = np.cumsum(np.where(volume > 0, bar_vwap * volume, 0.0), axis=1)
        cum_vwap = np.where(cum_volume > 0, cum_amount / cum_volume, np.nan)
    return bar_vwap, cum_vwap


def simulate(
    rule: T0Rule,
    close: np.ndarray,
    volume: np.ndarray,
    bar_vwap: np.ndarray,
    cum_vwap: np.ndarray,
    up: np.ndarray,
    down: np.ndarray,
    rv20: np.ndarray,
    sell_first_shares: np.ndarray,
    buy_first_shares: np.ndarray,
) -> dict[str, np.ndarray]:
    """One round trip at most per row (stock-day); see the module docstring for the rules.

    Returns per row: ``side`` (-1 sold first, +1 bought first, 0 no trade), ``shares``, ``entry_price``,
    ``exit_price``, ``entry_slot``, ``exit_slot`` and ``stuck``.
    """
    rows = close.shape[0]
    state = np.zeros(rows, dtype=np.int8)  # 0 flat, 1 open, 2 done
    side = np.zeros(rows, dtype=np.int8)
    pending = np.zeros(rows, dtype=np.int8)
    exit_pending = np.zeros(rows, dtype=bool)
    shares = np.zeros(rows)
    entry_price = np.full(rows, np.nan)
    exit_price = np.full(rows, np.nan)
    entry_slot = np.full(rows, -1, dtype=np.int16)
    exit_slot = np.full(rows, -1, dtype=np.int16)
    sell_first = np.asarray(sell_first_shares, dtype=float)
    buy_first = np.asarray(buy_first_shares, dtype=float)
    if rule.sides == "sell_first":
        buy_first = np.zeros(rows)
    threshold = rule.k * np.asarray(rv20, dtype=float)
    usable = np.isfinite(threshold) & (threshold > 0)
    last = SLOTS - 1
    for t in range(SLOTS):
        traded = volume[:, t] > 0
        price = bar_vwap[:, t]
        buy_ok = traded & ~(close[:, t] >= up - EPS)
        sell_ok = traded & ~(close[:, t] <= down + EPS)
        # Entries signalled at the previous minute's close.
        size = np.where(pending > 0, buy_first, sell_first)
        liquid = volume[:, t] * PARTICIPATION >= size
        fill = (state == 0) & (pending != 0) & liquid & np.where(pending > 0, buy_ok, sell_ok)
        state[fill] = 1
        side[fill] = pending[fill]
        shares[fill] = size[fill]
        entry_price[fill] = price[fill]
        entry_slot[fill] = t
        pending[:] = 0
        # Exits signalled at the previous minute's close, or forced from 14:55.
        liquid = (volume[:, t] * PARTICIPATION >= shares) | (t == last)
        want = (state == 1) & (exit_pending | (t >= FORCE_EXIT)) & (entry_slot < t)
        fill = want & liquid & np.where(side > 0, sell_ok, buy_ok)
        state[fill] = 2
        exit_price[fill] = price[fill]
        exit_slot[fill] = t
        exit_pending[:] = False
        # Signals at this minute's close.
        with np.errstate(divide="ignore", invalid="ignore"):
            dev = close[:, t] / cum_vwap[:, t] - 1.0
        valid = usable & np.isfinite(dev)
        if ENTRY_FIRST <= t <= ENTRY_LAST:
            above = valid & (dev > threshold)
            below = valid & (dev < -threshold)
            if rule.mode == "revert":
                signal = np.where(above, -1, np.where(below, 1, 0))
            else:
                signal = np.where(above, 1, np.where(below, -1, 0))
            signal = np.where(((signal < 0) & (sell_first <= 0)) | ((signal > 0) & (buy_first <= 0)), 0, signal)
            pending = np.where(state == 0, signal, 0).astype(np.int8)
        if t < FORCE_EXIT:
            back = side * dev >= 0 if rule.mode == "revert" else side * dev <= 0
            exit_pending = (state == 1) & valid & back
    stuck = state == 1
    exit_price[stuck] = close[stuck, last]
    exit_slot[stuck] = SLOTS
    return {
        "side": side,
        "shares": shares,
        "entry_price": entry_price,
        "exit_price": exit_price,
        "entry_slot": entry_slot,
        "exit_slot": exit_slot,
        "stuck": stuck,
    }


def trade_costs(trades: pd.DataFrame, schedule: CostSchedule) -> pd.DataFrame:
    """Add ``sell_value``, ``buy_value``, ``gross``, ``cost`` and ``net`` (yuan) to simulated round trips."""
    out = trades.copy()
    sold_first = out["side"] < 0
    sell_price = np.where(sold_first, out["entry_price"], out["exit_price"])
    buy_price = np.where(sold_first, out["exit_price"], out["entry_price"])
    out["sell_value"] = out["shares"] * sell_price
    out["buy_value"] = out["shares"] * buy_price
    out["gross"] = out["sell_value"] - out["buy_value"]
    days = pd.to_datetime(out["datetime"]).dt.date
    stamp = (
        np.where(days >= STAMP_TAX_CHANGE_DATE, schedule.stamp_tax_after, schedule.stamp_tax_before)
        * out["sell_value"].to_numpy()
    )

    def commission(values: Any) -> Any:
        values = np.asarray(values, dtype=float)
        return np.where(values > 0, np.maximum(schedule.minimum_commission, values * schedule.commission_rate), 0.0)

    out["cost"] = commission(out["sell_value"]) + commission(out["buy_value"]) + stamp
    out["net"] = out["gross"] - out["cost"]
    return out


def path_metrics(returns: pd.Series) -> dict[str, float]:
    """Annual (compounded, 252 days), Sharpe and maximum drawdown of daily returns."""
    nav = (1.0 + returns).cumprod()
    if len(returns) < 2:
        return {"annual": math.nan, "sharpe": math.nan, "max_drawdown": math.nan}
    std = returns.std(ddof=1)
    return {
        "annual": float(nav.iloc[-1] ** (252 / len(returns)) - 1),
        "sharpe": float(returns.mean() * 252 / (std * math.sqrt(252))) if std > 0 else math.nan,
        "max_drawdown": float((nav / nav.cummax() - 1).min()),
    }
