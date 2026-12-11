"""Minute-level model for the T0 overlay: intraday features at decision minutes and a LightGBM forecast of the next
``HORIZON`` minutes, traded on the overnight shares by ``simulate_model``.

Everything a row uses is known at its decision minute's close: the stock's minute bars up to that minute, the
previous days' daily statistics, and the same minute's cross-sectional means over the day's pool (the market's
recent move). The label is what a trade signalled at that minute would earn before costs: the log return from the
next minute's VWAP (the fill) to the VWAP of the minute ``HORIZON`` minutes later (14:55 at the latest, the forced
exit of ``rquant.workflow.t0``).

Rules fixed before any run (``MODEL_RULES``): at a decision minute, a forecast below ``-c`` sells first and one above
``+c`` buys first (within the book's cash), ``c`` in 15 / 25 / 40 bp, one round trip per stock and day, closed
``HORIZON`` minutes after the fill (from 14:55 at the latest) with the same fills, participation and limit rules as
the VWAP-deviation rules.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from rquant.data.minutes import SLOTS
from rquant.workflow.t0 import EPS, FORCE_EXIT, PARTICIPATION

DECISION_SLOTS = np.arange(15, 211, 5)  # 09:45 .. 14:30 every five minutes (slot 120 = 11:30, 121 = 13:01)
HORIZON = 30
LOOKBACKS = (1, 5, 15, 30, 60)
POOL_SIZE = 300
DAILY_FIELDS = ("ret_close30", "vwap_gap", "rv", "rskew", "efficiency", "smart_q")
MARKET_FIELDS = ("r5", "r30", "r_open", "dev")
LABEL_CLIP = 0.05


@dataclass(frozen=True)
class ModelRule:
    name: str
    threshold: float  # forecast log return needed to trade
    sides: str  # "both" | "sell_first"


MODEL_RULES = tuple(
    ModelRule(f"model_c{int(c * 1e4)}_{'both' if sides == 'both' else 'sell'}", c, sides)
    for c in (0.0015, 0.0025, 0.004)
    for sides in ("both", "sell_first")
)


def _fill_prices(close: np.ndarray, bar_vwap: np.ndarray) -> np.ndarray:
    return np.where(np.isfinite(bar_vwap), bar_vwap, close)


def intraday_features(
    close: np.ndarray,
    volume: np.ndarray,
    bar_vwap: np.ndarray,
    cum_vwap: np.ndarray,
    pre_close: np.ndarray,
    up: np.ndarray,
    down: np.ndarray,
    rv20: np.ndarray,
    adv20: np.ndarray,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """``(features, label)``: arrays of shape (rows, len(DECISION_SLOTS)) from each stock-day's 241 minute slots."""
    slots = DECISION_SLOTS
    with np.errstate(divide="ignore", invalid="ignore"):
        log_close = np.log(close)
        minute = np.diff(log_close, axis=1, prepend=log_close[:, :1])
        minute = np.where(np.isfinite(minute), minute, 0.0)
        rv_sofar = np.sqrt(np.cumsum(minute * minute, axis=1))
        cum_volume = np.cumsum(volume, axis=1)
        high = np.fmax.accumulate(close, axis=1)
        low = np.fmin.accumulate(close, axis=1)
        out: dict[str, np.ndarray] = {}
        here = log_close[:, slots]
        for k in LOOKBACKS:
            out[f"r{k}"] = here - log_close[:, np.maximum(slots - k, 0)]
        out["r_open"] = here - log_close[:, :1]
        out["gap"] = np.repeat(log_close[:, :1] - np.log(pre_close)[:, None], len(slots), axis=1)
        out["r_day"] = here - np.log(pre_close)[:, None]
        out["dev"] = close[:, slots] / cum_vwap[:, slots] - 1.0
        out["dev_z"] = out["dev"] / rv20[:, None]
        span = high[:, slots] - low[:, slots]
        out["range_pos"] = np.where(span > 0, (close[:, slots] - low[:, slots]) / span, 0.5)
        out["up_room"] = np.log(up[:, None] / close[:, slots])
        out["down_room"] = np.log(close[:, slots] / down[:, None])
        total = cum_volume[:, slots]
        back5, back30 = np.maximum(slots - 5, 0), np.maximum(slots - 30, 0)
        out["vol5_share"] = (total - cum_volume[:, back5]) / total
        out["vol30_share"] = (total - cum_volume[:, back30]) / total
        out["vol_pace"] = total / adv20[:, None]
        out["rv_sofar"] = rv_sofar[:, slots] / rv20[:, None]
        out["rv30"] = (rv_sofar[:, slots] ** 2 - rv_sofar[:, back30] ** 2).clip(min=0) ** 0.5 / rv20[:, None]
        out["time"] = np.broadcast_to(slots / (SLOTS - 1), here.shape).copy()
        fills = _fill_prices(close, bar_vwap)
        exit_slots = np.minimum(slots + 1 + HORIZON, FORCE_EXIT)
        label = np.log(fills[:, exit_slots] / fills[:, slots + 1])
    for name, values in out.items():
        out[name] = np.where(np.isfinite(values), values, np.nan).astype(np.float32)
    label = np.where(np.isfinite(label), np.clip(label, -LABEL_CLIP, LABEL_CLIP), np.nan).astype(np.float32)
    return out, label


def add_market_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Same-minute means over the day's pool rows (``in_pool``) of ``MARKET_FIELDS`` and the stock's r30 against it."""
    pool = frame[frame["in_pool"]]
    means = pool.groupby(["datetime", "slot"])[list(MARKET_FIELDS)].mean()
    means.columns = [f"mkt_{name}" for name in MARKET_FIELDS]
    frame = frame.join(means, on=["datetime", "slot"])
    frame["rel_r30"] = frame["r30"] - frame["mkt_r30"]
    return frame


FEATURES = (
    *(f"r{k}" for k in LOOKBACKS),
    "r_open",
    "gap",
    "r_day",
    "dev",
    "dev_z",
    "range_pos",
    "up_room",
    "down_room",
    "vol5_share",
    "vol30_share",
    "vol_pace",
    "rv_sofar",
    "rv30",
    "time",
    *(f"mkt_{name}" for name in MARKET_FIELDS),
    "rel_r30",
    *(f"prev_{name}" for name in DAILY_FIELDS),
    "rv20",
    "log_mv",
)


def microcap_pool(panels: dict[str, pd.DataFrame], size: int = POOL_SIZE) -> pd.DataFrame:
    """Boolean date x instrument panel of the live pool: the ``size`` smallest total market values among universe
    members that traded today, with a 20-day mean turnover of at least 5 million yuan (10 traded days at least) and
    an unadjusted close of at least 2 yuan (as ``rules-r1-microcap_model``)."""
    amount = panels["amount"]
    mean_amount = amount.rolling(20, min_periods=10).mean()
    base = panels["member"] & amount.gt(0) & mean_amount.ge(5_000_000.0) & panels["raw_close"].ge(2.0)
    mv = panels["total_mv"].where(base & panels["total_mv"].gt(0))
    rank = mv.rank(axis=1, method="first")
    return rank.le(size)


def simulate_model(
    rule: ModelRule,
    forecast: np.ndarray,
    close: np.ndarray,
    volume: np.ndarray,
    bar_vwap: np.ndarray,
    up: np.ndarray,
    down: np.ndarray,
    sell_first_shares: np.ndarray,
    buy_first_shares: np.ndarray,
) -> dict[str, np.ndarray]:
    """Round trips from forecasts at ``DECISION_SLOTS`` (``forecast`` is rows x len(DECISION_SLOTS), NaN = none).

    Same outputs as ``rquant.workflow.t0.simulate``.
    """
    rows = close.shape[0]
    state = np.zeros(rows, dtype=np.int8)
    side = np.zeros(rows, dtype=np.int8)
    pending = np.zeros(rows, dtype=np.int8)
    shares = np.zeros(rows)
    entry_price = np.full(rows, np.nan)
    exit_price = np.full(rows, np.nan)
    entry_slot = np.full(rows, -1, dtype=np.int16)
    exit_slot = np.full(rows, -1, dtype=np.int16)
    sell_first = np.asarray(sell_first_shares, dtype=float)
    buy_first = np.zeros(rows) if rule.sides == "sell_first" else np.asarray(buy_first_shares, dtype=float)
    column = {int(slot): i for i, slot in enumerate(DECISION_SLOTS)}
    last = SLOTS - 1
    for t in range(SLOTS):
        traded = volume[:, t] > 0
        price = bar_vwap[:, t]
        buy_ok = traded & ~(close[:, t] >= up - EPS)
        sell_ok = traded & ~(close[:, t] <= down + EPS)
        size = np.where(pending > 0, buy_first, sell_first)
        liquid = volume[:, t] * PARTICIPATION >= size
        fill = (state == 0) & (pending != 0) & liquid & np.where(pending > 0, buy_ok, sell_ok)
        state[fill] = 1
        side[fill] = pending[fill]
        shares[fill] = size[fill]
        entry_price[fill] = price[fill]
        entry_slot[fill] = t
        pending[:] = 0
        due = (state == 1) & (entry_slot < t) & ((t >= entry_slot + HORIZON) | (t >= FORCE_EXIT))
        liquid = (volume[:, t] * PARTICIPATION >= shares) | (t == last)
        fill = due & liquid & np.where(side > 0, sell_ok, buy_ok)
        state[fill] = 2
        exit_price[fill] = price[fill]
        exit_slot[fill] = t
        if t in column:
            f = forecast[:, column[t]]
            signal = np.where(f > rule.threshold, 1, np.where(f < -rule.threshold, -1, 0))
            signal = np.where(((signal < 0) & (sell_first <= 0)) | ((signal > 0) & (buy_first <= 0)), 0, signal)
            pending = np.where(state == 0, signal, 0).astype(np.int8)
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
