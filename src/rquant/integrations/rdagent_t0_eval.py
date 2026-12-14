"""Scoring of intraday (T0) factors for RD-Agent: the minute model of ``rquant.workflow.t0_model`` with extra columns.

This module runs inside RD-Agent's environment on Linux/WSL (``rdagent_t0_setup.py`` installs it there as
``rquant_t0_eval.py``), so it only needs pandas, NumPy and LightGBM and never imports ``rquant``.

The rows are those of the T0 minute model (``scripts/analysis/t0_model.py features``) for the daily pool, the 300
smallest main-board stocks that pass the live pool's screens: one row per stock-day and decision minute (09:45 to 14:30
every five minutes), with the model's own features and its label, the log return from the next minute's VWAP (the
fill) to the VWAP ``HORIZON`` minutes later. A new factor joins those rows by the latest value it has at or before the
decision minute on the same day; a factor stamped at midnight of a day counts as known before that day's open.

``evaluate`` fits one LightGBM on the train segment (early stopping on the valid segment) and scores the test segment:

* ``IC``: mean over decision minutes of the cross-sectional rank correlation of forecast and label;
* ``pooled_IC``: the correlation over all test rows (the model also times the whole pool, which ``IC`` ignores);
* per threshold ``c`` (25 / 40 / 60 bp): the first decision minute of a stock-day whose forecast exceeds ``c`` in
  absolute value trades one round trip in the forecast's direction (one per stock-day, as in ``t0_model``);
  ``edge_bp_c<c>`` is the mean gross return of those trips and ``trips_pct_c<c>`` the share of stock-days that trade;
* ``annual_net_pct_20k`` / ``annual_net_pct_4k``: the best threshold's yearly net return on the traded positions,
  ``sum(trip - cost) / stock-days x 242``, at the round-trip cost of a 20,000 / 4,000 yuan position per stock with
  0.01% commission (5 yuan minimum per order) and 0.05% stamp tax on the sell (10 bp / 30 bp). The user backtests
  T0 at 20,000 yuan per stock, so ``annual_net_pct_20k`` is the headline.

The trip returns assume every pool stock-day can trade both ways (overnight shares to sell first, cash to buy first);
``scripts/analysis/t0_overlay.py`` measures the real book afterwards.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

DECISION_SLOTS = tuple(range(15, 211, 5))  # 09:45 .. 14:30 (slot 120 = 11:30, 121 = 13:01)
HORIZON = 30
KEYS = ("datetime", "instrument", "slot")
LABEL = "label"
NEW_PREFIX = "new."
# A factor stamped at midnight of a day is known before that day's open; it is joined as if stamped at 09:25.
PRE_OPEN = pd.Timedelta(hours=9, minutes=25)
THRESHOLDS_BP = (25, 40, 60)
TRADING_DAYS = 242
COMMISSION = 0.0001
MINIMUM_COMMISSION = 5.0
STAMP_TAX = 0.0005
# Yuan per stock traded; the first is the headline (the user backtests T0 at 20,000 yuan per stock).
POSITIONS = {"20k": 20_000.0, "4k": 4_000.0}
# Same model as scripts/analysis/t0_model.py.
LGB_PARAMS = {
    "objective": "regression",
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_data_in_leaf": 2000,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 10.0,
    "num_threads": 16,
    "verbosity": -1,
    "seed": 0,
}
MAX_ROUNDS = 2000
EARLY_STOP = 100
# What RD-Agent's feedback and trace prompts show; the first is the headline the feedback is told to improve.
PROMPT_METRICS = ("annual_net_pct_20k", "annual_net_pct_4k", "IC", "edge_bp_c40")


@dataclass(frozen=True)
class Split:
    train_start: str = "2017-01-01"
    train_end: str = "2018-12-31"
    valid_start: str = "2019-01-01"
    valid_end: str = "2019-12-31"
    test_start: str = "2020-01-01"
    test_end: str = "2021-12-31"


def slot_offset(slots: Any) -> Any:
    """Time after midnight of each one-minute slot's end: slot 0 is 09:30, slot 120 11:30, slot 121 13:01."""
    slots = np.asarray(slots, dtype=np.int64)
    minutes = np.where(slots <= 120, 9 * 60 + 30 + slots, 13 * 60 + slots - 120)
    return pd.to_timedelta(minutes, unit="min")


def offset_slot(stamps: Any) -> Any:
    """Inverse of ``slot_offset`` for times inside the sessions; -1 elsewhere."""
    stamps = pd.DatetimeIndex(stamps)
    minutes = np.asarray(stamps.hour * 60 + stamps.minute, dtype=np.int64)
    slot = np.full(len(minutes), -1, dtype=np.int64)
    morning = (minutes >= 9 * 60 + 30) & (minutes <= 11 * 60 + 30)
    afternoon = (minutes >= 13 * 60 + 1) & (minutes <= 15 * 60)
    slot[morning] = minutes[morning] - (9 * 60 + 30)
    slot[afternoon] = minutes[afternoon] - 13 * 60 + 120
    return slot


def decision_stamps(frame: pd.DataFrame) -> pd.Series:
    """Timestamp of each row's decision minute from its ``datetime`` (day) and ``slot``."""
    return pd.to_datetime(frame["datetime"]).dt.normalize() + slot_offset(frame["slot"].to_numpy())


def trip_cost(value: float) -> float:
    """Round-trip cost as a share of the traded value for a position of ``value`` yuan."""
    per_order = max(MINIMUM_COMMISSION, COMMISSION * value) / value
    return 2.0 * per_order + STAMP_TAX


def align_to_grid(factors: pd.DataFrame, stamps: Any, instruments: Any) -> pd.DataFrame:
    """Each factor's latest value at or before every (stamp, instrument), on the same day; NaN when there is none.

    ``factors`` is indexed by (datetime, instrument); rows stamped at midnight count as 09:25 of that day. Missing
    values are skipped, so each column is joined on its own rows. The result has one row per input stamp, in the
    input order.
    """
    if "datetime" not in factors.index.names or "instrument" not in factors.index.names:
        raise ValueError("factors must be indexed by (datetime, instrument)")
    when = pd.DatetimeIndex(factors.index.get_level_values("datetime"))
    day = when.normalize()
    keys = pd.DataFrame(
        {
            "_key": np.where(when == day, day + PRE_OPEN, when).astype("datetime64[ns]"),
            "_day": day.astype("datetime64[ns]"),
            "instrument": pd.Index(factors.index.get_level_values("instrument")).astype(str),
        }
    )
    left = pd.DataFrame(
        {
            "_stamp": pd.DatetimeIndex(stamps).astype("datetime64[ns]"),
            "instrument": pd.Index(instruments).astype(str),
            "_order": np.arange(len(stamps)),
        }
    ).sort_values("_stamp", kind="stable")
    order = left["_order"].to_numpy()
    stamp_day = left["_stamp"].dt.normalize().to_numpy()
    out = pd.DataFrame(index=range(len(left)))
    for name in factors.columns:
        values = pd.to_numeric(pd.Series(factors[name].to_numpy()), errors="coerce").astype("float64")
        right = keys.assign(_value=values.to_numpy())
        right = right[np.isfinite(right["_value"].to_numpy())]
        right = right.sort_values("_key", kind="stable").drop_duplicates(["_key", "instrument"], keep="last")
        merged = pd.merge_asof(left, right, left_on="_stamp", right_on="_key", by="instrument", direction="backward")
        column = merged["_value"].to_numpy(dtype=np.float64)
        column[merged["_day"].to_numpy() != stamp_day] = np.nan
        result = np.empty(len(left), dtype=np.float32)
        result[order] = column
        out[name] = result
    return out


def rank_ic(frame: pd.DataFrame, left: str, right: str, groups: list[str]) -> float:
    """Mean over ``groups`` of the cross-sectional Spearman correlation of ``left`` and ``right``."""
    work = frame[[*groups, left, right]].dropna()
    if work.empty:
        return math.nan
    grouped = work.groupby(groups, sort=False)
    x = grouped[left].rank()
    y = grouped[right].rank()
    x = x - x.groupby([work[g] for g in groups], sort=False).transform("mean")
    y = y - y.groupby([work[g] for g in groups], sort=False).transform("mean")
    sums = pd.DataFrame({"xy": x * y, "xx": x * x, "yy": y * y})
    for g in groups:
        sums[g] = work[g].to_numpy()
    totals = sums.groupby(groups, sort=False)[["xy", "xx", "yy"]].sum()
    denominator = np.sqrt(totals["xx"] * totals["yy"])
    values = (totals["xy"] / denominator.where(denominator > 0)).dropna()
    return float(values.mean()) if len(values) else math.nan


def trade_metrics(frame: pd.DataFrame) -> dict[str, float]:
    """IC and trip metrics of ``forecast`` against ``label`` per (day, instrument, slot) row."""
    frame = frame[frame[LABEL].notna() & frame["forecast"].notna()]
    out: dict[str, float] = {
        "IC": rank_ic(frame, "forecast", LABEL, ["datetime", "slot"]),
        "pooled_IC": float(np.corrcoef(frame["forecast"], frame[LABEL])[0, 1]) if len(frame) > 1 else math.nan,
        "rows": float(len(frame)),
    }
    stock_days = frame[["datetime", "instrument"]].drop_duplicates().shape[0]
    out["stock_days"] = float(stock_days)
    ordered = frame.sort_values(["datetime", "instrument", "slot"], kind="stable")
    deciles = pd.qcut(frame["forecast"].rank(method="first"), 10, labels=False) if len(frame) >= 10 else None
    if deciles is not None:
        means = frame[LABEL].groupby(deciles).mean()
        out["long_short_bp"] = float((means.iloc[-1] - means.iloc[0]) * 1e4)
    best = {name: -math.inf for name in POSITIONS}
    for bp in THRESHOLDS_BP:
        chosen = ordered[ordered["forecast"].abs() > bp / 1e4]
        first = chosen.drop_duplicates(["datetime", "instrument"], keep="first")
        trips = np.sign(first["forecast"].to_numpy()) * first[LABEL].to_numpy()
        out[f"trips_pct_c{bp}"] = 100.0 * len(trips) / stock_days if stock_days else math.nan
        out[f"edge_bp_c{bp}"] = float(trips.mean() * 1e4) if len(trips) else math.nan
        for name, value in POSITIONS.items():
            net = 100.0 * TRADING_DAYS * float((trips - trip_cost(value)).sum()) / stock_days if stock_days else 0.0
            out[f"annual_net_pct_{name}_c{bp}"] = net
            best[name] = max(best[name], net)
    for name in POSITIONS:
        # Not trading at all earns nothing, so the best threshold is never below zero.
        out[f"annual_net_pct_{name}"] = max(0.0, best[name])
    return out


def evaluate(
    base: pd.DataFrame,
    factors: pd.DataFrame | None = None,
    *,
    split: Split | None = None,
    threads: int = 16,
) -> tuple[pd.Series, str]:
    """Fit the minute model on ``base``'s features plus ``factors`` and score the test segment.

    ``base`` holds ``KEYS``, the model's features and ``label``. ``factors`` (indexed by (datetime, instrument)) are
    joined by ``align_to_grid``. Returns the metrics as a Series named "0" (the shape RD-Agent reads from Qlib) and a
    text log for RD-Agent's feedback.
    """
    import lightgbm as lgb

    began = time.time()
    split = split or Split()
    features = [column for column in base.columns if column not in (*KEYS, LABEL)]
    day = pd.to_datetime(base["datetime"]).dt.normalize()
    names = features.copy()
    matrix = np.empty((len(base), len(features) + (0 if factors is None else factors.shape[1])), dtype=np.float32)
    for i, column in enumerate(features):
        matrix[:, i] = base[column].to_numpy(dtype=np.float32)
    coverage: dict[str, float] = {}
    if factors is not None and factors.shape[1]:
        aligned = align_to_grid(factors, decision_stamps(base), base["instrument"])
        for j, column in enumerate(aligned.columns):
            matrix[:, len(features) + j] = aligned[column].to_numpy()
            coverage[column] = float(np.isfinite(aligned[column].to_numpy()).mean())
        names += [f"{NEW_PREFIX}{column}" for column in aligned.columns]
    label = base[LABEL].to_numpy(dtype=np.float32)
    has_label = np.isfinite(label)

    def segment(start: str, end: str) -> np.ndarray:
        return ((day >= pd.Timestamp(start)) & (day <= pd.Timestamp(end))).to_numpy()

    train = segment(split.train_start, split.train_end) & has_label
    valid = segment(split.valid_start, split.valid_end) & has_label
    test = segment(split.test_start, split.test_end)
    if not train.any() or not valid.any() or not test.any():
        raise ValueError("the base rows do not cover the train, valid and test segments")
    params = {**LGB_PARAMS, "num_threads": threads}
    booster = lgb.train(
        params,
        lgb.Dataset(matrix[train], label[train], feature_name=names, free_raw_data=True),
        num_boost_round=MAX_ROUNDS,
        valid_sets=[lgb.Dataset(matrix[valid], label[valid], feature_name=names, free_raw_data=True)],
        callbacks=[lgb.early_stopping(EARLY_STOP, verbose=False)],
    )
    scored = base.loc[test, ["datetime", "instrument", "slot", LABEL]].copy()
    scored["datetime"] = day[test].to_numpy()
    scored["forecast"] = booster.predict(matrix[test], num_iteration=booster.best_iteration).astype(np.float32)
    metrics = trade_metrics(scored)
    metrics["trees"] = float(booster.best_iteration)

    lines = [
        f"T0 minute model: {int(train.sum())} train / {int(valid.sum())} valid rows, test {split.test_start} to "
        f"{split.test_end} ({int(metrics['rows'])} rows, {int(metrics['stock_days'])} stock-days), "
        f"{int(metrics['trees'])} trees, {time.time() - began:.0f}s.",
        "Round-trip costs: "
        + ", ".join(f"{name} per stock {trip_cost(value) * 1e4:.0f} bp" for name, value in POSITIONS.items())
        + ".",
        "Test metrics: " + ", ".join(f"{key}={value:.4f}" for key, value in metrics.items()),
    ]
    if coverage:
        gain = pd.Series(booster.feature_importance("gain"), index=names)
        share = gain / gain.sum() if gain.sum() > 0 else gain
        rank = share.rank(ascending=False)
        test_rows = base.loc[test, ["datetime", "slot", LABEL]].copy()
        test_rows["datetime"] = day[test].to_numpy()
        for j, column in enumerate(coverage):
            name = f"{NEW_PREFIX}{column}"
            test_rows["factor"] = matrix[test, len(features) + j]
            alone = rank_ic(test_rows, "factor", LABEL, ["datetime", "slot"])
            lines.append(
                f"New factor {column}: coverage {coverage[column]:.1%} of model rows, rank IC alone {alone:+.4f}, "
                f"gain share {share[name]:.1%} (rank {int(rank[name])} of {len(names)} features)."
            )
    top = pd.Series(booster.feature_importance("gain"), index=names).sort_values(ascending=False)
    lines.append("Top features by gain: " + ", ".join(top.index[:8]))
    result = pd.Series(metrics, name="0", dtype="float64")
    result.index.name = None
    return result, "\n".join(lines)


def load_base(path: Any) -> pd.DataFrame:
    """The minute model's rows exported by ``scripts/analysis/t0_rdagent_export.py``."""
    frame = pd.read_parquet(path)
    frame["datetime"] = pd.to_datetime(frame["datetime"])
    frame["instrument"] = frame["instrument"].astype(str)
    return frame
