"""Tushare one-minute bars and the daily intraday statistics the ``hf_min`` factor set reads.

Three steps, each resumable:

1. ``plan_minute_months`` lists one request per stock and calendar month: every stock-month of the universe's boards
   with a traded daily bar in the canonical dataset (a month of one stock is about 23 x 241 rows, below Tushare's
   8,000-row page).
2. ``sync_minutes`` fetches ``stk_mins`` (``freq=1min``) through the collector's cached, rate-limited partitions and
   writes ``stk_mins_index.parquet`` (one row per partition with its hash) and ``stk_mins_manifest.json``.
3. ``MinuteDailyBuilder`` turns each month of partitions into one row per stock and trading day of intraday statistics
   (``MINUTE_DAILY_FIELDS``) in ``<canonical>/minute_daily/month=YYYYMM/data.parquet``; months whose inputs did not
   change are kept.

Tushare labels a bar by its end time: 09:30 is the opening call auction, 09:31-11:30 and 13:01-15:00 the continuous
minutes, and the 15:00 bar holds the closing call auction. Every statistic is a ratio of prices or volumes within one
day, so raw (unadjusted) prices give the same values as adjusted ones, and a stock-day's values use only that day's
bars: they are known at its close.
"""

from __future__ import annotations

import json
import math
import sys
import threading
from collections.abc import Callable, Iterable
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from datetime import date
from pathlib import Path
from typing import Any

from rquant.data.canonical import ts_code_to_qlib
from rquant.errors import DataContractError, DependencyError
from rquant.io import atomic_write_json, sha256_file, stable_hash

MINUTE_ENDPOINT = "stk_mins"
MINUTE_FREQ = "1min"
# Tushare pages hold at most 8,000 rows; a full page may have been cut short.
MINUTE_ROW_GUARD = 8000
SYNC_INDEX = "stk_mins_index.parquet"
SYNC_MANIFEST = "stk_mins_manifest.json"
MINUTE_DAILY_DIR = "minute_daily"
MINUTE_DAILY_VERSION = 2
# Slots of a day: 0 is the opening auction (09:30), 1-120 the morning minutes ending 09:31-11:30, 121-240 the
# afternoon minutes ending 13:01-15:00 (240 holds the closing auction).
SLOTS = 241
FIRST_HALF_HOUR = 30
LAST_HALF_HOUR = SLOTS - 1 - 30
# Share of the day's volume the "smart money" minutes cover, and the share of minutes counted as high-volume.
SMART_VOLUME_SHARE = 0.2
HIGH_VOLUME_MINUTES = 24
# A stock-day needs at least this many traded minutes for the distribution statistics.
MIN_TRADED_MINUTES = 20
# Half-hour bars of ``bar_vol_asym`` (the first holds the opening auction, the last the closing auction), the number
# of highest- and lowest-volume bars it compares, and the bars with a print it needs.
ASYM_BAR_MINUTES = 30
ASYM_BARS = 3
ASYM_MIN_BARS = 2 * ASYM_BARS

# (field, definition). Returns are one-minute log returns of the bar closes from the auction price on.
MINUTE_DAILY_FIELDS: tuple[tuple[str, str], ...] = (
    ("rv", "realised volatility: square root of the sum of squared one-minute returns"),
    ("rskew", "realised skewness: sqrt(240) sum r^3 / rv^3"),
    ("rkurt", "realised kurtosis: 240 sum r^4 / rv^4"),
    ("down_share", "share of the realised variance from negative minutes"),
    ("jump_share", "share of the realised variance above the bipower variation (jumps), floored at 0"),
    ("ret_open30", "log return from the opening auction to 10:00"),
    ("ret_close30", "log return from 14:30 to the close"),
    ("ret_pm", "log return from 11:30 to the close"),
    ("auction_open_share", "opening-auction volume over the day's volume"),
    ("auction_close_share", "volume of the 15:00 bar (closing auction) over the day's volume"),
    ("vol_open30_share", "volume share of the opening auction and the first 30 minutes"),
    ("vol_close30_share", "volume share of the last 30 minutes, closing auction included"),
    ("vol_hhi", "Herfindahl index of the 240 minutes' volume shares"),
    ("corr_pv", "correlation of the minute close with the minute volume"),
    ("corr_rv", "correlation of the minute return with the minute volume"),
    ("corr_absr_v", "correlation of the absolute minute return with the minute volume"),
    ("smart_q", "VWAP of the minutes with the highest |r| / sqrt(volume) covering 20% of volume over the day's VWAP"),
    ("efficiency", "day return over the sum of absolute minute returns"),
    ("ret_high_vol", "sum of the returns of the 24 highest-volume minutes"),
    ("ret_low_vol", "sum of the returns of the other minutes"),
    ("vwap_gap", "log of the close over the day's VWAP"),
    ("illiq", "sum of absolute minute returns per 100 million yuan traded"),
    ("max_ret", "largest one-minute return"),
    ("min_ret", "smallest one-minute return"),
    ("up_share", "share of rising minutes among the minutes that moved"),
    ("traded_share", "share of the 240 minutes with volume"),
    ("bar_vol_asym", "volume-weighted return (close over open) of the 3 highest-volume half-hour bars minus that of "
     "the 3 lowest-volume ones"),
)
MINUTE_DAILY_NAMES = tuple(name for name, _ in MINUTE_DAILY_FIELDS)
# Statistics added after hf_min was published; hf_min keeps its original 26.
HF_MIN_STATISTICS = tuple(name for name in MINUTE_DAILY_NAMES if name != "bar_vol_asym")


def _dependencies() -> tuple[Any, Any]:
    try:
        import numpy as np
        import pandas as pd
    except ImportError as exc:
        raise DependencyError("pandas, pyarrow and NumPy are required for minute data") from exc
    return pd, np


def qlib_to_ts_code(instrument: str) -> str:
    value = str(instrument).upper()
    exchange, symbol = value[:2], value[2:]
    if exchange not in {"SH", "SZ", "BJ"} or not symbol.isdigit():
        raise DataContractError(f"Invalid Qlib instrument: {instrument}")
    return f"{symbol}.{exchange}"


# ---------------------------------------------------------------------------------------------------- plan and sync
def plan_minute_months(
    canonical_root: str | Path,
    prefixes: tuple[str, ...] | None,
    start: date,
    through: date,
) -> Any:
    """One request per (instrument, month): stock-months with a traded canonical bar between ``start`` and ``through``.

    ``prefixes`` keeps instruments starting with one of them (``None`` keeps every instrument). Returns a frame with
    ``instrument``, ``month`` (``YYYYMM``), ``first_day`` and ``last_day`` (the first and last traded day of the month).
    """
    pd, _ = _dependencies()
    bars_root = Path(canonical_root) / "bars"
    if not bars_root.exists():
        raise DataContractError(f"Canonical bars do not exist: {bars_root}; run `rquant data build-qlib`")
    if start > through:
        raise DataContractError("--start must not be after --through")
    frames = []
    for year in range(start.year, through.year + 1):
        path = bars_root / f"year={year}" / "bars.parquet"
        if not path.exists():
            continue
        frame = pd.read_parquet(path, columns=["instrument", "datetime", "raw_volume"])
        frame = frame[frame["raw_volume"].fillna(0) > 0]
        stamps = pd.to_datetime(frame["datetime"])
        frame = frame[(stamps >= pd.Timestamp(start)) & (stamps <= pd.Timestamp(through))]
        if prefixes is not None:
            frame = frame[frame["instrument"].astype(str).str.upper().str.startswith(prefixes)]
        frames.append(frame[["instrument", "datetime"]])
    if not frames or not sum(len(frame) for frame in frames):
        raise DataContractError(f"No traded canonical bars between {start} and {through}")
    days = pd.concat(frames, ignore_index=True)
    days["datetime"] = pd.to_datetime(days["datetime"])
    days["month"] = days["datetime"].dt.strftime("%Y%m")
    grouped = days.groupby(["instrument", "month"], sort=True)["datetime"].agg(["min", "max"]).reset_index()
    grouped = grouped.rename(columns={"min": "first_day", "max": "last_day"})
    return grouped.sort_values(["month", "instrument"]).reset_index(drop=True)


def minute_partition(instrument: str, month: str) -> str:
    return f"freq={MINUTE_FREQ}/ts_code={qlib_to_ts_code(instrument).replace('.', '_')}/month={month}"


def minute_query(instrument: str, month: str, last_day: Any) -> dict[str, str]:
    """The month from its first calendar day through ``last_day``'s close."""
    pd, _ = _dependencies()
    last = pd.Timestamp(last_day)
    return {
        "ts_code": qlib_to_ts_code(instrument),
        "freq": MINUTE_FREQ,
        "start_date": f"{month[:4]}-{month[4:]}-01 09:00:00",
        "end_date": f"{last:%Y-%m-%d} 15:30:00",
    }


def sync_minutes(
    collector: Any,
    requests: Any,
    *,
    workers: int = 4,
    force: bool = False,
    show_progress: bool = False,
    describe: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Fetch every request row's month of one-minute bars and write the partition index and the sync manifest."""
    pd, _ = _dependencies()
    from tqdm import tqdm

    if isinstance(workers, bool) or not isinstance(workers, int) or workers <= 0:
        raise DataContractError("sync workers must be a positive integer")
    rows = list(requests.itertuples(index=False))
    progress = tqdm(
        total=len(rows), desc="Tushare stk_mins", unit="request", disable=not show_progress, file=sys.stderr
    )
    lock = threading.Lock()
    counts = {"cached": 0, "fetched": 0}

    def fetch(row: Any) -> dict[str, Any]:
        month = str(row.month)
        query = minute_query(row.instrument, month, row.last_day)
        partition = minute_partition(row.instrument, month)
        artifact, cached = collector._fetch_partition(MINUTE_ENDPOINT, query, partition, force=force)
        if artifact.rows >= MINUTE_ROW_GUARD:
            raise DataContractError(
                f"Tushare {MINUTE_ENDPOINT} returned {artifact.rows} rows for {query['ts_code']} in {month}; "
                "the page may be truncated"
            )
        with lock:
            counts["cached" if cached else "fetched"] += 1
            progress.set_postfix_str(f"cached={counts['cached']} fetched={counts['fetched']}", refresh=False)
            progress.update()
        return {
            "instrument": str(row.instrument),
            "month": month,
            # The cached manifest may record another machine's absolute path; the partition's place is fixed.
            "path": f"{MINUTE_ENDPOINT}/{partition}/data.parquet",
            "rows": int(artifact.rows),
            "sha256": artifact.sha256,
        }

    try:
        if workers == 1:
            files = [fetch(row) for row in rows]
        else:
            executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="tushare-minutes")
            futures = [executor.submit(fetch, row) for row in rows]
            try:
                files = [future.result() for future in futures]
            finally:
                executor.shutdown(wait=True, cancel_futures=True)
    finally:
        progress.close()
    index = pd.DataFrame(files, columns=["instrument", "month", "path", "rows", "sha256"])
    index_path = Path(collector.raw_root) / SYNC_INDEX
    temporary = index_path.with_name(f".{index_path.name}.tmp")
    index.to_parquet(temporary, index=False)
    temporary.replace(index_path)
    manifest = {
        "status": "complete",
        "endpoint": MINUTE_ENDPOINT,
        "freq": MINUTE_FREQ,
        **(describe or {}),
        "requests": len(files),
        "cached": counts["cached"],
        "fetched": counts["fetched"],
        "empty": int((index["rows"] == 0).sum()),
        "rows": int(index["rows"].sum()),
        "index_sha256": sha256_file(index_path),
        "fingerprint": stable_hash(sorted([item["path"], item["sha256"]] for item in files)),
    }
    atomic_write_json(Path(collector.raw_root) / SYNC_MANIFEST, manifest)
    return manifest


# ---------------------------------------------------------------------------------------------------- statistics
def minute_slots(stamps: Any) -> Any:
    """Slot (0-240) of each bar end time; prints outside the session join the nearest session bar."""
    pd, np = _dependencies()
    stamps = pd.DatetimeIndex(stamps)
    minutes = (stamps.hour * 60 + stamps.minute).to_numpy(dtype=np.int64)
    morning_open, morning_close = 9 * 60 + 30, 11 * 60 + 30
    afternoon_open, close = 13 * 60, 15 * 60
    slots = np.where(minutes <= morning_open, 0, minutes - morning_open)
    lunch = (minutes > morning_close) & (minutes <= afternoon_open)
    slots = np.where(lunch & (minutes <= (morning_close + afternoon_open) // 2), 120, slots)
    slots = np.where(lunch & (minutes > (morning_close + afternoon_open) // 2), 121, slots)
    afternoon = minutes > afternoon_open
    slots = np.where(afternoon, np.minimum(minutes - afternoon_open, close - afternoon_open) + 120, slots)
    return slots.astype(np.int64)


def minute_daily_stats(frame: Any) -> Any:
    """One row per (instrument, trading day) of ``MINUTE_DAILY_FIELDS`` from raw ``stk_mins`` rows.

    ``frame`` holds ``ts_code``, ``trade_time``, ``close``, ``vol`` (shares) and ``amount`` (yuan); ``open`` is used
    for minutes before the day's first print when present. Days without volume are dropped. Distribution statistics
    need ``MIN_TRADED_MINUTES`` traded minutes; with fewer they are missing.
    """
    pd, np = _dependencies()
    required = {"ts_code", "trade_time", "close", "vol", "amount"}
    if not required.issubset(frame.columns):
        raise DataContractError(f"stk_mins rows lack {sorted(required - set(frame.columns))}")
    if frame.empty:
        return pd.DataFrame(columns=["instrument", "datetime", *MINUTE_DAILY_NAMES])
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
    )
    work = work.sort_values(["ts_code", "day", "stamp"], kind="stable")
    bars = work.groupby(["ts_code", "day", "slot"], sort=True).agg(
        open=("open", "first"), close=("close", "last"), vol=("vol", "sum"), amount=("amount", "sum")
    )
    bars = bars.reset_index()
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
    asymmetry = _bar_volume_asymmetry(np, first_open, close, volume)
    # A minute without a print carries the last close; minutes before the first print take its open.
    close = _forward_fill(np, close)
    opening = _first_valid(np, first_open)
    close = np.where(np.isnan(close), opening[:, None], close)
    close = np.where(close > 0, close, np.nan)

    total_volume = volume.sum(axis=1)
    total_amount = amount.sum(axis=1)
    keep = (total_volume > 0) & np.isfinite(close[:, -1]) & np.isfinite(close[:, 0])
    close, volume, amount = close[keep], volume[keep], amount[keep]
    keys = keys[keep].reset_index(drop=True)
    total_volume, total_amount = total_volume[keep], total_amount[keep]
    asymmetry = asymmetry[keep]

    with np.errstate(divide="ignore", invalid="ignore"):
        logp = np.log(close)
        r = np.diff(logp, axis=1)  # 240 returns ending at slots 1..240
        minute_volume = volume[:, 1:]
        traded = (minute_volume > 0).sum(axis=1)
        enough = traded >= MIN_TRADED_MINUTES
        r2 = r * r
        variance = r2.sum(axis=1)
        rv = np.sqrt(variance)
        moving = variance > 0
        count = r.shape[1]
        out: dict[str, Any] = {}
        out["rv"] = rv
        out["rskew"] = np.where(moving, math.sqrt(count) * (r2 * r).sum(axis=1) / rv**3, np.nan)
        out["rkurt"] = np.where(moving, count * (r2 * r2).sum(axis=1) / variance**2, np.nan)
        out["down_share"] = np.where(moving, (r2 * (r < 0)).sum(axis=1) / variance, np.nan)
        bipower = (math.pi / 2.0) * (np.abs(r[:, 1:]) * np.abs(r[:, :-1])).sum(axis=1)
        out["jump_share"] = np.where(moving, np.maximum(variance - bipower, 0.0) / variance, np.nan)
        out["ret_open30"] = logp[:, FIRST_HALF_HOUR] - logp[:, 0]
        out["ret_close30"] = logp[:, -1] - logp[:, LAST_HALF_HOUR]
        out["ret_pm"] = logp[:, -1] - logp[:, 120]
        share = volume / total_volume[:, None]
        out["auction_open_share"] = share[:, 0]
        out["auction_close_share"] = share[:, -1]
        out["vol_open30_share"] = share[:, : FIRST_HALF_HOUR + 1].sum(axis=1)
        out["vol_close30_share"] = share[:, LAST_HALF_HOUR + 1 :].sum(axis=1)
        minute_share = minute_volume / np.where(minute_volume.sum(axis=1) > 0, minute_volume.sum(axis=1), np.nan)[
            :, None
        ]
        out["vol_hhi"] = (minute_share * minute_share).sum(axis=1)
        out["corr_pv"] = _row_corr(np, close[:, 1:], minute_volume)
        out["corr_rv"] = _row_corr(np, r, minute_volume)
        out["corr_absr_v"] = _row_corr(np, np.abs(r), minute_volume)
        out["smart_q"] = _smart_money(np, r, minute_volume, amount[:, 1:], total_amount / total_volume)
        absolute = np.abs(r).sum(axis=1)
        out["efficiency"] = np.where(absolute > 0, (logp[:, -1] - logp[:, 0]) / absolute, np.nan)
        order = np.argsort(-minute_volume, axis=1, kind="stable")[:, :HIGH_VOLUME_MINUTES]
        high = np.take_along_axis(r, order, axis=1).sum(axis=1)
        out["ret_high_vol"] = high
        out["ret_low_vol"] = r.sum(axis=1) - high
        out["vwap_gap"] = logp[:, -1] - np.log(total_amount / total_volume)
        out["illiq"] = np.where(total_amount > 0, absolute / (total_amount / 1e8), np.nan)
        out["max_ret"] = r.max(axis=1)
        out["min_ret"] = r.min(axis=1)
        moved = (r != 0).sum(axis=1)
        out["up_share"] = np.where(moved > 0, (r > 0).sum(axis=1) / np.maximum(moved, 1), np.nan)
        out["traded_share"] = traded / float(count)
        out["bar_vol_asym"] = asymmetry
    distribution = (
        "rskew", "rkurt", "down_share", "jump_share", "vol_hhi", "corr_pv", "corr_rv", "corr_absr_v", "smart_q",
        "efficiency", "ret_high_vol", "ret_low_vol", "up_share",
    )
    for name in distribution:
        out[name] = np.where(enough, out[name], np.nan)
    result = pd.DataFrame(
        {
            "instrument": keys["ts_code"].map(ts_code_to_qlib).to_numpy(),
            "datetime": pd.to_datetime(keys["day"]).to_numpy(),
        }
    )
    for name in MINUTE_DAILY_NAMES:
        values = np.asarray(out[name], dtype=float)
        result[name] = np.where(np.isfinite(values), values, np.nan)
    return result.sort_values(["datetime", "instrument"]).reset_index(drop=True)


def _bar_volume_asymmetry(np: Any, first_open: Any, last_close: Any, volume: Any) -> Any:
    """``bar_vol_asym`` of each row from per-slot first opens, last closes (missing without a print) and volumes.

    A half-hour bar exists when one of its slots has a print; its open is the first print's open and its close the
    last print's close. Bars are ranked by volume with ties going to the earlier bar; a group whose volume is zero is
    weighted equally. Missing with fewer than ``ASYM_MIN_BARS`` bars.
    """
    edges = [0, *range(ASYM_BAR_MINUTES + 1, SLOTS, ASYM_BAR_MINUTES), SLOTS]
    returns, volumes = [], []
    for start, stop in zip(edges[:-1], edges[1:], strict=True):
        opening = _first_valid(np, first_open[:, start:stop])
        closing = _first_valid(np, last_close[:, start:stop][:, ::-1])
        with np.errstate(divide="ignore", invalid="ignore"):
            returns.append(np.where(opening > 0, closing / opening - 1.0, np.nan))
        volumes.append(volume[:, start:stop].sum(axis=1))
    ret = np.column_stack(returns)
    vol = np.column_stack(volumes)
    present = np.isfinite(ret)
    rows = np.arange(len(ret))[:, None]
    high = np.argsort(np.where(present, -vol, np.inf), axis=1, kind="stable")[:, :ASYM_BARS]
    low = np.argsort(np.where(present, vol, np.inf), axis=1, kind="stable")[:, :ASYM_BARS]

    def weighted(order: Any) -> Any:
        r, v = ret[rows, order], vol[rows, order]
        total = v.sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(total > 0, (r * v).sum(axis=1) / total, r.mean(axis=1))

    result = weighted(high) - weighted(low)
    return np.where(present.sum(axis=1) >= ASYM_MIN_BARS, result, np.nan)


def _forward_fill(np: Any, values: Any) -> Any:
    index = np.where(np.isnan(values), 0, np.arange(values.shape[1])[None, :])
    np.maximum.accumulate(index, axis=1, out=index)
    filled = values[np.arange(values.shape[0])[:, None], index]
    return filled


def _first_valid(np: Any, values: Any) -> Any:
    present = ~np.isnan(values)
    first = present.argmax(axis=1)
    picked = values[np.arange(values.shape[0]), first]
    return np.where(present.any(axis=1), picked, np.nan)


def _row_corr(np: Any, left: Any, right: Any) -> Any:
    """Pearson correlation of each row pair; missing where either row is constant."""
    a = left - left.mean(axis=1, keepdims=True)
    b = right - right.mean(axis=1, keepdims=True)
    denominator = np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1))
    with np.errstate(divide="ignore", invalid="ignore"):
        result = (a * b).sum(axis=1) / denominator
    return np.where(denominator > 0, np.clip(result, -1.0, 1.0), np.nan)


def _smart_money(np: Any, r: Any, volume: Any, amount: Any, day_vwap: Any) -> Any:
    """VWAP of the minutes ranked highest by |r| / sqrt(volume) until they cover 20% of volume, over the day's VWAP."""
    with np.errstate(divide="ignore", invalid="ignore"):
        score = np.where(volume > 0, np.abs(r) / np.sqrt(volume), -np.inf)
    order = np.argsort(-score, axis=1, kind="stable")
    v = np.take_along_axis(volume, order, axis=1)
    a = np.take_along_axis(amount, order, axis=1)
    cumulative = np.cumsum(v, axis=1)
    total = cumulative[:, -1:]
    # Take minutes while the volume before them is below the target share, so the crossing minute is included.
    before = cumulative - v
    chosen = (before < SMART_VOLUME_SHARE * total) & (v > 0)
    smart_volume = (v * chosen).sum(axis=1)
    smart_amount = (a * chosen).sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        smart_vwap = smart_amount / smart_volume
        result = smart_vwap / day_vwap
    return np.where((smart_volume > 0) & (day_vwap > 0), result, np.nan)


# ---------------------------------------------------------------------------------------------------- bars
def bar_end_times(minutes: int) -> list[str]:
    """End times (HH:MM) of the session's ``minutes``-minute bars; the first bar holds the opening auction."""
    if minutes < 1 or 120 % minutes:
        raise ValueError(f"Bar length must divide the 120-minute sessions: {minutes}")
    per_session = 120 // minutes
    ends = []
    for session_start in (9 * 60 + 30, 13 * 60):
        for index in range(1, per_session + 1):
            end = session_start + index * minutes
            ends.append(f"{end // 60:02d}:{end % 60:02d}")
    return ends


def intraday_bars(frame: Any, minutes: int = 30) -> Any:
    """Aggregate raw ``stk_mins`` rows into ``minutes``-minute bars labelled by their end time.

    The first bar of the day includes the opening auction (09:30) and the last one the closing auction (15:00).
    Prices and volumes stay raw (unadjusted); returns one row per instrument and bar with any print, sorted by bar
    end and instrument.
    """
    pd, np = _dependencies()
    ends = bar_end_times(minutes)
    columns = ["instrument", "datetime", "open", "high", "low", "close", "volume", "amount"]
    if frame.empty:
        return pd.DataFrame(columns=columns)
    stamps = pd.to_datetime(frame["trade_time"])
    slots = minute_slots(stamps)
    bar = np.maximum(slots - 1, 0) // minutes
    offsets = pd.to_timedelta([f"{end}:00" for end in ends])
    work = pd.DataFrame(
        {
            "ts_code": frame["ts_code"].astype(str).to_numpy(),
            "stamp": stamps.to_numpy(),
            "datetime": (stamps.dt.normalize() + offsets[bar]).to_numpy(),
            "open": frame["open"].astype(float).to_numpy(),
            "high": frame["high"].astype(float).to_numpy(),
            "low": frame["low"].astype(float).to_numpy(),
            "close": frame["close"].astype(float).to_numpy(),
            "volume": frame["vol"].astype(float).fillna(0.0).to_numpy(),
            "amount": frame["amount"].astype(float).fillna(0.0).to_numpy(),
        }
    )
    work = work.sort_values(["ts_code", "stamp"], kind="stable")
    bars = work.groupby(["ts_code", "datetime"], sort=False).agg(
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
        volume=("volume", "sum"),
        amount=("amount", "sum"),
    )
    bars = bars.reset_index()
    bars.insert(0, "instrument", bars.pop("ts_code").map(ts_code_to_qlib))
    return bars[columns].sort_values(["datetime", "instrument"]).reset_index(drop=True)


def _month_bars(raw_root: str, paths: list[str], minutes: int) -> Any:
    pd, _ = _dependencies()
    frames = [pd.read_parquet(Path(raw_root) / path) for path in paths]
    frames = [frame for frame in frames if not frame.empty]
    if not frames:
        return intraday_bars(pd.DataFrame(), minutes)
    return intraday_bars(pd.concat(frames, ignore_index=True), minutes)


def load_intraday_bars(
    raw_root: str | Path,
    instruments: Iterable[str],
    start: date,
    end: date,
    *,
    minutes: int = 30,
    workers: int = 8,
) -> Any:
    """Raw ``minutes``-minute bars of ``instruments`` from ``start`` to ``end`` (inclusive), read from the synced
    one-minute partitions listed in ``stk_mins_index.parquet``."""
    pd, _ = _dependencies()
    raw_root = Path(raw_root)
    index_path = raw_root / SYNC_INDEX
    if not index_path.exists():
        raise DataContractError("Minute bars are not synced; run `rquant data sync-minutes` first")
    index = pd.read_parquet(index_path)
    members = set(instruments)
    index = index[index["instrument"].isin(members)]
    months = index["month"].astype(str)
    index = index[(months >= f"{start:%Y%m}") & (months <= f"{end:%Y%m}")]
    groups = [list(group["path"]) for _, group in index.groupby("month", sort=True)]
    if not groups:
        raise DataContractError(f"No synced minute bars between {start} and {end}")
    if workers <= 1 or len(groups) <= 1:
        parts = [_month_bars(str(raw_root), paths, minutes) for paths in groups]
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(_month_bars, str(raw_root), paths, minutes) for paths in groups]
            parts = [future.result() for future in futures]
    bars = pd.concat(parts, ignore_index=True)
    days = pd.to_datetime(bars["datetime"]).dt.normalize()
    keep = (days >= pd.Timestamp(start)) & (days <= pd.Timestamp(end))
    return bars[keep].reset_index(drop=True)


# ---------------------------------------------------------------------------------------------------- build
def _build_month(raw_root: str, month: str, paths: list[str], destination: str) -> dict[str, Any]:
    pd, _ = _dependencies()
    frames = []
    for path in paths:
        frame = pd.read_parquet(Path(raw_root) / path)
        if not frame.empty:
            frames.append(frame)
    if frames:
        stats = minute_daily_stats(pd.concat(frames, ignore_index=True))
    else:
        stats = pd.DataFrame(columns=["instrument", "datetime", *MINUTE_DAILY_NAMES])
    stats["datetime"] = pd.to_datetime(stats["datetime"])
    for name in MINUTE_DAILY_NAMES:
        stats[name] = stats[name].astype("float64")
    target = Path(destination)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.tmp")
    stats.to_parquet(temporary, index=False)
    temporary.replace(target)
    return {"month": month, "stock_days": len(stats), "sha256": sha256_file(target)}


class MinuteDailyBuilder:
    """Write ``<canonical>/minute_daily/month=YYYYMM/data.parquet`` and its manifest from the synced partitions."""

    def __init__(self, raw_root: str | Path, canonical_root: str | Path) -> None:
        self.raw_root = Path(raw_root)
        self.root = Path(canonical_root) / MINUTE_DAILY_DIR

    def build(self, *, workers: int = 4, log: Callable[[str], None] | None = None) -> dict[str, Any]:
        pd, _ = _dependencies()
        manifest_path = self.raw_root / SYNC_MANIFEST
        index_path = self.raw_root / SYNC_INDEX
        if not manifest_path.exists() or not index_path.exists():
            raise DataContractError("Minute bars are not synced; run `rquant data sync-minutes` first")
        sync = json.loads(manifest_path.read_text(encoding="utf-8"))
        if sync.get("status") != "complete" or sync.get("index_sha256") != sha256_file(index_path):
            raise DataContractError("Minute sync is incomplete or its index changed; rerun `rquant data sync-minutes`")
        index = pd.read_parquet(index_path)
        previous = self._previous()
        months: dict[str, dict[str, Any]] = {}
        todo: list[tuple[str, list[str], str]] = []
        for month, group in index.groupby("month", sort=True):
            month = str(month)
            pairs = zip(group["path"], group["sha256"], strict=True)
            inputs = stable_hash(sorted([path, digest] for path, digest in pairs))
            target = self.root / f"month={month}" / "data.parquet"
            known = previous.get(month)
            if (
                known is not None
                and known.get("inputs") == inputs
                and target.exists()
                and known.get("sha256") == sha256_file(target)
            ):
                months[month] = known
                continue
            months[month] = {"inputs": inputs}
            todo.append((month, [str(path) for path in group["path"]], str(target)))
        if log is not None:
            log(f"{len(todo)} of {len(months)} months to build")
        results = _map_months(todo, str(self.raw_root), workers)
        for result in results:
            months[result["month"]].update(stock_days=result["stock_days"], sha256=result["sha256"])
            if log is not None:
                log(f"{result['month']}: {result['stock_days']} stock-days")
        # Months the index no longer lists are not part of the dataset.
        manifest: dict[str, Any] = {
            "status": "complete",
            "version": MINUTE_DAILY_VERSION,
            "fields": list(MINUTE_DAILY_NAMES),
            "sync_fingerprint": sync.get("fingerprint"),
            "months": {month: months[month] for month in sorted(months)},
            "stock_days": int(sum(item.get("stock_days", 0) for item in months.values())),
        }
        manifest["fingerprint"] = stable_hash(manifest)
        atomic_write_json(self.root / "manifest.json", manifest)
        return {key: value for key, value in manifest.items() if key != "months"} | {
            "months": len(months),
            "built": len(todo),
        }

    def _previous(self) -> dict[str, dict[str, Any]]:
        path = self.root / "manifest.json"
        if not path.exists():
            return {}
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("status") != "complete" or payload.get("version") != MINUTE_DAILY_VERSION:
            return {}
        return dict(payload.get("months", {}))


def _map_months(todo: list[tuple[str, list[str], str]], raw_root: str, workers: int) -> Iterable[dict[str, Any]]:
    if workers <= 1 or len(todo) <= 1:
        for month, paths, target in todo:
            yield _build_month(raw_root, month, paths, target)
        return
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(_build_month, raw_root, month, paths, target) for month, paths, target in todo]
        for future in futures:
            yield future.result()


def load_minute_daily_manifest(canonical_root: str | Path) -> dict[str, Any]:
    path = Path(canonical_root) / MINUTE_DAILY_DIR / "manifest.json"
    if not path.exists():
        raise DataContractError(
            "Minute statistics do not exist; run `rquant data sync-minutes` and `rquant data build-minute-daily`"
        )
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("status") != "complete":
        raise DataContractError(f"Minute statistics are not complete: {path}")
    payload = dict(manifest)
    if payload.pop("fingerprint", None) != stable_hash(payload):
        raise DataContractError("Minute statistics manifest fingerprint is invalid")
    if manifest.get("version") != MINUTE_DAILY_VERSION or tuple(manifest.get("fields", ())) != MINUTE_DAILY_NAMES:
        raise DataContractError("Minute statistics were built by another version; run `rquant data build-minute-daily`")
    return manifest


def minute_daily_panels(
    canonical_root: str | Path, dates: Any, instruments: Any, fields: Iterable[str] = MINUTE_DAILY_NAMES
) -> tuple[dict[str, Any], dict[str, str]]:
    """``mf_<field>`` panels on ``dates`` x ``instruments`` and the hashes of the month files read."""
    pd, np = _dependencies()
    manifest = load_minute_daily_manifest(canonical_root)
    root = Path(canonical_root) / MINUTE_DAILY_DIR
    dates = pd.DatetimeIndex(dates)
    instruments = pd.Index(instruments)
    fields = tuple(fields)
    wanted_months = set(dates.strftime("%Y%m"))
    shape = (len(dates), len(instruments))
    values = {field: np.full(shape, np.nan) for field in fields}
    read: dict[str, str] = {}
    members = set(instruments)
    for month, item in sorted(manifest["months"].items()):
        if month not in wanted_months or "sha256" not in item:
            continue
        path = root / f"month={month}" / "data.parquet"
        if sha256_file(path) != item["sha256"]:
            raise DataContractError(f"Minute statistics file differs from its manifest: {path}")
        read[month] = item["sha256"]
        frame = pd.read_parquet(path, columns=["instrument", "datetime", *fields])
        frame = frame[frame["instrument"].isin(members)]
        rows = dates.get_indexer(pd.to_datetime(frame["datetime"]))
        columns = instruments.get_indexer(frame["instrument"])
        keep = (rows >= 0) & (columns >= 0)
        for field in fields:
            values[field][rows[keep], columns[keep]] = frame[field].to_numpy(dtype=np.float64)[keep]
    panels = {f"mf_{field}": pd.DataFrame(values[field], index=dates, columns=instruments) for field in fields}
    hashes = {"minute_daily": manifest["fingerprint"], "minute_daily_files": stable_hash(read)}
    return panels, hashes
