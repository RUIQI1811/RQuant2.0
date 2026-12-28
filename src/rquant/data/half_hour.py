"""Daily fields from half-hour bars: ``rquant data build-half-hour-daily``.

A step of its own beside ``rquant.data.minutes``: that module's source is part of the fingerprint of hf_min, rdagent_v1
and rdagent_v2, so a new statistic there would make their stores stale. The bars are ``minutes.intraday_bars``: the
first one holds the opening auction, the last one the closing auction. Every field of day t uses only day t's bars.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from rquant.data.minutes import SYNC_INDEX, SYNC_MANIFEST, _month_bars, bar_end_times
from rquant.errors import DataContractError
from rquant.io import atomic_write_json, sha256_file, stable_hash

HALF_HOUR_DIR = "half_hour_daily"
HALF_HOUR_VERSION = 1
BARS = 8
# (field, definition). A bar exists when one of its minutes has a print; bar fields are missing without one.
HALF_HOUR_FIELDS: tuple[tuple[str, str], ...] = (
    ("bars", "number of half-hour bars with a print; present on every stock-day with minute bars"),
    *((f"ret_{bar}", f"close over open minus 1 of half-hour bar {bar}") for bar in range(1, BARS + 1)),
    *((f"share_{bar}", f"volume of half-hour bar {bar} over the day's volume") for bar in range(1, BARS + 1)),
    ("lunch_gap", "log of the open of the 13:30 bar over the close of the 11:30 bar"),
)
HALF_HOUR_NAMES = tuple(name for name, _ in HALF_HOUR_FIELDS)
# Stock-months read at once: a whole month of the main board needs several GB.
CHUNK = 100


def half_hour_daily(bars: pd.DataFrame) -> pd.DataFrame:
    """One row of ``HALF_HOUR_NAMES`` per stock and day from the half-hour bars of ``intraday_bars``."""
    if bars.empty:
        return pd.DataFrame(columns=["instrument", "datetime", *HALF_HOUR_NAMES])
    stamps = pd.to_datetime(bars["datetime"])
    keys = pd.MultiIndex.from_arrays([bars["instrument"], stamps.dt.normalize()])
    codes, days = keys.factorize(sort=True)
    slot = pd.Index(bar_end_times(30)).get_indexer(stamps.dt.strftime("%H:%M"))

    def wide(column: str) -> np.ndarray:
        values = np.full((len(days), BARS), np.nan)
        values[codes, slot] = bars[column].to_numpy(dtype=np.float64)
        return values

    open_, close, volume = (wide(column) for column in ("open", "close", "volume"))
    open_, close = np.where(open_ > 0, open_, np.nan), np.where(close > 0, close, np.nan)
    total = np.nansum(volume, axis=1, keepdims=True)
    share = volume / np.where(total > 0, total, np.nan)
    ret = close / open_ - 1.0
    result = days.to_frame(index=False, name=["instrument", "datetime"])
    result["bars"] = np.isfinite(volume).sum(axis=1).astype(np.float64)
    for bar in range(BARS):
        result[f"ret_{bar + 1}"] = ret[:, bar]
    for bar in range(BARS):
        result[f"share_{bar + 1}"] = share[:, bar]
    half = BARS // 2
    result["lunch_gap"] = np.log(open_[:, half] / close[:, half - 1])
    return result


def _build_month(raw_root: str, month: str, paths: list[str], destination: str) -> dict[str, Any]:
    # The sync index has one partition per stock and month, so a chunk never splits a stock-day.
    chunks = [half_hour_daily(_month_bars(raw_root, paths[at : at + CHUNK], 30)) for at in range(0, len(paths), CHUNK)]
    chunks = [chunk for chunk in chunks if not chunk.empty] or [half_hour_daily(pd.DataFrame())]
    daily = pd.concat(chunks, ignore_index=True)
    daily["datetime"] = pd.to_datetime(daily["datetime"])
    daily = daily.astype(dict.fromkeys(HALF_HOUR_NAMES, "float64"))
    target = Path(destination)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.tmp")
    daily.to_parquet(temporary, index=False)
    temporary.replace(target)
    return {"stock_days": len(daily), "sha256": sha256_file(target)}


def build_half_hour_daily(
    raw_root: str | Path, canonical_root: str | Path, *, workers: int = 4, log: Callable[[str], None] | None = None
) -> dict[str, Any]:
    """Write ``<canonical>/half_hour_daily/month=YYYYMM/data.parquet`` and its manifest from the synced minute bars.

    Months whose synced partitions did not change since the last build are kept.
    """
    raw_root, root = Path(raw_root), Path(canonical_root) / HALF_HOUR_DIR
    index_path = raw_root / SYNC_INDEX
    if not (raw_root / SYNC_MANIFEST).exists() or not index_path.exists():
        raise DataContractError("Minute bars are not synced; run `rquant data sync-minutes` first")
    sync = json.loads((raw_root / SYNC_MANIFEST).read_text(encoding="utf-8"))
    if sync.get("status") != "complete" or sync.get("index_sha256") != sha256_file(index_path):
        raise DataContractError("Minute sync is incomplete or its index changed; rerun `rquant data sync-minutes`")
    previous: dict[str, Any] = {}
    if (root / "manifest.json").exists():
        recorded = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        if recorded.get("version") == HALF_HOUR_VERSION:
            previous = recorded["months"]
    months: dict[str, dict[str, Any]] = {}
    futures: dict[str, Any] = {}
    with ProcessPoolExecutor(max_workers=workers) as executor:
        for month, group in pd.read_parquet(index_path).groupby("month", sort=True):
            month = str(month)
            inputs = stable_hash(sorted(map(list, zip(group["path"], group["sha256"], strict=True))))
            target = root / f"month={month}" / "data.parquet"
            known = previous.get(month, {})
            months[month] = {"inputs": inputs}
            if known.get("inputs") == inputs and target.exists() and known["sha256"] == sha256_file(target):
                months[month] = known
                continue
            paths = [str(path) for path in group["path"]]
            futures[month] = executor.submit(_build_month, str(raw_root), month, paths, str(target))
        for month, future in futures.items():
            months[month].update(future.result())
            if log is not None:
                log(f"{month}: {months[month]['stock_days']} stock-days")
    manifest: dict[str, Any] = {
        "status": "complete",
        "version": HALF_HOUR_VERSION,
        "fields": list(HALF_HOUR_NAMES),
        "sync_fingerprint": sync.get("fingerprint"),
        "months": months,
        "stock_days": sum(item["stock_days"] for item in months.values()),
    }
    manifest["fingerprint"] = stable_hash(manifest)
    atomic_write_json(root / "manifest.json", manifest)
    return {**manifest, "months": len(months), "built": len(futures)}


def half_hour_panels(
    canonical_root: str | Path, dates: Any, instruments: Any, fields: Iterable[str] = HALF_HOUR_NAMES
) -> tuple[dict[str, pd.DataFrame], dict[str, str]]:
    """``hh_<field>`` panels on ``dates`` x ``instruments`` and the hashes of the month files read."""
    root = Path(canonical_root) / HALF_HOUR_DIR
    if not (root / "manifest.json").exists():
        raise DataContractError("Half-hour fields do not exist; run `rquant data build-half-hour-daily`")
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    payload = dict(manifest)
    if payload.pop("fingerprint", None) != stable_hash(payload):
        raise DataContractError("Half-hour manifest fingerprint is invalid")
    if manifest["version"] != HALF_HOUR_VERSION or tuple(manifest["fields"]) != HALF_HOUR_NAMES:
        raise DataContractError("Half-hour fields are of another version; run `rquant data build-half-hour-daily`")
    dates, instruments, fields = pd.DatetimeIndex(dates), pd.Index(instruments), tuple(fields)
    values = {field: np.full((len(dates), len(instruments)), np.nan) for field in fields}
    read: dict[str, str] = {}
    for month in sorted(set(dates.strftime("%Y%m")) & set(manifest["months"])):
        path = root / f"month={month}" / "data.parquet"
        read[month] = sha256_file(path)
        if read[month] != manifest["months"][month]["sha256"]:
            raise DataContractError(f"Half-hour file differs from its manifest: {path}")
        frame = pd.read_parquet(path, columns=["instrument", "datetime", *fields])
        rows, columns = dates.get_indexer(frame["datetime"]), instruments.get_indexer(frame["instrument"])
        keep = (rows >= 0) & (columns >= 0)
        for field in fields:
            values[field][rows[keep], columns[keep]] = frame[field].to_numpy()[keep]
    panels = {f"hh_{field}": pd.DataFrame(values.pop(field), index=dates, columns=instruments) for field in fields}
    return panels, {"half_hour_daily": manifest["fingerprint"], "half_hour_daily_files": stable_hash(read)}
