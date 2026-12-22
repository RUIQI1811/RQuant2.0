"""Daily Tushare data beyond prices: money flow by order size, margin trading and the Dragon-Tiger list.

RQuant's factor libraries only see prices, volumes and fundamentals, and RD-Agent mining on the same inputs kept
rediscovering them. These three endpoints carry information prices do not:

- ``moneyflow``: each stock-day's buy and sell volume and amount by order size (small, medium, large, extra large) and
  the net inflow. Published the evening of the trading day.
- ``margin_detail``: each margin-eligible stock's financing balance, financing buys and repayments, and short-selling
  balance and volumes. Exchanges publish a day's figures the next morning, so ``load_alt_daily`` moves them to the
  next trading day: a value is never used before it was public.
- ``top_list``: the Dragon-Tiger list (stocks with an exchange disclosure reason that day) with the buying and selling
  of the top five seats. A stock can appear under several reasons a day; ``load_alt_daily`` keeps one row per
  stock-day. Published the evening of the trading day.

``sync_alt_daily`` fetches one request per endpoint and trading day (paged by ``offset``) through the collector's
cached, rate-limited partitions and records them in ``alt_daily_manifest.json`` under the raw root.
"""

from __future__ import annotations

import sys
import threading
import time
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

from rquant.data.canonical import ts_code_to_qlib
from rquant.errors import DataContractError, DependencyError
from rquant.io import atomic_write_json, sha256_file, stable_hash

ALT_MANIFEST = "alt_daily_manifest.json"
# Rows asked for per request; Tushare caps these endpoints at 6,000 (moneyflow, margin_detail) and 10,000 (top_list).
PAGE_ROWS = 5000
# Columns that identify a row or repeat the daily bars, never exported as values.
KEY_COLUMNS = ("ts_code", "trade_date", "name", "reason", "exalter")


@dataclass(frozen=True)
class AltEndpoint:
    """One Tushare endpoint: the name RD-Agent sees, whether every trading day has rows, and the next-day shift."""

    endpoint: str
    name: str
    every_day: bool
    published_next_day: bool
    # The query's date parameter, whether calendar days (announcements fall on weekends too) replace trading days,
    # and the rows asked for per request (at most the endpoint's cap, or paging stops early).
    query_field: str = "trade_date"
    calendar_days: bool = False
    page_rows: int | None = None  # None: PAGE_ROWS
    # Query whole calendar months (``start_date``/``end_date``) instead of single days, and wait this many seconds
    # before each request (Tushare limits some endpoints per hour; such endpoints run one worker).
    monthly: bool = False
    min_interval: float = 0.0


ALT_ENDPOINTS = {
    "moneyflow": AltEndpoint("moneyflow", "moneyflow", every_day=True, published_next_day=False),
    "margin_detail": AltEndpoint("margin_detail", "margin", every_day=True, published_next_day=True),
    "top_list": AltEndpoint("top_list", "top_list", every_day=False, published_next_day=False),
}
# Events and analyst data for ``rquant.data.event_panels``: one request per day of the date that makes a row public.
EVENT_ENDPOINTS = {
    name: AltEndpoint(name, name, every_day=False, published_next_day=True, query_field=field, calendar_days=calendar,
                      page_rows=1000)
    for name, field, calendar in (
        ("forecast", "ann_date", True),
        ("express", "ann_date", True),
        ("stk_holdernumber", "ann_date", True),
        ("stk_holdertrade", "ann_date", True),
        ("repurchase", "ann_date", True),
        ("share_float", "ann_date", True),
        ("pledge_stat", "end_date", True),
        ("block_trade", "trade_date", False),
        ("top_inst", "trade_date", False),
        ("hk_hold", "trade_date", False),
    )
}
# Analyst forecasts: this account may call the endpoint only 10 times a day (checked 2026-12-17), so whole months of
# 3,000-row pages; 2015 onwards needs weeks of daily runs. Each failed request is retried and spends the quota.
EVENT_ENDPOINTS["report_rc"] = AltEndpoint(
    "report_rc", "report_rc", every_day=False, published_next_day=True, query_field="report_date",
    calendar_days=True, page_rows=3000, monthly=True, min_interval=370.0,
)
SYNC_ENDPOINTS = {**ALT_ENDPOINTS, **EVENT_ENDPOINTS}
# Partitions cached before the collector recorded the rows it was sent count as full at this share of the page size
# (the collector drops duplicate rows before counting; Tushare's stk_holdertrade repeats up to ~45% of a page).
FULL_PAGE = 0.2
ALT_NAMES = {spec.name: key for key, spec in ALT_ENDPOINTS.items()}
# Dragon-Tiger seat columns kept per stock-day (the list also repeats the day's close, change, turnover and amount).
TOP_LIST_VALUES = ("l_buy", "l_sell", "l_amount", "net_amount", "net_rate", "amount_rate")


def _dependencies() -> Any:
    try:
        import pandas as pd
    except ImportError as exc:
        raise DependencyError("pandas and pyarrow are required for alternative daily data") from exc
    return pd


def alt_partition(day: date, page: int) -> str:
    return f"trade_date={day:%Y%m%d}/page={page:02d}"


def sync_alt_daily(
    collector: Any,
    endpoints: Iterable[str],
    days: list[date],
    *,
    workers: int = 4,
    force: bool = False,
    show_progress: bool = False,
) -> dict[str, Any]:
    """Fetch every trading day in ``days`` of each endpoint and merge them into the raw root's manifest.

    A day's pages are fetched until one comes back short. An endpoint that should have rows every day (money flow,
    margin) and has none for a day raises, since the day is not published yet; the Dragon-Tiger list may be empty.
    """
    from tqdm import tqdm

    if isinstance(workers, bool) or not isinstance(workers, int) or workers <= 0:
        raise DataContractError("sync workers must be a positive integer")
    endpoints = list(endpoints)
    unknown = sorted(set(endpoints) - set(SYNC_ENDPOINTS))
    if unknown:
        raise DataContractError(f"Unknown endpoints: {', '.join(unknown)}; choose from {', '.join(SYNC_ENDPOINTS)}")
    if not days:
        raise DataContractError("No trading days to sync")
    manifest_path = Path(collector.raw_root) / ALT_MANIFEST
    manifest = load_alt_manifest(collector.raw_root, missing_ok=True)
    lock = threading.Lock()
    for endpoint in endpoints:
        spec = SYNC_ENDPOINTS[endpoint]
        progress = tqdm(
            total=len(days), desc=f"Tushare {endpoint}", unit="day", disable=not show_progress, file=sys.stderr
        )
        counts = {"cached": 0, "fetched": 0}

        def fetch(day: date, spec: AltEndpoint = spec, progress: Any = progress, counts: dict = counts) -> list:
            files = []
            page_rows = spec.page_rows or PAGE_ROWS
            for page in range(1000):
                if spec.monthly:
                    last = (date(day.year + day.month // 12, day.month % 12 + 1, 1) - timedelta(days=1))
                    window = {"start_date": f"{day:%Y%m%d}", "end_date": f"{last:%Y%m%d}"}
                else:
                    window = {spec.query_field: f"{day:%Y%m%d}"}
                query = {**window, "offset": page * page_rows, "limit": page_rows}
                partition = alt_partition(day, page)
                if spec.min_interval and not collector_has_cache(collector, spec.endpoint, partition):
                    time.sleep(spec.min_interval)
                artifact, cached = collector._fetch_partition(
                    spec.endpoint, query, partition, force=force, require_rows=spec.every_day and page == 0
                )
                files.append(
                    {
                        "date": f"{day:%Y-%m-%d}",
                        "page": page,
                        "path": f"{spec.endpoint}/{partition}/data.parquet",
                        "rows": int(artifact.rows),
                        "sha256": artifact.sha256,
                    }
                )
                with lock:
                    counts["cached" if cached else "fetched"] += 1
                sent = artifact.fetched_rows
                if (artifact.rows < page_rows * FULL_PAGE) if sent is None else (sent < page_rows):
                    break
            with lock:
                progress.set_postfix_str(f"cached={counts['cached']} fetched={counts['fetched']}", refresh=False)
                progress.update()
            return files

        try:
            if workers == 1:
                results = [fetch(day) for day in days]
            else:
                executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix=f"tushare-{endpoint}")
                futures = [executor.submit(fetch, day) for day in days]
                try:
                    results = [future.result() for future in futures]
                finally:
                    executor.shutdown(wait=True, cancel_futures=True)
        finally:
            progress.close()
        # Another sync may have written other endpoints meanwhile (report_rc runs for hours): read the file again.
        manifest = load_alt_manifest(collector.raw_root, missing_ok=True)
        previous = {item["date"]: item for item in manifest["endpoints"].get(endpoint, {}).get("files", [])}
        merged: dict[str, dict[str, Any]] = {}
        for item in previous.values():
            merged[f"{item['date']}/{item['page']:02d}"] = item
        for day, files in zip(days, results, strict=True):
            # A refetched day replaces every page it had before.
            for key in [key for key in merged if key.startswith(f"{day:%Y-%m-%d}/")]:
                del merged[key]
            for item in files:
                merged[f"{item['date']}/{item['page']:02d}"] = item
        files = [merged[key] for key in sorted(merged)]
        manifest["endpoints"][endpoint] = {
            "first": files[0]["date"],
            "last": files[-1]["date"],
            "days": len({item["date"] for item in files}),
            "rows": sum(item["rows"] for item in files),
            "cached": counts["cached"],
            "fetched": counts["fetched"],
            "fingerprint": stable_hash([[item["path"], item["sha256"]] for item in files]),
            "files": files,
        }
        manifest["status"] = "complete"
        manifest["fingerprint"] = stable_hash(
            {name: item["fingerprint"] for name, item in manifest["endpoints"].items()}
        )
        atomic_write_json(manifest_path, manifest)
    return {
        "status": "complete",
        "endpoints": {
            name: {key: value for key, value in item.items() if key != "files"}
            for name, item in manifest["endpoints"].items()
        },
    }


def collector_has_cache(collector: Any, endpoint: str, partition: str) -> bool:
    """Whether a partition was fetched before (its manifest exists); such requests skip the per-hour wait."""
    return (Path(collector.raw_root) / endpoint / partition / "manifest.json").exists()


def month_starts(start: date, through: date) -> list[date]:
    """First day of every calendar month from ``start``'s month through ``through``'s."""
    days, day = [], date(start.year, start.month, 1)
    while day <= through:
        days.append(day)
        day = date(day.year + day.month // 12, day.month % 12 + 1, 1)
    return days


def load_alt_manifest(raw_root: str | Path, *, missing_ok: bool = False) -> dict[str, Any]:
    import json

    path = Path(raw_root) / ALT_MANIFEST
    if not path.exists():
        if missing_ok:
            return {"status": "incomplete", "endpoints": {}}
        raise DataContractError(f"{path} does not exist; run `rquant data sync-alt`")
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_alt_daily(
    raw_root: str | Path,
    endpoint: str,
    members: Iterable[str],
    start: date,
    end: date,
    calendar: list[date],
) -> Any:
    """One endpoint's values of ``members`` from ``start`` to ``end``, indexed (datetime, instrument).

    Columns are the endpoint's numeric fields as ``$<field>`` in float32. Margin figures are dated the trading day
    after the one they describe (``calendar`` gives the trading days). The Dragon-Tiger list keeps one row per
    stock-day: ``$lhb_entries`` counts the reasons it was listed under and the seat columns are averaged over them.
    """
    pd = _dependencies()
    import numpy as np

    spec = ALT_ENDPOINTS.get(endpoint)
    if spec is None:
        raise DataContractError(f"Unknown endpoint {endpoint}")
    manifest = load_alt_manifest(raw_root)
    entry = manifest["endpoints"].get(endpoint)
    if entry is None:
        raise DataContractError(f"{endpoint} is not synced; run `rquant data sync-alt --endpoints {endpoint}`")
    days = sorted(calendar)
    next_day = {day: days[index + 1] for index, day in enumerate(days[:-1])}
    root = Path(raw_root)
    wanted = set(members)
    frames = []
    for item in entry["files"]:
        if item["rows"] == 0:
            continue
        described = datetime.strptime(item["date"], "%Y-%m-%d").date()
        known = next_day.get(described) if spec.published_next_day else described
        if known is None or known < start or known > end:
            continue
        path = root / item["path"]
        if sha256_file(path) != item["sha256"]:
            raise DataContractError(f"{endpoint} file differs from its manifest: {path}")
        frame = pd.read_parquet(path)
        frame["instrument"] = [ts_code_to_qlib(code) for code in frame["ts_code"]]
        frame = frame[frame["instrument"].isin(wanted)]
        frame["datetime"] = pd.Timestamp(known)
        frames.append(frame)
    if not frames:
        raise DataContractError(f"No {endpoint} rows between {start} and {end}")
    frame = pd.concat(frames, ignore_index=True)
    if endpoint == "top_list":
        values = frame[["datetime", "instrument", *TOP_LIST_VALUES]].copy()
        for column in TOP_LIST_VALUES:
            values[column] = pd.to_numeric(values[column], errors="coerce")
        grouped = values.groupby(["datetime", "instrument"], sort=True)
        result = grouped[list(TOP_LIST_VALUES)].mean()
        result.columns = [f"lhb_{column.removeprefix('l_')}" for column in TOP_LIST_VALUES]
        result.insert(0, "lhb_entries", grouped.size().astype(np.float64))
    else:
        columns = [
            column
            for column in frame.columns
            if column not in (*KEY_COLUMNS, "instrument", "datetime")
            and pd.api.types.is_numeric_dtype(frame[column])
        ]
        # A page boundary can split a day; overlapping pages repeat rows, which keep their first copy.
        result = frame.drop_duplicates(["datetime", "instrument"]).set_index(["datetime", "instrument"])[columns]
        result = result.sort_index()
    result.columns = [f"${column}" for column in result.columns]
    return result.astype("float32")


# Panels ``alt_daily_panels`` serves: reference input -> (endpoint, column of ``load_alt_daily``).
ALT_PANELS = {
    "alt_buy_sm": ("moneyflow", "$buy_sm_amount"),
    "alt_sell_sm": ("moneyflow", "$sell_sm_amount"),
    "alt_buy_lg": ("moneyflow", "$buy_lg_amount"),
    "alt_sell_lg": ("moneyflow", "$sell_lg_amount"),
    "alt_buy_elg": ("moneyflow", "$buy_elg_amount"),
    "alt_sell_elg": ("moneyflow", "$sell_elg_amount"),
    "alt_net_mf": ("moneyflow", "$net_mf_amount"),
    "alt_rzye": ("margin_detail", "$rzye"),
    "alt_rzmre": ("margin_detail", "$rzmre"),
    "alt_rqye": ("margin_detail", "$rqye"),
    "alt_lhb_entries": ("top_list", "$lhb_entries"),
    "alt_lhb_net": ("top_list", "$lhb_net_amount"),
}
# Tushare reports money flow in 10,000 CNY; every panel is in CNY (``alt_lhb_entries`` is a count).
MONEYFLOW_UNIT = 10_000.0


def alt_daily_panels(
    raw_root: str | Path, dates: Any, instruments: Any, names: Iterable[str] = tuple(ALT_PANELS)
) -> tuple[dict[str, Any], dict[str, str]]:
    """``names`` panels (``ALT_PANELS``) on ``dates`` x ``instruments`` and the fingerprints of the endpoints read.

    A stock without a margin row is not eligible for margin trading and one without a Dragon-Tiger row was not listed
    that day, so both are 0 on every day the endpoint covers. Days before the first synced day stay missing, and so
    do stock-days without a money-flow row. Margin figures sit on the day they became known (``load_alt_daily``).
    """
    pd = _dependencies()
    import numpy as np

    dates = pd.DatetimeIndex(dates)
    instruments = pd.Index(instruments)
    names = tuple(names)
    unknown = sorted(set(names) - set(ALT_PANELS))
    if unknown:
        raise DataContractError(f"Unknown alternative data panels: {', '.join(unknown)}")
    manifest = load_alt_manifest(raw_root)
    calendar = [day.date() for day in dates]
    panels: dict[str, Any] = {}
    hashes: dict[str, str] = {}
    for endpoint, spec in ALT_ENDPOINTS.items():
        wanted = [name for name in names if ALT_PANELS[name][0] == endpoint]
        if not wanted:
            continue
        frame = load_alt_daily(raw_root, endpoint, instruments, calendar[0], calendar[-1], calendar)
        entry = manifest["endpoints"][endpoint]
        hashes[f"alt_{spec.name}"] = entry["fingerprint"]
        rows = dates.get_indexer(frame.index.get_level_values("datetime"))
        columns = instruments.get_indexer(frame.index.get_level_values("instrument"))
        keep = (rows >= 0) & (columns >= 0)
        # The grid days the endpoint has data for, after the next-day shift of the margin figures.
        synced = dates.isin(pd.to_datetime(sorted({item["date"] for item in entry["files"]})))
        covered = np.r_[False, synced[:-1]] if spec.published_next_day else synced
        for name in wanted:
            values = np.full((len(dates), len(instruments)), np.nan)
            if endpoint != "moneyflow":
                values[covered] = 0.0
            data = frame[ALT_PANELS[name][1]].to_numpy(dtype=np.float64)
            data = data * MONEYFLOW_UNIT if endpoint == "moneyflow" else np.nan_to_num(data, nan=0.0)
            values[rows[keep], columns[keep]] = data[keep]
            panels[name] = pd.DataFrame(values, index=dates, columns=instruments)
    return panels, hashes


def trading_days(qlib_root: str | Path, start: date, through: date) -> list[date]:
    """Trading days of the Qlib calendar from ``start`` through ``through``."""
    path = Path(qlib_root) / "calendars" / "day.txt"
    if not path.exists():
        raise DataContractError(f"Qlib calendar does not exist: {path}; run `rquant data build-qlib`")
    days = [date.fromisoformat(line.strip()[:10]) for line in path.read_text(encoding="utf-8").splitlines() if line]
    return [day for day in days if start <= day <= through]
