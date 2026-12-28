"""Raw data and point-in-time panels for the Open Source Asset Pricing signals added after ``oap``.

Everything here is kept apart from the main sync: files live under ``<raw>/oap_extra`` with their own manifest, so
the canonical bars, the fundamentals and every built factor store stay current.

``sync_oap_extra`` fetches four parts and merges each into one file:

- ``early_prices``: split- and dividend-adjusted closes from 1993 to 2008, before the canonical bars start;
- ``contract_liab``: contract liabilities (合同负债), first-reported, one row per stock and quarter from 2018 on;
- ``founding``: each company's registration date;
- ``forecasts``: sell-side reports with their profit forecasts and ratings (Tushare ``report_rc``). This account may
  call it 10 times a day (checked 2026-12-17), so ``max_requests`` bounds one run, quarters are fetched newest first,
  a failed request is not retried, and a run that hits the quota keeps what it has. Run it once a day until the
  result says ``"remaining_quarters": 0``.

The panel functions place each value on the first trading day it could be used, see their docstrings.
"""

from __future__ import annotations

import json
import sys
import time
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from rquant.data.canonical import ts_code_to_qlib
from rquant.data.collector import STATEMENT_ROW_GUARD, RequestRateLimiter, TushareCollector
from rquant.data.contracts import STATEMENT_KEY_FIELDS
from rquant.data.event_panels import DATE_COLUMN, EventGrid, load_event_rows
from rquant.data.reference import first_reported
from rquant.errors import DataContractError
from rquant.io import atomic_write_json, sha256_file, stable_hash
from rquant.universe import BOARD_PREFIXES

EXTRA_DIRECTORY = "oap_extra"
PARTS = ("early_prices", "contract_liab", "founding", "forecasts")

EARLY_START, EARLY_END = date(1993, 1, 1), date(2008, 12, 31)
# Tushare returns at most 6,000 daily rows per request; the early years of one stock have fewer than 4,000.
EARLY_ROW_GUARD = 5000
# Tushare reports contract liabilities from the 2018 statements on (the new revenue standard).
CONTRACT_FIRST_YEAR = 2018
CONTRACT_WINDOW_YEARS = 4
FORECAST_START = date(2010, 1, 1)
FORECAST_PAGE = 3000
# report_rc also refuses a second call within a minute, and refused one sent exactly 60 seconds later (2026-12-27).
FORECAST_SPARE_SECONDS = 10.0

MONTH = 21
# Months back that each long-horizon seasonality signal averages, and how many of them it needs.
OLD_MONTHS = {
    "MomSeason11YrPlus": (tuple(range(132, 181, 12)), 2),
    "MomOffSeason11YrPlus": (tuple(j for j in range(121, 181) if j % 12), 27),
    "MomSeason16YrPlus": (tuple(range(192, 241, 12)), 2),
    "MomOffSeason16YrPlus": (tuple(j for j in range(181, 241) if j % 12), 27),
}
# A broker's forecast or rating counts until its next one, for at most this many calendar days.
FORECAST_LIFE_DAYS = 180
# Reports are published through the evening and collected again the next morning: usable one trading day later.
FORECAST_LAG = 1
FORECAST_UNIT = 10_000.0
REPURCHASE_DONE = ("实施", "完成")
REPURCHASE_DAYS = 365
# Rating words of Chinese brokers on the 1 (strong buy) to 5 (sell) scale; other words are ignored. A few brokers add a
# risk grade (买入-A), which is cut off first.
RISK_GRADE = r"-[A-C]$"
RATINGS = {
    **dict.fromkeys(("强烈推荐", "强烈买入", "强推", "买入", "买进", "强力买入"), 1.0),
    **dict.fromkeys(
        ("推荐", "增持", "优于大市", "跑赢行业", "跑赢大市", "强于大市", "审慎推荐", "谨慎推荐", "审慎增持",
         "谨慎增持", "谨慎买入", "领先大市", "超配"), 2.0
    ),
    **dict.fromkeys(("中性", "持有", "同步大市", "观望", "标配", "区间操作", "大市同步"), 3.0),
    **dict.fromkeys(("减持", "弱于大市", "跑输行业", "跑输大市", "落后大市", "低配"), 4.0),
    **dict.fromkeys(("卖出", "回避", "强烈卖出"), 5.0),
}


# ------------------------------------------------------------------------------------------------------------- sync
def sync_oap_extra(
    raw_root: str | Path,
    parts: Iterable[str],
    *,
    through: date,
    universe: str = "main",
    max_requests: int = 10,
    max_requests_per_minute: int = 190,
    workers: int = 8,
    client: Any | None = None,
) -> dict[str, Any]:
    """Fetch ``parts``, skipping requests already on disk, and record each part's merged file in the manifest."""
    parts = list(parts)
    unknown = sorted(set(parts) - set(PARTS))
    if unknown or not parts:
        raise DataContractError(f"Unknown parts: {', '.join(unknown)}; choose from {', '.join(PARTS)}")
    root = Path(raw_root) / EXTRA_DIRECTORY
    collector = TushareCollector(root, max_requests_per_minute=max_requests_per_minute, client=client)
    summary: dict[str, Any] = {}
    for part in parts:
        print(f"Syncing {part}", file=sys.stderr, flush=True)
        if part == "early_prices":
            frame, detail = _sync_early_prices(collector, _codes(raw_root, universe, listed_by=EARLY_END), workers)
        elif part == "contract_liab":
            frame, detail = _sync_contract_liab(collector, _codes(raw_root, universe), through, workers)
        elif part == "founding":
            frame, detail = _sync_founding(collector)
        else:
            # One attempt per request: retries would spend the daily quota.
            slow = TushareCollector(root, retries=1, rate_limiter=forecast_limiter(), client=client)
            frame, detail = _sync_forecasts(slow, through, max_requests)
        if frame is not None:
            detail = {**_publish(root, part, frame, detail), "rows": len(frame)}
        summary[part] = detail
    return {"status": "complete", "parts": summary}


def forecast_limiter(
    clock: Callable[[], float] = time.monotonic, sleeper: Callable[[float], None] = time.sleep
) -> RequestRateLimiter:
    """One request a minute with a margin."""
    return RequestRateLimiter(1, clock=clock, sleeper=lambda delay: sleeper(delay + FORECAST_SPARE_SECONDS))


def _publish(root: Path, part: str, frame: pd.DataFrame, detail: dict[str, Any]) -> dict[str, Any]:
    path = root / f"{part}.parquet"
    temporary = path.with_suffix(".tmp")
    frame.to_parquet(temporary)
    temporary.replace(path)
    manifest_path = root / "manifest.json"
    # Read again right before writing: the daily forecast run may overlap another part.
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    manifest[part] = {**detail, "sha256": sha256_file(path)}
    atomic_write_json(manifest_path, manifest)
    return manifest[part]


def _codes(raw_root: str | Path, universe: str, listed_by: date | None = None) -> list[str]:
    """Tushare codes on the universe's boards, optionally only those listed by a date."""
    paths = sorted((Path(raw_root) / "stock_basic").glob("**/data.parquet"))
    frames = [pd.read_parquet(path) for path in paths]
    frames = [frame for frame in frames if not frame.empty]
    if not frames:
        raise DataContractError("No raw stock_basic rows; run `rquant data sync` first")
    if universe not in BOARD_PREFIXES:
        raise DataContractError(f"Pass --universe {' or '.join(BOARD_PREFIXES)}")
    basic = pd.concat(frames, ignore_index=True).drop_duplicates("ts_code", keep="last")
    basic = basic[[ts_code_to_qlib(code).startswith(BOARD_PREFIXES[universe]) for code in basic["ts_code"]]]
    if listed_by is not None:
        basic = basic[basic["list_date"].astype(str) <= f"{listed_by:%Y%m%d}"]
    return sorted(basic["ts_code"])


def _map(function: Callable[[Any], Any], items: list[Any], workers: int) -> list[Any]:
    executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="tushare-oap")
    try:
        return [future.result() for future in [executor.submit(function, item) for item in items]]
    finally:
        executor.shutdown(wait=True, cancel_futures=True)


def _sync_early_prices(collector: Any, codes: list[str], workers: int) -> tuple[pd.DataFrame, dict[str, Any]]:
    window = {"start_date": f"{EARLY_START:%Y%m%d}", "end_date": f"{EARLY_END:%Y%m%d}"}
    calendar = pd.read_parquet(
        collector.fetch_partition("trade_cal", {"exchange": "SSE", **window}, "early", require_rows=True).path
    )
    days = pd.to_datetime(calendar.loc[calendar["is_open"].astype(int).eq(1), "cal_date"].astype(str))
    days = pd.DatetimeIndex(sorted(days))

    def fetch(code: str) -> pd.Series:
        frames = {}
        for endpoint, column in (("daily", "close"), ("adj_factor", "adj_factor")):
            query = {"ts_code": code, **window, "fields": f"ts_code,trade_date,{column}"}
            artifact = collector.fetch_partition(endpoint, query, f"ts_code={code.replace('.', '_')}")
            if artifact.rows >= EARLY_ROW_GUARD:
                raise DataContractError(f"Tushare {endpoint} may have truncated {code}: {artifact.rows} rows")
            frame = pd.read_parquet(artifact.path)
            if frame.empty:
                return pd.Series(np.nan, index=days)
            stamps = pd.to_datetime(frame["trade_date"].astype(str))
            values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)
            frames[column] = pd.Series(values, index=stamps).groupby(level=0).last()
        return (frames["close"] * frames["adj_factor"]).reindex(days)

    columns = dict(zip([ts_code_to_qlib(code) for code in codes], _map(fetch, codes, workers), strict=True))
    frame = pd.DataFrame(columns, index=days)
    return frame, {"first": f"{days[0]:%Y-%m-%d}", "last": f"{days[-1]:%Y-%m-%d}", "stocks": len(codes)}


def _sync_contract_liab(
    collector: Any, codes: list[str], through: date, workers: int
) -> tuple[pd.DataFrame, dict[str, Any]]:
    fields = ",".join((*STATEMENT_KEY_FIELDS, "contract_liab"))
    windows = [
        (first, min(first + CONTRACT_WINDOW_YEARS - 1, through.year))
        for first in range(CONTRACT_FIRST_YEAR, through.year + 1, CONTRACT_WINDOW_YEARS)
    ]

    def fetch(task: tuple[str, tuple[int, int]]) -> pd.DataFrame:
        code, (first, last) = task
        end = min(f"{last}1231", f"{through:%Y%m%d}")
        query = {"ts_code": code, "start_date": f"{first}0101", "end_date": end, "fields": fields}
        partition = f"ts_code={code.replace('.', '_')}/ann={first}-{last}"
        artifact = collector.fetch_partition("balancesheet", query, partition)
        if artifact.rows >= STATEMENT_ROW_GUARD:
            raise DataContractError(f"Tushare balancesheet may have truncated {code} {first}-{last}")
        return pd.read_parquet(artifact.path)

    frames = _map(fetch, [(code, window) for code in codes for window in windows], workers)
    frames = [frame for frame in frames if not frame.empty]
    if not frames:
        raise DataContractError("Tushare balancesheet returned no rows")
    frame = first_reported(pd.concat(frames, ignore_index=True), ["contract_liab"], pd, np)
    if not frame["contract_liab"].notna().any():
        raise DataContractError("Tushare balancesheet returned no contract_liab values")
    frame.insert(0, "instrument", frame.pop("ts_code").map(ts_code_to_qlib))
    for column in ("end_date", "available"):
        frame[column] = pd.to_datetime(frame[column].astype(str), format="%Y%m%d")
    return frame, {"through": through.isoformat(), "stocks": len(codes)}


def _sync_founding(collector: Any) -> tuple[pd.DataFrame, dict[str, Any]]:
    frames = []
    for exchange in ("SSE", "SZSE"):
        query = {"exchange": exchange, "fields": "ts_code,setup_date"}
        artifact = collector.fetch_partition("stock_company", query, f"exchange={exchange}", require_rows=True)
        frames.append(pd.read_parquet(artifact.path))
    frame = pd.concat(frames, ignore_index=True).drop_duplicates("ts_code")
    founded = pd.to_datetime(frame["setup_date"].astype("string"), format="%Y%m%d", errors="coerce")
    result = pd.DataFrame({"instrument": frame["ts_code"].map(ts_code_to_qlib), "founded": founded})
    return result, {"stocks": int(founded.notna().sum())}


def forecast_quarters(through: date) -> list[tuple[str, date, date]]:
    """(name, first day, last day) of the calendar quarters from 2010 through ``through``, newest first."""
    quarters = []
    for number in range(FORECAST_START.year * 4, through.year * 4 + (through.month - 1) // 3 + 1):
        first = date(number // 4, number % 4 * 3 + 1, 1)
        last = date((number + 1) // 4, (number + 1) % 4 * 3 + 1, 1) - timedelta(days=1)
        quarters.append((f"{number // 4}Q{number % 4 + 1}", first, min(last, through)))
    return quarters[::-1]


def _sync_forecasts(collector: Any, through: date, max_requests: int) -> tuple[pd.DataFrame | None, dict[str, Any]]:
    """Fetch pages until the quota or ``max_requests`` is used; keep the complete quarters up to the first gap."""
    quarters = forecast_quarters(through)
    complete: list[tuple[date, list[Any]]] = []
    requests, stopped = 0, None
    for name, first, last in quarters:
        pages = []
        for page in range(1000):
            query = {"start_date": f"{first:%Y%m%d}", "end_date": f"{last:%Y%m%d}",
                     "offset": page * FORECAST_PAGE, "limit": FORECAST_PAGE}
            partition = f"quarter={name}/page={page:02d}"
            target = collector.raw_root / "report_rc" / partition
            cached = collector._validated_cache(target / "data.parquet", target / "manifest.json", "report_rc", query)
            if cached is None:
                if requests >= max_requests:
                    stopped = f"{max_requests} requests used"
                    break
                requests += 1
                try:
                    cached = collector.fetch_partition("report_rc", query, partition)
                except DataContractError as exc:
                    stopped = str(exc)
                    break
            pages.append(cached)
            if (cached.fetched_rows or 0) < FORECAST_PAGE:
                break
        if stopped:
            break
        complete.append((first, pages))
    detail = {
        "requests": requests,
        "stopped": stopped,
        "remaining_quarters": len(quarters) - len(complete),
        "through": through.isoformat(),
    }
    if not complete:
        return None, detail
    frames = [pd.read_parquet(page.path) for _, pages in complete for page in pages if page.rows]
    if not frames:
        raise DataContractError("Tushare report_rc returned no rows")
    frame = pd.concat(frames, ignore_index=True)
    frame = frame[["ts_code", "report_date", "org_name", "quarter", "np", "rating"]].drop_duplicates()
    return frame.reset_index(drop=True), {**detail, "first": complete[-1][0].isoformat()}


# ----------------------------------------------------------------------------------------------------------- panels
def load_part(raw_root: str | Path, part: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    """A synced part's merged file, checked against the manifest, and its manifest entry."""
    root = Path(raw_root) / EXTRA_DIRECTORY
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    if part not in manifest:
        raise DataContractError(f"{part} is not synced; run `rquant data sync-oap-extra --parts {part}`")
    path = root / f"{part}.parquet"
    if sha256_file(path) != manifest[part]["sha256"]:
        raise DataContractError(f"{path} differs from its manifest")
    return pd.read_parquet(path), manifest[part]


def early_season_panels(
    canonical_root: str | Path, raw_root: str | Path, prices: pd.DataFrame, dates: Any, instruments: Any
) -> dict[str, np.ndarray]:
    """``early_month_sums`` of the canonical closes, brought to the level of ``prices``, the synced early prices."""
    dates = pd.DatetimeIndex(dates)
    known = pd.Index(instruments).intersection(prices.columns[prices.notna().any()], sort=False)
    files = [Path(canonical_root) / "bars" / f"year={year}" / "bars.parquet" for year in sorted(set(dates.year))]
    fields = ["datetime", "instrument", "close", "raw_close"]
    wanted = [("instrument", "in", list(known))]
    frame = pd.concat([pd.read_parquet(path, columns=fields, filters=wanted) for path in files], ignore_index=True)
    close, raw_close = (
        frame.pivot(index="datetime", columns="instrument", values=name).reindex(index=dates, columns=known)
        for name in ("close", "raw_close")
    )
    level = _shared_level(prices, close)
    # Stocks suspended over all the shared days: the adjustment factor of their first quote gives the level.
    for name in level.index[level.isna() & close.notna().any()]:
        day = close[name].first_valid_index()
        path = Path(raw_root) / "adj_factor" / f"trade_date={day:%Y%m%d}" / "data.parquet"
        if not path.exists():
            raise DataContractError(f"No raw adjustment factors for {name}'s first quote: {path}")
        factors = pd.read_parquet(path, columns=["ts_code", "adj_factor"])
        factor = factors.loc[factors["ts_code"].map(ts_code_to_qlib).eq(name), "adj_factor"].astype(float)
        if factor.empty or not np.isfinite(factor.iloc[-1]):
            raise DataContractError(f"No adjustment factor for {name} in {path}")
        level[name] = raw_close.at[day, name] * factor.iloc[-1] / close.at[day, name]
    return early_month_sums(prices, close, level, instruments)


def _shared_level(prices: pd.DataFrame, close: pd.DataFrame) -> pd.Series:
    """Early price over canonical close on each stock's last day with both; missing without such a day."""
    dates = close.index
    shared = prices.index[prices.index.searchsorted(dates[0]):]
    if len(shared) < MONTH or not shared[: len(dates)].equals(dates[: len(shared)]):
        raise DataContractError(
            f"Early prices ({prices.index[0]:%Y-%m-%d} to {prices.index[-1]:%Y-%m-%d}) must share at least {MONTH} "
            f"trading days with the factor calendar, which starts {dates[0]:%Y-%m-%d}"
        )
    return (prices.reindex(index=shared, columns=close.columns) / close.reindex(shared)).ffill().iloc[-1]


def early_month_sums(
    prices: pd.DataFrame, close: pd.DataFrame, level: pd.Series, instruments: Any
) -> dict[str, np.ndarray]:
    """For each ``OLD_MONTHS`` signal, the sum and number of its monthly returns that the bars alone cannot give.

    Those are the 21-day returns that start before a stock's first canonical quote. ``close`` holds canonical closes
    and ``level`` brings them to the level of ``prices``. The factor graph adds the later months, so none counts twice.
    """
    dates, instruments = close.index, pd.Index(instruments)
    offset = int(prices.index.searchsorted(dates[0]))
    early = prices.iloc[:offset].reindex(columns=close.columns)
    joined = pd.concat([early, close * level]).ffill()
    returns = (joined / joined.shift(MONTH) - 1.0).to_numpy(dtype=float)
    quoted = close.notna().to_numpy()
    first = np.where(quoted.any(axis=0), quoted.argmax(axis=0), len(dates))
    returns[np.arange(len(joined))[:, None] - offset - MONTH >= first] = np.nan
    finite = np.isfinite(returns)
    returns[~finite] = 0.0
    used = finite.any(axis=1)
    end = len(used) - int(used[::-1].argmax()) if used.any() else 0
    columns = instruments.get_indexer(close.columns)
    panels = {}
    for name, (lags, _) in OLD_MONTHS.items():
        total = np.zeros((len(dates), len(columns)))
        count = np.zeros_like(total)
        for lag in lags:
            shift = MONTH * (lag - 1) - offset  # grid row minus source row
            rows = slice(max(shift, 0), max(min(end + shift, len(dates)), 0))
            source = slice(rows.start - shift, rows.stop - shift)
            if rows.start < rows.stop:
                total[rows] += returns[source]
                count[rows] += finite[source]
        for kind, values in (("sum", total), ("count", count)):
            panel = np.zeros((len(dates), len(instruments)))
            panel[:, columns] = values
            panels[f"early_{kind}_{name}"] = panel
    return panels


def with_contract_liabilities(fundamentals: pd.DataFrame, contracts: pd.DataFrame) -> pd.DataFrame:
    """``fundamentals`` plus ``contract_liab``: zero before 2018 and where a synced statement leaves it blank.

    It stays missing from 2018 on for quarters that were not synced or became public after the fundamentals row.
    """
    merged = fundamentals.merge(contracts, on=["instrument", "end_date"], how="left", validate="one_to_one")
    synced = merged["available"].notna() & (merged["available"] <= pd.to_datetime(merged["ann_date"]))
    before = pd.to_datetime(merged["end_date"]).dt.year < CONTRACT_FIRST_YEAR
    merged["contract_liab"] = merged["contract_liab"].fillna(0.0).where(synced | before)
    return merged.drop(columns="available")


def repurchase_year(raw_root: str | Path, dates: Any, instruments: Any) -> tuple[np.ndarray, str]:
    """1 with a repurchase reported as under way or finished in the last 365 days, else 0, and the data fingerprint.

    Missing until the synced announcements cover a full year.
    """
    rows, first, fingerprint = load_event_rows(raw_root, "repurchase")
    done = rows[rows["proc"].isin(REPURCHASE_DONE)].assign(one=1.0)
    if done.empty:
        raise DataContractError(f"No repurchase announcement has a stage in {REPURCHASE_DONE}")
    grid = EventGrid(dates, instruments)
    count = grid.window_sum(grid.rows(done, DATE_COLUMN["repurchase"]), "one", REPURCHASE_DAYS)
    result = (count > 0).astype(float)
    result[grid.dates < pd.Timestamp(first) + pd.Timedelta(days=REPURCHASE_DAYS)] = np.nan
    return result, fingerprint


class _Consensus:
    """Mean, spread and number of the brokers' current values, from intervals over which each value counts."""

    def __init__(self, shape: tuple[int, int], frame: pd.DataFrame, value: str) -> None:
        values = frame[value].to_numpy(dtype=float)
        cols, start, end = (frame[name].to_numpy() for name in ("col", "row", "end"))

        def running(amounts: np.ndarray) -> np.ndarray:
            change = np.zeros((shape[0] + 1, shape[1]))
            np.add.at(change, (start, cols), amounts)
            np.add.at(change, (end, cols), -amounts)
            return np.cumsum(change, axis=0)[:-1]

        self.count = np.rint(running(np.ones(len(values))))
        known = np.where(self.count > 0, self.count, np.nan)
        self.mean = running(values) / known
        squares = running(values**2) - self.mean**2 * known
        # Rounding leaves a tiny remainder where every broker forecasts the same number.
        squares = np.where(squares > 1e-10 * self.mean**2 * known, squares, 0.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            self.std = np.where(self.count > 1, np.sqrt(squares / (known - 1.0)), np.nan)


def _current_values(frame: pd.DataFrame, keys: list[str], value: str, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """One row per value with the grid rows [``row``, ``end``) it counts on; same-day values are averaged."""
    frame = frame.groupby([*keys, "row"], as_index=False).agg({value: "mean", "public": "max"})
    expiry = dates.searchsorted((frame["public"] + pd.Timedelta(days=FORECAST_LIFE_DAYS)).to_numpy(), side="right")
    following = frame.groupby(keys)["row"].shift(-1).fillna(len(dates)).to_numpy()
    frame["end"] = np.maximum(np.minimum(expiry, following), frame["row"]).astype(int)
    return frame


FORECAST_PANELS = (
    "an_np",  # mean forecast net profit (CNY) of the first fiscal year without a published annual report
    "an_np_before",  # the same fiscal year's mean forecast 21 trading days earlier
    "an_np_std",  # standard deviation across brokers
    "an_brokers",  # brokers with a current forecast for that year
    "an_rating",  # mean rating, 1 strong buy to 5 sell
    "an_surprise",  # on the day an annual report becomes usable: net profit minus the previous day's mean forecast
)


def forecast_panels(
    reports: pd.DataFrame, first: str, fundamentals: pd.DataFrame, dates: Any, instruments: Any
) -> dict[str, np.ndarray]:
    """Consensus panels (``FORECAST_PANELS``) from ``report_rc`` rows synced from ``first`` on.

    A report counts from the trading day after its date. Each broker's newest forecast of a fiscal year (and its
    newest rating) counts until it is replaced, for at most 180 days. Only net-profit forecasts for full years are
    used; a forecast of exactly zero is a blank. The first 180 days after ``first`` are missing.
    """
    grid = EventGrid(dates, instruments)
    dates, shape = grid.dates, grid.shape
    reports = grid.rows(reports.dropna(subset=["org_name"]), "report_date", FORECAST_LAG)
    panels = {name: np.full(shape, np.nan) for name in FORECAST_PANELS}

    # Net profit of each annual report and the grid day it becomes usable.
    annual = fundamentals[pd.to_datetime(fundamentals["end_date"]).dt.month == 12]
    annual = pd.DataFrame(
        {
            "col": grid.instruments.get_indexer(annual["instrument"]),
            "year": pd.to_datetime(annual["end_date"]).dt.year.to_numpy(),
            "row": dates.searchsorted(pd.to_datetime(annual["ann_date"]).to_numpy(), side="left"),
            "profit": pd.to_numeric(annual["n_income_attr_p"], errors="coerce").to_numpy(dtype=float),
        }
    )
    annual = annual[(annual["col"] >= 0) & (annual["row"] < shape[0])]
    published = np.full(shape, -1.0)
    np.maximum.at(published, (annual["row"].to_numpy(), annual["col"].to_numpy()), annual["year"].to_numpy(float))
    published = np.maximum.accumulate(published, axis=0)
    # Annual reports are due by the end of April; a stock without any known report follows that calendar.
    due = np.where(dates.month > 4, dates.year, dates.year - 1).astype(float)[:, None]
    target = np.where(published < 0, due, np.maximum(published + 1.0, dates.year.to_numpy()[:, None] - 1.0))

    quarter = reports["quarter"].astype(str)
    forecasts = reports[quarter.str.fullmatch(r"\d{4}Q4")].copy()
    forecasts["year"] = forecasts["quarter"].astype(str).str[:4].astype(int)
    forecasts["np"] = pd.to_numeric(forecasts["np"], errors="coerce") * FORECAST_UNIT
    forecasts = forecasts[np.isfinite(forecasts["np"]) & forecasts["np"].ne(0)]
    forecasts = _current_values(forecasts, ["col", "org_name", "year"], "np", dates)
    for year, frame in forecasts.groupby("year"):
        consensus = _Consensus(shape, frame, "np")
        wanted = target == year
        before = np.full(shape, np.nan)
        before[MONTH:] = consensus.mean[:-MONTH]
        for name, values in (("an_np", consensus.mean), ("an_np_before", before), ("an_np_std", consensus.std),
                             ("an_brokers", consensus.count)):
            panels[name][wanted] = values[wanted]
        reported = annual[(annual["year"] == year) & (annual["row"] > 0)]
        rows, cols = reported["row"].to_numpy(), reported["col"].to_numpy()
        panels["an_surprise"][rows, cols] = reported["profit"].to_numpy() - consensus.mean[rows - 1, cols]

    words = reports["rating"].astype("string").str.strip().str.replace(RISK_GRADE, "", regex=True)
    ratings = reports.assign(score=words.map(RATINGS).astype(float))
    ratings = ratings[ratings["score"].notna()]
    if ratings.empty:
        raise DataContractError("No analyst rating matches the known rating words")
    panels["an_rating"] = _Consensus(
        shape, _current_values(ratings, ["col", "org_name"], "score", dates), "score"
    ).mean
    covered_from = pd.Timestamp(first) + pd.Timedelta(days=FORECAST_LIFE_DAYS)
    for values in panels.values():
        values[dates < covered_from] = np.nan
    return panels


def part_hash(entry: dict[str, Any]) -> str:
    return stable_hash({key: entry[key] for key in ("sha256", "first") if key in entry})
