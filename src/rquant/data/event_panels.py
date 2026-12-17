"""Point-in-time daily panels from Tushare event data (``rquant data sync-events``) for the ``event_alpha`` library.

Every row is placed on the first grid day on or after the day it became public, plus the endpoint's lag:

- announcements (``forecast``, ``express``, ``stk_holdernumber``, ``stk_holdertrade``, ``repurchase``,
  ``share_float``) are dated by ``ann_date``. Listed companies publish in the evening or before the open, so a value
  sits on its announcement day (or the next trading day for weekend announcements) and is traded the next open, like
  the money-flow data of ``rquant.data.alt_daily``;
- ``block_trade`` and ``top_inst`` are published the evening of the trading day and sit on it;
- ``hk_hold`` (Stock Connect holdings) is published the next morning: one trading day later;
- ``pledge_stat`` describes the Friday ``end_date``; its publication date is not given, so it waits five trading days.

Days before an endpoint's first synced day are missing. After that, a stock without an event has 0 in the count and
sum panels; the "latest value" panels stay missing until the stock's first value and after it expires.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

from rquant.data.alt_daily import EVENT_ENDPOINTS, load_alt_manifest
from rquant.data.canonical import ts_code_to_qlib
from rquant.errors import DataContractError
from rquant.io import sha256_file

# Trading days between an endpoint's public date and the grid day its rows sit on.
LAG = {"hk_hold": 1, "pledge_stat": 5}
# Column holding each endpoint's public date.
DATE_COLUMN = {name: spec.query_field for name, spec in EVENT_ENDPOINTS.items() if name != "report_rc"}
# Preannouncement types: good news +1, bad news -1 (不确定 and others 0).
FORECAST_TYPE = {"预增": 1.0, "略增": 1.0, "扭亏": 1.0, "续盈": 1.0, "预减": -1.0, "略减": -1.0, "首亏": -1.0,
                 "续亏": -1.0}
# Tushare units: block trades in 10,000 CNY, everything else used here in CNY, shares or percent.
BLOCK_TRADE_UNIT = 10_000.0
INSTITUTION_SEAT = "机构专用"

EVENT_PANELS = (
    "ev_fc_pchg",  # latest preannounced net-profit change (mid of the range, signed log), 180 days
    "ev_fc_type",  # latest preannouncement type, +1 good / -1 bad, 180 days
    "ev_fc_event",  # preannouncement type on the day it became known, else 0
    "ev_ex_yoy",  # latest flash report's net-profit growth (signed log), 180 days
    "ev_hn_chg",  # latest shareholder count over the previous report's, minus 1, 200 days
    "ev_hn_chg2",  # latest shareholder count over the count two reports earlier, minus 1, 200 days
    "ev_ht_net_90",  # holders' net increase (percent of shares) announced in 90 days
    "ev_ht_exec_180",  # executives' net increase (percent of shares) announced in 180 days
    "ev_ht_event",  # increase minus decrease announcements on the day
    "ev_rp_count_180",  # repurchase announcements in 180 days
    "ev_rp_amount_180",  # largest repurchase amount (CNY) announced in 180 days
    "ev_sf_next_30",  # shares (percent) unlocking in the next 30 days, as announced
    "ev_sf_last_30",  # shares (percent) unlocked in the last 30 days
    "ev_bt_amount",  # block-trade amount on the day (CNY)
    "ev_bt_day",  # 1 on days with a block trade
    "ev_ti_net",  # institution seats' net buying on the Dragon-Tiger list on the day (CNY)
    "ev_hk_ratio",  # Stock Connect holdings, percent of shares, kept 100 days (quarterly from 2024-08)
    "ev_pl_ratio",  # pledged shares, percent of total shares, kept 40 days
)


def _pd() -> Any:
    import pandas as pd

    return pd


def load_event_rows(raw_root: str | Path, endpoint: str) -> tuple[Any, str, str]:
    """Every synced row of ``endpoint`` (checked against the manifest), its first synced day and fingerprint."""
    pd = _pd()
    manifest = load_alt_manifest(raw_root)
    entry = manifest["endpoints"].get(endpoint)
    if entry is None:
        raise DataContractError(f"{endpoint} is not synced; run `rquant data sync-events --endpoints {endpoint}`")
    root = Path(raw_root)
    frames = []
    for item in entry["files"]:
        if item["rows"] == 0:
            continue
        path = root / item["path"]
        if sha256_file(path) != item["sha256"]:
            raise DataContractError(f"{endpoint} file differs from its manifest: {path}")
        frames.append(pd.read_parquet(path))
    frame = pd.concat(frames, ignore_index=True).drop_duplicates() if frames else pd.DataFrame()
    return frame, entry["first"], entry["fingerprint"]


class EventGrid:
    """Places event rows on a dates x instruments grid."""

    def __init__(self, dates: Any, instruments: Any) -> None:
        pd = _pd()
        self.dates = pd.DatetimeIndex(dates)
        self.instruments = pd.Index(instruments)
        self.shape = (len(self.dates), len(self.instruments))

    def rows(self, frame: Any, date_column: str, lag: int = 0) -> Any:
        """``frame`` with ``row`` (grid day it sits on) and ``col``; rows off the grid are dropped."""
        pd = _pd()
        # Stock Connect data also lists Hong Kong stocks.
        frame = frame[frame["ts_code"].astype(str).str.upper().str.endswith((".SH", ".SZ", ".BJ"))].copy()
        frame["instrument"] = [ts_code_to_qlib(code) for code in frame["ts_code"]]
        frame["col"] = self.instruments.get_indexer(frame["instrument"])
        public = pd.to_datetime(frame[date_column].astype(str), format="%Y%m%d", errors="coerce")
        frame["public"] = public
        frame["row"] = self.dates.searchsorted(public.to_numpy(), side="left") + lag
        keep = (frame["col"] >= 0) & public.notna() & (frame["row"] < len(self.dates))
        return frame[keep]

    def day_sum(self, frame: Any, value: str) -> Any:
        """Sum of ``value`` per grid day and stock, 0 elsewhere."""
        import numpy as np

        panel = np.zeros(self.shape)
        np.add.at(panel, (frame["row"].to_numpy(), frame["col"].to_numpy()), frame[value].to_numpy(dtype=float))
        return panel

    def window_sum(self, frame: Any, value: str, days: int) -> Any:
        """Sum of ``value`` over rows public in the last ``days`` calendar days (grid day included)."""
        import numpy as np

        cumulative = np.cumsum(self.day_sum(frame, value), axis=0)
        start = self.dates - _pd().Timedelta(days=days)
        before = self.dates.searchsorted(start, side="right") - 1
        previous = np.where(before[:, None] >= 0, cumulative[np.clip(before, 0, None)], 0.0)
        return cumulative - previous

    def window_max(self, frame: Any, value: str, days: int) -> Any:
        """Largest ``value`` among rows public in the last ``days`` calendar days, 0 without one."""
        import numpy as np

        panel = np.zeros(self.shape)
        for row, col, amount, public in frame[["row", "col", value, "public"]].itertuples(index=False):
            if not np.isfinite(amount):
                continue
            end = self.dates.searchsorted(public + _pd().Timedelta(days=days), side="right")
            panel[row:end, col] = np.maximum(panel[row:end, col], amount)
        return panel

    def latest(self, frame: Any, value: str, days: int, order: Iterable[str] = ()) -> Any:
        """The newest ``value`` of each stock, kept ``days`` calendar days after it became public, else missing.

        Rows sitting on the same grid day keep the last one in ``order`` (then input order).
        """
        import numpy as np

        pd = _pd()
        frame = frame[np.isfinite(frame[value].to_numpy(dtype=float))]
        frame = frame.sort_values(["row", *order], kind="stable").drop_duplicates(["row", "col"], keep="last")
        values = np.full(self.shape, np.nan)
        stamps = np.full(self.shape, np.nan)
        rows, cols = frame["row"].to_numpy(), frame["col"].to_numpy()
        values[rows, cols] = frame[value].to_numpy(dtype=float)
        stamps[rows, cols] = frame["public"].to_numpy().astype("datetime64[D]").astype(float)
        values = pd.DataFrame(values).ffill().to_numpy()
        stamps = pd.DataFrame(stamps).ffill().to_numpy()
        today = self.dates.to_numpy().astype("datetime64[D]").astype(float)[:, None]
        return np.where(today - stamps <= days, values, np.nan)

    def interval_sum(self, frame: Any, value: str, start: Any, end: Any) -> Any:
        """Sum of ``value`` on grid days from row ``start`` (inclusive) to row ``end`` (exclusive) of each event."""
        import numpy as np

        diff = np.zeros((self.shape[0] + 1, self.shape[1]))
        start, end = np.asarray(start), np.asarray(end)
        cols, amounts = frame["col"].to_numpy(), frame[value].to_numpy(dtype=float)
        keep = (start < end) & np.isfinite(amounts)
        np.add.at(diff, (start[keep], cols[keep]), amounts[keep])
        np.add.at(diff, (end[keep], cols[keep]), -amounts[keep])
        return np.cumsum(diff, axis=0)[:-1]


def signed_log(values: Any) -> Any:
    """``sign(x) * log(1 + |x| / 100)`` of a percent change."""
    import numpy as np

    values = np.asarray(values, dtype=float)
    return np.sign(values) * np.log1p(np.abs(values) / 100.0)


def event_panels(
    raw_root: str | Path, dates: Any, instruments: Any, names: Iterable[str] = EVENT_PANELS
) -> tuple[dict[str, Any], dict[str, str]]:
    """``names`` panels (``EVENT_PANELS``) on ``dates`` x ``instruments`` and the fingerprints of the endpoints read."""
    import numpy as np

    pd = _pd()
    grid = EventGrid(dates, instruments)
    names = tuple(names)
    unknown = sorted(set(names) - set(EVENT_PANELS))
    if unknown:
        raise DataContractError(f"Unknown event panels: {', '.join(unknown)}")
    panels: dict[str, Any] = {}
    hashes: dict[str, str] = {}
    cache: dict[str, Any] = {}

    def rows(endpoint: str) -> Any:
        if endpoint not in cache:
            frame, first, fingerprint = load_event_rows(raw_root, endpoint)
            hashes[f"event_{endpoint}"] = fingerprint
            if frame.empty:
                raise DataContractError(f"{endpoint} has no rows")
            # Grid days before the first synced day have no data.
            covered_from = grid.dates.searchsorted(pd.Timestamp(first), side="left") + LAG.get(endpoint, 0)
            cache[endpoint] = (grid.rows(frame, DATE_COLUMN[endpoint], LAG.get(endpoint, 0)), covered_from)
        return cache[endpoint]

    def put(name: str, endpoint: str, values: Any) -> None:
        if name not in names:
            return
        values = np.array(values, dtype=float)
        values[: rows(endpoint)[1]] = np.nan
        panels[name] = pd.DataFrame(values, index=grid.dates, columns=grid.instruments)

    wanted = set(names)
    if wanted & {"ev_fc_pchg", "ev_fc_type", "ev_fc_event"}:
        frame = rows("forecast")[0]
        frame = frame.assign(
            mid=signed_log(
                (pd.to_numeric(frame["p_change_min"], errors="coerce")
                 + pd.to_numeric(frame["p_change_max"], errors="coerce")) / 2.0
            ),
            score=frame["type"].map(FORECAST_TYPE).fillna(0.0),
        )
        put("ev_fc_pchg", "forecast", grid.latest(frame, "mid", 180, order=("end_date",)))
        put("ev_fc_type", "forecast", grid.latest(frame, "score", 180, order=("end_date",)))
        # One score per stock-day: the newest period's.
        newest = frame.sort_values(["row", "end_date"]).drop_duplicates(["row", "col"], keep="last")
        put("ev_fc_event", "forecast", grid.day_sum(newest, "score"))
    if "ev_ex_yoy" in wanted:
        frame = rows("express")[0]
        frame = frame.assign(yoy=signed_log(pd.to_numeric(frame["yoy_net_profit"], errors="coerce")))
        put("ev_ex_yoy", "express", grid.latest(frame, "yoy", 180, order=("end_date",)))
    if wanted & {"ev_hn_chg", "ev_hn_chg2"}:
        frame = rows("stk_holdernumber")[0]
        frame = frame.assign(holders=pd.to_numeric(frame["holder_num"], errors="coerce"))
        frame = frame[frame["holders"] > 0].sort_values(["col", "end_date", "ann_date"])
        # Each report's count against the stock's earlier reports (by period, latest revision).
        periods = frame.drop_duplicates(["col", "end_date"], keep="last").copy()
        for lag, column in ((1, "chg"), (2, "chg2")):
            previous = periods.groupby("col")["holders"].shift(lag)
            periods[column] = periods["holders"] / previous - 1.0
        put("ev_hn_chg", "stk_holdernumber", grid.latest(periods, "chg", 200, order=("end_date",)))
        put("ev_hn_chg2", "stk_holdernumber", grid.latest(periods, "chg2", 200, order=("end_date",)))
    if wanted & {"ev_ht_net_90", "ev_ht_exec_180", "ev_ht_event"}:
        frame = rows("stk_holdertrade")[0]
        sign = frame["in_de"].map({"IN": 1.0, "DE": -1.0}).fillna(0.0)
        frame = frame.assign(
            sign=sign, net=sign * pd.to_numeric(frame["change_ratio"], errors="coerce").fillna(0.0)
        )
        put("ev_ht_net_90", "stk_holdertrade", grid.window_sum(frame, "net", 90))
        put("ev_ht_exec_180", "stk_holdertrade", grid.window_sum(frame[frame["holder_type"] == "G"], "net", 180))
        # One announcement per stock, day and direction.
        events = frame.drop_duplicates(["row", "col", "sign"])
        put("ev_ht_event", "stk_holdertrade", grid.day_sum(events, "sign"))
    if wanted & {"ev_rp_count_180", "ev_rp_amount_180"}:
        frame = rows("repurchase")[0]
        frame = frame.assign(one=1.0, amount=pd.to_numeric(frame["amount"], errors="coerce"))
        put("ev_rp_count_180", "repurchase", grid.window_sum(frame.drop_duplicates(["row", "col"]), "one", 180))
        put("ev_rp_amount_180", "repurchase", grid.window_max(frame, "amount", 180))
    if wanted & {"ev_sf_next_30", "ev_sf_last_30"}:
        frame = rows("share_float")[0]
        frame = frame.assign(ratio=pd.to_numeric(frame["float_ratio"], errors="coerce"))
        unlock = pd.to_datetime(frame["float_date"].astype(str), format="%Y%m%d", errors="coerce")
        frame = frame[unlock.notna()]
        unlock = unlock[unlock.notna()].to_numpy()
        at = grid.dates.searchsorted(unlock, side="left")
        known = frame["row"].to_numpy()
        month = np.timedelta64(30, "D")
        upcoming_start = np.maximum(known, grid.dates.searchsorted(unlock - month, side="left"))
        put("ev_sf_next_30", "share_float", grid.interval_sum(frame, "ratio", upcoming_start, at))
        put("ev_sf_last_30", "share_float",
            grid.interval_sum(frame, "ratio", np.maximum(known, at), grid.dates.searchsorted(unlock + month)))
    if wanted & {"ev_bt_amount", "ev_bt_day"}:
        frame = rows("block_trade")[0]
        frame = frame.assign(amount=pd.to_numeric(frame["amount"], errors="coerce") * BLOCK_TRADE_UNIT, one=1.0)
        put("ev_bt_amount", "block_trade", grid.day_sum(frame, "amount"))
        put("ev_bt_day", "block_trade", grid.day_sum(frame.drop_duplicates(["row", "col"]), "one"))
    if "ev_ti_net" in wanted:
        frame = rows("top_inst")[0]
        frame = frame[frame["exalter"].astype(str).str.contains(INSTITUTION_SEAT, regex=False)]
        # A seat appears once per listing reason; keep one row per seat, side and day.
        frame = frame.drop_duplicates(["row", "col", "exalter", "side", "buy", "sell"])
        frame = frame.assign(net=pd.to_numeric(frame["buy"], errors="coerce").fillna(0.0)
                             - pd.to_numeric(frame["sell"], errors="coerce").fillna(0.0))
        put("ev_ti_net", "top_inst", grid.day_sum(frame, "net"))
    if "ev_hk_ratio" in wanted:
        frame = rows("hk_hold")[0]
        frame = frame.assign(ratio=pd.to_numeric(frame["ratio"], errors="coerce"))
        ratio = grid.latest(frame, "ratio", 100)
        put("ev_hk_ratio", "hk_hold", np.nan_to_num(ratio, nan=0.0))
    if "ev_pl_ratio" in wanted:
        frame = rows("pledge_stat")[0]
        frame = frame.assign(ratio=pd.to_numeric(frame["pledge_ratio"], errors="coerce"))
        put("ev_pl_ratio", "pledge_stat", np.nan_to_num(grid.latest(frame, "ratio", 40), nan=0.0))
    return panels, hashes
