"""Daily cross-stock and price-limit panels for the ``paper_alpha`` library.

* ``pp_code``: the listing code as a number (Shenzhen codes shifted by 10 million, so the exchanges never mix);
* ``pp_price``: the unadjusted close;
* ``pp_up_close``, ``pp_up_fail``, ``pp_up_hit``, ``pp_down_close``, ``pp_any_hit``: 1 on days the stock closed at its
  upper limit, touched it but closed below, touched it, closed at its lower limit, or touched either; 0 otherwise and
  missing without a quote or a published limit (Tushare ``stk_limit``);
* ``pp_peer_ret``: the day's mean return of the stock's 50 most correlated stocks, and ``pp_peer_beta``: the stock's
  beta on them. Peers and betas are chosen on the first trading day of each month from the 250 trading days before it.

Everything on a row uses that day and earlier only.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from rquant.data.canonical import ts_code_to_qlib
from rquant.data.minutes import _dependencies
from rquant.data.paper_minutes import mean_abs_correlation
from rquant.errors import DataContractError

PEERS = 50
PEER_WINDOW = 250
PEER_MINIMUM = 200
SZ_CODE_SHIFT = 10_000_000
LIMIT_PANELS = ("pp_up_close", "pp_up_fail", "pp_up_hit", "pp_down_close", "pp_any_hit")
PAPER_PANELS = ("pp_code", "pp_price", *LIMIT_PANELS, "pp_peer_ret", "pp_peer_beta")


def paper_daily_panels(canonical_root: str | Path, dates: Any, instruments: Any) -> tuple[dict[str, Any], dict]:
    """``PAPER_PANELS`` on ``dates`` x ``instruments`` and the fingerprint of the data read."""
    pd, np = _dependencies()
    canonical_root = Path(canonical_root)
    manifest = json.loads((canonical_root / "manifest.json").read_text(encoding="utf-8"))
    dates, instruments = pd.DatetimeIndex(dates), pd.Index(instruments)
    fields = ("close", "raw_close", "raw_high", "raw_low")
    values = {field: np.full((len(dates), len(instruments)), np.nan) for field in fields}
    for path in sorted((canonical_root / "bars").glob("year=*/bars.parquet")):
        frame = pd.read_parquet(
            path, columns=["instrument", "datetime", *fields], filters=[("instrument", "in", list(instruments))]
        )
        rows = dates.get_indexer(pd.to_datetime(frame["datetime"]))
        columns = instruments.get_indexer(frame["instrument"])
        keep = (rows >= 0) & (columns >= 0)
        for field in fields:
            values[field][rows[keep], columns[keep]] = frame[field].to_numpy(dtype=np.float64)[keep]
    bars = {field: pd.DataFrame(value, index=dates, columns=instruments) for field, value in values.items()}
    codes = [int(name[2:]) + (SZ_CODE_SHIFT if name[:2] == "SZ" else 0) for name in instruments]
    returns = bars["close"] / bars["close"].ffill().shift(1) - 1.0
    peer_return, peer_beta = peer_panels(returns)
    panels = {
        "pp_code": pd.DataFrame(np.tile(np.array(codes, dtype=float), (len(dates), 1)), dates, instruments),
        "pp_price": bars["raw_close"],
        **limit_panels(canonical_root.parent / "raw", bars["raw_high"], bars["raw_low"], bars["raw_close"]),
        "pp_peer_ret": peer_return,
        "pp_peer_beta": peer_beta,
    }
    # The canonical manifest pins the raw sync, stk_limit included.
    return panels, {"paper_canonical": manifest["fingerprint"]}


def limit_panels(raw_root: str | Path, high: Any, low: Any, close: Any) -> dict[str, Any]:
    """``LIMIT_PANELS`` from unadjusted prices and the published limits of ``<raw>/stk_limit``."""
    pd, np = _dependencies()
    dates, instruments = close.index, close.columns
    up, down = (np.full(close.shape, np.nan) for _ in range(2))
    paths = sorted((Path(raw_root) / "stk_limit").glob("**/data.parquet"))
    if not paths:
        raise DataContractError("No raw artifacts for endpoint: stk_limit")
    codes: dict[str, int] = {}
    for path in paths:
        frame = pd.read_parquet(path)
        if frame.empty or not {"ts_code", "trade_date", "up_limit", "down_limit"}.issubset(frame.columns):
            continue
        rows = dates.get_indexer(pd.to_datetime(frame["trade_date"].astype(str), format="%Y%m%d"))
        for code in set(frame["ts_code"]) - codes.keys():
            codes[code] = instruments.get_loc(name) if (name := ts_code_to_qlib(code)) in instruments else -1
        columns = frame["ts_code"].map(codes).to_numpy()
        keep = (rows >= 0) & (columns >= 0)
        up[rows[keep], columns[keep]] = pd.to_numeric(frame["up_limit"], errors="coerce").to_numpy(float)[keep]
        down[rows[keep], columns[keep]] = pd.to_numeric(frame["down_limit"], errors="coerce").to_numpy(float)[keep]
    high, low, close = (frame.to_numpy(dtype=float).round(2) for frame in (high, low, close))
    up, down = up.round(2), down.round(2)
    known = np.isfinite(close) & np.isfinite(up) & np.isfinite(down)
    flags = {
        "pp_up_close": close >= up,
        "pp_up_fail": (high >= up) & (close < up),
        "pp_up_hit": high >= up,
        "pp_down_close": close <= down,
        "pp_any_hit": (high >= up) | (low <= down),
    }
    return {
        name: pd.DataFrame(np.where(known, flag, np.nan), index=dates, columns=instruments)
        for name, flag in flags.items()
    }


def peer_panels(
    returns: Any, *, peers: int = PEERS, window: int = PEER_WINDOW, minimum: int = PEER_MINIMUM
) -> tuple[Any, Any]:
    """The mean return of each stock's ``peers`` most correlated stocks and its beta on them.

    On the first grid day of each month the peers are chosen from the ``window`` rows before it, among stocks with at
    least ``minimum`` returns there; missing returns count as the stock's mean in the correlation.
    """
    pd, np = _dependencies()
    values = returns.to_numpy(dtype=float)
    mean, beta = np.full(values.shape, np.nan), np.full(values.shape, np.nan)
    months = returns.index.to_period("M")
    starts = np.flatnonzero(np.r_[True, months[1:] != months[:-1]])
    for start, stop in zip(starts, [*starts[1:], len(values)], strict=True):
        if start < window:
            continue
        past = values[start - window : start]
        usable = np.flatnonzero(np.isfinite(past).sum(axis=0) >= minimum)
        past = past[:, usable]
        spread = np.nanstd(past, axis=0) if len(usable) else np.empty(0)
        usable, past, spread = usable[spread > 0], past[:, spread > 0], spread[spread > 0]
        if len(usable) <= peers:
            continue
        score = np.nan_to_num((past - np.nanmean(past, axis=0)) / spread)
        correlation = score.T @ score
        np.fill_diagonal(correlation, -np.inf)
        chosen = np.argpartition(-correlation, peers - 1, axis=1)[:, :peers]
        peer_past = _present_mean(np, past, chosen)
        both = np.isfinite(past) & np.isfinite(peer_past)
        count = both.sum(axis=0)
        x, y = np.where(both, peer_past, 0.0), np.where(both, past, 0.0)
        covariance = (x * y).sum(axis=0) - x.sum(axis=0) * y.sum(axis=0) / count
        variance = (x * x).sum(axis=0) - x.sum(axis=0) ** 2 / count
        mean[start:stop, usable] = _present_mean(np, values[start:stop][:, usable], chosen)
        beta[start:stop, usable] = covariance / variance
    index, columns = returns.index, returns.columns
    return pd.DataFrame(mean, index=index, columns=columns), pd.DataFrame(beta, index=index, columns=columns)


def _present_mean(np: Any, values: Any, chosen: Any) -> Any:
    """Rows x stocks mean of the present ``values`` of each stock's ``chosen`` columns."""
    present = np.isfinite(values)
    member = np.zeros((values.shape[1], len(chosen)))
    member[chosen, np.arange(len(chosen))[:, None]] = 1.0
    count = present.astype(float) @ member
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(count > 0, (np.where(present, values, 0.0) @ member) / count, np.nan)


def rolling_mean_abs_correlation(panel: Any, window: int) -> Any:
    """Each day, a stock's mean absolute correlation over ``window`` rows with every other stock complete there."""
    pd, np = _dependencies()
    values = panel.to_numpy(dtype=float)
    result = np.full(values.shape, np.nan)
    for row in range(window - 1, len(values)):
        past = values[row - window + 1 : row + 1]
        complete = np.isfinite(past).all(axis=0)
        if complete.sum() > 1:
            result[row, complete] = mean_abs_correlation(np, past[:, complete].T)
    return pd.DataFrame(result, index=panel.index, columns=panel.columns)
