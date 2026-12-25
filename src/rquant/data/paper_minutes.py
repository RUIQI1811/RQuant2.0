"""Daily intraday statistics from published A-share research, for the ``paper_alpha`` factor set.

Built from the same synced one-minute partitions as ``rquant.data.minutes`` (``rquant data sync-minutes``) and written
to ``<canonical>/paper_minutes/month=YYYYMM/data.parquet`` by ``rquant data build-paper-minutes``. They live in their
own dataset so that adding them neither rebuilds ``minute_daily`` nor changes the factor sets that read it.

Slots follow ``rquant.data.minutes``: 0 is the opening auction and 1-240 the minutes ending 09:31-15:00. The sources
drop the call auctions, so every statistic uses slots 1-237 (09:31-14:57). A minute without a print carries the last
close with no volume. All values of a stock-day use only that day's bars, and are known at its close.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from rquant.data.canonical import ts_code_to_qlib
from rquant.data.minutes import SLOTS, SYNC_INDEX, SYNC_MANIFEST, _dependencies, minute_slots
from rquant.errors import DataContractError
from rquant.io import atomic_write_json, sha256_file, stable_hash

PAPER_MINUTES_DIR = "paper_minutes"
PAPER_MINUTES_VERSION = 1
# Last continuous minute (14:57); the closing auction follows.
LAST = 237
# A stock-day needs at least this many traded minutes for any statistic.
MIN_TRADED_MINUTES = 60
# Surge minutes: the volume increment is above the day's mean by this many standard deviations; the volatility of the
# surge is measured over the surge minute and the next four.
SURGE_STD = 1.0
SURGE_WINDOW = 5
# Half width of the tide's nine-minute volume neighbourhood.
TIDE_HALF = 4
# "Follow" minutes: the ten largest volumes after 9:45, more than five minutes apart, and the five minutes after each.
FOLLOW_FIRST = 16
FOLLOW_COUNT = 10
FOLLOW_GAP = 5
# Lags of the volume increment in the minute regression, besides the current one.
REGRESSION_LAGS = 5
AMPLITUDE_SHARE = 0.2

PAPER_MINUTE_FIELDS: tuple[tuple[str, str], ...] = (
    ("surge_vol", "standard deviation of the minute returns over a volume-surge minute and the next four, day mean"),
    ("surge_ret", "mean return of the volume-surge minutes"),
    ("tide_full", "price speed per minute from the volume trough before the day's volume peak to the one after it"),
    ("tide_strong", "price speed of the side of the tide with the lower volume trough"),
    ("tide_weak", "price speed of the other side of the tide"),
    ("follow", "volume of the five minutes after a large-volume minute over that minute's volume, mean"),
    ("lone_goose", "mean absolute correlation of minute turnover with every other stock in the market's quiet minutes"),
    ("fog_std", "standard deviation of the t-values of five lagged volume increments in the minute return regression"),
    ("reg_t0", "t-value of the intercept of the minute return regression"),
    ("reg_f", "F statistic of the minute return regression"),
    ("jump_degree", "mean Taylor residual of simple against log minute returns, 2(r - ln(1+r)) - ln(1+r)^2, x 1e6"),
    ("amp_cut", "mean minute amplitude of the 20% highest-return minutes minus that of the 20% lowest-return ones"),
)
PAPER_MINUTE_NAMES = tuple(name for name, _ in PAPER_MINUTE_FIELDS)


def paper_minute_stats(frame: Any) -> Any:
    """One row per (instrument, trading day) of ``PAPER_MINUTE_FIELDS`` from raw ``stk_mins`` rows.

    ``lone_goose`` compares each stock with the other stocks of ``frame`` on the same day, so a call must hold every
    stock of its days. Stock-days without volume are dropped.
    """
    pd, np = _dependencies()
    required = {"ts_code", "trade_time", "open", "high", "low", "close", "vol", "amount"}
    if not required.issubset(frame.columns):
        raise DataContractError(f"stk_mins rows lack {sorted(required - set(frame.columns))}")
    empty = pd.DataFrame(columns=["instrument", "datetime", *PAPER_MINUTE_NAMES])
    if frame.empty:
        return empty
    stamps = pd.DatetimeIndex(pd.to_datetime(frame["trade_time"]))
    order = np.argsort(stamps.to_numpy(), kind="stable")
    stamps = stamps[order]
    slots = minute_slots(stamps)
    days, day_of = np.unique(stamps.normalize().to_numpy(), return_inverse=True)
    code_of, codes = pd.factorize(frame["ts_code"], sort=True)
    code_of = code_of[order]
    fields = {
        name: frame[name].to_numpy(dtype=np.float64, na_value=np.nan)[order]
        for name in ("open", "high", "low", "close", "vol", "amount")
    }
    instruments = np.array([ts_code_to_qlib(code) for code in codes])
    bounds = np.searchsorted(day_of, np.arange(len(days) + 1))
    parts = []
    for index, day in enumerate(days):
        rows = slice(bounds[index], bounds[index + 1])
        grids = _day_grids(np, len(codes), code_of[rows], slots[rows], {k: v[rows] for k, v in fields.items()})
        present = grids["vol"].sum(axis=1) > 0
        if not present.any():
            continue
        stats = _day_stats(np, {name: grid[present] for name, grid in grids.items()})
        parts.append(pd.DataFrame({"instrument": instruments[present], "datetime": day, **stats}))
    if not parts:
        return empty
    return pd.concat(parts, ignore_index=True).sort_values(["datetime", "instrument"]).reset_index(drop=True)


def _day_grids(np: Any, stocks: int, code: Any, slot: Any, fields: dict[str, Any]) -> dict[str, Any]:
    """Stocks x slots grids of one day's prints, sorted by time; several prints of a slot are merged into one bar."""
    shape = (stocks, SLOTS)
    close, first_open = np.full(shape, np.nan), np.full(shape, np.nan)
    high, low = np.full(shape, np.nan), np.full(shape, np.nan)
    close[code, slot] = fields["close"]  # the last print of a slot wins
    first_open[code[::-1], slot[::-1]] = fields["open"][::-1]  # the first one
    np.fmax.at(high, (code, slot), fields["high"])
    np.fmin.at(low, (code, slot), fields["low"])
    volume, amount = np.zeros(shape), np.zeros(shape)
    np.add.at(volume, (code, slot), np.nan_to_num(fields["vol"]))
    np.add.at(amount, (code, slot), np.nan_to_num(fields["amount"]))
    # A minute without a print carries the last close; minutes before the first print take its open.
    filled = _forward_fill(np, close)
    opening = first_open[np.arange(stocks), (~np.isnan(first_open)).argmax(axis=1)]
    close = np.where(np.isnan(filled), opening[:, None], filled)
    close = np.where(close > 0, close, np.nan)
    high, low = np.where(np.isnan(high), close, high), np.where(np.isnan(low), close, low)
    return {"close": close, "high": high, "low": low, "vol": volume, "amount": amount}


def _forward_fill(np: Any, values: Any) -> Any:
    index = np.where(np.isnan(values), 0, np.arange(values.shape[1])[None, :])
    np.maximum.accumulate(index, axis=1, out=index)
    return values[np.arange(values.shape[0])[:, None], index]


def _day_stats(np: Any, grids: dict[str, Any]) -> dict[str, Any]:
    close, volume = grids["close"], grids["vol"]
    n = len(close)
    out = {name: np.full(n, np.nan) for name in PAPER_MINUTE_NAMES}
    keep = (volume[:, 1 : LAST + 1] > 0).sum(axis=1) >= MIN_TRADED_MINUTES
    keep &= np.isfinite(close).all(axis=1)
    if not keep.any():
        return out
    close, volume = close[keep], volume[keep]
    high, low, amount = grids["high"][keep], grids["low"][keep], grids["amount"][keep]
    # Column t holds slot t, so the formulas below read like the sources; column 0 (the auction) has no return.
    r = np.zeros_like(close)
    r[:, 1:] = np.diff(np.log(close), axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        result = {
            **_surge(np, r, volume),
            **_tide(np, close, volume),
            "follow": _follow(np, volume),
            "lone_goose": _lone_goose(np, r[:, 1 : LAST + 1], amount[:, 1 : LAST + 1]),
            **_regression(np, r, volume),
            "jump_degree": _jump_degree(np, r[:, 1 : LAST + 1]),
            "amp_cut": _amplitude_cut(np, r[:, 1 : LAST + 1], (high / low - 1.0)[:, 1 : LAST + 1]),
        }
    for name, values in result.items():
        out[name][keep] = np.where(np.isfinite(values), values, np.nan)
    return out


def _surge(np: Any, r: Any, volume: Any) -> dict[str, Any]:
    increments = np.diff(volume[:, 1 : LAST + 1], axis=1)  # slots 2..LAST
    line = increments.mean(axis=1) + SURGE_STD * increments.std(axis=1, ddof=1)
    surge = increments > line[:, None]
    windows = np.lib.stride_tricks.sliding_window_view(r[:, 2 : LAST + 1], SURGE_WINDOW, axis=1)
    spread = windows.std(axis=2, ddof=1)  # window starting at slots 2..LAST-4
    complete = surge[:, : spread.shape[1]]
    return {
        "surge_vol": (spread * complete).sum(axis=1) / complete.sum(axis=1),
        "surge_ret": (r[:, 2 : LAST + 1] * surge).sum(axis=1) / surge.sum(axis=1),
    }


def _tide(np: Any, close: Any, volume: Any) -> dict[str, Any]:
    width = 2 * TIDE_HALF + 1
    hood = np.lib.stride_tricks.sliding_window_view(volume[:, 1 : LAST + 1], width, axis=1).sum(axis=2)
    first = 1 + TIDE_HALF  # slot of the first centre
    position = np.arange(hood.shape[1])[None, :]
    rows = np.arange(len(hood))
    peak = hood.argmax(axis=1)
    before = np.where(position < peak[:, None], hood, np.inf).argmin(axis=1)
    after = np.where(position > peak[:, None], hood, np.inf).argmin(axis=1)
    two_sided = (peak > 0) & (peak < hood.shape[1] - 1)
    c_before, c_peak, c_after = (close[rows, index + first] for index in (before, peak, after))
    full = (c_after / c_before - 1.0) / (after - before)
    rise = (c_peak / c_before - 1.0) / (peak - before)
    fall = (c_after / c_peak - 1.0) / (after - peak)
    rise_strong = hood[rows, before] < hood[rows, after]
    return {
        "tide_full": np.where(two_sided, full, np.nan),
        "tide_strong": np.where(two_sided, np.where(rise_strong, rise, fall), np.nan),
        "tide_weak": np.where(two_sided, np.where(rise_strong, fall, rise), np.nan),
    }


def _follow(np: Any, volume: Any) -> Any:
    stop = LAST - FOLLOW_GAP  # five minutes must follow
    order = np.argsort(-volume[:, FOLLOW_FIRST : stop + 1], axis=1, kind="stable")[:, :FOLLOW_COUNT]
    chosen = np.sort(order, axis=1) + FOLLOW_FIRST
    cumulative = np.cumsum(volume, axis=1)
    rows = np.arange(len(volume))
    total, count = np.zeros(len(volume)), np.zeros(len(volume))
    previous = np.full(len(volume), -SLOTS)
    for column in range(FOLLOW_COUNT):
        slot = chosen[:, column]
        own = volume[rows, slot]
        kept = (slot - previous > FOLLOW_GAP) & (own > 0)
        ratio = (cumulative[rows, slot + FOLLOW_GAP] - cumulative[rows, slot]) / own
        total += np.where(kept, ratio, 0.0)
        count += kept
        previous = np.where(kept, slot, previous)
    return total / count


def _lone_goose(np: Any, r: Any, amount: Any) -> Any:
    if len(r) < 2:
        return np.full(len(r), np.nan)
    spread = r.std(axis=0, ddof=1)
    quiet = spread < spread.mean()
    return mean_abs_correlation(np, amount[:, quiet])


def mean_abs_correlation(np: Any, rows: Any) -> Any:
    """Mean absolute Pearson correlation of each row with every other row; constant or missing rows are left out."""
    result = np.full(len(rows), np.nan)
    if rows.shape[1] < 2:
        return result
    centred = rows - rows.mean(axis=1, keepdims=True)
    norm = np.sqrt((centred * centred).sum(axis=1))
    flat = ~(norm > 1e-12 * np.abs(rows).max(axis=1))
    use = np.flatnonzero(np.isfinite(norm) & ~flat)
    if len(use) < 2:
        return result
    unit = centred[use] / norm[use, None]
    correlation = np.abs(unit @ unit.T)
    result[use] = (correlation.sum(axis=1) - np.diagonal(correlation)) / (len(use) - 1)
    return result


def _regression(np: Any, r: Any, volume: Any) -> dict[str, Any]:
    first = REGRESSION_LAGS + 2
    # t-values and F do not depend on the scale of the increments; the day's mean volume keeps the system well scaled.
    scaled = volume / volume[:, 1 : LAST + 1].mean(axis=1, keepdims=True)
    increments = np.zeros_like(scaled)
    increments[:, 1:] = np.diff(scaled, axis=1)
    columns = [np.ones((len(r), LAST + 1 - first))]
    columns += [increments[:, first - lag : LAST + 1 - lag] for lag in range(REGRESSION_LAGS + 1)]
    x = np.stack(columns, axis=2)
    y = r[:, first : LAST + 1]
    cross = np.einsum("nti,ntj->nij", x, x)
    solvable = np.linalg.cond(cross) < 1e12
    inverse = np.full_like(cross, np.nan)
    inverse[solvable] = np.linalg.inv(cross[solvable])
    beta = np.einsum("nij,ntj,nt->ni", inverse, x, y, optimize=True)
    residual = y - np.einsum("nti,ni->nt", x, beta)
    squares = (residual * residual).sum(axis=1)
    total = ((y - y.mean(axis=1, keepdims=True)) ** 2).sum(axis=1)
    regressors = x.shape[2]
    variance = squares / (x.shape[1] - regressors)
    variance = np.where(squares > 1e-12 * total, variance, np.nan)
    t = beta / np.sqrt(variance[:, None] * np.einsum("nii->ni", inverse))
    return {
        "fog_std": t[:, 2:].std(axis=1, ddof=1),
        "reg_t0": t[:, 0],
        "reg_f": (total - squares) / (regressors - 1) / variance,
    }


def _jump_degree(np: Any, r: Any) -> Any:
    return 1e6 * (2.0 * (np.expm1(r) - r) - r * r).mean(axis=1)


def _amplitude_cut(np: Any, r: Any, amplitude: Any) -> Any:
    width = int(AMPLITUDE_SHARE * r.shape[1])
    ranked = np.take_along_axis(amplitude, np.argsort(r, axis=1, kind="stable"), axis=1)
    return ranked[:, -width:].mean(axis=1) - ranked[:, :width].mean(axis=1)


# ---------------------------------------------------------------------------------------------------- build
def _build_month(raw_root: str, month: str, paths: list[str], destination: str) -> dict[str, Any]:
    pd, _ = _dependencies()
    columns = ["ts_code", "trade_time", "open", "high", "low", "close", "vol", "amount"]
    frames = [pd.read_parquet(Path(raw_root) / path) for path in paths]
    frames = [frame[columns] for frame in frames if not frame.empty]
    stats = paper_minute_stats(pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=columns))
    stats["datetime"] = pd.to_datetime(stats["datetime"])
    stats = stats.astype(dict.fromkeys(PAPER_MINUTE_NAMES, "float64"))
    target = Path(destination)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.tmp")
    stats.to_parquet(temporary, index=False)
    temporary.replace(target)
    return {"month": month, "stock_days": len(stats), "sha256": sha256_file(target)}


class PaperMinuteBuilder:
    """Write ``<canonical>/paper_minutes/month=YYYYMM/data.parquet`` and its manifest from the synced partitions."""

    def __init__(self, raw_root: str | Path, canonical_root: str | Path) -> None:
        self.raw_root = Path(raw_root)
        self.root = Path(canonical_root) / PAPER_MINUTES_DIR

    def build(self, *, workers: int = 4, log: Callable[[str], None] | None = None) -> dict[str, Any]:
        """Build every month whose inputs changed; finished months are kept, so an interrupted build resumes."""
        pd, _ = _dependencies()
        index_path = self.raw_root / SYNC_INDEX
        manifest_path = self.raw_root / SYNC_MANIFEST
        if not manifest_path.exists() or not index_path.exists():
            raise DataContractError("Minute bars are not synced; run `rquant data sync-minutes` first")
        sync = json.loads(manifest_path.read_text(encoding="utf-8"))
        if sync.get("status") != "complete" or sync.get("index_sha256") != sha256_file(index_path):
            raise DataContractError("Minute sync is incomplete or its index changed; rerun `rquant data sync-minutes`")
        previous = self._previous()
        months: dict[str, dict[str, Any]] = {}
        todo: list[tuple[str, list[str], str]] = []
        for month, group in pd.read_parquet(index_path).groupby("month", sort=True):
            month = str(month)
            pairs = zip(group["path"], group["sha256"], strict=True)
            inputs = stable_hash(sorted([path, digest] for path, digest in pairs))
            target = self.root / f"month={month}" / "data.parquet"
            known = previous.get(month, {})
            if known.get("inputs") == inputs and target.exists() and known.get("sha256") == sha256_file(target):
                months[month] = known
                continue
            months[month] = {"inputs": inputs}
            todo.append((month, [str(path) for path in group["path"]], str(target)))
        if log is not None:
            log(f"{len(todo)} of {len(months)} months to build")
        for result in _map_months(todo, str(self.raw_root), workers):
            months[result["month"]].update(stock_days=result["stock_days"], sha256=result["sha256"])
            if log is not None:
                log(f"{result['month']}: {result['stock_days']} stock-days")
        manifest: dict[str, Any] = {
            "status": "complete",
            "version": PAPER_MINUTES_VERSION,
            "fields": list(PAPER_MINUTE_NAMES),
            "sync_fingerprint": sync.get("fingerprint"),
            "months": {month: months[month] for month in sorted(months)},
            "stock_days": sum(item["stock_days"] for item in months.values()),
        }
        manifest["fingerprint"] = stable_hash(manifest)
        atomic_write_json(self.root / "manifest.json", manifest)
        summary = {key: value for key, value in manifest.items() if key != "months"}
        return {**summary, "months": len(months), "built": len(todo)}

    def _previous(self) -> dict[str, dict[str, Any]]:
        path = self.root / "manifest.json"
        if not path.exists():
            return {}
        payload = json.loads(path.read_text(encoding="utf-8"))
        return dict(payload["months"]) if payload.get("version") == PAPER_MINUTES_VERSION else {}


def _map_months(todo: list[tuple[str, list[str], str]], raw_root: str, workers: int) -> Iterable[dict[str, Any]]:
    if workers <= 1 or len(todo) <= 1:
        for month, paths, target in todo:
            yield _build_month(raw_root, month, paths, target)
        return
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(_build_month, raw_root, month, paths, target) for month, paths, target in todo]
        for future in futures:
            yield future.result()


def paper_minute_panels(canonical_root: str | Path, dates: Any, instruments: Any) -> tuple[dict[str, Any], dict]:
    """``pm_<field>`` panels on ``dates`` x ``instruments`` and the hashes of the month files read."""
    pd, np = _dependencies()
    root = Path(canonical_root) / PAPER_MINUTES_DIR
    path = root / "manifest.json"
    if not path.exists():
        raise DataContractError("Paper minute statistics do not exist; run `rquant data build-paper-minutes`")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    payload = dict(manifest)
    if payload.pop("fingerprint", None) != stable_hash(payload):
        raise DataContractError("Paper minute manifest fingerprint is invalid")
    if manifest["version"] != PAPER_MINUTES_VERSION or tuple(manifest["fields"]) != PAPER_MINUTE_NAMES:
        raise DataContractError("Paper minute statistics are of another version; run `rquant data build-paper-minutes`")
    dates, instruments = pd.DatetimeIndex(dates), pd.Index(instruments)
    wanted = set(dates.strftime("%Y%m"))
    values = {name: np.full((len(dates), len(instruments)), np.nan) for name in PAPER_MINUTE_NAMES}
    read: dict[str, str] = {}
    for month, item in sorted(manifest["months"].items()):
        if month not in wanted:
            continue
        file = root / f"month={month}" / "data.parquet"
        if sha256_file(file) != item["sha256"]:
            raise DataContractError(f"Paper minute file differs from its manifest: {file}")
        read[month] = item["sha256"]
        frame = pd.read_parquet(file)
        rows = dates.get_indexer(pd.to_datetime(frame["datetime"]))
        columns = instruments.get_indexer(frame["instrument"])
        keep = (rows >= 0) & (columns >= 0)
        for name in PAPER_MINUTE_NAMES:
            values[name][rows[keep], columns[keep]] = frame[name].to_numpy(dtype=np.float64)[keep]
    panels = {f"pm_{name}": pd.DataFrame(panel, index=dates, columns=instruments) for name, panel in values.items()}
    return panels, {"paper_minutes": manifest["fingerprint"], "paper_minutes_files": stable_hash(read)}
