"""Novelty screen for RD-Agent's new factors, installed next to RD-Agent's factor runner by ``rdagent_setup.py``.

RD-Agent 1.0.0 only drops a new factor when its mean daily correlation with an already accepted factor reaches
0.99, and never compares with Alpha158 or any other known library, so its loop keeps rediscovering Alpha158. This
screen rejects a new factor when

* it reads future rows: its code is run again on RD-Agent's debug data with the last quarter of the days removed,
  and its values on the remaining days change (``RQUANT_LEAK_CHECK=0`` turns this off; when the rerun cannot be
  done, code with ``shift(-n)``, ``diff(-n)``, ``pct_change(-n)`` or centred windows is rejected instead),
* it barely differs across stocks on a day (the same market-wide value for every stock, or a ratio that is 1 by
  construction), which a cross-sectional model cannot use and a rank correlation cannot compare,
* fewer than ``RQUANT_MIN_COVERAGE`` (default 0.7) of the reference rows have a value, or
* its mean daily rank correlation, in absolute value, with a reference factor (Alpha158, WorldQuant 101, GTJA 191
  and TA-Lib values exported by RQuant) or an accepted RD-Agent factor reaches ``RQUANT_MAX_CORRELATION``
  (default 0.7).

Reference values are read from ``RQUANT_REFERENCE_FACTORS`` (default
``git_ignore_folder/rquant_reference_factors.parquet`` under the directory RD-Agent runs from); they hold a sample
of trading days, and correlations are measured on those days. It only needs pandas and NumPy.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

DEFAULT_MAX_CORRELATION = 0.7
DEFAULT_MIN_COVERAGE = 0.7
DEFAULT_REFERENCE_PATH = Path("git_ignore_folder") / "rquant_reference_factors.parquet"
# Days to sample when there is no reference file to take them from.
FALLBACK_DATES = 150
# shift(-1), shift(periods=-h) and centred rolling windows all read rows after the current day. With intraday bars a
# shift(-1) inside one day is legitimate, so this pattern only decides when the truncation rerun cannot be done.
LOOK_AHEAD = re.compile(r"(?:shift|diff|pct_change)\(\s*(?:periods\s*=\s*)?-|center\s*=\s*True")
DEFAULT_LEAK_DATA = Path("git_ignore_folder") / "factor_implementation_source_data_debug"
# The rerun keeps this share of the debug days; values on them must not change.
LEAK_KEEP_SHARE = 0.75
# A shift(-1) changes one value per stock (about 0.3% of two years); allow only float noise far below that.
LEAK_MAX_CHANGED_SHARE = 0.0005
LEAK_TIMEOUT_SECONDS = 900
# Intraday factors (``RQUANT_LEAK_INTRADAY_CUT=HH:MM``): the rerun also keeps the cut day's bars up to that time, and
# that day's daily rows only with their values blanked (they are known at its close). A same-day read of a later bar
# changes one decision minute of the cut day per stock, a few percent of that day's values, so the cut day has its own
# tolerance.
LEAK_MAX_CHANGED_SHARE_CUT_DAY = 0.005
# A factor must take at least this share of distinct values across the stocks of a typical day ...
MIN_DISTINCT_SHARE = 0.05
# ... and spread by more than this relative to its typical size (amount / (volume * vwap) is 1 up to rounding).
MIN_RELATIVE_SPREAD = 1e-4


def screen_new_factors(
    new: Any, accepted: Any = None, reference: Any = None, codes: dict[str, str] | None = None
) -> tuple[Any, list[str]]:
    """Return the new factors that pass, and one line per rejected factor saying why.

    ``codes`` maps factor names to the source of the ``factor.py`` that computed them.
    """
    import pandas as pd

    max_correlation = float(os.environ.get("RQUANT_MAX_CORRELATION", DEFAULT_MAX_CORRELATION))
    min_coverage = float(os.environ.get("RQUANT_MIN_COVERAGE", DEFAULT_MIN_COVERAGE))
    if reference is None:
        reference = load_reference()
    if reference is not None:
        dates = reference.index.get_level_values("datetime").unique()
    else:
        all_dates = new.index.get_level_values("datetime").unique().sort_values()
        dates = all_dates[:: max(1, len(all_dates) // FALLBACK_DATES)]

    sample = _rows_on(new, dates)
    if reference is not None:
        # Coverage counts the rows RQuant trades: point-in-time members on the sampled days.
        sample = sample.reindex(reference.index)
    coverage = sample.notna().mean()

    comparisons = []
    if reference is not None:
        comparisons.append(reference)
    if accepted is not None and not accepted.empty:
        comparisons.append(_rows_on(accepted, dates).add_prefix("accepted."))
    others = pd.concat(comparisons, axis=1) if comparisons else None
    correlation = rank_correlation(sample, others) if others is not None else None

    allow_flat = os.environ.get("RQUANT_ALLOW_FLAT", "0") == "1"
    intraday_cut = os.environ.get("RQUANT_LEAK_INTRADAY_CUT") or None
    leak_check = os.environ.get("RQUANT_LEAK_CHECK", "1") != "0"
    leak_data = Path(os.environ.get("RQUANT_LEAK_DATA", DEFAULT_LEAK_DATA)).expanduser()
    kept, rejected = [], []
    for column in new.columns:
        code = (codes or {}).get(column, "")
        flat = None if allow_flat else _flat_reason(sample[column])
        if flat:
            rejected.append(f"{column}: {flat}; a factor must rank stocks against each other on each day")
            continue
        if coverage[column] < min_coverage:
            rejected.append(f"{column}: has a value on only {coverage[column]:.0%} of stock-days")
            continue
        if correlation is not None:
            row = correlation.loc[column].abs()
            if not row.dropna().empty and row.max() >= max_correlation:
                rejected.append(
                    f"{column}: rank correlation {correlation.loc[column, row.idxmax()]:+.2f} with existing factor "
                    f"{row.idxmax()}"
                )
                continue
        leak, checked = None, False
        if code:
            if leak_check:
                checked, leak = future_leak_check(code, leak_data, intraday_cut=intraday_cut)
            if not checked:
                match = LOOK_AHEAD.search(code)
                if match:
                    leak = f"its code reads future rows ({match.group(0)!r})"
        if leak:
            rejected.append(f"{column}: {leak}; use only data up to and including each day")
            continue
        kept.append(column)
    return new[kept], rejected


def future_leak_check(
    code: str,
    data_folder: Path,
    *,
    timeout: int = LEAK_TIMEOUT_SECONDS,
    python: str = sys.executable,
    intraday_cut: str | None = None,
) -> tuple[bool, str | None]:
    """Run ``code`` on ``data_folder`` and on a copy without its last days; return (checked, why it leaks or None).

    A factor that uses only past and current data has the same values on the kept days either way. ``checked`` is
    False when the check could not be made (no data, or the code failed or returned nothing usable), so callers can
    fall back to reading the code.

    With ``intraday_cut`` ("HH:MM") the copy also keeps the cut day's intraday rows stamped up to that time and blanks
    the values of the cut day's daily rows (files whose stamps are all at midnight), and the factor's values on the cut
    day up to that time must not change either: this catches reads of later bars of the same day and of the day's own
    close.
    """
    import numpy as np
    import pandas as pd

    data_folder = Path(data_folder)
    files = sorted(data_folder.glob("*.h5"))
    daily = data_folder / "daily_pv.h5"
    if not code or not daily.exists():
        return False, None
    days = pd.read_hdf(daily, key="data").index.get_level_values("datetime").normalize().unique().sort_values()
    if len(days) < 40:
        return False, None
    cut = days[int(len(days) * LEAK_KEEP_SHARE) - 1]
    cut_stamp = None
    if intraday_cut:
        # The cut day is the first one removed by the daily rule; its morning is kept up to the cut time.
        cut = days[int(len(days) * LEAK_KEEP_SHARE)]
        cut_stamp = cut + pd.Timedelta(intraday_cut + ":00")
    with tempfile.TemporaryDirectory(prefix="rquant-leak-") as temporary:
        full_dir = Path(temporary) / "full"
        cut_dir = Path(temporary) / "cut"
        full_dir.mkdir()
        cut_dir.mkdir()
        for path in files:
            (full_dir / path.name).symlink_to(path.resolve())
            frame = pd.read_hdf(path, key="data")
            stamps = frame.index.get_level_values("datetime")
            if cut_stamp is None:
                kept = stamps.normalize() <= cut
            elif (stamps == stamps.normalize()).all():
                # The cut day's daily row stays, blanked: shifting it gives the previous day's values as before,
                # while reading the day's own values (known only at its close) now gives missing values.
                kept = stamps <= cut
                frame = frame.copy()
                frame.loc[stamps == cut] = float("nan")
            else:
                kept = stamps <= cut_stamp
            frame[kept].to_hdf(cut_dir / path.name, key="data")
        results = []
        for directory in (full_dir, cut_dir):
            (directory / "factor.py").write_text(code, encoding="utf-8")
            try:
                subprocess.run(
                    [python, "factor.py"], cwd=directory, check=True, capture_output=True, timeout=timeout
                )
                result = pd.read_hdf(directory / "result.h5")
            except (subprocess.SubprocessError, OSError, ValueError, KeyError):
                return False, None
            if isinstance(result, pd.DataFrame):
                if result.shape[1] == 0:
                    return False, None
                result = result.iloc[:, 0]
            results.append(pd.to_numeric(result, errors="coerce").astype("float64"))
    full, short = results
    if full.index.nlevels != short.index.nlevels or "datetime" not in (full.index.names or []):
        return False, None
    if cut_stamp is not None:
        return True, _intraday_leak(full, short, cut, cut_stamp)
    dates = short.index.get_level_values("datetime")
    short = short[dates.normalize() <= cut]
    full_dates = full.index.get_level_values("datetime")
    full = full[full_dates.normalize() <= cut]
    index = full.index.union(short.index)
    left = full.reindex(index).to_numpy()
    right = short.reindex(index).to_numpy()
    if len(index) == 0:
        return False, None
    changed = ~np.isclose(left, right, rtol=1e-5, atol=1e-8, equal_nan=True)
    share = changed.mean()
    if share <= LEAK_MAX_CHANGED_SHARE:
        return True, None
    first = index[np.flatnonzero(changed)[0]]
    return True, (
        f"it reads future rows: removing the data after {cut:%Y-%m-%d} changed {share:.2%} of its earlier values "
        f"(first at {first})"
    )


def _intraday_leak(full: Any, short: Any, cut: Any, cut_stamp: Any) -> str | None:
    """Why ``full`` and ``short`` (the rerun cut at ``cut_stamp``) disagree on days before ``cut`` or on ``cut`` up to
    ``cut_stamp``, or None when they agree."""
    import numpy as np

    def kept(series: Any, before_day: bool) -> Any:
        stamps = series.index.get_level_values("datetime")
        days = stamps.normalize()
        mask = days < cut if before_day else (days == cut) & (stamps <= cut_stamp)
        return series[mask]

    for before_day, tolerance, where in (
        (True, LEAK_MAX_CHANGED_SHARE, f"before {cut:%Y-%m-%d}"),
        (False, LEAK_MAX_CHANGED_SHARE_CUT_DAY, f"on {cut:%Y-%m-%d} up to {cut_stamp:%H:%M}"),
    ):
        left_series, right_series = kept(full, before_day), kept(short, before_day)
        index = left_series.index.union(right_series.index)
        if len(index) == 0:
            continue
        left = left_series.reindex(index).to_numpy()
        right = right_series.reindex(index).to_numpy()
        changed = ~np.isclose(left, right, rtol=1e-5, atol=1e-8, equal_nan=True)
        share = changed.mean()
        if share > tolerance:
            first = index[np.flatnonzero(changed)[0]]
            return (
                f"it reads future data: removing the bars after {cut_stamp:%Y-%m-%d %H:%M} (and blanking that day's "
                f"daily rows) changed {share:.2%} of its values {where} (first at {first})"
            )
    return None


def _flat_reason(values: Any) -> str | None:
    """Why a factor does not separate stocks on a day, or None when it does."""
    days = values.dropna().groupby(level="datetime")
    if days.ngroups == 0:
        return None
    distinct = (days.nunique() / days.size()).median()
    if distinct < MIN_DISTINCT_SHARE:
        return f"on a typical day only {distinct:.0%} of stocks have distinct values"
    spread = (days.std() / days.apply(lambda day: day.abs().median()).replace(0.0, float("nan"))).median()
    if spread == spread and spread < MIN_RELATIVE_SPREAD:
        return "its values are practically identical across stocks"
    return None


def load_reference() -> Any:
    import pandas as pd

    path = Path(os.environ.get("RQUANT_REFERENCE_FACTORS", DEFAULT_REFERENCE_PATH)).expanduser()
    if not path.exists():
        return None
    return pd.read_parquet(path)


def rank_correlation(left: Any, right: Any) -> Any:
    """Mean over days of the cross-sectional Spearman correlation of every left column with every right column.

    Both frames are indexed by <datetime, instrument>. Each day uses the stocks present in both; a stock missing one
    value counts as the day's median rank for it.
    """
    import numpy as np
    import pandas as pd

    left, right = left.align(right, join="inner", axis=0)
    left = _centered_ranks(left)
    right = _centered_ranks(right)
    total = np.zeros((left.shape[1], right.shape[1]))
    days = np.zeros_like(total)
    positions = left.index.get_level_values("datetime")
    left_values = left.to_numpy()
    right_values = right.to_numpy()
    for day in positions.unique():
        mask = positions == day
        x = left_values[mask]
        y = right_values[mask]
        x_norm = np.sqrt((x**2).sum(axis=0))
        y_norm = np.sqrt((y**2).sum(axis=0))
        denominator = np.outer(x_norm, y_norm)
        with np.errstate(invalid="ignore", divide="ignore"):
            daily = (x.T @ y) / denominator
        valid = denominator > 0
        total[valid] += daily[valid]
        days[valid] += 1
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(days > 0, total / days, np.nan)
    return pd.DataFrame(mean, index=left.columns, columns=right.columns)


def _rows_on(frame: Any, dates: Any) -> Any:
    return frame[frame.index.get_level_values("datetime").isin(dates)]


def _centered_ranks(frame: Any) -> Any:
    ranks = frame.groupby(level="datetime").rank(pct=True)
    return (ranks - ranks.groupby(level="datetime").transform("mean")).fillna(0.0).astype("float64")
