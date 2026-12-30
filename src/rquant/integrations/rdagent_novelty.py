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
* its code fits a model (a machine-learning library, ``.fit(``/``.predict(`` or a least-squares solve): a factor
  must be a formula, and the factors RD-Agent kept that way only refitted a return forecast,
* its mean daily rank correlation, in absolute value, with a reference factor (Alpha158, WorldQuant 101, GTJA 191
  and TA-Lib values exported by RQuant) or an accepted RD-Agent factor reaches ``RQUANT_MAX_CORRELATION``
  (default 0.7),
* with ``RQUANT_STANDALONE_IC=1``: the factor on its own shows no sign of predicting the next open-to-open return
  (``standalone_ic``): its mean daily Rank IC over ``RQUANT_IC_YEARS`` is below ``RQUANT_MIN_ABS_RANKIC`` in absolute
  value, or the Rank IC of more than ``RQUANT_MAX_FLIPPED_YEARS`` of those years has the other sign. This is a coarse
  screen on purpose: LightGBM combines factors that are weak alone, so whether the kept ones help is decided by a
  walk-forward with all of them. Limits on the Rank IC IR (mean over standard deviation of the daily values,
  ``RQUANT_MIN_RANKIC_IR``) and on the IC (``RQUANT_MIN_ABS_IC``, same sign as the Rank IC) are off by default. Only
  days on which a stock is a member of the universe count (``RQUANT_MEMBERS``). Every factor measured here, kept or
  not, is appended to ``RQUANT_IC_LOG`` with the t of its Rank IC: after the round,
  ``scripts/analysis/multiple_testing.py bh`` corrects the kept ones for all the tries.

Reference values are read from ``RQUANT_REFERENCE_FACTORS`` (default
``git_ignore_folder/rquant_reference_factors.parquet`` under the directory RD-Agent runs from); they hold a sample
of trading days, and correlations are measured on those days. It only needs pandas and NumPy.
"""

from __future__ import annotations

import json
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
MODEL_CODE = re.compile(
    r"\b(?:sklearn|lightgbm|lgb|xgboost|catboost|torch|tensorflow|keras|statsmodels)\b|\.fit\(|\.fit_transform\(|"
    r"\.predict\(|\blstsq\(|\b(?:LinearRegression|Ridge|Lasso|ElasticNet|LGBMRegressor)\b"
)
# standalone_ic: the years measured (2022 on stays held out) and the thresholds, set on 2026-12-23. The first version
# (2019-2021, Rank IC 0.03, IR 0.3, IC 0.015, every year) passed 3 of jq240's 233 factors. The seven-year mean Rank IC
# has a standard error of about 0.003, so 0.01 is about three of them.
DEFAULT_IC_YEARS = "2015,2016,2017,2018,2019,2020,2021"
DEFAULT_MIN_ABS_RANKIC = 0.01
DEFAULT_MIN_RANKIC_IR = 0.0
DEFAULT_MIN_ABS_IC = 0.0
DEFAULT_MAX_FLIPPED_YEARS = 1
# A year counts for the sign rule from this many days on (minute data starts in July 2016); a year with the other sign
# is only forgiven when at least this many years were measured.
MIN_YEAR_DAYS = 60
MIN_YEARS_FOR_FLIP = 5
DEFAULT_IC_LOG = Path("git_ignore_folder") / "rquant_ic_log.jsonl"
# Lags of the Newey-West t, as in scripts/analysis/group_test.py.
NW_LAG = 5
DEFAULT_LABEL_DATA = Path("git_ignore_folder") / "factor_implementation_source_data" / "daily_pv.h5"
# The universe's point-in-time members (a Qlib instruments file: code, first day, last day), put there by the setup
# script. daily_pv.h5 has every row of any stock that was ever a member, including its ST and pre-entry days; measured
# on those, run main_v5 rejected a factor (IC -0.007) that passes on the members (-0.017).
DEFAULT_MEMBERS_PATH = Path("git_ignore_folder") / "rquant_members.txt"
# Standalone statistics of the factors the last screen kept, for the SOTA decision's message.
LAST_KEPT: dict[str, dict[str, Any]] = {}
# sota_decision: new factors are kept only when the model's Rank IC rises in every test year and on average by at
# least this. Adding three columns of pure noise to the jq240 baseline (1-day label, 2020-2021) moved the Rank IC by
# -0.0008 and the excess return by -4.8 points, so the margin is about twice the noise.
DEFAULT_MIN_IC_GAIN = 0.002
DEFAULT_LEAK_DATA = Path("git_ignore_folder") / "factor_implementation_source_data_debug"
# The rerun keeps this share of the debug days; values on them must not change.
LEAK_KEEP_SHARE = 0.75
# A shift(-1) changes one value per stock (about 0.3% of two years); allow only float noise far below that.
LEAK_MAX_CHANGED_SHARE = 0.0005
LEAK_TIMEOUT_SECONDS = 900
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

    leak_check = os.environ.get("RQUANT_LEAK_CHECK", "1") != "0"
    leak_data = Path(os.environ.get("RQUANT_LEAK_DATA", DEFAULT_LEAK_DATA)).expanduser()
    standalone = os.environ.get("RQUANT_STANDALONE_IC") == "1"
    label = load_label() if standalone else None
    LAST_KEPT.clear()
    stats: dict[str, Any] = {}
    kept, rejected = [], []
    for column in new.columns:
        code = (codes or {}).get(column, "")
        model = MODEL_CODE.search(code) if code else None
        if model:
            rejected.append(
                f"{column}: it fits a model ({model.group(0)!r}); a factor must be a fixed formula of the data, not a "
                "trained predictor"
            )
            continue
        flat = _flat_reason(sample[column])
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
        if label is not None:
            stats = standalone_ic(new[column], label)
            failure = standalone_failure(stats)
            log_ic(column, stats, failure)
            if failure:
                rejected.append(f"{column}: {failure} ({describe_ic(stats)})")
                continue
        leak, checked = None, False
        if code:
            if leak_check:
                checked, leak = future_leak_check(code, leak_data)
            if not checked:
                match = LOOK_AHEAD.search(code)
                if match:
                    leak = f"its code reads future rows ({match.group(0)!r})"
        if leak:
            rejected.append(f"{column}: {leak}; use only data up to and including each day")
            continue
        if label is not None:
            LAST_KEPT[column] = stats
        kept.append(column)
    return new[kept], rejected


def sota_decision(current: Any, sota: Any) -> tuple[bool, str]:
    """Whether a backtest's factors replace the best result, and the rule's reading of it.

    ``current`` and ``sota`` are RD-Agent results (metric name to value) with ``Rank IC <year>`` for each test year.
    The new factors are kept only when the Rank IC rises in every year and on average by at least
    ``RQUANT_MIN_RANKIC_GAIN`` (default 0.002).
    """
    import math

    min_gain = float(os.environ.get("RQUANT_MIN_RANKIC_GAIN", DEFAULT_MIN_IC_GAIN))
    if current is None or sota is None:
        return False, "RQuant rule: no backtest result to compare, so the factors are not kept."
    current, sota = _as_dict(current), _as_dict(sota)
    years = sorted(key for key in current if str(key).startswith("Rank IC 20") and key in sota)
    gains = {}
    for key in years:
        new, old = float(current[key]), float(sota[key])
        if not math.isfinite(new) or not math.isfinite(old):
            return False, f"RQuant rule: {key} is missing, so the factors are not kept."
        gains[key[-4:]] = (new, old, new - old)
    if not gains:
        return False, "RQuant rule: no per-year Rank IC in the results, so the factors are not kept."
    mean = sum(gain for _, _, gain in gains.values()) / len(gains)
    keep = all(gain > 0 for _, _, gain in gains.values()) and mean >= min_gain
    detail = ", ".join(f"{year} {new:.4f} vs {old:.4f} ({gain:+.4f})" for year, (new, old, gain) in gains.items())
    verdict = "kept as the new SOTA" if keep else "NOT kept"
    return keep, (
        "RQuant rule (the only thing that decides SOTA): the factors are kept only if adding them raises the Rank IC "
        f"in every test year and by at least {min_gain:.4f} on average. Rank IC per year, current vs SOTA: {detail}; "
        f"average gain {mean:+.4f}. Result: {verdict}. Returns are not used, because over two test years they are "
        "mostly noise."
    )


def load_label() -> Any:
    """The next open-to-open return (open two days later over open the next day, minus 1) of the universe's members."""
    import pandas as pd

    path = Path(os.environ.get("RQUANT_LABEL_DATA", DEFAULT_LABEL_DATA)).expanduser()
    members = Path(os.environ.get("RQUANT_MEMBERS", DEFAULT_MEMBERS_PATH)).expanduser()
    if not members.exists():
        raise FileNotFoundError(f"{members} is missing; rerun rdagent_setup.py to measure the IC on universe members")
    return on_members(label_from_opens(pd.read_hdf(path, key="data")["$open"]), members)


def on_members(label: Any, members: Path) -> Any:
    """The rows of ``label`` (datetime, instrument) on which the stock is a member per the Qlib instruments file."""
    import numpy as np
    import pandas as pd

    spans = pd.read_csv(members, sep="\t", header=None, names=["code", "start", "end"], usecols=[0, 1, 2])
    days = pd.DatetimeIndex(label.index.get_level_values("datetime")).normalize()
    codes = label.index.get_level_values("instrument")
    rows = pd.Series(np.arange(len(label))).groupby(np.asarray(codes)).indices
    keep = np.zeros(len(label), dtype=bool)
    starts, ends = pd.to_datetime(spans["start"]), pd.to_datetime(spans["end"])
    for code, start, end in zip(spans["code"], starts, ends, strict=True):
        positions = rows.get(code)
        if positions is not None:
            keep[positions[(days[positions] >= start) & (days[positions] <= end)]] = True
    return label[keep]


def label_from_opens(opens: Any) -> Any:
    """``load_label`` from a Series of opens indexed (datetime, instrument)."""
    opens = opens.astype("float64")
    opens = opens.swaplevel().sort_index() if opens.index.names[0] != "instrument" else opens.sort_index()
    grouped = opens.groupby(level="instrument")
    label = grouped.shift(-2) / grouped.shift(-1) - 1.0
    return label.swaplevel().sort_index().rename("label")


def standalone_ic(values: Any, label: Any) -> dict[str, Any]:
    """Daily IC and Rank IC of ``values`` against ``label`` on the years ``RQUANT_IC_YEARS``: means, IR, per year."""
    import numpy as np
    import pandas as pd

    years = [int(year) for year in os.environ.get("RQUANT_IC_YEARS", DEFAULT_IC_YEARS).split(",") if year.strip()]
    values = pd.to_numeric(values, errors="coerce").astype("float64")
    if values.index.names[0] != "datetime":
        values = values.swaplevel()
    frame = pd.concat([values.rename("factor"), label], axis=1, join="inner").dropna()
    dates = frame.index.get_level_values("datetime")
    frame = frame[np.isin(pd.DatetimeIndex(dates).year, years)]
    days = frame.groupby(level="datetime")
    counts = days.size()
    frame = frame[frame.index.get_level_values("datetime").isin(counts[counts >= 30].index)]
    days = frame.groupby(level="datetime")
    ic = days.apply(lambda day: day["factor"].corr(day["label"]))
    ranks = days.rank(pct=True)
    rank_ic = ranks.groupby(level="datetime").apply(lambda day: day["factor"].corr(day["label"]))
    ic, rank_ic = ic.dropna(), rank_ic.dropna()
    if rank_ic.empty:
        return {"days": 0}
    yearly = rank_ic.groupby(pd.DatetimeIndex(rank_ic.index).year)
    by_year = yearly.mean()[yearly.size() >= MIN_YEAR_DAYS]
    deviation = rank_ic.std()
    return {
        "days": int(len(rank_ic)),
        "ic": float(ic.mean()),
        "rank_ic": float(rank_ic.mean()),
        "rank_ic_ir": float(rank_ic.mean() / deviation) if deviation > 0 else 0.0,
        "rank_ic_t": newey_west_t(rank_ic.to_numpy()),
        "rank_ic_by_year": {int(year): float(value) for year, value in by_year.items()},
    }


def newey_west_t(values: Any, lag: int = NW_LAG) -> float:
    """t of the mean of a daily series, its error allowing for autocorrelation (Bartlett weights)."""
    centred = values - values.mean()
    variance = centred @ centred
    for step in range(1, min(lag, len(values) - 1) + 1):
        variance += 2.0 * (1.0 - step / (lag + 1)) * (centred[step:] @ centred[:-step])
    return float(values.sum() / variance**0.5) if variance > 0 else float("nan")


def log_ic(name: str, stats: dict[str, Any], failure: str | None) -> None:
    """Append one measured factor to the round's log, whether it is kept or not."""
    path = Path(os.environ.get("RQUANT_IC_LOG", DEFAULT_IC_LOG)).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {"factor": name, "days": stats.get("days", 0), "rank_ic": stats.get("rank_ic"),
           "t": stats.get("rank_ic_t"), "passes_screen": failure is None}
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row) + "\n")


def standalone_failure(stats: dict[str, Any]) -> str | None:
    """Why a factor's standalone statistics are not good enough, or None."""
    min_rank_ic = float(os.environ.get("RQUANT_MIN_ABS_RANKIC", DEFAULT_MIN_ABS_RANKIC))
    min_ir = float(os.environ.get("RQUANT_MIN_RANKIC_IR", DEFAULT_MIN_RANKIC_IR))
    min_ic = float(os.environ.get("RQUANT_MIN_ABS_IC", DEFAULT_MIN_ABS_IC))
    max_flipped = int(os.environ.get("RQUANT_MAX_FLIPPED_YEARS", DEFAULT_MAX_FLIPPED_YEARS))
    if not stats.get("days") or not stats["rank_ic_by_year"]:
        return "it has too few days with values and next-day returns to measure its IC on"
    rank_ic, ic = stats["rank_ic"], stats["ic"]
    if abs(rank_ic) < min_rank_ic:
        return f"its Rank IC on its own is too weak: |{rank_ic:+.4f}| < {min_rank_ic}"
    if abs(stats["rank_ic_ir"]) < min_ir:
        return f"its Rank IC is not stable enough: IR |{stats['rank_ic_ir']:+.2f}| < {min_ir}"
    if min_ic > 0 and (abs(ic) < min_ic or ic * rank_ic < 0):
        return f"its IC {ic:+.4f} is too weak or has the other sign than its Rank IC"
    flipped = [year for year, value in stats["rank_ic_by_year"].items() if value * rank_ic <= 0]
    if len(flipped) > (max_flipped if len(stats["rank_ic_by_year"]) >= MIN_YEARS_FOR_FLIP else 0):
        return f"its Rank IC has the other sign in {', '.join(map(str, flipped))}"
    return None


def describe_ic(stats: dict[str, Any]) -> str:
    if not stats.get("days"):
        return "no IC"
    years = ", ".join(f"{year} {value:+.4f}" for year, value in stats["rank_ic_by_year"].items())
    return (f"IC {stats['ic']:+.4f}, Rank IC {stats['rank_ic']:+.4f}, Rank IC IR {stats['rank_ic_ir']:+.2f}; "
            f"Rank IC by year {years}")


def standalone_decision(current: Any) -> tuple[bool, str]:
    """With ``RQUANT_STANDALONE_IC=1``: keep the factors the screen passed, judged on their own IC, not the model's."""
    if current is None or not LAST_KEPT:
        return False, "RQuant rule: no factor passed the standalone IC screen, so nothing is kept."
    detail = "; ".join(f"{name}: {describe_ic(stats)}" for name, stats in LAST_KEPT.items())
    return True, (
        "RQuant rule (the only thing that decides SOTA): factors are judged on their own IC and Rank IC against the "
        "next open-to-open return, and every factor that reached the backtest already passed the thresholds and is "
        f"kept. Kept: {detail}. The backtest result is shown for information only."
    )


def _as_dict(result: Any) -> dict[Any, Any]:
    """RD-Agent results are Series (or one-column frames) of metric values."""
    if hasattr(result, "iloc") and getattr(result, "ndim", 1) == 2:
        result = result.iloc[:, 0]
    return dict(result)


def future_leak_check(
    code: str, data_folder: Path, *, timeout: int = LEAK_TIMEOUT_SECONDS, python: str = sys.executable
) -> tuple[bool, str | None]:
    """Run ``code`` on ``data_folder`` and on a copy without its last days; return (checked, why it leaks or None).

    A factor that uses only past and current data has the same values on the kept days either way. ``checked`` is
    False when the check could not be made (no data, or the code failed or returned nothing usable), so callers can
    fall back to reading the code.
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
    with tempfile.TemporaryDirectory(prefix="rquant-leak-") as temporary:
        full_dir = Path(temporary) / "full"
        cut_dir = Path(temporary) / "cut"
        full_dir.mkdir()
        cut_dir.mkdir()
        for path in files:
            (full_dir / path.name).symlink_to(path.resolve())
            frame = pd.read_hdf(path, key="data")
            kept = frame.index.get_level_values("datetime").normalize() <= cut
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
