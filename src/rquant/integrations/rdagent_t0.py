"""Export the inputs for mining intraday (T0, "底仓做 T") factors with RD-Agent.

RD-Agent's ``fin_factor`` loop normally scores factors with a daily Qlib backtest. For T0 the score is the minute
model of ``rquant.workflow.t0_model`` instead (``rdagent_t0_eval.py``): LightGBM forecasts the next 30 minutes from
the model's own features plus the new factors at every decision minute (09:45 to 14:30, every five minutes) of the
live pool's stock-days (the 300 smallest main-board stocks that pass the live screens).

Run in the rquant environment on the machine that holds the data, after ``scripts/analysis/t0_model.py features``
(which writes the minute model's rows under ``runs/t0/<tag>/features``)::

    python -m rquant.integrations.rdagent_t0 --root . --features-tag m1 --workers 16

It writes ``data/rdagent-t0/``:

* ``factor_source_data/`` and ``factor_source_data_debug/``: ``minute_bars.parquet`` (adjusted 5-minute bars of each
  pool stock-day and the 60 trading days before the stock enters the pool), ``daily_pv.parquet`` and
  ``minute_daily.parquet`` (daily bars and daily minute statistics of the same stocks), all cut at the mining end;
  the debug copy holds the last two years of 100 stocks;
* ``t0_base.parquet``: the minute model's pool rows (features and label) from the train start to the mining end;
* ``reference_factors.parquet``: the model's features at the decision minutes of ~150 sampled days, for the novelty
  screen;
* ``README.md`` (the data description RD-Agent quotes to the LLM), ``rdagent.env``, the scripts that run in RD-Agent's
  environment and ``manifest.json``.

Everything after the mining end (default 2021-12-31) stays out, so 2022 onward is left for the out-of-sample check
with ``scripts/analysis/t0_model.py`` and ``t0_overlay.py``.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from rquant.integrations.rdagent import (
    PV_FIELDS,
    RDAGENT_VERSION,
    MiningWindow,
    RDAgentExporter,
    _minute_field_lines,
    _summary,
    env_template,
)
from rquant.io import atomic_write_json, stable_hash

HERE = Path(__file__).parent
SCRIPTS = {
    "rdagent_setup.py": HERE / "rdagent_setup.py",
    "rdagent_t0_setup.py": HERE / "rdagent_t0_setup.py",
    "rdagent_novelty.py": HERE / "rdagent_novelty.py",
    "rdagent_t0_eval.py": HERE / "rdagent_t0_eval.py",
    "rdagent_t0_rdagent.py": HERE / "rdagent_t0_rdagent.py",
}
BAR_FILE = "minute_bars"
UNIVERSE = "main"
# The minute model's features (rquant.workflow.t0_model.FEATURES) and what they mean, for the LLM.
FEATURE_DESCRIPTIONS = {
    "r1": "log return over the last 1 minute",
    "r5": "log return over the last 5 minutes",
    "r15": "log return over the last 15 minutes",
    "r30": "log return over the last 30 minutes",
    "r60": "log return over the last 60 minutes",
    "r_open": "log return since the 09:30 opening auction",
    "gap": "overnight gap: log(open / previous close)",
    "r_day": "log return since the previous close",
    "dev": "close / the day's cumulative VWAP - 1",
    "dev_z": "dev divided by rv20",
    "range_pos": "position of the close in the day's high-low range so far (0 = low, 1 = high)",
    "up_room": "log distance to the up limit price",
    "down_room": "log distance to the down limit price",
    "vol5_share": "share of the day's volume so far traded in the last 5 minutes",
    "vol30_share": "share of the day's volume so far traded in the last 30 minutes",
    "vol_pace": "volume so far today / 20-day average daily volume",
    "rv_sofar": "realized volatility of one-minute returns so far today / rv20",
    "rv30": "realized volatility of the last 30 one-minute returns / rv20",
    "time": "time of day (slot / 240)",
    "mkt_r5": "pool-wide mean of r5 at the same minute",
    "mkt_r30": "pool-wide mean of r30 at the same minute",
    "mkt_r_open": "pool-wide mean of r_open at the same minute",
    "mkt_dev": "pool-wide mean of dev at the same minute",
    "rel_r30": "r30 - mkt_r30",
    "prev_ret_close30": "previous day's return over its last 30 minutes",
    "prev_vwap_gap": "previous day's close / VWAP - 1",
    "prev_rv": "previous day's realized volatility of one-minute returns",
    "prev_rskew": "previous day's skewness of one-minute returns",
    "prev_efficiency": "previous day's |net move| / sum of |one-minute moves|",
    "prev_smart_q": "previous day's smart-money ratio (VWAP of the most informed minutes / day VWAP)",
    "rv20": "mean daily realized volatility over the 20 days before today",
    "log_mv": "log total market value at the previous close",
}
DATA_README = """\
# How to read files.
For example, if you want to read `filename.h5`
```Python
import pandas as pd
df = pd.read_hdf("filename.h5", key="data")
```
NOTE: **key is always "data" for all hdf5 files **.
All files are written in pandas' fixed format: always read the whole file and select columns afterwards. Passing
`columns=` or `where=` to `pd.read_hdf` raises "cannot pass a column specification when reading a Fixed format store".

# Here is a short description about the data

| Filename           | Description                                                                 |
| ------------------ | --------------------------------------------------------------------------- |
| "{bars}.h5"   | Adjusted {minutes}-minute bars of small China A-share main-board stocks.          |
| "daily_pv.h5"      | Adjusted daily price and volume data of the same stocks.                   |
| "minute_daily.h5"  | Daily statistics of each stock's one-minute bars (known at that day's close). |

The stocks are the 300 smallest main-board stocks by total market value on each day (codes 60 and 000-003, no ST,
at least 2 yuan, 20-day mean turnover at least 5 million yuan), the pool a T0 trader holds.

## {minutes}-minute bars
`{bars}.h5` has one row per stock and bar. The index is a MultiIndex of (datetime, instrument) where datetime is the
bar's END time ({ends}); the first bar includes the 09:30 opening call auction and the last one the 15:00 closing call
auction. A stock has bars on each day it is in the pool and on the {warmup} trading days before it enters the pool,
so rolling windows of up to {warmup} days are complete on pool days; other days are missing.
$open, $high, $low, $close: prices of the bar, backward-adjusted like daily_pv (ratios across days are returns).
$volume: traded shares in the bar, scaled inversely to the price adjustment.
$amount: traded value in the bar in CNY (not adjusted); $amount / $volume is the bar's adjusted VWAP.

## Daily price and volume data
`daily_pv.h5` is indexed by (datetime, instrument) with datetime at midnight of the trading day, from {daily_start}.
**A day's row holds that day's open, close, high, low and volume, so it is only known after that day's close.**
At any moment of day D you may only use rows of days before D (for example `groupby(level="instrument").shift(1)`).
Prices are backward-adjusted; each stock's adjusted close starts at 1.0 on its first day.
{pv_fields}

## Daily statistics of one-minute bars
`minute_daily.h5` has the same index as `daily_pv.h5`; every column was computed from that day's one-minute bars, so
it is also only known after that day's close: use rows of earlier days only.
{minute_fields}

# What the factor must output
The factor forecasts the stock's return over the next 30 minutes inside the same day. Return a DataFrame indexed by
(datetime, instrument) where datetime is **the moment the value becomes known**: the END time of the last bar it
uses, e.g. `2020-01-02 10:15:00`. The model reads factors at the decision minutes 09:45, 09:50, ..., 11:30, 13:05,
..., 14:30 (the ends of the 5-minute bars) and takes the latest value at or before each decision minute on the same
day, so output at least those bar ends. A value computed only from earlier days may be stamped at midnight of the
day it is used on (known before the open). Never use a bar that ends after the stamp, and never use the same day's
daily_pv or minute_daily row. Example (return since 30 minutes ago, cross-sectional rank within each bar end):
```Python
bars = pd.read_hdf("{bars}.h5", key="data")
day = bars.index.get_level_values("datetime").normalize()
instrument = bars.index.get_level_values("instrument")
close = bars["$close"]
r30 = close / close.groupby([day, instrument]).shift(6) - 1   # 6 bars of 5 minutes, same day only
factor = r30.groupby(level="datetime").rank(pct=True)
factor.to_frame("ret30_rank").to_hdf("result.h5", key="data")
```
Loading the bars takes a few GB of memory: read the file once, keep only the columns you need, and avoid Python
loops over stock-days or bars.

# Novelty and leak screens
A new factor is compared with the model's {count} existing features at the decision minutes of sampled days: one
whose mean cross-sectional rank correlation with any of them, or with a factor already accepted in this run, reaches
0.7 in absolute value is rejected, and so is one with values on fewer than 70% of the pool's decision minutes. Plain
recent returns, VWAP deviations, volume shares and volatility ratios are already features. Pool-wide values (the same
number for every stock at a minute, e.g. the pool's dispersion or breadth) are allowed: the model is pooled over time
and also times the whole pool.

Before a factor is accepted its code is run again on the data with every bar after 11:00 of one day, and every later
day, removed; if any value up to that moment changes, the factor used later data and is rejected.
"""
SIMULATOR_FEATURES_HEADER = "Existing features of the minute model (the new factor is added to them):"


def _bar_ends(minutes: int) -> str:
    from rquant.data.minutes import bar_end_times

    ends = bar_end_times(minutes)
    return ", ".join(ends[:3]) + ", ..., " + ", ".join(ends[-2:])


def base_rows(features_dir: Path, start: str, end: str) -> Any:
    """The minute model's pool rows from ``start`` to ``end``: keys, features and label as float32."""
    import numpy as np
    import pandas as pd

    from rquant.workflow.t0_model import FEATURES

    first, last = pd.Timestamp(start), pd.Timestamp(end)
    columns = ["datetime", "instrument", "slot", "in_pool", *FEATURES, "label"]
    parts = []
    for path in sorted(features_dir.glob("month=*/data.parquet")):
        month = path.parent.name.split("=", 1)[1]
        if month < f"{first:%Y%m}" or month > f"{last:%Y%m}":
            continue
        frame = pd.read_parquet(path, columns=columns)
        frame = frame[frame["in_pool"]].drop(columns="in_pool")
        frame["datetime"] = pd.to_datetime(frame["datetime"])
        frame = frame[(frame["datetime"] >= first) & (frame["datetime"] <= last)]
        parts.append(frame)
    if not parts:
        raise FileNotFoundError(f"no minute-model rows under {features_dir} between {start} and {end}")
    base = pd.concat(parts, ignore_index=True)
    base["instrument"] = base["instrument"].astype(str)
    base["slot"] = base["slot"].astype(np.int16)
    for column in (*FEATURES, "label"):
        base[column] = base[column].astype(np.float32)
    return base.sort_values(["datetime", "slot", "instrument"], kind="stable").reset_index(drop=True)


def needed_days(pool: Any, calendar: Any, warmup: int) -> Any:
    """Boolean day x instrument panel: in the pool that day or within the next ``warmup`` trading days."""
    import pandas as pd

    flags = pool.assign(flag=1.0).pivot_table(index="datetime", columns="instrument", values="flag", aggfunc="max")
    flags = flags.reindex(pd.DatetimeIndex(calendar)).fillna(0.0)
    ahead = flags.iloc[::-1].rolling(warmup + 1, min_periods=1).max().iloc[::-1]
    return ahead > 0


def reference_rows(base: Any, days: int) -> Any:
    """The model's features at the decision minutes of ``days`` evenly spread days, indexed by (stamp, instrument)."""
    import pandas as pd

    from rquant.integrations.rdagent_t0_eval import decision_stamps
    from rquant.workflow.t0_model import FEATURES

    all_days = pd.DatetimeIndex(sorted(base["datetime"].unique()))
    sample = all_days[:: max(1, len(all_days) // days)]
    rows = base[base["datetime"].isin(sample)]
    index = pd.MultiIndex.from_arrays(
        [decision_stamps(rows).to_numpy(), rows["instrument"].to_numpy()], names=["datetime", "instrument"]
    )
    frame = pd.DataFrame({f"t0.{name}": rows[name].to_numpy() for name in FEATURES}, index=index)
    return frame.sort_index().astype("float32")


def export(args: argparse.Namespace) -> dict[str, Any]:
    import pandas as pd
    import qlib
    from qlib.constant import REG_CN

    from rquant.qlib_ext.runtime import qlib_init_kwargs
    from rquant.workflow.t0_model import FEATURES

    began = time.time()
    root = Path(args.root).resolve()
    out = Path(args.out).resolve() if args.out else root / "data" / "rdagent-t0"
    end = date.fromisoformat(args.mining_end)
    window = MiningWindow(
        train_start=date.fromisoformat(args.train_start),
        train_end=date.fromisoformat(args.valid_start) - timedelta(days=1),
        valid_start=date.fromisoformat(args.valid_start),
        valid_end=date.fromisoformat(args.test_start) - timedelta(days=1),
        test_start=date.fromisoformat(args.test_start),
        test_end=end,
    )

    def log(message: str) -> None:
        print(f"[{time.time() - began:6.0f}s] {message}", flush=True)

    base = base_rows(root / "runs" / "t0" / args.features_tag / "features", args.train_start, args.mining_end)
    log(f"minute-model rows: {len(base)} ({base['datetime'].nunique()} days)")
    pool = base[["datetime", "instrument"]].drop_duplicates()

    qlib_root = root / "data" / "qlib"
    qlib.init(provider_uri=str(qlib_root), region=REG_CN, **qlib_init_kwargs())
    from qlib.data import D

    first_pool = pool["datetime"].min()
    calendar = [day for day in D.calendar(freq="day") if day.date() <= end]
    position = next(i for i, day in enumerate(calendar) if day >= first_pool)
    bars_start = calendar[max(0, position - args.warmup_days)]
    calendar = [day for day in calendar if day >= bars_start]
    needed = needed_days(pool, calendar, args.warmup_days)
    members = sorted(needed.columns[needed.any(axis=0)])
    log(f"{len(members)} stocks, bars from {bars_start:%Y-%m-%d}")

    exporter = RDAgentExporter(
        qlib_root,
        out,
        UNIVERSE,
        canonical_root=root / "data" / "canonical",
        raw_root=root / "data" / "raw",
        intraday_minutes=args.minutes,
        workers=args.workers,
    )
    daily_start = pd.Timestamp(bars_start) - pd.Timedelta(days=args.daily_warmup_days)
    features = RDAgentExporter._features(D, members, daily_start, end)
    bars = exporter._intraday(members, bars_start.date(), end, features["$factor"])
    stamps = bars.index.get_level_values("datetime")
    keep = pd.MultiIndex.from_arrays([stamps.normalize(), bars.index.get_level_values("instrument")])
    wanted = needed.stack()
    wanted = wanted[wanted].index
    bars = bars[keep.isin(wanted)]
    log(f"{args.minutes}-minute bars: {len(bars)} rows")
    minute_daily = exporter._minute_daily(members, end)
    full = {BAR_FILE: bars, "daily_pv": features[list(PV_FIELDS)], "minute_daily": minute_daily}

    debug_start = pd.Timestamp(date(end.year - 1, 1, 1))
    recent = sorted(pool.loc[pool["datetime"] >= debug_start, "instrument"].unique())
    debug_members = recent[:: max(1, len(recent) // args.debug_instruments)][: args.debug_instruments]
    debug = {}
    for name, frame in full.items():
        dates = frame.index.get_level_values("datetime")
        debug[name] = frame[(dates >= debug_start) & frame.index.get_level_values("instrument").isin(debug_members)]

    reference = reference_rows(base, args.reference_days)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    summaries: dict[str, dict[str, Any]] = {"full": {}, "debug": {}}
    for folder, key, frames in (("factor_source_data", "full", full), ("factor_source_data_debug", "debug", debug)):
        (out / folder).mkdir()
        for name, frame in frames.items():
            path = out / folder / f"{name}.parquet"
            frame.to_parquet(path)
            summaries[key][name] = _summary(frame, path)
    base_path = out / "t0_base.parquet"
    base.to_parquet(base_path, index=False)
    reference_path = out / "reference_factors.parquet"
    reference.to_parquet(reference_path)
    pv_lines = "\n".join(
        f"{field}: {text}"
        for field, text in (
            ("$open", "adjusted open price."),
            ("$close", "adjusted close price."),
            ("$high", "adjusted high price."),
            ("$low", "adjusted low price."),
            ("$volume", "traded shares, scaled so that $volume * $vwap equals $amount."),
            ("$amount", "traded value in CNY (not adjusted)."),
            ("$vwap", "adjusted volume-weighted average price."),
        )
    )
    readme = DATA_README.format(
        bars=BAR_FILE,
        minutes=args.minutes,
        ends=_bar_ends(args.minutes),
        warmup=args.warmup_days,
        daily_start=f"{daily_start:%Y-%m-%d}",
        pv_fields=pv_lines,
        minute_fields=_minute_field_lines(),
        count=len(FEATURES),
    )
    (out / "README.md").write_text(readme, encoding="utf-8", newline="\n")
    features_text = "\n".join(f"- {name}: {FEATURE_DESCRIPTIONS.get(name, name)}" for name in FEATURES)
    (out / "features.md").write_text(
        SIMULATOR_FEATURES_HEADER + "\n" + features_text + "\n", encoding="utf-8", newline="\n"
    )
    (out / "rdagent.env").write_text(env_template(window), encoding="utf-8", newline="\n")
    for name, source in SCRIPTS.items():
        shutil.copyfile(source, out / name)
    manifest: dict[str, Any] = {
        "status": "complete",
        "kind": "t0",
        "rdagent_version": RDAGENT_VERSION,
        "universe": UNIVERSE,
        "window": {name: value.isoformat() for name, value in window.__dict__.items()},
        "features_tag": args.features_tag,
        "minutes": args.minutes,
        "warmup_days": args.warmup_days,
        "files": sorted(full),
        "data": summaries,
        "base": {**_summary_rows(base), "file": base_path.name},
        "reference": {"rows": int(len(reference)), "factors": int(reference.shape[1]), "file": reference_path.name},
        "features": list(FEATURES),
    }
    manifest["fingerprint"] = stable_hash(manifest)
    atomic_write_json(out / "manifest.json", manifest)
    log(f"done -> {out}")
    return manifest


def _summary_rows(base: Any) -> dict[str, Any]:
    return {
        "rows": int(len(base)),
        "days": int(base["datetime"].nunique()),
        "start": str(base["datetime"].min().date()),
        "end": str(base["datetime"].max().date()),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default=".")
    parser.add_argument("--out", default=None, help="default <root>/data/rdagent-t0")
    parser.add_argument("--features-tag", default="m1", help="runs/t0/<tag>/features from t0_model.py features")
    parser.add_argument("--train-start", default="2017-01-01")
    parser.add_argument("--valid-start", default="2019-01-01")
    parser.add_argument("--test-start", default="2020-01-01")
    parser.add_argument("--mining-end", default="2021-12-31")
    parser.add_argument("--minutes", type=int, default=5, help="bar length of the exported intraday bars")
    parser.add_argument("--warmup-days", type=int, default=60, help="trading days of bars before a stock's pool days")
    parser.add_argument("--daily-warmup-days", type=int, default=400, help="calendar days of daily data before bars")
    parser.add_argument("--reference-days", type=int, default=150)
    parser.add_argument("--debug-instruments", type=int, default=100)
    parser.add_argument("--workers", type=int, default=8)
    manifest = export(parser.parse_args(argv))
    print(json.dumps({key: manifest[key] for key in ("window", "base", "reference")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
