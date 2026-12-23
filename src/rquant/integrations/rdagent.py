from __future__ import annotations

import json
import shutil
from dataclasses import asdict, dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from rquant.errors import DataContractError, DependencyError
from rquant.factors.catalog import get_catalog
from rquant.io import atomic_write_json, sha256_file, stable_hash
from rquant.qlib_ext.runtime import qlib_init_kwargs

# RD-Agent ships its Qlib factor templates inside the package, so the setup script patches one exact release.
RDAGENT_VERSION = "1.0.0"
# RD-Agent's own daily_pv.h5 also carries $factor, which its README calls "factor value of the stock". In a 16-loop
# run the LLM treated that adjustment factor as fundamental data in half the loops, so it is left out; turnover and
# VWAP give the model more to work with than a dividend-adjustment series.
PV_FIELDS = ("$open", "$close", "$high", "$low", "$volume", "$amount", "$vwap")
# Replaces RD-Agent's factor_data_template/README.md, which the factor prompts quote as the data description.
DATA_README = """\
# How to read files.
For example, if you want to read `filename.h5`
```Python
import pandas as pd
df = pd.read_hdf("filename.h5", key="data")
```
NOTE: **key is always "data" for all hdf5 files **.
All files are written in pandas' fixed format: always read the whole file and select columns afterwards, e.g.
`pd.read_hdf("minute_daily.h5", key="data")[["$rv", "$rskew"]]`. Passing `columns=` or `where=` to `pd.read_hdf`
raises "cannot pass a column specification when reading a Fixed format store".

# Here is a short description about the data

| Filename       | Description                                                      |
| -------------- | -----------------------------------------------------------------|
| "daily_pv.h5"  | Adjusted daily price and volume data of China A-share stocks.    |
{extra_rows}
# For different data, We have some basic knowledge for them

## Daily price and volume data
The index is a MultiIndex of (datetime, instrument). The rows cover every stock that was in the {universe} at any
time in the period, including the days before it entered and after it left.

Prices are backward-adjusted for dividends and splits, so returns computed from them are total returns. Each stock's
adjusted close starts at 1.0 on its first day, so price levels are not comparable across stocks or meaningful on their
own; use ratios, returns and ranks instead. There is no fundamental, financial-statement or index-membership data.

$open: adjusted open price of the stock on that day.
$close: adjusted close price of the stock on that day.
$high: adjusted high price of the stock on that day.
$low: adjusted low price of the stock on that day.
$volume: traded shares on that day, scaled inversely to the price adjustment so that $volume * $vwap equals $amount.
$amount: traded value on that day in CNY (not adjusted). Use it for liquidity and size of trading.
$vwap: adjusted volume-weighted average price of the stock on that day.
"""
UNIVERSE_DESCRIPTIONS = {
    "csi300": "CSI 300 index",
    "main": "Shanghai/Shenzhen main board (codes 60, 000-003; ST stocks and stocks in their first 60 trading days are "
    "excluded day by day)",
    "sh_main": "Shanghai main board (codes 60; ST stocks and stocks in their first 60 trading days are excluded day by "
    "day)",
    "all": "China A-share market",
}
MINUTE_DAILY_FILE = "minute_daily"
INTRADAY_FILE = "intraday_bars"
BASELINE_FILE = "baseline_factors.parquet"
MINUTE_DAILY_README = """
## Daily statistics of one-minute bars
`minute_daily.h5` has one row per stock and trading day, with the same (datetime, instrument) index as
`daily_pv.h5`, starting {start}. Every column was computed from that day's one-minute bars only (240 continuous
minutes plus the opening and closing call auctions), so its value is known at that day's close. One-minute returns are
log returns of consecutive minute closes. Values are missing on days without trading or, for the distribution
statistics, with fewer than 20 traded minutes.

{fields}
"""
INTRADAY_README = """
## Intraday {minutes}-minute bars
`{file}.h5` has one row per stock and {minutes}-minute bar, starting {start}. The index is a MultiIndex of (datetime,
instrument) where datetime is the bar's END time ({ends}); the first bar includes the 09:30 opening call auction and
the last one the 15:00 closing call auction. Prices and volumes are adjusted exactly like `daily_pv.h5`, so the last
bar's $close equals the day's $close and the bars' $amount add up to the day's $amount.

$open, $high, $low, $close: adjusted prices of the bar.
$volume: traded shares in the bar, scaled like daily_pv's $volume.
$amount: traded value in the bar in CNY (not adjusted).

**The factor must be daily.** Aggregate the bars to one value per stock and trading day, then return it on the
(datetime, instrument) index of `daily_pv.h5` with datetime at midnight of the trading day, e.g.:
```Python
bars = pd.read_hdf("{file}.h5", key="data")
day = bars.index.get_level_values("datetime").normalize()
instrument = bars.index.get_level_values("instrument")
daily = bars.groupby([day, instrument])["$volume"].apply(lambda v: v.iloc[0] / v.sum())
daily.index = daily.index.set_names(["datetime", "instrument"])
```
A day's value may use all of that day's bars (the model trades at the next day's open), never a later day's.
Loading this file takes a few GB of memory: read it whole, keep only the columns you need right away, and avoid
Python loops over stock-days.
"""
ALT_DESCRIPTIONS = {
    "moneyflow": "Daily buy and sell volume and value of each stock by order size.",
    "margin": "Daily margin-trading balances and flows of margin-eligible stocks.",
    "top_list": "Dragon-Tiger list: the top seats' buying and selling on listed stock-days.",
}
ALT_README = {
    "moneyflow": """
## Money flow by order size
`moneyflow.h5` has one row per stock and trading day from {start}, on the (datetime, instrument) index of
`daily_pv.h5` (rows are missing on days the stock did not trade). Each trade is classed by the size of its order:
small (below 50,000 CNY), medium (50,000 to 200,000), large (200,000 to 1,000,000) and extra large (1,000,000 and
more). Published the evening of the trading day, so a day's values are known before the next open.

$buy_sm_vol, $sell_sm_vol, $buy_md_vol, $sell_md_vol, $buy_lg_vol, $sell_lg_vol, $buy_elg_vol, $sell_elg_vol: volume
bought or sold by orders of that size, in lots of 100 shares (not adjusted for splits).
$buy_sm_amount, $sell_sm_amount, ... $sell_elg_amount: the same in value, in 10,000 CNY.
$net_mf_vol, $net_mf_amount: net inflow (buys minus sells over all sizes) in lots and in 10,000 CNY.
Compare sizes through ratios (e.g. extra-large net buying over the day's total amount) rather than raw levels.
""",
    "margin": """
## Margin trading
`margin.h5` has one row per margin-eligible stock and trading day from {start}, on the (datetime, instrument) index
of `daily_pv.h5`. Only stocks eligible for margin trading (about two thirds of the universe today, fewer before 2019)
have rows. A stock without a row cannot be bought on margin or sold short, so it has no margin activity: reindex a
margin factor to the `daily_pv.h5` index and fill those stock-days with 0 (or another value meaning "no margin
trading"), since a factor missing on more than 30% of stock-days is rejected. Exchanges publish a day's figures the
next morning, so each row is dated the trading day AFTER the one it describes: the value on day t is known at day t's
close.

$rzye: financing (margin buying) balance in CNY.  $rzmre: financing buys in CNY.  $rzche: financing repaid in CNY.
$rqye: short-selling balance in CNY.  $rqyl: shares sold short outstanding.  $rqmcl: shares sold short that day.
$rqchl: short shares repaid that day.  $rzrqye: financing plus short-selling balance in CNY.
Scale by size or trading (e.g. $rzye over the 20-day mean $amount, or the change of $rzye) rather than raw levels.
""",
    "top_list": """
## Dragon-Tiger list
`top_list.h5` has a row only for the stock-days on the exchanges' Dragon-Tiger list (a disclosure triggered by an
unusual move, turnover or a limit hit) from {start}; on all other stock-days the stock was not listed. Published the
evening of the trading day. A stock can be listed under several reasons a day: $lhb_entries counts them and the other
columns are averaged over them.

$lhb_entries: number of reasons the stock was listed under that day.
$lhb_buy, $lhb_sell: value bought and sold by the five most active seats, in CNY.
$lhb_amount: their total turnover in CNY.  $lhb_net_amount: their net buying in CNY.
$lhb_net_rate: net buying as a percentage of the day's turnover.  $lhb_amount_rate: their turnover as a percentage of
the day's turnover.
Most stock-days have no row, so a factor built on it must cover non-listed days itself, e.g. count listings or sum net
buying over the last 20 trading days on the `daily_pv.h5` index with missing days as zero; a factor that is missing on
most stock-days is rejected.
""",
}
JUDGING_README = """
# How factors are judged
The model learns the next day's open-to-open return ($open two days ahead over $open one day ahead) and the portfolio
is rebalanced every day, so a factor should carry information about the next one or two days. New factors are added to
the {count} factors of {baseline}, so a factor only helps if it says something those do not. Whether a factor is kept
is decided by a fixed rule, not by return: on its own, its mean daily Rank IC with that return over 2015-2021 must be at
least 0.01 in absolute value (either sign) and have the same sign in all of those years but at most one. Data that
starts later is judged on the years it has. Returns over two test years are mostly noise and are not used.

A factor must be a fixed formula of the data. Factors that fit a model (scikit-learn, LightGBM, statsmodels, a rolling
regression that predicts returns, `.fit(`) are rejected: the model that uses the factors is already a LightGBM. A
rolling beta or correlation computed by formula is fine.
"""
NOVELTY_README = """
# Novelty requirement
Every new factor is compared with {count} existing factors ({libraries}). A factor whose daily cross-sectional rank
correlation with any of them, or with a factor already accepted in this run, reaches 0.7 in absolute value is
rejected, and so is a factor that has a value on fewer than 70% of stock-days. Simple momentum, reversal,
volatility, moving-average, candlestick-shape, VWAP-ratio and volume-ratio variants are almost always rejected, and so
are plain rolling means of a single minute statistic; look for different economic mechanisms instead, such as how
the intraday pattern of returns and volume changes over days, or how intraday behaviour interacts with the daily
price path. Directions documented for China A-shares include splitting returns into overnight ($open over the
previous $close) and intraday ($close over $open) parts, which behave very differently, and conditioning momentum or
reversal on how dispersed returns are across stocks.

Factors are also rejected when they use future data. Before a factor is accepted its code is run a second time on
the data with the last months removed; if any earlier value changes, the factor read later rows (for example through
`shift(-n)`, `diff(-n)`, `bfill`, `center=True`, or a normalisation over the whole sample) and is rejected. Factors
are rejected as well when they barely differ across stocks on a day: a market-wide value repeated for every stock (a
cross-sectional skewness, a market regime weight), or a ratio that is 1 by construction such as
$amount / ($volume * $vwap). Compute every rolling statistic over time within each instrument, for example
`df.groupby(level="instrument")[col].rolling(20)`, never across instruments after a transpose.
"""
SETUP_SCRIPT = Path(__file__).with_name("rdagent_setup.py")
NOVELTY_MODULE = Path(__file__).with_name("rdagent_novelty.py")
# The price/volume libraries RD-Agent can rediscover from daily_pv.h5; its new factors are screened against them.
DEFAULT_REFERENCE_SETS = ("qlib_alpha158", "wq_alpha101", "gtja191", "talib")
# On the main boards the price/volume libraries built there, the live model's jq240 and the minute factors hf_min,
# which RD-Agent would otherwise rediscover from minute_daily.h5.
MAIN_REFERENCE_SETS = ("qlib_alpha158", "wq_alpha101", "gtja191", "jq240", "hf_min")
REFERENCE_SET_NAMES = {
    "qlib_alpha158": "Qlib Alpha158",
    "wq_alpha101": "WorldQuant Alpha101",
    "gtja191": "GTJA Alpha191",
    "talib": "TA-Lib indicators",
    "jq240": "JoinQuant factor library",
    "hf_min": "RQuant minute-bar factors",
}
# One-minute bars start in July 2016; three months of them warm up 60-day windows before training starts.
MINUTE_TRAIN_START = date(2016, 10, 1)
# Daily bars exported before train_start so RD-Agent's rolling windows (up to a year) are warm on its first day.
WARMUP_DAYS = 400
# The standalone screen (rdagent_novelty.standalone_ic) measures a factor's Rank IC from this day on, so daily bars
# start WARMUP_DAYS before it even when training starts later.
IC_START = date(2015, 1, 1)
# Correlations between factors are stable enough that ~150 days spread over the mining period measure them well.
DEFAULT_REFERENCE_DATES = 150


@dataclass(frozen=True)
class MiningWindow:
    """RD-Agent's fixed train/valid/test split, all of it inside the mining period.

    RD-Agent keeps a factor only when its backtest on ``test`` beats the current best, so ``test`` is used for
    selection. Everything after ``test_end`` must stay unseen and is left to RQuant's walk-forward.
    """

    train_start: date
    train_end: date
    valid_start: date
    valid_end: date
    test_start: date
    test_end: date

    def __post_init__(self) -> None:
        ordered = (self.train_start, self.train_end, self.valid_start, self.valid_end, self.test_start, self.test_end)
        if any(left >= right for left, right in zip(ordered, ordered[1:], strict=False)):
            raise ValueError(f"RD-Agent segments must be strictly increasing: {ordered}")

    def env(self) -> dict[str, str]:
        return {f"QLIB_FACTOR_{name.upper()}": value.isoformat() for name, value in asdict(self).items()}


def default_mining_window(formal_start: date, mining_end: date) -> MiningWindow:
    """Test on the last three calendar years, validate on the two before, train on everything earlier."""
    test_start = date(mining_end.year - 2, 1, 1)
    valid_start = date(mining_end.year - 4, 1, 1)
    train_end = date(valid_start.year - 1, 12, 31)
    if train_end.year - formal_start.year + 1 < 3:
        raise ValueError(f"Mining end {mining_end} leaves fewer than three training years after {formal_start}")
    return MiningWindow(
        train_start=formal_start,
        train_end=train_end,
        valid_start=valid_start,
        valid_end=date(test_start.year - 1, 12, 31),
        test_start=test_start,
        test_end=mining_end,
    )


def minute_mining_window(mining_end: date, train_start: date = MINUTE_TRAIN_START) -> MiningWindow:
    """Split for minute data, which starts in 2016: test on the last two years, validate on the one before."""
    test_start = date(mining_end.year - 1, 1, 1)
    valid_start = date(mining_end.year - 2, 1, 1)
    return MiningWindow(
        train_start=train_start,
        train_end=valid_start - timedelta(days=1),
        valid_start=valid_start,
        valid_end=test_start - timedelta(days=1),
        test_start=test_start,
        test_end=mining_end,
    )


def env_template(window: MiningWindow) -> str:
    lines = [
        "# RD-Agent settings for RQuant. Fill in the API keys; never commit this file.",
        "# Chat: DeepSeek (api.deepseek.com). deepseek-v4-pro is the stronger model, deepseek-flash about 4x cheaper.",
        "# Both think before answering by default; the reasoning comes back separately and RD-Agent ignores it.",
        "CHAT_MODEL=deepseek/deepseek-v4-pro",
        "DEEPSEEK_API_KEY=",
        "",
        "# Embedding: DeepSeek has none. Alibaba Cloud Model Studio (DashScope) text-embedding-v4 ...",
        "EMBEDDING_MODEL=dashscope/text-embedding-v4",
        "DASHSCOPE_API_KEY=",
        "# DashScope embeds at most 10 texts per request; rdagent_setup.py patches RD-Agent to batch by this.",
        "EMBEDDING_MAX_STR_NUM=10",
        "# ... or SiliconFlow's BAAI/bge-m3 (comment out the three DashScope lines above).",
        "# EMBEDDING_MODEL=litellm_proxy/BAAI/bge-m3",
        "# LITELLM_PROXY_API_KEY=",
        "# LITELLM_PROXY_API_BASE=https://api.siliconflow.cn/v1",
        "",
        "# Alternative chat: Qwen on DashScope with the same key (comment out the DeepSeek lines above).",
        "# CHAT_MODEL=dashscope/qwen-plus",
        "",
        "# Run Qlib backtests in a local conda env (rdagent4qlib) instead of Docker.",
        "MODEL_CoSTEER_ENV_TYPE=conda",
        "# rdagent4qlib installs MLflow 3.x, which refuses qlib's ./mlruns file store without this.",
        "MLFLOW_ALLOW_FILE_STORE=true",
        "# A fixed rule on each factor's own Rank IC decides which factors are kept, not the LLM (rdagent_novelty).",
        "# For the older rule (the model's Rank IC must rise in every test year) set RQUANT_RANKIC_RULE=1 instead.",
        "RQUANT_STANDALONE_IC=1",
        "",
        "# Mining split. Everything after QLIB_FACTOR_TEST_END is held out for RQuant walk-forward.",
        *(f"{key}={value}" for key, value in window.env().items()),
        "",
    ]
    return "\n".join(lines)


class RDAgentExporter:
    """Write the inputs RD-Agent's fin_factor loop needs, cut off at the end of the mining period.

    ``canonical_root`` adds ``minute_daily.h5`` (the daily statistics of one-minute bars ``hf_min`` reads) and
    ``raw_root`` with ``intraday_minutes`` adds ``intraday_bars.h5`` (one-minute bars aggregated to longer bars).
    """

    def __init__(
        self,
        qlib_root: str | Path,
        output_root: str | Path,
        universe: str = "csi300",
        *,
        factor_root: str | Path | None = None,
        reference_sets: tuple[str, ...] = (),
        canonical_root: str | Path | None = None,
        raw_root: str | Path | None = None,
        intraday_minutes: int = 0,
        workers: int = 8,
        baseline_set: str | None = None,
        alt_root: str | Path | None = None,
        alt_data: tuple[str, ...] = (),
    ) -> None:
        self.qlib_root = Path(qlib_root)
        self.output_root = Path(output_root)
        self.universe = universe
        self.factor_root = Path(factor_root) if factor_root is not None else None
        self.reference_sets = reference_sets
        self.canonical_root = Path(canonical_root) if canonical_root is not None else None
        self.raw_root = Path(raw_root) if raw_root is not None else None
        self.intraday_minutes = intraday_minutes
        self.workers = workers
        self.baseline_set = baseline_set
        if (reference_sets or baseline_set) and self.factor_root is None:
            raise ValueError("reference_sets and baseline_set need a factor_root")
        if intraday_minutes and self.raw_root is None:
            raise ValueError("intraday bars need a raw_root")
        from rquant.data.alt_daily import ALT_NAMES

        unknown = sorted(set(alt_data) - set(ALT_NAMES))
        if unknown:
            raise ValueError(f"Unknown alternative data {', '.join(unknown)}; choose from {', '.join(ALT_NAMES)}")
        if alt_data and alt_root is None:
            raise ValueError("alternative data needs an alt_root")
        self.alt_root = Path(alt_root) if alt_root is not None else None
        self.alt_data = alt_data

    def export(
        self, window: MiningWindow, *, debug_instruments: int = 100, reference_dates: int = DEFAULT_REFERENCE_DATES
    ) -> dict[str, Any]:
        if debug_instruments < 1:
            raise ValueError("debug_instruments must be positive")
        if reference_dates < 1:
            raise ValueError("reference_dates must be positive")
        qlib_manifest = self.qlib_root / "manifest.json"
        if not qlib_manifest.exists():
            raise DataContractError(f"Qlib manifest does not exist: {qlib_manifest}")
        try:
            import pandas as pd
            import qlib
            from qlib.constant import REG_CN
        except ImportError as exc:
            raise DependencyError("pyqlib==0.9.7 is required to export RD-Agent data") from exc

        qlib.init(provider_uri=str(self.qlib_root), region=REG_CN, **qlib_init_kwargs())
        from qlib.data import D

        calendar = D.calendar(freq="day")
        if len(calendar) == 0 or calendar[-1].date() < window.test_end:
            raise DataContractError(f"Qlib calendar does not reach the mining end {window.test_end}")
        first_day = calendar[0]
        if first_day.date() > window.train_start:
            raise DataContractError(f"Qlib calendar starts {first_day.date()}, after train_start {window.train_start}")
        # Enough history to warm up rolling windows; earlier years only slow RD-Agent down.
        start = max(first_day, pd.Timestamp(min(window.train_start, IC_START) - timedelta(days=WARMUP_DAYS)))

        # Every stock that was a point-in-time member at any time up to the mining end, with its history from the
        # warm-up on so rolling windows are filled. Rows after the mining end are never written.
        members = D.list_instruments(
            D.instruments(market=self.universe),
            start_time=start,
            end_time=window.test_end.isoformat(),
            freq="day",
            as_list=True,
        )
        if not members:
            raise DataContractError(f"No {self.universe} members before {window.test_end}")
        members = sorted(members)
        features = self._features(D, members, start, window.test_end)
        full = {"daily_pv": features[list(PV_FIELDS)]}
        extra_rows, extra_readme = [], ""
        if self.canonical_root is not None:
            minute_daily = self._minute_daily(members, window.test_end)
            full[MINUTE_DAILY_FILE] = minute_daily
            first = minute_daily.index.get_level_values("datetime").min()
            extra_rows.append(f'| "{MINUTE_DAILY_FILE}.h5" | Daily statistics of each stock\'s one-minute bars. |')
            extra_readme += MINUTE_DAILY_README.format(start=f"{first:%Y-%m-%d}", fields=_minute_field_lines())
        if self.intraday_minutes:
            bars = self._intraday(members, start.date(), window.test_end, features["$factor"])
            full[INTRADAY_FILE] = bars
            from rquant.data.minutes import bar_end_times

            first = bars.index.get_level_values("datetime").min()
            extra_rows.append(f'| "{INTRADAY_FILE}.h5" | Adjusted intraday {self.intraday_minutes}-minute bars. |')
            extra_readme += INTRADAY_README.format(
                minutes=self.intraday_minutes,
                file=INTRADAY_FILE,
                start=f"{first:%Y-%m-%d}",
                ends=", ".join(bar_end_times(self.intraday_minutes)),
            )

        if self.alt_data:
            from rquant.data.alt_daily import ALT_NAMES, load_alt_daily

            assert self.alt_root is not None
            days = [day.date() for day in calendar]
            for name in self.alt_data:
                frame = load_alt_daily(self.alt_root, ALT_NAMES[name], members, start.date(), window.test_end, days)
                full[name] = frame
                first = frame.index.get_level_values("datetime").min()
                extra_rows.append(f'| "{name}.h5" | {ALT_DESCRIPTIONS[name]} |')
                extra_readme += ALT_README[name].format(start=f"{first:%Y-%m-%d}")

        # Debug data: the last two years of an even spread of members (both exchanges, not just the first codes).
        debug_start = pd.Timestamp(date(window.test_end.year - 1, 1, 1))
        recent = sorted(
            D.list_instruments(
                D.instruments(market=self.universe),
                start_time=debug_start,
                end_time=window.test_end.isoformat(),
                freq="day",
                as_list=True,
            )
        )
        step = max(1, len(recent) // debug_instruments)
        debug_members = recent[::step][:debug_instruments]
        debug = {name: _debug_rows(frame, debug_start, debug_members) for name, frame in full.items()}

        mining_days = [day for day in calendar if window.train_start <= day.date() <= window.test_end]
        sample_days = mining_days[:: max(1, len(mining_days) // reference_dates)]
        reference, reference_manifest = self._reference(sample_days)

        if self.output_root.exists():
            shutil.rmtree(self.output_root)
        self.output_root.mkdir(parents=True)
        summaries: dict[str, dict[str, Any]] = {"full": {}, "debug": {}}
        for folder, key, frames in (("factor_source_data", "full", full), ("factor_source_data_debug", "debug", debug)):
            (self.output_root / folder).mkdir(parents=True)
            for name, frame in frames.items():
                path = self.output_root / folder / f"{name}.parquet"
                frame.to_parquet(path)
                summaries[key][name] = _summary(frame, path)
        # RD-Agent reads this file on Linux; Windows line endings would leave a CR at the end of every value.
        (self.output_root / "rdagent.env").write_text(env_template(window), encoding="utf-8", newline="\n")
        baseline_summary = None
        if self.baseline_set is not None:
            baseline, baseline_summary = self._baseline(window)
            baseline_path = self.output_root / BASELINE_FILE
            baseline.to_parquet(baseline_path)
            baseline_summary.update(_summary(baseline, baseline_path))
            del baseline
        readme = DATA_README.format(
            universe=UNIVERSE_DESCRIPTIONS.get(self.universe, self.universe),
            extra_rows="".join(row + "\n" for row in extra_rows),
        )
        readme += extra_readme
        if baseline_summary is not None:
            set_name = REFERENCE_SET_NAMES.get(self.baseline_set, self.baseline_set)
            readme += JUDGING_README.format(count=baseline_summary["factors"], baseline=set_name)
        else:
            readme += JUDGING_README.format(count=20, baseline="RD-Agent's Alpha158 baseline")
        reference_summary = None
        if reference is not None:
            reference_path = self.output_root / "reference_factors.parquet"
            reference.to_parquet(reference_path)
            libraries = ", ".join(REFERENCE_SET_NAMES.get(name, name) for name in self.reference_sets)
            readme += NOVELTY_README.format(count=reference.shape[1], libraries=libraries)
            reference_summary = {**_summary(reference, reference_path), "sets": reference_manifest}
        (self.output_root / "README.md").write_text(readme, encoding="utf-8", newline="\n")
        shutil.copyfile(SETUP_SCRIPT, self.output_root / SETUP_SCRIPT.name)
        shutil.copyfile(NOVELTY_MODULE, self.output_root / NOVELTY_MODULE.name)

        with qlib_manifest.open("r", encoding="utf-8") as handle:
            qlib_fingerprint = json.load(handle).get("fingerprint")
        manifest: dict[str, Any] = {
            "status": "complete",
            "rdagent_version": RDAGENT_VERSION,
            "universe": self.universe,
            "window": {name: value.isoformat() for name, value in asdict(window).items()},
            "qlib_fingerprint": qlib_fingerprint,
            "fields": list(PV_FIELDS),
            "intraday_minutes": self.intraday_minutes,
            "alt_data": list(self.alt_data),
            "files": sorted(full),
            "full": summaries["full"]["daily_pv"],
            "debug": summaries["debug"]["daily_pv"],
            "data": summaries,
            "reference": reference_summary,
            "baseline": baseline_summary,
        }
        manifest["fingerprint"] = stable_hash(manifest)
        atomic_write_json(self.output_root / "manifest.json", manifest)
        return manifest

    def _minute_daily(self, members: list[str], end: date) -> Any:
        """``minute_daily`` statistics of ``members`` up to ``end`` with RD-Agent's index and ``$`` column names."""
        import pandas as pd

        from rquant.data.minutes import MINUTE_DAILY_DIR, MINUTE_DAILY_NAMES, load_minute_daily_manifest

        assert self.canonical_root is not None
        manifest = load_minute_daily_manifest(self.canonical_root)
        root = self.canonical_root / MINUTE_DAILY_DIR
        wanted = set(members)
        parts = []
        for month, item in sorted(manifest["months"].items()):
            if month > f"{end:%Y%m}" or "sha256" not in item:
                continue
            path = root / f"month={month}" / "data.parquet"
            if sha256_file(path) != item["sha256"]:
                raise DataContractError(f"Minute statistics file differs from its manifest: {path}")
            frame = pd.read_parquet(path)
            parts.append(frame[frame["instrument"].isin(wanted)])
        if not parts:
            raise DataContractError(f"No minute statistics before {end}")
        frame = pd.concat(parts, ignore_index=True)
        frame["datetime"] = pd.to_datetime(frame["datetime"])
        frame = frame[frame["datetime"] <= pd.Timestamp(end)]
        frame = frame.set_index(["datetime", "instrument"]).sort_index()[list(MINUTE_DAILY_NAMES)]
        frame.columns = [f"${name}" for name in MINUTE_DAILY_NAMES]
        return frame.astype("float32")

    def _intraday(self, members: list[str], start: date, end: date, factor: Any) -> Any:
        """Intraday bars adjusted like daily_pv: prices times the day's adjustment factor, volume divided by it."""
        import numpy as np
        import pandas as pd

        from rquant.data.minutes import load_intraday_bars

        assert self.raw_root is not None
        bars = load_intraday_bars(
            self.raw_root, members, start, end, minutes=self.intraday_minutes, workers=self.workers
        )
        days = pd.to_datetime(bars["datetime"]).dt.normalize()
        lookup = pd.MultiIndex.from_arrays([days, bars["instrument"]])
        adjustment = factor.reindex(lookup).to_numpy(dtype=np.float64)
        for column in ("open", "high", "low", "close"):
            bars[column] = bars[column].to_numpy(dtype=np.float64) * adjustment
        bars["volume"] = bars["volume"].to_numpy(dtype=np.float64) / adjustment
        # Bars of days without a daily bar (suspension prints, data gaps) have no adjustment and are dropped.
        bars = bars[np.isfinite(adjustment)]
        bars = bars.set_index(["datetime", "instrument"]).sort_index()
        bars.columns = [f"${name}" for name in bars.columns]
        return bars[["$open", "$high", "$low", "$close", "$volume", "$amount"]].astype("float32")

    def _reference(self, days: list[Any]) -> tuple[Any, dict[str, Any]]:
        """Values of RQuant's built factor sets on the sampled days, with columns named ``<set>.<factor>``."""
        if not self.reference_sets:
            return None, {}
        import pandas as pd

        assert self.factor_root is not None
        wanted = pd.DatetimeIndex(days)
        frames, sets = [], {}
        for name in self.reference_sets:
            root = self.factor_root / name
            manifest_path = root / "manifest.json"
            if not manifest_path.exists():
                raise DataContractError(f"Factor set {name} is not built ({manifest_path}); run `rquant factors build`")
            with manifest_path.open("r", encoding="utf-8") as handle:
                manifest = json.load(handle)
            if manifest.get("status") != "complete":
                raise DataContractError(f"Factor set {name} is incomplete: {manifest_path}")
            parts = []
            for year in sorted(set(wanted.year)):
                partition = root / f"year={year}" / "factors.parquet"
                if not partition.exists():
                    continue
                # Main-board years hold hundreds of columns for ~3,000 stocks; read only the sampled days.
                frame = pd.read_parquet(partition, filters=[("datetime", "in", list(wanted[wanted.year == year]))])
                parts.append(frame[pd.to_datetime(frame["datetime"]).isin(wanted)])
            if not parts:
                raise DataContractError(f"Factor set {name} has no rows in the mining period")
            frame = pd.concat(parts, ignore_index=True)
            frame["datetime"] = pd.to_datetime(frame["datetime"])
            frame = frame.set_index(["datetime", "instrument"]).sort_index().astype("float32")
            # A handful of extreme values overflow float32; ranks only need finite values.
            frame = frame.replace([float("inf"), float("-inf")], float("nan"))
            # Name columns by the library's own factor names (STD5, alpha012) so rejections read well to the LLM.
            source_names = {spec.canonical_name: spec.source_name for spec in get_catalog().select(name)}
            frame.columns = [f"{name}.{source_names.get(column, column)}" for column in frame.columns]
            frames.append(frame)
            sets[name] = {"fingerprint": manifest.get("fingerprint"), "factors": int(frame.shape[1])}
        return pd.concat(frames, axis=1).sort_index(), sets

    def _baseline(self, window: MiningWindow) -> tuple[Any, dict[str, Any]]:
        """The ``baseline_set`` store from ``train_start`` to the mining end, as RD-Agent's static baseline features.

        Qlib's static loader takes a frame indexed by (datetime, instrument) with ("feature", name) columns. Values are
        float32; infinite values and values beyond float32's range are missing.
        """
        import numpy as np
        import pandas as pd

        assert self.factor_root is not None and self.baseline_set is not None
        name = self.baseline_set
        root = self.factor_root / name
        manifest_path = root / "manifest.json"
        if not manifest_path.exists():
            raise DataContractError(f"Factor set {name} is not built ({manifest_path}); run `rquant factors build`")
        with manifest_path.open("r", encoding="utf-8") as handle:
            manifest = json.load(handle)
        if manifest.get("status") != "complete":
            raise DataContractError(f"Factor set {name} is incomplete: {manifest_path}")
        start, end = pd.Timestamp(window.train_start), pd.Timestamp(window.test_end)
        parts = []
        for year in range(start.year, end.year + 1):
            partition = root / f"year={year}" / "factors.parquet"
            if not partition.exists():
                continue
            frame = pd.read_parquet(partition)
            frame["datetime"] = pd.to_datetime(frame["datetime"])
            frame = frame[(frame["datetime"] >= start) & (frame["datetime"] <= end)]
            # Reading a hive partition can add its directory key as a column.
            columns = [column for column in frame.columns if column not in ("datetime", "instrument", "year")]
            values = frame[columns].to_numpy(dtype=np.float64)
            values[~np.isfinite(values) | (np.abs(values) > 3e38)] = np.nan
            index = pd.MultiIndex.from_arrays(
                [frame["datetime"].to_numpy(), frame["instrument"].to_numpy()], names=["datetime", "instrument"]
            )
            parts.append(pd.DataFrame(values.astype(np.float32), index=index, columns=columns))
            del frame, values
        if not parts:
            raise DataContractError(f"Factor set {name} has no rows in the mining period")
        baseline = pd.concat(parts).sort_index()
        baseline.columns = pd.MultiIndex.from_tuples([("feature", f"{name}.{column}") for column in baseline.columns])
        return baseline, {"set": name, "file": BASELINE_FILE, "fingerprint": manifest.get("fingerprint"),
                          "factors": int(baseline.shape[1])}

    @staticmethod
    def _features(D: Any, instruments: list[str], start: Any, end: date) -> Any:
        fields = [*PV_FIELDS, "$factor"]
        frame = D.features(instruments, fields, start_time=start, end_time=end.isoformat(), freq="day")
        # RD-Agent factor code expects <datetime, instrument>, the reverse of D.features.
        frame = frame.swaplevel().sort_index()
        frame.index = frame.index.set_names(["datetime", "instrument"])
        return frame[fields].astype("float32")


def _debug_rows(frame: Any, start: Any, members: list[str]) -> Any:
    dates = frame.index.get_level_values("datetime")
    return frame[(dates >= start) & frame.index.get_level_values("instrument").isin(members)]


def _minute_field_lines() -> str:
    from rquant.data.minutes import MINUTE_DAILY_FIELDS

    return "\n".join(f"${name}: {definition}." for name, definition in MINUTE_DAILY_FIELDS)


def _summary(frame: Any, path: Path) -> dict[str, Any]:
    dates = frame.index.get_level_values("datetime")
    return {
        "rows": int(len(frame)),
        "instruments": int(frame.index.get_level_values("instrument").nunique()),
        "start": str(dates.min().date()) if len(frame) else None,
        "end": str(dates.max().date()) if len(frame) else None,
        "sha256": sha256_file(path),
    }
