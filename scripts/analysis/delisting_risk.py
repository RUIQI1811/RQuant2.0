"""Does not buying stocks close to a financial delisting avoid ST names without costing return?

The rule is fixed in ``docs/auto-research-week.md``. A stock is risky from the day its latest annual report is out when

- the lower of its net profit and its net profit without one-off items is negative and its revenue is below 300 million
  CNY, or
- its net assets are negative.

Risky stocks are not bought; a holding that becomes risky is ranked and sold like any other.

Usage (project root, rquant environment):

    python scripts/analysis/delisting_risk.py fetch --root .
    python scripts/analysis/delisting_risk.py run --root . --tag d1 --model poolsize-pool1-gru_paper-1000
    python scripts/analysis/delisting_risk.py compare --root . --tag d1

``fetch`` reads the profit without one-off items (Tushare ``fina_indicator``, which the project's statements lack) of
every main-board stock, about 7,000 requests, and skips the ones it has. ``run`` backtests the model's saved
predictions with and without the rule (200k CNY, square-root impact with Y = 1). ``compare`` writes the verdict to
``runs/rules/delist-<tag>/summary.md``.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from impact_cost import run_backtest  # noqa: E402
from rule_strategies import UNIVERSE, _complete  # noqa: E402

from rquant.data.canonical import ts_code_to_qlib  # noqa: E402
from rquant.data.reference import first_reported  # noqa: E402
from rquant.errors import DataContractError  # noqa: E402
from rquant.universe import on_board  # noqa: E402
from rquant.workflow.rule_strategies import window_metrics  # noqa: E402

ENDPOINT = "fina_indicator"
FIELDS = "ts_code,ann_date,end_date,profit_dedt,update_flag"
# Report periods asked for: the 2018 annual report is the latest one known in January 2020. A window stays well below
# the endpoint's 100 rows a request.
PERIODS = (("20180101", "20211231"), ("20220101", "20261231"))
ROW_LIMIT = 100
MIN_REVENUE = 3e8
START = "2020-01-01"
EVENT_DAYS = 120
MIN_EVENTS = 10
MAX_COST = 0.01
CAPITAL = 200_000
IMPACT = 1.0
VARIANTS = {"base": "不加规则", "rule": "不买有退市风险的"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("fetch", "run", "compare"):
        command = commands.add_parser(name)
        command.add_argument("--root", default=".")
        if name != "fetch":
            command.add_argument("--tag", required=True)
        if name == "run":
            command.add_argument("--model", required=True, help="run whose predictions are already inside the pool")
    args = parser.parse_args()
    {"fetch": _fetch, "run": _run, "compare": _compare}[args.command](args)


def annual_risk(fundamentals: pd.DataFrame, deducted: pd.DataFrame) -> pd.DataFrame:
    """One row per stock and annual report: ``instrument``, ``end_date``, ``known`` (the day it is all out), ``risky``.

    ``fundamentals`` is the reference table of first-reported statements; ``deducted`` has ``profit_dedt`` by
    ``instrument`` and ``end_date`` with the date it was ``available``. A report without it is judged on net profit.
    """
    annual = fundamentals[fundamentals["end_date"].dt.month == 12]
    annual = annual.merge(deducted, on=["instrument", "end_date"], how="left")
    profit = annual[["n_income_attr_p", "profit_dedt"]].min(axis=1)
    risky = (profit.lt(0) & annual["revenue"].lt(MIN_REVENUE)) | annual["total_hldr_eqy_exc_min_int"].lt(0)
    known = annual[["ann_date", "available"]].max(axis=1)
    return annual[["instrument", "end_date"]].assign(known=known, risky=risky)


def no_buy_rows(risk: pd.DataFrame, days: pd.DatetimeIndex) -> pd.DataFrame:
    """The (``datetime``, ``instrument``) rows of ``days`` on which the stock's latest annual report is risky.

    A report counts from the first trading day on or after it came out, whose signal trades at the next open.
    """
    rows = []
    for instrument, reports in risk.sort_values("end_date").groupby("instrument"):
        if not reports["risky"].any():
            continue
        state = np.zeros(len(days), dtype=bool)
        # In report order, so a year published late never replaces a newer one.
        for first, risky in zip(days.searchsorted(reports["known"]), reports["risky"], strict=True):
            state[first:] = risky
        rows.append(pd.DataFrame({"datetime": days[state], "instrument": instrument}))
    if not rows:
        return pd.DataFrame({"datetime": pd.DatetimeIndex([]), "instrument": pd.Series([], dtype=str)})
    return pd.concat(rows, ignore_index=True)


def trouble_dates(bars: pd.DataFrame, delisted: pd.Series) -> pd.DataFrame:
    """The days a stock became ST (or got a delisting name) or left the market: ``instrument``, ``datetime``.

    ``bars`` has ``instrument``, ``datetime`` and ``is_st``; ``delisted`` maps instruments to their delisting date.
    """
    bars = bars.sort_values(["instrument", "datetime"])
    st = bars["is_st"].fillna(False).astype(bool)
    before = st.groupby(bars["instrument"]).shift(1, fill_value=False)
    starts = bars.loc[st & ~before, ["instrument", "datetime"]]
    left = delisted.dropna().rename("datetime").rename_axis("instrument").reset_index()
    return pd.concat([starts, left[["instrument", "datetime"]]], ignore_index=True)


def troubled_buys(trades: pd.DataFrame, trouble: pd.DataFrame, days: pd.DatetimeIndex) -> pd.DataFrame:
    """The buys of ``trades`` whose stock got into trouble within ``EVENT_DAYS`` trading days."""
    buys = trades.loc[trades["direction"] == "buy", ["datetime", "instrument"]].reset_index(drop=True)
    bought = days.get_indexer(pd.to_datetime(buys["datetime"]))
    when = {key: days.searchsorted(rows) for key, rows in trouble.groupby("instrument")["datetime"]}
    hit = [
        any(day <= event <= day + EVENT_DAYS for event in when.get(code, ()))
        for code, day in zip(buys["instrument"], bought, strict=True)
    ]
    return buys[pd.Series(hit, dtype=bool)]


def verdict(events: dict[str, int], annual: dict[str, float]) -> str:
    if events["base"] < MIN_EVENTS:
        return "样本太少，看不出来"
    fewer = events["rule"] <= events["base"] / 2
    cheap = annual["rule"] >= annual["base"] - MAX_COST
    return "两条都满足，建议加" if fewer and cheap else "没通过，不加"


def _fetch(args: argparse.Namespace) -> None:
    from rquant.data.collector import TushareCollector

    root = Path(args.root).resolve()
    stocks = pd.read_parquet(root / "data" / "canonical" / "reference" / "stock_basic.parquet")
    codes = sorted(stocks["ts_code"].astype(str).unique())
    codes = [code for code in codes if on_board(pd.Series([ts_code_to_qlib(code)]), UNIVERSE).item()]
    collector = TushareCollector(root / "data" / "raw")
    for position, code in enumerate(codes, 1):
        for first, last in PERIODS:
            query = {"ts_code": code, "start_date": first, "end_date": last, "fields": FIELDS}
            artifact = collector.fetch_partition(ENDPOINT, query, f"ts_code={code}/periods={first}-{last}")
            if (artifact.fetched_rows or artifact.rows) >= ROW_LIMIT:
                raise DataContractError(f"{code} {first}-{last} fills a whole page; the response may be cut off")
        if position % 200 == 0 or position == len(codes):
            print(f"{position}/{len(codes)}", flush=True)


def _deducted(root: Path) -> pd.DataFrame:
    paths = sorted((root / "data" / "raw" / ENDPOINT).glob("ts_code=*/periods=*/data.parquet"))
    frames = [frame for frame in map(pd.read_parquet, paths) if len(frame)]
    if not frames:
        raise DataContractError("No fina_indicator rows; run the fetch command first")
    frame = first_reported(pd.concat(frames, ignore_index=True), ["profit_dedt"], pd, np)
    return pd.DataFrame(
        {
            "instrument": frame["ts_code"].map(ts_code_to_qlib),
            "end_date": pd.to_datetime(frame["end_date"].astype(str), format="%Y%m%d"),
            "available": pd.to_datetime(frame["available"].astype(str), format="%Y%m%d"),
            "profit_dedt": frame["profit_dedt"],
        }
    )


def _target(root: Path, tag: str, variant: str) -> Path:
    return root / "runs" / "walk-forward" / f"delist-{tag}-{variant}"


def _run(args: argparse.Namespace) -> None:
    root = Path(args.root).resolve()
    source = root / "runs" / "walk-forward" / args.model
    out = root / "runs" / "rules" / f"delist-{args.tag}"
    out.mkdir(parents=True, exist_ok=True)
    predictions = pd.read_parquet(source / "predictions.parquet", columns=["datetime", "instrument"])
    predictions["datetime"] = pd.to_datetime(predictions["datetime"])
    fundamentals = pd.read_parquet(root / "data" / "canonical" / "reference" / "fundamentals.parquet")
    risk = annual_risk(fundamentals, _deducted(root))
    no_buy = no_buy_rows(risk, pd.DatetimeIndex(sorted(predictions["datetime"].unique())))
    # Only the pool's rows matter, and their count says how much the rule can change.
    no_buy = no_buy.merge(predictions, on=["datetime", "instrument"])
    no_buy.to_parquet(out / "no_buy.parquet", index=False)
    print(f"池内每天平均 {len(no_buy) / predictions['datetime'].nunique():.1f} 只有风险", flush=True)
    for variant in VARIANTS:
        target = _target(root, args.tag, variant)
        if _complete(target):
            print(f"done already: {target.name}", flush=True)
            continue
        target.mkdir(parents=True, exist_ok=True)
        for file in ("predictions.parquet", "walk_forward.json"):
            shutil.copy2(source / file, target / file)
        run_backtest(root, target, CAPITAL, IMPACT, no_buy=no_buy if variant == "rule" else None)
        print(f"finished: {target.name}", flush=True)


def _compare(args: argparse.Namespace) -> None:
    root = Path(args.root).resolve()
    out = root / "runs" / "rules" / f"delist-{args.tag}"
    canonical = root / "data" / "canonical"
    stocks = pd.read_parquet(canonical / "reference" / "stock_basic.parquet").drop_duplicates("ts_code", keep="last")
    delisted = pd.Series(
        pd.to_datetime(stocks["delist_date"].astype(str), format="%Y%m%d", errors="coerce").to_numpy(),
        index=stocks["ts_code"].map(ts_code_to_qlib),
    )
    trades = {name: pd.read_parquet(_target(root, args.tag, name) / "trades.parquet") for name in VARIANTS}
    first = pd.Timestamp(START).year
    # From the year before, so a stock that is ST throughout does not look newly ST on the first day.
    years = [int(path.name.removeprefix("year=")) for path in (canonical / "bars").glob("year=*")]
    bars = pd.concat(
        [
            pd.read_parquet(canonical / "bars" / f"year={year}" / "bars.parquet",
                            columns=["instrument", "datetime", "is_st"])
            for year in sorted(years)
            if year >= first - 1
        ],
        ignore_index=True,
    )
    bars["datetime"] = pd.to_datetime(bars["datetime"])
    days = pd.DatetimeIndex(sorted(bars["datetime"].unique()))
    trouble = trouble_dates(bars, delisted[delisted <= days[-1]])
    events, annual = {}, {}
    lines = [f"# 不买有退市风险的股票（{args.tag}，2020 年以后，20 万，Y = {IMPACT:g}）", ""]
    lines += [f"| 版本 | 年化 | Sharpe | 最大回撤 | 买入 | 买入后 {EVENT_DAYS} 个交易日内被 ST 或退市 |"]
    lines += ["|" + " --- |" * 6]
    for name, label in VARIANTS.items():
        port = pd.read_parquet(_target(root, args.tag, name) / "portfolio.parquet")
        net = (port["return"] - port["cost"]).astype(float).set_axis(pd.to_datetime(port["datetime"]))
        metrics = window_metrics(net[net.index >= START])
        hits = troubled_buys(trades[name], trouble, days)
        hits.to_csv(out / f"events-{name}.csv", index=False)
        events[name], annual[name] = len(hits), metrics["annual"]
        lines.append(
            f"| {label} | {metrics['annual']:+.1%} | {metrics['sharpe']:.2f} | {metrics['max_drawdown']:.1%} | "
            f"{int((trades[name]['direction'] == 'buy').sum())} | {len(hits)} |"
        )
    result = verdict(events, annual)
    rule = f"标准：次数至少少一半，年化最多低 {MAX_COST:.0%}；不加规则时少于 {MIN_EVENTS} 次就不判。"
    lines += ["", rule, "", result]
    (out / "summary.json").write_text(
        json.dumps({"events": events, "annual": annual, "verdict": result}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
