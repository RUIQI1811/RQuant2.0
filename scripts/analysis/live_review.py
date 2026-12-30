"""Check the live strategy's daily report and compare the live account with the backtest's rules (docs/live-review.md).

Usage (project root, rquant environment):

    python scripts/analysis/live_review.py daily MAIL_OR_LOG.txt --out runs/live/reports
    python scripts/analysis/live_review.py score --start 2026-12-01 --end 2026-12-31 --out runs/live/scores.parquet
    python scripts/analysis/live_review.py weekly --reports runs/live/reports --scores runs/live/scores.parquet \
        --history runs/walk-forward/poolsize-pool1-gru_paper-1000/predictions.parquet --out runs/live/weekly/20261231

``daily`` needs no market data: it reads the report block of a mail (or of a pasted PTrade log), saves the report and
prints what is off; it exits with 2 when something needs the user. ``score`` scores the main board with the exported
models the live file carries (GRU and jq240 + paper_alpha LightGBM seeds, half each), from Tushare's data.
``weekly`` runs a shadow book over the reported days: it starts from the account's own holdings and cash, and trades
every day by the backtest's rules (``trading/qmt/runtime/paper.py``, checked against Qlib) on RQuant's own scores at the
open. The live return minus the shadow's is then split into the dealt price,
orders that did not fill, fees, and different holdings (sizing, cash, and scores that differ).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import minute_gru  # noqa: E402
from rule_strategies import _pivot, load_panels  # noqa: E402

from rquant.live_review import (  # noqa: E402
    COMMISSION,
    MINIMUM_COMMISSION,
    STAMP_TAX,
    daily_issues,
    execution_gap,
    parse_reports,
    qlib_code,
)
from rquant.workflow.rule_strategies import RuleParams, microcap_score, top_n, tradable_base  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
QUOTE_COLUMNS = ("instrument", "datetime", "raw_open", "raw_close", "raw_pre_close", "open", "close", "factor",
                 "limit_buy", "limit_sell")
MODELS = Path("runs") / "live" / "models"  # under --root: the exported GRU is too large for git
FLOW_SHARE = 0.005  # cash that moves by more than this share of the account without a trade is a deposit or withdrawal
STALE_DAYS = 30  # how long a holding may have been suspended
IC_DAYS = 20
IC_ALARM = 0.10  # the 20-day mean Rank IC is weak below this quantile of its own history


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    daily = commands.add_parser("daily")
    daily.add_argument("text", type=Path)
    daily.add_argument("--out", type=Path, help="folder for the decoded reports")
    score = commands.add_parser("score")
    score.add_argument("--start", required=True)
    score.add_argument("--end", required=True)
    score.add_argument("--year", type=int, default=2026, help="prediction year of the models in the live file")
    score.add_argument("--models", type=Path, help="folder of the exported models (default <root>/runs/live/models)")
    weekly = commands.add_parser("weekly")
    weekly.add_argument("--reports", type=Path, required=True)
    weekly.add_argument("--scores", type=Path, required=True, help="datetime, instrument, score of the main board")
    weekly.add_argument("--history", type=Path, help="past scores inside the pool, for the usual range of the Rank IC")
    for command in (score, weekly):
        command.add_argument("--root", type=Path, default=Path("."))
        command.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    return {"daily": _daily, "score": _score, "weekly": _weekly}[args.command](args)


def _daily(args: argparse.Namespace) -> int:
    reports = parse_reports(args.text.read_text(encoding="utf-8"))
    if not reports:
        print("没有找到日报")
        return 2
    alert = False
    for report in reports:
        if args.out:
            args.out.mkdir(parents=True, exist_ok=True)
            path = args.out / f"{report['day']}-{report['kind']}.json"
            path.write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")
        issues = daily_issues(report)
        print(f"{report['day']} {report['kind']}：" + ("正常" if not issues else ""))
        for level, text in issues:
            alert |= level == "alert"
            print(f"- [{'要处理' if level == 'alert' else '记录'}] {text}")
    return 2 if alert else 0


def _module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def live_scores(core: dict[str, Any], paper: dict[str, Any], gru: dict[str, Any], panel: pd.DataFrame,
                rows: pd.DataFrame, features: np.ndarray) -> pd.DataFrame:
    """The live blend of every day: ``panel`` holds the paper model's features by (datetime, instrument), ``rows`` and
    ``features`` the stocks with minute bars. ``core`` is the live file's code (``build_microcap_paper.runtime``)."""
    frames = []
    days = rows["datetime"].to_numpy()
    for day, block in panel.groupby(level="datetime"):
        today = days == np.datetime64(day)
        if not today.any():
            raise SystemExit(f"No five-minute bars on {day:%Y-%m-%d}: run minute_gru.py build")
        codes = block.index.get_level_values("instrument").astype(str)
        union = pd.Series(core["paper_seed_mean"](paper, block.to_numpy()), index=codes)
        minute = pd.Series(core["gru_scores"](gru, features[today], log=lambda *_: None),
                           index=rows.loc[today, "instrument"].astype(str).to_numpy())
        blended = core["gru_blend"](minute, union)
        frames.append(pd.DataFrame({"datetime": day, "instrument": blended.index, "score": blended.to_numpy()}))
    return pd.concat(frames, ignore_index=True)


def _score(args: argparse.Namespace) -> int:
    build = _module("build_microcap_paper", ROOT / "trading" / "ptrade" / "build_microcap_paper.py")
    export = _module("export_model", ROOT / "trading" / "qmt" / "export_model.py")
    folder = args.models or args.root / MODELS
    paper, gru = (json.loads((folder / f"{name}_{args.year}.json").read_text(encoding="utf-8"))
                  for name in ("lgb_paper", "gru_minute"))
    store = args.root / "data" / "factors-main" / "jq240_paper_alpha"
    panel = export.load_panel(store, args.start, args.end, paper["features"])
    wanted = panel.index.to_frame(index=False)[["datetime", "instrument"]].astype({"instrument": str})
    rows, features = minute_gru.row_features(args.root, wanted, pd.Timestamp(args.start), pd.Timestamp(args.end))
    scores = live_scores(build.runtime(), paper, gru, panel, rows, features)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    scores.to_parquet(args.out, index=False)
    first, last = scores["datetime"].min(), scores["datetime"].max()
    print(f"{args.out}: {len(scores)} rows, {first:%Y-%m-%d} to {last:%Y-%m-%d}")
    return 0


def load_quotes(canonical_root: Path, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Bars of every stock between ``start`` and ``end``, indexed by (datetime, instrument)."""
    frames = []
    for year in range(start.year, end.year + 1):
        path = canonical_root / "bars" / f"year={year}" / "bars.parquet"
        frame = pd.read_parquet(path, columns=list(QUOTE_COLUMNS))
        frame["datetime"] = pd.to_datetime(frame["datetime"])
        frames.append(frame[(frame["datetime"] >= start) & (frame["datetime"] <= end)])
    return pd.concat(frames, ignore_index=True).set_index(["datetime", "instrument"]).sort_index()


def paper_module() -> Any:
    """The live strategy's paper book with the account's commission."""
    paper = _module("paper", ROOT / "trading" / "qmt" / "runtime" / "paper.py")
    paper.COMMISSION, paper.MIN_COMMISSION, paper.STAMP_TAX = COMMISSION, MINIMUM_COMMISSION, STAMP_TAX
    return paper


def shadow_book(paper: Any, state: dict[str, Any], before: pd.DataFrame) -> Any:
    """A book of the account's shares and cash, valued at the previous close (``before``: each stock's last bar)."""
    shares = {qlib_code(code): count for code, count in state["positions"].items()}
    missing = sorted(set(shares) - set(before.index))
    if missing:
        raise ValueError(f"No bar in the {STALE_DAYS} days before for {missing}")
    return paper.Book(
        state["cash"],
        {code: count / before.at[code, "factor"] for code, count in shares.items()},
        {code: before.at[code, "close"] for code in shares},
        dict.fromkeys(shares, 1),
    )


def shadow_day(
    paper: Any, book: Any, scores: pd.Series, bars: pd.DataFrame, report: dict[str, Any]
) -> dict[str, float]:
    """Trade ``book`` for one day by the backtest's rules; its return and costs."""
    began = book.value()
    codes = sorted(set(scores.index) | set(book.amount))
    table = bars.reindex(codes)
    day = paper.Day(
        None, table["open"].to_dict(), table["close"].to_dict(), table["factor"].to_dict(),
        table["limit_buy"].eq(True).to_dict(), table["limit_sell"].eq(True).to_dict(),
    )
    fills = paper.trade_day(scores, book, day, report["topk"], report["n_drop"])
    return {"return": book.value() / began - 1.0, "fees": sum(fill["cost"] for fill in fills) / began,
            "cash": book.cash / book.value()}


def live_day(report: dict[str, Any], previous: dict[str, Any] | None, bars: pd.DataFrame) -> dict[str, float]:
    """The account's return of the day without deposits, and the parts that dealing explains, as shares of it."""
    start, close = report["start"], report["close"]
    base = previous["close"]["total"] if previous else start["total"]
    overnight = start["cash"] - previous["close"]["cash"] if previous else 0.0
    sides = {code: side for side, code, _, _ in report["orders"]}
    traded = sum(value if sides.get(code) == "sell" else -value for code, _, value in report["fills"])
    intraday = close["cash"] - start["cash"] - traded
    flow = sum(move for move in (overnight, intraday) if abs(move) > FLOW_SHARE * base)
    parts = execution_gap(report, bars)
    return {
        "return": (close["total"] - base - flow) / base, "flow": flow, "cash": close["cash"] / close["total"],
        **{name: value / base for name, value in parts.items()},
    }


def compare_days(reports: list[dict[str, Any]], scores: pd.DataFrame, quotes: pd.DataFrame) -> pd.DataFrame:
    """One row per reported day: live and shadow returns, and the gap's parts. ``scores``: day x stock, NaN outside the
    pool; ``quotes``: ``load_quotes`` from at least one session before the first report."""
    paper = paper_module()
    sessions = quotes.index.get_level_values("datetime").unique().sort_values()
    rows, book, previous, last = [], None, None, None
    for report in reports:
        day = pd.Timestamp(report["day"])
        at = sessions.get_indexer([day])[0]
        if at < 1:
            raise ValueError(f"No bars for {day:%Y-%m-%d} and the session before it")
        if report["start"] is None or report["close"] is None:
            book = previous = None  # start afresh from the next complete report
            continue
        if last is not None and at != last + 1:
            book = previous = None
        bars, signal = quotes.loc[day], sessions[at - 1]
        if signal not in scores.index:
            raise ValueError(f"No scores for {signal:%Y-%m-%d}")
        today = scores.loc[signal].dropna()
        live = live_day(report, previous, bars)
        if live["flow"]:
            book = None  # the shadow must hold the same money
        if book is None:
            # A suspended holding has no bar on the day before, so take each stock's last one.
            recent = quotes.loc[signal - pd.Timedelta(days=STALE_DAYS) : signal]
            book = shadow_book(paper, report["start"], recent.groupby(level="instrument").last())
        shadow = shadow_day(paper, book, today, bars, report)
        held = {qlib_code(code) for code in report["close"]["positions"]}
        gap = live["return"] - shadow["return"]
        fees = shadow["fees"] - live["fees"]
        rows.append({
            "day": day, "live": live["return"], "shadow": shadow["return"], "gap": gap, "price": live["price"],
            "unfilled": live["unfilled"], "fees": fees, "holdings": gap - live["price"] - live["unfilled"] - fees,
            "live_cash": live["cash"], "shadow_cash": shadow["cash"], "flow": live["flow"],
            "held_in_common": len(held & set(book.amount)) / max(len(held), 1),
            "orders": len(report["orders"]), "fills": len(report["fills"]),
        })
        previous, last = report, at
    return pd.DataFrame(rows)


def plan_overlap(reports: list[dict[str, Any]], scores: pd.DataFrame, paper: Any) -> pd.Series:
    """Share of the live plan's top stocks that RQuant's own scores of the same day also put on top."""
    found = {}
    for report in reports:
        day = pd.Timestamp(report["plan"]["date"]) if report["plan"] else None
        if day in scores.index:
            ours = {qlib_code(code) for code in report["plan"]["top"]}
            theirs = set(paper.ranked(scores.loc[day].dropna())[: len(ours)])
            found[day] = len(ours & theirs) / max(len(ours), 1)
    return pd.Series(found, dtype=float)


def rank_ic(scores: pd.DataFrame, open_: pd.DataFrame) -> pd.Series:
    """Daily Rank IC of ``scores`` with the return from the next open to the one after it (the training label)."""
    label = open_.shift(-2) / open_.shift(-1) - 1.0
    label = label.reindex(index=scores.index, columns=scores.columns)
    both = scores.notna() & label.notna()
    ranked, labels = scores.where(both).rank(axis=1), label.where(both).rank(axis=1)
    return ranked.corrwith(labels, axis=1).where(both.sum(axis=1) >= 30).dropna()


def write_summary(days: pd.DataFrame, overlap: pd.Series, ic: dict[str, float] | None) -> str:
    """The comparison in Chinese: this week (the last five reported days) and everything reported so far."""
    lines = ["# 实盘和回测的差距", ""]
    lines += ["影子账户从实盘自己的持仓和现金出发，每天按回测规则、用 RQuant 自己的分数、按开盘价成交。", "",
              "| 时间段 | 天数 | 实盘 | 影子回测 | 差距 | 成交价 | 没成交 | 费用 | 持仓不同 |", "|" + " --- |" * 9]
    names = ("live", "shadow", "gap", "price", "unfilled", "fees", "holdings")
    for label, part in (("最近 5 天", days.tail(5)), ("全部", days)):
        sums = part[list(names)].sum()  # daily returns added up, so the parts add up to the gap
        lines.append(f"| {label} | {len(part)} | " + " | ".join(f"{sums[name]:+.2%}" for name in names) + " |")
    week = days.tail(5)
    parts = {"成交价": week["price"].sum(), "没买到或没卖掉": week["unfilled"].sum(), "费用": week["fees"].sum(),
             "持仓不同（下单规模、现金或分数）": week["holdings"].sum()}
    largest = max(parts, key=lambda name: abs(parts[name]))
    lines += ["", f"- 最近 5 天差距最大的一项：{largest}，{parts[largest]:+.2%}。"]
    lines.append(f"- 持仓重合 {week['held_in_common'].mean():.0%}，现金占比 实盘 {week['live_cash'].mean():.0%}、"
                 f"影子 {week['shadow_cash'].mean():.0%}。")
    if len(overlap):
        lines.append(f"- PTrade 计划的前几名和 RQuant 自己算的重合 {overlap.tail(5).mean():.0%}"
                     "（低于 76% 说明两边数据或分数对不上）。")
    if ic:
        weak = ic["quantile"] < IC_ALARM
        lines.append(f"- 池内 Rank IC 最近 {IC_DAYS} 天平均 {ic['recent']:+.3f}，2022 年以后平均 {ic['mean']:+.3f}，"
                     f"处在历史的第 {ic['quantile']:.0%} 分位"
                     + ("：**模型最近明显偏弱**。" if weak else "，在正常范围内。"))
    if len(days) > 1 and days["gap"].std(ddof=1) > 0:
        t = days["gap"].mean() / (days["gap"].std(ddof=1) / np.sqrt(len(days)))
        lines.append(f"- 全部 {len(days)} 天的日差距 t 值 {t:.1f}"
                     + ("，还在噪声内。" if abs(t) < 2 else "，不是噪声。"))
    if days["flow"].ne(0).any():
        lines.append(f"- 有 {int(days['flow'].ne(0).sum())} 天存取过现金，已从收益里去掉，影子账户从那天重新对齐。")
    return "\n".join(lines) + "\n"


def ic_position(recent: pd.Series, history: pd.Series) -> dict[str, float] | None:
    """Where the latest ``IC_DAYS``-day mean Rank IC stands among all such means of ``history``."""
    past = history.rolling(IC_DAYS).mean().dropna()
    if len(recent) < IC_DAYS or past.empty:
        return None
    value = float(recent.tail(IC_DAYS).mean())
    return {"recent": value, "mean": float(history.mean()), "quantile": float((past < value).mean())}


def pool_scores(root: Path, frame: pd.DataFrame, pool: int, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """``frame``'s scores inside each day's ``pool`` smallest tradable stocks, as the backtest picks them."""
    params = RuleParams()
    panels = load_panels(root / "data" / "canonical", start - pd.DateOffset(days=90), end)
    base = tradable_base(panels["member"], panels["raw_close"], panels["amount"], params)
    model = _pivot(frame, "score", base.index, base.columns)
    inside = top_n(microcap_score(base, panels["total_mv"]), pool)
    return model.where(inside).loc[start:end].dropna(how="all")


def _weekly(args: argparse.Namespace) -> int:
    reports = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(args.reports.glob("*-daily.json"))]
    if not reports:
        raise SystemExit(f"No daily reports in {args.reports}")
    if any(state is not None and "positions" not in state for report in reports
           for state in (report["start"], report["close"])):
        raise SystemExit("The reports carry no positions: set \"positions\": true in PTrade's rq_mail.json")
    pools = {report["pool"] for report in reports}
    if len(pools) != 1:
        raise SystemExit(f"The reports mix strategies with pools of {sorted(pools)} stocks; compare them apart")
    first, last = pd.Timestamp(reports[0]["day"]), pd.Timestamp(reports[-1]["day"])
    frame = pd.read_parquet(args.scores)
    frame["datetime"] = pd.to_datetime(frame["datetime"])
    canonical = args.root / "data" / "canonical"
    history = None
    if args.history:
        history = pd.read_parquet(args.history)
        history["datetime"] = pd.to_datetime(history["datetime"])
        history = history[history["datetime"] >= pd.Timestamp("2022-01-01")]
    scores = pool_scores(args.root, frame, pools.pop(), min(frame["datetime"].min(), first), last)
    start = first - pd.Timedelta(days=STALE_DAYS + 10) if history is None else pd.Timestamp("2022-01-01")
    quotes = load_quotes(canonical, start, last)
    days = compare_days(reports, scores, quotes)
    if days.empty:
        raise SystemExit("No reported day has the account at the auction and at the close")
    ic = None
    if history is not None:
        opened = quotes["open"].unstack("instrument")
        past = history.pivot(index="datetime", columns="instrument", values="score")
        ic = ic_position(rank_ic(scores, opened), rank_ic(past, opened))
    text = write_summary(days, plan_overlap(reports, scores, paper_module()), ic)
    args.out.mkdir(parents=True, exist_ok=True)
    days.to_csv(args.out / "days.csv", index=False)
    (args.out / "summary.md").write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
