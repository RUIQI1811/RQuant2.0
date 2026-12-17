"""Backtest the intraday T0 overlay (``rquant.workflow.t0``) on the overnight shares of finished daily backtests.

Usage (from the project root, in the rquant environment, after ``data sync-minutes`` and ``data build-minute-daily``):

    python scripts/analysis/t0_overlay.py --root . --tag t1 \
        --book live200k=rules-r1-microcap_model-live200k \
        --book research1m=rules-r1-microcap_model-top50-drop5 --workers 16

Each ``--book`` is ``label=run_dir`` under ``runs/walk-forward``; the run needs ``positions.parquet`` and
``portfolio.parquet`` (a finished ``report`` or rule-strategy backtest). Minute bars come from ``data/raw`` (the
``stk_mins_index.parquet`` that ``data sync-minutes`` writes), the volatility scale from ``data/canonical/minute_daily``
and the previous close and ST flag from the canonical bars.

``--position-value 20000`` replaces the books' share counts by a fixed position: every stock-day a book holds
overnight is traded as if it held ``lots(20000 / previous close)`` shares, with ``--position-cash`` yuan of cash per
stock for the buy-first trips (0 by default: a fully invested account can only sell first). The overlay's return is
then the net yuan over the fixed positions held that day (``holdings x position value``).

Writes ``runs/t0/<tag>/``: ``trades.parquet`` (every simulated round trip of every book and rule), ``daily.parquet``
(per book, rule, cost schedule and day: the overlay's net yuan and its return on the previous close's account),
``summary.md`` and ``params.json``.
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from rquant.workflow.t0 import (
    COSTS,
    ENTRY_FIRST,
    ENTRY_LAST,
    FORCE_EXIT,
    PARTICIPATION,
    RULES,
    cash_per_holding,
    day_grids,
    limit_prices,
    lots,
    overnight_shares,
    path_metrics,
    price_paths,
    rv_threshold,
    simulate,
    trade_costs,
)
from rquant.workflow.t0_model import DECISION_SLOTS, MODEL_RULES, ModelRule, simulate_model

WINDOWS = {"2020+": ("2020-01-01", "2100-01-01"), "2022+": ("2022-01-01", "2100-01-01")}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default=".")
    parser.add_argument("--tag", required=True)
    parser.add_argument("--book", action="append", required=True, help="label=run_dir under runs/walk-forward")
    parser.add_argument("--start", default="2020-01-01")
    parser.add_argument("--end", default="2100-01-01")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--predictions", help="minute-model forecasts (scripts/analysis/t0_model.py train)")
    parser.add_argument("--only-model", action="store_true", help="skip the VWAP-deviation rules")
    parser.add_argument("--position-value", type=float, help="trade a fixed position of this many yuan per stock")
    parser.add_argument("--position-cash", type=float, default=0.0, help="cash per stock with --position-value")
    args = parser.parse_args()
    rules = [] if args.only_model else [rule.name for rule in RULES]
    if args.predictions:
        rules += [rule.name for rule in MODEL_RULES]
    root = Path(args.root).resolve()
    began = time.time()
    out = root / "runs" / "t0" / args.tag
    out.mkdir(parents=True, exist_ok=True)

    books = {}
    for item in args.book:
        label, run = item.split("=", 1)
        run_dir = root / "runs" / "walk-forward" / run
        positions = pd.read_parquet(run_dir / "positions.parquet")
        portfolio = pd.read_parquet(run_dir / "portfolio.parquet")
        portfolio["datetime"] = pd.to_datetime(portfolio["datetime"])
        held = overnight_shares(positions)
        cash = cash_per_holding(portfolio, positions)
        held["cash_per_holding"] = held["datetime"].map(cash).fillna(0.0)
        window = (held["datetime"] >= pd.Timestamp(args.start)) & (held["datetime"] <= pd.Timestamp(args.end))
        books[label] = {"run": run, "held": held[window].reset_index(drop=True), "portfolio": portfolio}
        print(f"book {label}: {window.sum()} stock-days with overnight shares", flush=True)

    need = pd.concat([book["held"][["datetime", "instrument"]] for book in books.values()]).drop_duplicates()
    for label, book in books.items():
        part = book["held"].rename(columns={"overnight": f"overnight__{label}", "cash_per_holding": f"cash__{label}"})
        need = need.merge(part, on=["datetime", "instrument"], how="left")
    need = need.fillna({c: 0.0 for c in need.columns if c.startswith(("overnight__", "cash__"))})
    need = _attach_daily(root / "data" / "canonical", need)
    if args.position_value:
        need = fixed_positions(need, list(books), args.position_value, args.position_cash)
    need["month"] = need["datetime"].dt.strftime("%Y%m")
    print(f"{len(need)} stock-days, {need['month'].nunique()} months; inputs in {time.time() - began:.0f}s", flush=True)

    forecasts: dict[str, pd.DataFrame] = {}
    if args.predictions:
        path = Path(args.predictions)
        path = path if path.is_absolute() else root / path
        preds = pd.read_parquet(path, columns=["datetime", "instrument", "slot", "forecast"])
        preds["datetime"] = pd.to_datetime(preds["datetime"])
        preds = preds.merge(need[["datetime", "instrument"]], on=["datetime", "instrument"], how="inner")
        forecasts = dict(tuple(preds.groupby(preds["datetime"].dt.strftime("%Y%m"))))
        print(f"{len(preds)} forecasts for the books' stock-days", flush=True)

    index = pd.read_parquet(root / "data" / "raw" / "stk_mins_index.parquet")
    index["instrument"] = index["instrument"].astype(str).str.upper()
    index = index.set_index(["instrument", "month"])["path"]
    jobs = []
    missing = 0
    for month, rows in need.groupby("month", sort=True):
        keys = list(dict.fromkeys(zip(rows["instrument"], rows["month"], strict=True)))
        paths = [index.get(key) for key in keys]
        missing += sum(path is None for path in paths)
        jobs.append(
            (
                str(root / "data" / "raw"),
                [p for p in paths if p is not None],
                rows,
                list(books),
                rules,
                forecasts.get(month),
            )
        )
    print(f"{len(jobs)} month jobs; {missing} stock-months without a minute partition", flush=True)

    frames = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for done, frame in enumerate(pool.map(_month_job, jobs), start=1):
            frames.append(frame)
            if done % 10 == 0 or done == len(jobs):
                print(f"  {done}/{len(jobs)} months, {time.time() - began:.0f}s", flush=True)
    trades = pd.concat(frames, ignore_index=True)
    trades.to_parquet(out / "trades.parquet", index=False)

    daily, summary = _summarise(trades, books, need, rules, args.position_value)
    daily.to_parquet(out / "daily.parquet", index=False)
    (out / "summary.md").write_text(summary, encoding="utf-8")
    params = {
        "books": {label: book["run"] for label, book in books.items()},
        "start": args.start,
        "end": args.end,
        "rules": [asdict(rule) for rule in (*RULES, *MODEL_RULES) if rule.name in rules],
        "predictions": args.predictions,
        "position_value": args.position_value,
        "position_cash": args.position_cash if args.position_value else None,
        "costs": [asdict(cost) for cost in COSTS],
        "entry_slots": [ENTRY_FIRST, ENTRY_LAST],
        "force_exit_slot": FORCE_EXIT,
        "participation": PARTICIPATION,
        "stock_days": len(need),
        "missing_stock_months": missing,
        "seconds": round(time.time() - began),
    }
    (out / "params.json").write_text(json.dumps(params, indent=2, ensure_ascii=False), encoding="utf-8")
    print(summary)
    print(f"done in {time.time() - began:.0f}s -> {out}", flush=True)


def fixed_positions(need: pd.DataFrame, labels: list[str], value: float, cash: float) -> pd.DataFrame:
    """Each held stock-day's shares become ``lots(value / previous raw close)`` and its cash ``cash`` yuan."""
    need = need.copy()
    pre = need["raw_pre_close"].to_numpy(dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        shares = np.where(pre > 0, lots(np.where(pre > 0, value / pre, 0.0)), 0.0)
    for label in labels:
        held = need[f"overnight__{label}"].to_numpy(dtype=float) > 0
        need[f"overnight__{label}"] = np.where(held, shares, 0.0)
        need[f"cash__{label}"] = np.where(held, cash, 0.0)
    return need


def _attach_daily(canonical: Path, need: pd.DataFrame) -> pd.DataFrame:
    """Previous raw close and ST flag (canonical bars) and rv20 (minute_daily) of every needed stock-day."""
    years = sorted(need["datetime"].dt.year.unique())
    instruments = set(need["instrument"])
    bars = []
    for year in years:
        frame = pd.read_parquet(
            canonical / "bars" / f"year={year}" / "bars.parquet",
            columns=["instrument", "datetime", "raw_pre_close", "is_st"],
        )
        frame["instrument"] = frame["instrument"].astype(str).str.upper()
        bars.append(frame[frame["instrument"].isin(instruments)])
    bar = pd.concat(bars, ignore_index=True)
    bar["datetime"] = pd.to_datetime(bar["datetime"])
    need = need.merge(bar, on=["datetime", "instrument"], how="left")

    first_month = (need["datetime"].min() - pd.DateOffset(months=2)).strftime("%Y%m")
    stats = []
    for path in sorted((canonical / "minute_daily").glob("month=*/data.parquet")):
        if path.parent.name.split("=")[1] < first_month:
            continue
        frame = pd.read_parquet(path, columns=["instrument", "datetime", "rv"])
        frame["instrument"] = frame["instrument"].astype(str).str.upper()
        stats.append(frame[frame["instrument"].isin(instruments)])
    rv = rv_threshold(pd.concat(stats, ignore_index=True))
    return need.merge(rv, on=["datetime", "instrument"], how="left")


def _month_job(job: tuple) -> pd.DataFrame:
    raw_root, paths, rows, labels, rules, forecasts = job
    frames = [pd.read_parquet(Path(raw_root) / path) for path in paths]
    frames = [frame for frame in frames if not frame.empty]
    if not frames:
        return pd.DataFrame()
    keys, close, volume, amount = day_grids(pd.concat(frames, ignore_index=True))
    keys["row"] = np.arange(len(keys))
    rows = rows.merge(keys, on=["datetime", "instrument"], how="inner")
    if rows.empty:
        return pd.DataFrame()
    pick = rows["row"].to_numpy()
    close, volume, amount = close[pick], volume[pick], amount[pick]
    bar_vwap, cum_vwap = price_paths(close, volume, amount)
    up, down = limit_prices(rows["raw_pre_close"].to_numpy(), rows["is_st"].fillna(False).to_numpy())
    rv20 = rows["rv20"].to_numpy(dtype=float)
    pre = rows["raw_pre_close"].to_numpy(dtype=float)
    forecast = np.full((len(rows), len(DECISION_SLOTS)), np.nan)
    if forecasts is not None and len(forecasts):
        at = rows[["datetime", "instrument"]].reset_index(drop=True).reset_index().rename(columns={"index": "r"})
        hit = forecasts.merge(at, on=["datetime", "instrument"], how="inner")
        column = np.searchsorted(DECISION_SLOTS, hit["slot"].to_numpy())
        valid = (column < len(DECISION_SLOTS)) & (
            DECISION_SLOTS[np.minimum(column, len(DECISION_SLOTS) - 1)] == hit["slot"]
        )
        forecast[hit["r"].to_numpy()[valid], column[valid]] = hit["forecast"].to_numpy()[valid]
    out = []
    for label in labels:
        overnight = rows[f"overnight__{label}"].to_numpy(dtype=float)
        budget = rows[f"cash__{label}"].to_numpy(dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            affordable = np.where(pre > 0, lots(budget / pre), 0.0)
        for rule in (*RULES, *MODEL_RULES):
            if rule.name not in rules:
                continue
            if isinstance(rule, ModelRule):
                size = lots(overnight)
                result = simulate_model(
                    rule, forecast, close, volume, bar_vwap, up, down, size, np.minimum(size, affordable)
                )
            else:
                size = lots(rule.size * overnight)
                result = simulate(
                    rule, close, volume, bar_vwap, cum_vwap, up, down, rv20, size, np.minimum(size, affordable)
                )
            traded = result["side"] != 0
            if not traded.any():
                continue
            frame = pd.DataFrame({key: value[traded] for key, value in result.items()})
            frame.insert(0, "instrument", rows["instrument"].to_numpy()[traded])
            frame.insert(0, "datetime", rows["datetime"].to_numpy()[traded])
            frame.insert(0, "rule", rule.name)
            frame.insert(0, "book", label)
            out.append(frame)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def _summarise(
    trades: pd.DataFrame, books: dict, need: pd.DataFrame, rules: list[str], position_value: float | None = None
) -> tuple[pd.DataFrame, str]:
    lines = [
        "# 底仓做 T 回测",
        "",
        "规则见 `src/rquant/workflow/t0.py`：09:45 至 14:30 价格偏离当日 VWAP 超过 k 倍 rv20 时开一笔，",
        "回到 VWAP 平掉，14:55 起强制平；下一分钟 VWAP 成交，单分钟成交量的 20% 以内；每只股票每天最多一个来回。",
        "`default` 是回测用的费率（佣金万 3、最低 5 元、卖出印花税），`low` 是万 1 免五对比，",
        "`user` 是用户实际费率（万 1、最低 5 元）。",
        "做 T 收益 = 每天做 T 净盈亏 / 前一天收盘账户市值；合计 = 底仓净收益 + 做 T 收益。",
        "`model_cN_*`：分钟模型（`rquant.workflow.t0_model`）预测之后 30 分钟收益超过 N bp 才做，",
        "持有 30 分钟（最晚 14:55）平。",
        "",
    ]
    if position_value:
        lines += [
            f"仓位按每只股票固定 {position_value:,.0f} 元算（底仓只决定哪天持有哪只）：做 T 收益 = 每天做 T 净盈亏 / "
            f"(当天持有只数 × {position_value:,.0f} 元)，也就是每只 {position_value:,.0f} 元底仓的做 T 收益率。",
            "",
        ]
    daily_frames = []
    for label, book in books.items():
        port = book["portfolio"].set_index("datetime").sort_index()
        base = (port["return"] - port["cost"]).rename("base")
        account = port["account"].shift(1)
        if position_value:
            held_count = need[need[f"overnight__{label}"] > 0].groupby("datetime").size()
            account = (held_count.reindex(port.index) * position_value).where(lambda x: x > 0)
        held_days = int((need[f"overnight__{label}"] > 0).sum())
        lines += [f"## {label}（`{book['run']}`，{held_days} 个可做 T 的股票日）", ""]
        for cost in COSTS:
            rows = []
            book_trades = trades[trades["book"] == label]
            for name in rules:
                rule_trades = trade_costs(book_trades[book_trades["rule"] == name], cost)
                per_day = rule_trades.groupby("datetime")["net"].sum()
                addon = (per_day.reindex(port.index).fillna(0.0) / account).fillna(0.0).rename("addon")
                daily_frames.append(
                    pd.DataFrame(
                        {"book": label, "rule": name, "cost": cost.name, "net_yuan": per_day.reindex(port.index)}
                    )
                    .assign(addon=addon)
                    .reset_index()
                )
                row = {"rule": name}
                for window, (start, end) in WINDOWS.items():
                    mask = (port.index >= start) & (port.index <= end) & (port.index >= need["datetime"].min())
                    b, a = base[mask], addon[mask]
                    combined = path_metrics(b + a)
                    t = rule_trades[(rule_trades["datetime"] >= start) & (rule_trades["datetime"] <= end)]
                    traded = t["sell_value"].sum()
                    row[f"{window} 做T年化"] = a.mean() * 252
                    row[f"{window} 合计 Sharpe"] = combined["sharpe"]
                    if window == "2020+":
                        row["底仓 Sharpe"] = path_metrics(b)["sharpe"]
                        row["合计年化"] = combined["annual"]
                        row["底仓年化"] = path_metrics(b)["annual"]
                        row["次/天"] = len(t) / max(int(mask.sum()), 1)
                        row["毛 bp"] = t["gross"].sum() / traded * 1e4 if traded else np.nan
                        row["成本 bp"] = t["cost"].sum() / traded * 1e4 if traded else np.nan
                        row["胜率"] = (t["net"] > 0).mean() if len(t) else np.nan
                        row["卡住"] = int(t["stuck"].sum())
                rows.append(row)
            table = pd.DataFrame(rows).set_index("rule")
            lines += [f"### 费率 {cost.name}", "", _markdown(table), ""]
        lines += ["### 按年做 T 收益（user 费率：万 1、最低 5 元）", ""]
        yearly = {}
        for name in rules:
            user = next(cost for cost in COSTS if cost.name == "user")
            rule_trades = trade_costs(trades[(trades["book"] == label) & (trades["rule"] == name)], user)
            per_day = rule_trades.groupby("datetime")["net"].sum()
            addon = (per_day.reindex(port.index).fillna(0.0) / account).fillna(0.0)
            addon = addon[addon.index >= need["datetime"].min()]
            yearly[name] = addon.groupby(addon.index.year).sum()
        lines += [_markdown(pd.DataFrame(yearly).T, percent=True), ""]
    daily = pd.concat(daily_frames, ignore_index=True)
    return daily, "\n".join(lines)


def _markdown(table: pd.DataFrame, percent: bool = False) -> str:
    def fmt(column: str, value: object) -> str:
        if value is None or (isinstance(value, float) and np.isnan(value)):
            return ""
        if percent or "年化" in column or column == "胜率":
            return f"{value * 100:+.2f}%" if "做T" in column or percent else f"{value * 100:.1f}%"
        if "Sharpe" in column:
            return f"{value:.2f}"
        if column in ("毛 bp", "成本 bp", "次/天"):
            return f"{value:.1f}" if column != "次/天" else f"{value:.2f}"
        return str(value)

    columns = [str(c) for c in table.columns]
    header = "| " + " | ".join([table.index.name or "", *columns]) + " |"
    rule = "| :--- | " + " | ".join("---:" for _ in columns) + " |"
    body = [
        "| " + " | ".join([str(index), *(fmt(c, v) for c, v in zip(columns, row, strict=True))]) + " |"
        for index, row in zip(table.index, table.itertuples(index=False), strict=True)
    ]
    return "\n".join([header, rule, *body])


if __name__ == "__main__":
    main()
