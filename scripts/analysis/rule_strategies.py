"""Build, backtest and compare the rule-based micro-cap and dividend strategies (``rquant.workflow.rule_strategies``).

Usage (from the project root, in the rquant environment; data through 2026-10-21):

    python scripts/analysis/rule_strategies.py build --root . --tag r1 --start 2020-01-01 --end 2026-10-21 \
        --model-run main-blend-jq240-size_value_china
    python scripts/analysis/rule_strategies.py backtest --root . --tag r1
    python scripts/analysis/rule_strategies.py compare --root . --tag r1

``build`` reads the canonical bars and the reference ``daily_basic`` set (no factor store, no training) and writes one
run per signal, ``runs/walk-forward/rules-<tag>-<signal>/`` (``predictions.parquet`` + ``walk_forward.json``), plus a
copy of ``--model-run``'s predictions over the same window as signal ``model`` so the live model is backtested with
exactly the same engine and dates. ``runs/rules/<tag>/`` gets ``params.json``, the main-board equal-weight benchmark
``ew_benchmark.parquet`` and ``pool_stats.csv``.

``backtest`` copies each signal run into ``rules-<tag>-<signal>-<setup>`` for every setup in ``PLAN`` and runs
``PortfolioBacktestRunner`` there in a child process (one Qlib session per backtest); finished ones are skipped, so it
can be restarted. ``compare`` writes ``runs/rules/<tag>/summary.md`` with 2020+ / 2022+ / yearly results against the
equal-weight benchmark.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from rquant.universe import BOARD_PREFIXES
from rquant.workflow.rule_strategies import (
    RuleParams,
    build_scores,
    equal_weight_benchmark,
    scores_to_predictions,
    window_metrics,
    yearly_returns,
)

UNIVERSE = "main"
# Portfolio setups: research (1M CNY, top 50) with the live model's daily drop-5 and with a monthly (20-day) full
# rebalance, and the live account (200k CNY, top 50 daily drop-5, as the live main blend trades).
SETUPS = {
    "top50-drop5": {"initial_capital": 1_000_000.0, "topk": 50, "n_drop": 5, "rebalance_days": 1},
    "top50-every20": {"initial_capital": 1_000_000.0, "topk": 50, "n_drop": 50, "rebalance_days": 20},
    "live200k": {"initial_capital": 200_000.0, "topk": 50, "n_drop": 5, "rebalance_days": 1},
}
ALL_SETUPS = tuple(SETUPS)
DAILY_SETUPS = ("top50-drop5", "live200k")
PLAN = {
    "model": DAILY_SETUPS,
    "microcap": ALL_SETUPS,
    "dividend": ALL_SETUPS,
    "dividend_lowvol": ALL_SETUPS,
    "microcap_model": DAILY_SETUPS,
    "dividend_model": DAILY_SETUPS,
}
LABELS = {
    "model": "实盘模型（main blend）",
    "microcap": "微盘",
    "dividend": "红利",
    "dividend_lowvol": "红利低波",
    "microcap_model": "微盘池 + 模型",
    "dividend_model": "红利池 + 模型",
}
BAR_COLUMNS = ("instrument", "datetime", "raw_close", "raw_amount", "close", "is_st", "listed_days")
BASIC_COLUMNS = ("total_mv", "dv_ttm", "pe_ttm")
LOOKBACK_YEARS = 3


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build")
    build.add_argument("--root", default=".")
    build.add_argument("--tag", required=True)
    build.add_argument("--start", default="2020-01-01")
    build.add_argument("--end", default="2026-10-21")
    build.add_argument("--universe", default=UNIVERSE, choices=sorted(BOARD_PREFIXES), help="stocks in the pools")
    build.add_argument("--model-run", help="walk-forward run whose predictions the overlays rank by")
    backtest = commands.add_parser("backtest")
    backtest.add_argument("--root", default=".")
    backtest.add_argument("--tag", required=True)
    backtest.add_argument("--only", action="append", help="signal or signal-setup to run (repeat); default all")
    one = commands.add_parser("one")
    one.add_argument("--root", default=".")
    one.add_argument("--run-dir", required=True)
    one.add_argument("--setup", required=True, choices=sorted(SETUPS))
    compare = commands.add_parser("compare")
    compare.add_argument("--root", default=".")
    compare.add_argument("--tag", required=True)
    args = parser.parse_args()
    {"build": _build, "backtest": _backtest, "one": _one, "compare": _compare}[args.command](args)


def _build(args: argparse.Namespace) -> None:
    root = Path(args.root).resolve()
    began = time.time()
    params = RuleParams()
    load_start = pd.Timestamp(args.start) - pd.DateOffset(years=LOOKBACK_YEARS)
    panels = load_panels(root / "data" / "canonical", load_start, args.end, args.universe)
    print(f"panels {panels['close'].shape} loaded in {time.time() - began:.0f}s", flush=True)
    model = None
    model_predictions = None
    if args.model_run:
        model_predictions = pd.read_parquet(root / "runs" / "walk-forward" / args.model_run / "predictions.parquet")
        model_predictions["datetime"] = pd.to_datetime(model_predictions["datetime"])
        model = _pivot(model_predictions, "score", panels["close"].index, panels["close"].columns)
    scores = build_scores(panels, params, model)
    out = root / "runs" / "rules" / args.tag
    out.mkdir(parents=True, exist_ok=True)
    window = (panels["close"].index >= pd.Timestamp(args.start)) & (panels["close"].index <= pd.Timestamp(args.end))
    stats = {}
    for name, score in scores.items():
        predictions = scores_to_predictions(score, args.start, args.end)
        _write_run(root, f"rules-{args.tag}-{name}", predictions, name, params, args)
        counts = score.loc[window].notna().sum(axis=1)
        top = score.loc[window].rank(axis=1, ascending=False, method="first").le(50)
        stats[name] = {
            "pool_mean": float(counts.mean()),
            "pool_min": float(counts.min()),
            "top50_median_total_mv_yi": float(panels["total_mv"].loc[window].where(top).stack().median() / 1e4),
            "top50_median_dv_ttm": float(panels["dv_ttm"].loc[window].where(top).stack().median()),
        }
        print(f"{name}: {len(predictions)} rows, {stats[name]}", flush=True)
    if model_predictions is not None:
        kept = model_predictions[
            (model_predictions["datetime"] >= pd.Timestamp(args.start))
            & (model_predictions["datetime"] <= pd.Timestamp(args.end))
        ][["datetime", "instrument", "score"]]
        _write_run(root, f"rules-{args.tag}-model", kept.reset_index(drop=True), "model", params, args)
    benchmark = equal_weight_benchmark(panels["member"], panels["close"])
    benchmark.loc[window].rename("ew_return").rename_axis("datetime").reset_index().to_parquet(
        out / "ew_benchmark.parquet", index=False
    )
    pd.DataFrame(stats).T.to_csv(out / "pool_stats.csv")
    (out / "params.json").write_text(
        json.dumps(
            {
                "created": datetime.now(UTC).isoformat(),
                "universe": args.universe,
                "start": args.start,
                "end": args.end,
                "model_run": args.model_run,
                "rule_params": asdict(params),
                "setups": SETUPS,
                "plan": {key: list(value) for key, value in PLAN.items()},
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"build done in {time.time() - began:.0f}s -> {out}", flush=True)


def load_panels(
    canonical_root: Path, start: object, end: object, universe: str = UNIVERSE
) -> dict[str, pd.DataFrame]:
    """Date x instrument panels of every instrument that is ever in ``universe`` between ``start`` and ``end``."""
    from rquant.universe import on_board, universe_mask

    first, last = pd.Timestamp(start), pd.Timestamp(end)
    frames = []
    for year in range(first.year, last.year + 1):
        frame = pd.read_parquet(canonical_root / "bars" / f"year={year}" / "bars.parquet", columns=list(BAR_COLUMNS))
        frame["datetime"] = pd.to_datetime(frame["datetime"])
        frame = frame[(frame["datetime"] >= first) & (frame["datetime"] <= last)]
        frame = frame[on_board(frame["instrument"], universe)]
        frame["member"] = universe_mask(frame, universe).to_numpy(dtype=bool)
        frames.append(frame.drop(columns=["is_st", "listed_days"]))
    bars = pd.concat(frames, ignore_index=True)
    del frames
    ever = sorted(set(bars.loc[bars["member"], "instrument"]))
    bars = bars[bars["instrument"].isin(ever)]
    index = pd.DatetimeIndex(sorted(bars["datetime"].unique()))
    columns = pd.Index(ever)
    panels = {
        "member": _pivot(bars, "member", index, columns, fill=False).astype(bool),
        "raw_close": _pivot(bars, "raw_close", index, columns),
        "amount": _pivot(bars, "raw_amount", index, columns),
        "close": _pivot(bars, "close", index, columns),
    }
    del bars
    basics = []
    for year in range(first.year, last.year + 1):
        path = canonical_root / "reference" / "daily_basic" / f"year={year}" / "data.parquet"
        frame = pd.read_parquet(path, columns=["datetime", "instrument", *BASIC_COLUMNS])
        frame["datetime"] = pd.to_datetime(frame["datetime"])
        basics.append(frame[frame["instrument"].isin(columns)])
    basic = pd.concat(basics, ignore_index=True).drop_duplicates(["datetime", "instrument"], keep="last")
    for name in BASIC_COLUMNS:
        panels[name] = _pivot(basic, name, index, columns)
    return panels


def _pivot(frame: pd.DataFrame, column: str, index: pd.Index, columns: pd.Index, fill: object = np.nan) -> pd.DataFrame:
    rows = index.get_indexer(frame["datetime"])
    cols = columns.get_indexer(frame["instrument"])
    keep = (rows >= 0) & (cols >= 0)
    values = np.full((len(index), len(columns)), fill, dtype=bool if fill is False else np.float64)
    values[rows[keep], cols[keep]] = frame[column].to_numpy()[keep]
    return pd.DataFrame(values, index=index, columns=columns)


def _write_run(
    root: Path, run_id: str, predictions: pd.DataFrame, signal: str, params: RuleParams, args: argparse.Namespace
) -> None:
    run_dir = root / "runs" / "walk-forward" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    predictions.to_parquet(run_dir / "predictions.parquet", index=False)
    manifest = {
        "status": "complete",
        "kind": "rule-strategy",
        "signal": signal,
        "universe": args.universe,
        "horizon": "1d",
        "start": args.start,
        "end": args.end,
        "model_run": args.model_run,
        "rule_params": asdict(params),
        "script": "scripts/analysis/rule_strategies.py",
    }
    (run_dir / "walk_forward.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


def _backtest(args: argparse.Namespace) -> None:
    root = Path(args.root).resolve()
    walk_forward = root / "runs" / "walk-forward"
    for signal, setups in PLAN.items():
        source = walk_forward / f"rules-{args.tag}-{signal}"
        if not (source / "predictions.parquet").exists():
            print(f"skip {signal}: {source} has no predictions", flush=True)
            continue
        for setup in setups:
            name = f"{signal}-{setup}"
            if args.only and signal not in args.only and name not in args.only:
                continue
            target = walk_forward / f"rules-{args.tag}-{name}"
            if _complete(target):
                print(f"done already: {target.name}", flush=True)
                continue
            target.mkdir(parents=True, exist_ok=True)
            for file in ("predictions.parquet", "walk_forward.json"):
                shutil.copy2(source / file, target / file)
            began = time.time()
            print(f"backtest {target.name} ...", flush=True)
            command = [sys.executable, __file__, "one", "--root", str(root), "--run-dir", str(target), "--setup", setup]
            subprocess.run(command, check=True)
            print(f"  finished in {(time.time() - began) / 60:.1f} min", flush=True)


def _complete(run_dir: Path) -> bool:
    manifest = run_dir / "backtest.json"
    if not manifest.exists():
        return False
    return json.loads(manifest.read_text(encoding="utf-8")).get("status") == "complete"


def _one(args: argparse.Namespace) -> None:
    from rquant.config import factor_root_for, load_config
    from rquant.reporting import build_report
    from rquant.workflow.backtest import PortfolioBacktestRunner, PortfolioConfig

    root = Path(args.root).resolve()
    backtest = load_config(root / "config" / "default.yaml").get("backtest", {})
    config = PortfolioConfig(
        **SETUPS[args.setup],
        trade_unit=int(backtest.get("trade_unit", 100)),
        commission_rate=float(backtest.get("commission_rate", 0.0003)),
        minimum_commission=float(backtest.get("minimum_commission", 5.0)),
        stamp_tax_before=float(backtest.get("stamp_tax_before_2023_08_28", 0.001)),
        stamp_tax_after=float(backtest.get("stamp_tax_from_2023_08_28", 0.0005)),
        impact_cost=float(backtest.get("impact_cost", 0.0)),
        impact_coefficient=float(backtest.get("impact_coefficient", 0.0)),
        universe=UNIVERSE,
    )
    run_dir = Path(args.run_dir)
    PortfolioBacktestRunner(
        qlib_root=root / "data" / "qlib",
        run_directory=run_dir,
        config=config,
        reference_root=root / "data" / "canonical" / "reference",
        horizon="1d",
        factor_root=factor_root_for(root / "data", UNIVERSE),
    ).run()
    build_report(run_dir)


def _compare(args: argparse.Namespace) -> None:
    root = Path(args.root).resolve()
    out = root / "runs" / "rules" / args.tag
    bench = pd.read_parquet(out / "ew_benchmark.parquet").set_index("datetime")["ew_return"]
    bench.index = pd.to_datetime(bench.index)
    rows, yearly, daily = [], {}, {}
    for signal, setups in PLAN.items():
        for setup in setups:
            run_dir = root / "runs" / "walk-forward" / f"rules-{args.tag}-{signal}-{setup}"
            if not _complete(run_dir):
                continue
            port = pd.read_parquet(run_dir / "portfolio.parquet")
            port["datetime"] = pd.to_datetime(port["datetime"])
            port = port.set_index("datetime")
            net = (port["return"] - port["cost"]).astype(float)
            signal_summary = json.loads((run_dir / "backtest.json").read_text(encoding="utf-8")).get("signal") or {}
            rank_ic = (signal_summary.get("overall") or {}).get("rank_ic")
            cash = (port["cash"] / port["account"]).mean() if {"cash", "account"} <= set(port.columns) else np.nan
            for window, start in (("2020+", "2000-01-01"), ("2022+", "2022-01-01")):
                part = net[net.index >= pd.Timestamp(start)]
                if part.empty:
                    continue
                metrics = window_metrics(part, bench)
                rows.append(
                    {
                        "strategy": LABELS[signal],
                        "setup": setup,
                        "window": window,
                        **metrics,
                        "turnover": float(port["turnover"][port.index >= pd.Timestamp(start)].mean()),
                        "cost_annual": float(port["cost"][port.index >= pd.Timestamp(start)].mean() * 252),
                        "cash": float(cash),
                        "rank_ic": rank_ic,
                    }
                )
            yearly[(LABELS[signal], setup)] = yearly_returns(net)
            daily[(LABELS[signal], setup)] = net
    table = pd.DataFrame(rows)
    table.to_csv(out / "summary.csv", index=False)
    yearly[("等权基准", "")] = yearly_returns(bench)
    years = pd.DataFrame(yearly).T
    years.to_csv(out / "yearly.csv")
    lines = [f"# 规则策略对比（{args.tag}，`main`，{bench.index.min().date()} 至 {bench.index.max().date()}）", ""]
    last = bench.index.max()
    windows = [(w, s) for w, s in (("2020+", "2000-01-01"), ("2022+", "2022-01-01")) if last >= pd.Timestamp(s)]
    bench_rows = [{"window": w, **window_metrics(bench[bench.index >= pd.Timestamp(s)])} for w, s in windows]
    lines.append("等权基准：" + "；".join(
        f"{r['window']} {r['annual']:+.1%}/{r['sharpe']:.2f}/{r['max_drawdown']:.1%}" for r in bench_rows))
    lines.append("")
    for window in ("2020+", "2022+"):
        part = table[table["window"] == window]
        header = "| 策略 | 组合 | 年化 | Sharpe | 最大回撤 | 超额 | IR | 换手/天 | 年成本 | 现金 | Rank IC |"
        lines += [f"## {window}", "", header, "|" + " --- |" * 11]
        for row in part.itertuples():
            ic = f"{row.rank_ic:.3f}" if row.rank_ic is not None and np.isfinite(row.rank_ic) else ""
            lines.append(
                f"| {row.strategy} | {row.setup} | {row.annual:+.1%} | {row.sharpe:.2f} | {row.max_drawdown:.1%} | "
                f"{row.excess_annual:+.1%} | {row.information_ratio:.2f} | {row.turnover:.1%} | "
                f"{row.cost_annual:.1%} | {row.cash:.1%} | {ic} |"
            )
        lines.append("")
    lines += ["## 逐年收益", "", "| 策略 | 组合 | " + " | ".join(str(y) for y in years.columns) + " |",
              "| --- | --- | " + " | ".join("---" for _ in years.columns) + " |"]
    for (name, setup), values in years.iterrows():
        lines.append(f"| {name} | {setup} | " + " | ".join(f"{v:+.1%}" for v in values) + " |")
    research = {key[0]: value for key, value in daily.items() if key[1] == "top50-drop5"}
    if research:
        corr = pd.DataFrame(research).corr()
        lines += ["", "## 日收益相关（研究口径 top50 每天换 5）", "", "| | " + " | ".join(corr.columns) + " |",
                  "| --- | " + " | ".join("---" for _ in corr.columns) + " |"]
        lines += [f"| {name} | " + " | ".join(f"{v:.2f}" for v in values) + " |" for name, values in corr.iterrows()]
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
