"""Backtest the live micro-cap strategy with different pool sizes (300, 400, 500, 800, 1000 smallest stocks).

Usage (project root, rquant environment):

    python scripts/analysis/microcap_pool_size.py run --root . --tag pool1 --model live=<RUN> --model gru_paper=<RUN> \
        --start 2020-01-01 --end 2026-12-08
    python scripts/analysis/microcap_pool_size.py compare --root . --tag pool1

Everything but the pool size follows the live strategy: the ``RuleParams`` screens of
``rquant.workflow.rule_strategies``, the model's top 50, at most 5 swaps a day, 200k CNY, the account's commission
(0.01%, at least 5 CNY). Size 0 is the reference without a size limit: every stock that passes the screens.
``--model name=run`` names a run under ``runs/walk-forward`` with main-board predictions; nothing is trained here.

``run`` writes ``runs/walk-forward/poolsize-<tag>-<model>-<size>/`` and skips the ones that are complete. ``compare``
writes ``runs/rules/poolsize-<tag>/summary.md``: 2015+ (when covered), 2020+ and 2022+ metrics, yearly returns, the
daily return difference to the 300 pool with its Newey-West t, and the market value and liquidity of what was bought.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from rule_strategies import LOOKBACK_YEARS, UNIVERSE, _complete, _pivot, load_panels  # noqa: E402

from rquant.workflow.rule_strategies import (  # noqa: E402
    RuleParams,
    equal_weight_benchmark,
    microcap_score,
    scores_to_predictions,
    top_n,
    tradable_base,
    window_metrics,
    yearly_returns,
)

BASE_SIZE = 300
SIZES = (BASE_SIZE, 400, 500, 800, 1000, 0)
SETUP = {
    "initial_capital": 200_000.0,
    "topk": 50,
    "n_drop": 5,
    "rebalance_days": 1,
    "commission_rate": 0.0001,
    "minimum_commission": 5.0,
}
WINDOWS = (("2015+", "2015-01-01"), ("2020+", "2020-01-01"), ("2022+", "2022-01-01"))
NW_LAGS = 10
HEADER = (
    "| 池子 | 年化 | Sharpe | 最大回撤 | 对最小 300 年差 | NW t | 相关 | 池内等权年化 | 换手/天 | 年成本 | 现金 |"
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("--root", default=".")
    run.add_argument("--tag", required=True)
    run.add_argument("--model", action="append", required=True, help="name=run directory name (repeat)")
    run.add_argument("--sizes", type=int, nargs="+", default=list(SIZES), help="pool sizes; 0 = no size limit")
    run.add_argument("--start", default="2020-01-01")
    run.add_argument("--end", required=True)
    # Three at once ran the 64 GB desktop out of commit memory next to its other programs (2026-12-23).
    run.add_argument("--jobs", type=int, default=1, help="backtests at the same time")
    one = commands.add_parser("one")
    one.add_argument("--root", required=True)
    one.add_argument("--run-dir", required=True)
    compare = commands.add_parser("compare")
    compare.add_argument("--root", default=".")
    compare.add_argument("--tag", required=True)
    args = parser.parse_args()
    {"run": _run, "one": _one, "compare": _compare}[args.command](args)


def pool_scores(model: pd.DataFrame, base: pd.DataFrame, total_mv: pd.DataFrame, size: int) -> pd.DataFrame:
    """``model`` inside each day's ``size`` smallest stocks of ``base`` (every stock of ``base`` when ``size`` is 0)."""
    small = microcap_score(base, total_mv)
    return model.where(small.notna() if size == 0 else top_n(small, size))


def newey_west_t(values: pd.Series, lags: int = NW_LAGS) -> float:
    """t-statistic of the mean of ``values`` with Bartlett weights over ``lags`` autocovariances."""
    x = values.dropna().to_numpy(dtype=float)
    if len(x) <= lags:
        return float("nan")
    centred = x - x.mean()
    variance = centred @ centred / len(x)
    for lag in range(1, lags + 1):
        variance += 2.0 * (1.0 - lag / (lags + 1.0)) * (centred[lag:] @ centred[:-lag]) / len(x)
    return float(x.mean() / np.sqrt(variance / len(x))) if variance > 0 else float("nan")


def _run(args: argparse.Namespace) -> None:
    root = Path(args.root).resolve()
    out = root / "runs" / "rules" / f"poolsize-{args.tag}"
    out.mkdir(parents=True, exist_ok=True)
    models = dict(item.split("=", 1) for item in args.model)
    params = RuleParams()
    load_start = pd.Timestamp(args.start) - pd.DateOffset(years=LOOKBACK_YEARS)
    panels = load_panels(root / "data" / "canonical", load_start, args.end)
    close = panels["close"]
    base = tradable_base(panels["member"], panels["raw_close"], panels["amount"], params)
    mean_amount = panels["amount"].rolling(params.amount_window, min_periods=params.amount_min_days).mean()
    window = (close.index >= pd.Timestamp(args.start)) & (close.index <= pd.Timestamp(args.end))
    ew = {"main": equal_weight_benchmark(panels["member"], close)}
    small = microcap_score(base, panels["total_mv"])
    stats, targets = [], []
    for size in args.sizes:
        pool = small.notna() if size == 0 else top_n(small, size)
        ew[str(size)] = equal_weight_benchmark(pool, close)
        limit = panels["total_mv"].where(pool).loc[window].max(axis=1) / 1e4
        for name, run_id in models.items():
            predictions = pd.read_parquet(root / "runs" / "walk-forward" / run_id / "predictions.parquet")
            predictions["datetime"] = pd.to_datetime(predictions["datetime"])
            model = _pivot(predictions, "score", close.index, close.columns)
            score = pool_scores(model, base, panels["total_mv"], size)
            picked = top_n(score, SETUP["topk"]).loc[window]
            value = (panels["total_mv"].loc[window].where(picked) / 1e4).stack()
            amount = (mean_amount.loc[window].where(picked) / 1e4).stack()
            scored = score.loc[window].notna().sum(axis=1)
            stats.append(
                {
                    "model": name,
                    "size": size,
                    "scored_mean": float(scored.mean()),
                    "scored_min": int(scored.min()),
                    "pool_max_mv_yi": float(limit.mean()),
                    "pool_max_mv_yi_last": float(limit.iloc[-1]),
                    "top50_mv_yi": float(value.median()),
                    "top50_amount_wan": float(amount.median()),
                    "top50_amount_wan_p10": float(amount.quantile(0.1)),
                    "top50_in_300": float((picked & top_n(small, BASE_SIZE).loc[window]).sum(axis=1).mean()),
                }
            )
            target = root / "runs" / "walk-forward" / f"poolsize-{args.tag}-{name}-{size}"
            if _complete(target):
                print(f"done already: {target.name}", flush=True)
                continue
            target.mkdir(parents=True, exist_ok=True)
            scores_to_predictions(score, args.start, args.end).to_parquet(target / "predictions.parquet", index=False)
            manifest = {
                "status": "complete",
                "kind": "rule-strategy",
                "signal": "microcap_model" if size else "tradable_model",
                "universe": UNIVERSE,
                "horizon": "1d",
                "start": args.start,
                "end": args.end,
                "model_run": run_id,
                "rule_params": {**dataclasses.asdict(params), "microcap_pool": size},
                "script": "scripts/analysis/microcap_pool_size.py",
            }
            (target / "walk_forward.json").write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            targets.append(target)
    pd.DataFrame(stats).to_csv(out / "pool_stats.csv", index=False)
    pd.DataFrame(ew).loc[window].rename_axis("datetime").reset_index().to_parquet(out / "ew.parquet", index=False)
    setup = {"models": models, "sizes": args.sizes, "start": args.start, "end": args.end, "setup": SETUP}
    (out / "params.json").write_text(json.dumps(setup, indent=2), encoding="utf-8")
    del panels, close, base, mean_amount, small

    def backtest(target: Path) -> None:
        began = time.time()
        command = [sys.executable, __file__, "one", "--root", str(root), "--run-dir", str(target)]
        with (target / "backtest.log").open("w", encoding="utf-8") as log:
            subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)
        print(f"{target.name} finished in {(time.time() - began) / 60:.1f} min", flush=True)

    with ThreadPoolExecutor(args.jobs) as pool_executor:
        list(pool_executor.map(backtest, targets))


def _one(args: argparse.Namespace) -> None:
    from rquant.config import factor_root_for, load_config
    from rquant.reporting import build_report
    from rquant.workflow.backtest import PortfolioBacktestRunner, PortfolioConfig

    root = Path(args.root).resolve()
    backtest = load_config(root / "config" / "default.yaml").get("backtest", {})
    config = PortfolioConfig(
        **SETUP,
        trade_unit=int(backtest.get("trade_unit", 100)),
        stamp_tax_before=float(backtest.get("stamp_tax_before_2023_08_28", 0.001)),
        stamp_tax_after=float(backtest.get("stamp_tax_from_2023_08_28", 0.0005)),
        universe=UNIVERSE,
    )
    PortfolioBacktestRunner(
        qlib_root=root / "data" / "qlib",
        run_directory=Path(args.run_dir),
        config=config,
        reference_root=root / "data" / "canonical" / "reference",
        horizon="1d",
        factor_root=factor_root_for(root / "data", UNIVERSE),
    ).run()
    build_report(Path(args.run_dir))


def _compare(args: argparse.Namespace) -> None:
    root = Path(args.root).resolve()
    out = root / "runs" / "rules" / f"poolsize-{args.tag}"
    setup = json.loads((out / "params.json").read_text(encoding="utf-8"))
    ew = pd.read_parquet(out / "ew.parquet").set_index("datetime")
    ew.index = pd.to_datetime(ew.index)
    windows = [(w, s) for w, s in WINDOWS if pd.Timestamp(s) >= pd.Timestamp(setup["start"])]
    label = {size: "不限市值" if size == 0 else f"最小 {size}" for size in setup["sizes"]}
    period = f"{setup['start']} 至 {setup['end']}"
    lines = [f"# 微盘池大小对比（{args.tag}，20 万，top50 每天最多换 5，万 1 最低 5 元，{period}）"]
    rows = []
    for name in setup["models"]:
        net, ports = {}, {}
        for size in setup["sizes"]:
            run_dir = root / "runs" / "walk-forward" / f"poolsize-{args.tag}-{name}-{size}"
            port = pd.read_parquet(run_dir / "portfolio.parquet")
            port = port.set_index(pd.to_datetime(port["datetime"]))
            ports[size], net[size] = port, (port["return"] - port["cost"]).astype(float)
        for window, start in windows:
            lines += ["", f"## {name} {window}", "", HEADER, "|" + " --- |" * 11]
            for size in setup["sizes"]:
                part = net[size][net[size].index >= pd.Timestamp(start)]
                port = ports[size].loc[part.index]
                diff = part - net[BASE_SIZE].reindex(part.index)
                pool = window_metrics(ew[str(size)].reindex(part.index).fillna(0.0))
                row = {
                    "model": name, "window": window, "size": size, **window_metrics(part, ew["main"]),
                    "diff_annual": float(diff.mean() * 252), "diff_t": newey_west_t(diff),
                    "corr": float(part.corr(net[BASE_SIZE])), "pool_ew_annual": pool["annual"],
                    "turnover": float(port["turnover"].mean()), "cost_annual": float(port["cost"].mean() * 252),
                    "cash": float((port["cash"] / port["account"]).mean()),
                }
                rows.append(row)
                lines.append(
                    f"| {label[size]} | {row['annual']:+.1%} | {row['sharpe']:.2f} | {row['max_drawdown']:.1%} | "
                    f"{row['diff_annual']:+.1%} | {row['diff_t']:.2f} | {row['corr']:.3f} | "
                    f"{row['pool_ew_annual']:+.1%} | {row['turnover']:.1%} | {row['cost_annual']:.1%} | "
                    f"{row['cash']:.1%} |"
                )
        years = pd.DataFrame({label[size]: yearly_returns(value) for size, value in net.items()}).T
        lines += ["", f"## {name} 逐年收益", "", "| 池子 | " + " | ".join(map(str, years.columns)) + " |",
                  "| --- |" + " --- |" * len(years.columns)]
        lines += [f"| {key} | " + " | ".join(f"{v:+.1%}" for v in values) + " |" for key, values in years.iterrows()]
    pd.DataFrame(rows).to_csv(out / "summary.csv", index=False)
    stats = pd.read_csv(out / "pool_stats.csv")
    lines += ["", "## 每天目标 top50 的市值和成交额", "", "| " + " | ".join(stats.columns) + " |",
              "|" + " --- |" * len(stats.columns)]
    lines += ["| " + " | ".join(f"{v:.1f}" if isinstance(v, float) else str(v) for v in values) + " |"
              for values in stats.itertuples(index=False)]
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
