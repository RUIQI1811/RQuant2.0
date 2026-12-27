"""What square-root market impact costs the micro-cap strategies at different account sizes.

Usage (project root, rquant environment):

    python scripts/analysis/impact_cost.py run --root . --tag i1 --model live=poolsize-pool1-live-300 \
        --model gru_paper=poolsize-pool1-gru_paper-1000
    python scripts/analysis/impact_cost.py compare --root . --tag i1

The table is fixed in ``docs/auto-research-week.md``: three account sizes times four impact coefficients per model,
from predictions that are already saved. Everything else is the live setup of ``microcap_pool_size.py`` (top 50, at
most 5 swaps a day, commission 0.01% and at least 5 CNY). It measures a cost; it does not choose anything.

``run`` writes ``runs/walk-forward/impact-<tag>-<model>-<capital>-y<coefficient>/`` one at a time and skips the ones
that are complete, so the same command resumes. ``compare`` writes ``runs/rules/impact-<tag>/summary.md``.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from microcap_pool_size import SETUP  # noqa: E402
from rule_strategies import UNIVERSE, _complete  # noqa: E402

from rquant.workflow.rule_strategies import window_metrics  # noqa: E402

CAPITALS = (200_000, 1_000_000, 5_000_000)
COEFFICIENTS = (0.0, 0.5, 1.0, 2.0)
MAIN_COEFFICIENT = 1.0
WINDOWS = (("2020+", "2020-01-01"), ("2022+", "2022-01-01"))
LOST_SHARE = 0.25


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("--root", default=".")
    run.add_argument("--tag", required=True)
    run.add_argument("--model", action="append", required=True, help="name=run directory name (repeat)")
    one = commands.add_parser("one")
    one.add_argument("--root", required=True)
    one.add_argument("--run-dir", required=True)
    one.add_argument("--capital", type=int, required=True)
    one.add_argument("--coefficient", type=float, required=True)
    compare = commands.add_parser("compare")
    compare.add_argument("--root", default=".")
    compare.add_argument("--tag", required=True)
    args = parser.parse_args()
    {"run": _run, "one": _one, "compare": _compare}[args.command](args)


def run_name(tag: str, model: str, capital: int, coefficient: float) -> str:
    return f"impact-{tag}-{model}-{capital // 1000}k-y{coefficient:g}"


def capital_losing(share: float, capitals: list[int], lost: list[float]) -> str:
    """The account size at which impact takes ``share`` of the annual return, between the tested sizes.

    Impact grows with the square root of the account, so ``lost`` is interpolated on that scale; outside the tested
    sizes only the bound is given.
    """
    if lost[0] >= share:
        return f"不到 {capitals[0] / 1e4:.0f} 万"
    if max(lost) < share:
        return f"超过 {capitals[-1] / 1e4:.0f} 万"
    upper = next(i for i, value in enumerate(lost) if value >= share)
    low, high = np.sqrt(capitals[upper - 1]), np.sqrt(capitals[upper])
    weight = (share - lost[upper - 1]) / (lost[upper] - lost[upper - 1])
    return f"约 {(low + weight * (high - low)) ** 2 / 1e4:.0f} 万"


def _run(args: argparse.Namespace) -> None:
    root = Path(args.root).resolve()
    runs = root / "runs" / "walk-forward"
    models = dict(item.split("=", 1) for item in args.model)
    out = root / "runs" / "rules" / f"impact-{args.tag}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "params.json").write_text(json.dumps({"models": models, "setup": SETUP}, indent=2), encoding="utf-8")
    for model, source in models.items():
        for capital in CAPITALS:
            for coefficient in COEFFICIENTS:
                target = runs / run_name(args.tag, model, capital, coefficient)
                if _complete(target):
                    print(f"done already: {target.name}", flush=True)
                    continue
                target.mkdir(parents=True, exist_ok=True)
                for file in ("predictions.parquet", "walk_forward.json"):
                    shutil.copy2(runs / source / file, target / file)
                began = time.time()
                command = [sys.executable, __file__, "one", "--root", str(root), "--run-dir", str(target)]
                command += ["--capital", str(capital), "--coefficient", str(coefficient)]
                with (target / "backtest.log").open("w", encoding="utf-8") as log:
                    subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)
                print(f"{target.name} finished in {(time.time() - began) / 60:.1f} min", flush=True)


def _one(args: argparse.Namespace) -> None:
    run_backtest(Path(args.root).resolve(), Path(args.run_dir), args.capital, args.coefficient)


def run_backtest(
    root: Path, run_dir: Path, capital: int, coefficient: float, no_buy: pd.DataFrame | None = None
) -> None:
    """Backtest ``run_dir``'s predictions in the live setup; ``no_buy`` as in ``PortfolioBacktestRunner``."""
    from rquant.config import factor_root_for, load_config
    from rquant.reporting import build_report
    from rquant.workflow.backtest import PortfolioBacktestRunner, PortfolioConfig

    backtest = load_config(root / "config" / "default.yaml").get("backtest", {})
    config = PortfolioConfig(
        **{**SETUP, "initial_capital": float(capital)},
        trade_unit=int(backtest.get("trade_unit", 100)),
        stamp_tax_before=float(backtest.get("stamp_tax_before_2023_08_28", 0.001)),
        stamp_tax_after=float(backtest.get("stamp_tax_from_2023_08_28", 0.0005)),
        impact_coefficient=coefficient,
        universe=UNIVERSE,
    )
    PortfolioBacktestRunner(
        qlib_root=root / "data" / "qlib",
        run_directory=run_dir,
        config=config,
        reference_root=root / "data" / "canonical" / "reference",
        horizon="1d",
        factor_root=factor_root_for(root / "data", UNIVERSE),
        no_buy=no_buy,
    ).run()
    build_report(run_dir)


def summarise(net: pd.Series, cost: pd.Series, trades: pd.DataFrame, start: str) -> dict[str, float]:
    """One table row: net performance from ``start`` and what the trades of the window paid."""
    part = net[net.index >= pd.Timestamp(start)]
    window = trades[pd.to_datetime(trades["datetime"]) >= pd.Timestamp(start)]
    return {
        **window_metrics(part),
        "cost_annual": float(cost[part.index].mean() * 252),
        "cost_bp": float(window["cost"].sum() / window["value"].sum() * 1e4),
        "median_trade": float(window["value"].median()),
    }


def _compare(args: argparse.Namespace) -> None:
    root = Path(args.root).resolve()
    out = root / "runs" / "rules" / f"impact-{args.tag}"
    models = json.loads((out / "params.json").read_text(encoding="utf-8"))["models"]
    rows = []
    for model in models:
        for capital in CAPITALS:
            for coefficient in COEFFICIENTS:
                run_dir = root / "runs" / "walk-forward" / run_name(args.tag, model, capital, coefficient)
                port = pd.read_parquet(run_dir / "portfolio.parquet")
                port = port.set_index(pd.to_datetime(port["datetime"]))
                net = (port["return"] - port["cost"]).astype(float)
                trades = pd.read_parquet(run_dir / "trades.parquet")
                for window, start in WINDOWS:
                    row = {"model": model, "capital": capital, "y": coefficient, "window": window}
                    rows.append({**row, **summarise(net, port["cost"].astype(float), trades, start)})
    table = pd.DataFrame(rows)
    free = table[table["y"] == 0].set_index(["model", "capital", "window"])["annual"]
    base = pd.Series(free.loc[list(zip(table["model"], table["capital"], table["window"], strict=True))].to_numpy())
    table["annual_lost"] = base - table["annual"]
    table["share_lost"] = table["annual_lost"] / base
    table.to_csv(out / "summary.csv", index=False)
    lines = [f"# 冲击成本（{args.tag}，top50 每天最多换 5，万 1 最低 5 元）", ""]
    lines += ["成本 = 佣金 + 印花税 + 冲击，单边平均。"]
    for window, _ in WINDOWS:
        lines += ["", f"## {window}", ""]
        lines += ["| 模型 | 本金 | Y | 年化 | Sharpe | 最大回撤 | 少赚/年 | 占年化 | 年成本 | 单边 bp | 单笔中位数 |"]
        lines += ["|" + " --- |" * 11]
        for r in table[table["window"] == window].itertuples():
            lines.append(
                f"| {r.model} | {r.capital / 1e4:.0f} 万 | {r.y:g} | {r.annual:+.1%} | {r.sharpe:.2f} | "
                f"{r.max_drawdown:.1%} | {r.annual_lost:.1%} | {r.share_lost:.0%} | {r.cost_annual:.1%} | "
                f"{r.cost_bp:.1f} | {r.median_trade:.0f} |"
            )
        lines += ["", f"冲击吃掉年化 {LOST_SHARE:.0%} 时的本金："]
        for model in models:
            for coefficient in COEFFICIENTS[1:]:
                keep = (table["window"] == window) & (table["model"] == model) & (table["y"] == coefficient)
                part = table[keep].sort_values("capital")
                size = capital_losing(LOST_SHARE, part["capital"].tolist(), part["share_lost"].tolist())
                mark = "（主结果）" if coefficient == MAIN_COEFFICIENT else ""
                lines.append(f"- {model}，Y = {coefficient:g}{mark}：{size}")
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
