"""Is a model that predicts a month and trades once a month better than the daily one? See ``docs/monthly-model.md``.

Usage (project root, rquant environment), after five 20-day-label walk-forward runs per factor set, seeds 42 to 46:

    python scripts/analysis/monthly_model.py --root . --tag m1 --daily <REPORTED BLEND> --month <5 RUNS>
        --month-oap <5 RUNS>

``--daily`` is the reported blend of the 1-day-label model (top 50, at most 5 swaps a day). Each monthly version
averages its five seeds and moves the whole book to that day's top 50 every 20 trading days. The day such a book
starts on is luck, so each version is run ``len(STARTS)`` times, starting 4 trading days apart, and its return is the
mean of those books, as if the money were split evenly between them. ``day_slow`` trades the daily model's own
scores once a month: it shows how much comes from trading less often and how much from the monthly label.

Writes ``runs/rules/monthly-<tag>/summary.md`` and skips finished backtests, so the same command resumes.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from blend_runs import KEYS, blend  # noqa: E402
from bootstrap_metrics import bootstrap  # noqa: E402
from label_ideas import OUT_OF_SAMPLE, SEEDS, _backtest, _net, _predictions, judge_main  # noqa: E402

from rquant.workflow.rule_strategies import window_metrics  # noqa: E402

HOLD_DAYS = 20
STARTS = (0, 4, 8, 12, 16)
FACTOR_SETS = {"month": "jq240_paper_alpha", "month_oap": "jq240_paper_alpha_oap_dedup"}
LABELS = {
    "daily": "现在的日频模型，每天最多换 5",
    "month": "月度模型，267 列",
    "month_oap": "月度模型，加去重后的 oap 共 339 列",
    "day_slow": "日频模型的分数，每月换一次",
    "half": "日频和月度（267 列）各一半钱",
}
JUDGED = ("month", "month_oap")
PERIODS = (("2015 年以后", "2015-01-01", None), ("2015 至 2021 年", "2015-01-01", "2021-12-31"),
           ("2020 年以后", "2020-01-01", None), ("2022 年以后", OUT_OF_SAMPLE, None))


def drop_first_days(scores: pd.DataFrame, days: int) -> pd.DataFrame:
    """``scores`` without its first ``days`` dates, so a book rebalanced from the first date starts later."""
    dates = np.sort(scores["datetime"].unique())
    return scores[scores["datetime"] >= dates[days]].reset_index(drop=True)


def tranche_mean(books: list[pd.Series]) -> pd.Series:
    """Daily mean return of the books, from the day all of them are running."""
    return pd.concat(books, axis=1).dropna().mean(axis=1)


def sharpe_gain(base: pd.Series, new: pd.Series) -> dict[str, float]:
    """Sharpe of ``new`` minus that of ``base``, with its middle 95% under a paired block bootstrap."""
    row = bootstrap(pd.DataFrame({"base": base, "new": new})).loc[("new - base", "sharpe")]
    return {"gain": float(row["value"]), "low": float(row["low"]), "high": float(row["high"])}


def check_member(name: str, manifest: dict, factor_set: str, seed: int) -> None:
    wanted = {"universe": "main", "model": "lgb", "horizon": "20d", "factor_set": factor_set, "seed": seed}
    wrong = {key: manifest.get(key) for key, value in wanted.items() if manifest.get(key) != value}
    if wrong or manifest.get("excluded_factors") or manifest.get("size_neutral_label"):
        raise SystemExit(f"{name} is not the 20-day {factor_set} run of seed {seed}: {wrong}")


def _cells(net: pd.Series) -> str:
    cells = []
    for _, start, end in PERIODS:
        row = window_metrics(net.loc[start:end])
        cells.append(f"{row['annual']:.1%}/{row['sharpe']:.2f}/{row['max_drawdown']:.1%}")
    return " | ".join(cells)


def _turnover(run_dir: Path) -> float:
    """Traded value over the account, both sides, per year."""
    return float(pd.read_parquet(run_dir / "portfolio.parquet", columns=["turnover"])["turnover"].mean() * 252)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default=".")
    parser.add_argument("--tag", required=True)
    parser.add_argument("--daily", required=True, help="reported blend of the 1-day-label model")
    for name in FACTOR_SETS:
        parser.add_argument(f"--{name.replace('_', '-')}", nargs=len(SEEDS), required=True, metavar="RUN",
                            help="20-day-label runs, seeds 42 to 46 in order")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    runs = root / "runs" / "walk-forward"
    out = root / "runs" / "rules" / f"monthly-{args.tag}"
    scores = {}
    for name, factor_set in FACTOR_SETS.items():
        for run, seed in zip(getattr(args, name), SEEDS, strict=True):
            manifest = json.loads((runs / run / "walk_forward.json").read_text(encoding="utf-8"))
            check_member(run, manifest, factor_set, seed)
        scores[name] = blend([_predictions(runs / run) for run in getattr(args, name)])
    scores["day_slow"] = _predictions(runs / args.daily)

    net, books, turnover = {"daily": _net(runs / args.daily)}, {}, {"daily": _turnover(runs / args.daily)}
    for name, frame in scores.items():
        books[name], traded = [], []
        for start in STARTS:
            target = runs / f"monthly-{args.tag}-{name}-start{start}"
            command = ["-m", "rquant", "--root", str(root), "--universe", "main", "report", target.name,
                       "--topk", "50", "--n-drop", "50", "--rebalance-days", str(HOLD_DAYS)]
            source = {"kind": "monthly-model", "signal": name, "start": start,
                      "horizon": "1d" if name == "day_slow" else "20d"}
            _backtest(target, drop_first_days(frame[[*KEYS, "score"]], start), source, command)
            books[name].append(_net(target))
            traded.append(_turnover(target))
        net[name] = tranche_mean(books[name])
        turnover[name] = float(np.mean(traded))
    net["half"] = (net["daily"] + net["month"]).dropna() / 2
    days = pd.concat(net.values(), axis=1).dropna().index
    net = {name: series.loc[days] for name, series in net.items()}

    lines = [f"# 月度模型对日频模型（{args.tag}，沪深主板，5 个种子平均，top50，100 万）", "",
             f"{days[0].date()} 至 {days[-1].date()}；月度的每 {HOLD_DAYS} 个交易日全部换一次，"
             f"{len(STARTS)} 个起始日平均", "",
             "| 版本 | " + " | ".join(period for period, _, _ in PERIODS) + " | 每年双边换手 |",
             "| --- | " + "--- | " * (len(PERIODS) + 1)]
    for name, label in LABELS.items():
        traded = f"{turnover[name]:.0f} 倍" if name in turnover else ""
        lines.append(f"| {label} | {_cells(net[name])} | {traded} |")
    lines += ["", "不同起始日，2022 年以后年化："]
    for name, series in books.items():
        each = "、".join(f"{window_metrics(book.loc[OUT_OF_SAMPLE:])['annual']:.1%}" for book in series)
        lines.append(f"- {LABELS[name]}：{each}")
    lines += ["", "判定："]
    verdicts = {}
    for name in JUDGED:
        row = verdicts[name] = judge_main(net["daily"], net[name])
        lines.append(f"- {LABELS[name]}减日频：2022 年以后每年 {row['diff_2022']:+.1%}（t {row['t_2022']:.2f}），"
                     f"2015 至 2021 年每年 {row['diff_before']:+.1%}，{'通过' if row['passed'] else '没通过'}")
    before = sharpe_gain(net["daily"].loc[:"2021-12-31"], net["half"].loc[:"2021-12-31"])
    after = sharpe_gain(net["daily"].loc[OUT_OF_SAMPLE:], net["half"].loc[OUT_OF_SAMPLE:])
    passed = after["low"] > 0 and before["gain"] > 0
    verdicts["half"] = {"before": before, "after": after, "passed": passed}
    lines.append(f"- 各一半钱的 Sharpe 减日频：2022 年以后 {after['gain']:+.2f}（95% 区间 {after['low']:+.2f} 至 "
                 f"{after['high']:+.2f}），2015 至 2021 年 {before['gain']:+.2f}，{'通过' if passed else '没通过'}")
    correlation = net["daily"].loc[OUT_OF_SAMPLE:].corr(net["month"].loc[OUT_OF_SAMPLE:])
    lines.append(f"- 日频和月度（267 列）2022 年以后日收益相关 {correlation:.2f}")
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(net).to_csv(out / "daily_net.csv", index_label="datetime")
    (out / "verdicts.json").write_text(json.dumps(verdicts, indent=2), encoding="utf-8")
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
