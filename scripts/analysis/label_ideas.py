"""Test the two training-label ideas of ``docs/auto-research-week.md`` against the 1-day-label model.

- ``mix5d``: the 1-day and the 5-day model's daily percentile ranks, half each.
- ``sizeneutral``: the model trained on the return minus its market-value decile's mean return.

Usage (project root, rquant environment), after five walk-forward runs of each kind, seeds 42 to 46 in that order:

    python scripts/analysis/label_ideas.py main --root . --tag w1 --base <5 RUNS> --five <5 RUNS> --neutral <5 RUNS>
    python scripts/analysis/label_ideas.py live --root . --tag w1 --gru <RUN> --reference poolsize-pool1-gru_paper-1000

``main`` averages each kind's five seeds and backtests on the main board (top 50, at most 5 swaps a day). ``live``
takes the ideas that passed ``main`` and puts each seed into the GRU half-and-half version (1,000 smallest stocks,
200k CNY, square-root impact with Y = 1). Its base must first pick the same stocks as ``--reference``. Both write
their verdict by the rules fixed in the document to ``runs/rules/ideas-<tag>/``, skip finished backtests, and resume
with the same command.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from blend_runs import KEYS, blend  # noqa: E402
from microcap_pool_size import SETUP, newey_west_t, pool_scores  # noqa: E402
from rule_strategies import LOOKBACK_YEARS, UNIVERSE, _complete, _pivot, load_panels  # noqa: E402

from rquant.workflow.rule_strategies import (  # noqa: E402
    RuleParams,
    scores_to_predictions,
    top_n,
    tradable_base,
    window_metrics,
)

SEEDS = (42, 43, 44, 45, 46)
FACTOR_SET = "jq240_paper_alpha"
# What the walk-forward manifests of each kind must say.
KINDS = {
    "base": {"horizon": "1d", "size_neutral_label": False},
    "five": {"horizon": "5d", "size_neutral_label": False, "predict_every_day": True},
    "neutral": {"horizon": "1d", "size_neutral_label": True},
}
IDEAS = {"mix5d": "1 日和 5 日标签各半", "sizeneutral": "标签减同市值组平均"}
OUT_OF_SAMPLE = "2022-01-01"
T_MAIN = 2.24
T_LIVE = 2.0
LIVE_START = "2020-01-01"
LIVE_POOL = 1000
LIVE_CAPITAL = 200_000
LIVE_IMPACT = 1.0
# The live base must hold the reference's top 50 on at least this share of days.
SAME_DAYS = 0.99
HERE = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    board = commands.add_parser("main")
    board.add_argument("--root", default=".")
    board.add_argument("--tag", required=True)
    for kind in KINDS:
        board.add_argument(f"--{kind}", nargs=len(SEEDS), required=True, metavar="RUN", help="seeds 42 to 46, in order")
    live = commands.add_parser("live")
    live.add_argument("--root", default=".")
    live.add_argument("--tag", required=True)
    live.add_argument("--gru", required=True, help="run with the 5-minute GRU's main-board predictions")
    live.add_argument("--reference", required=True, help="backtested run of the current GRU + paper-factor version")
    args = parser.parse_args()
    {"main": _main, "live": _live}[args.command](args)


def percentile_mix(first: pd.DataFrame, second: pd.DataFrame, how: str = "inner") -> pd.DataFrame:
    """The mean of the two scores' percentile ranks within each day, on the rows both score (``how="left"``: on the
    rows of ``first``, where a row ``second`` lacks keeps its rank in ``first``, as ``minute_gru.py`` does)."""
    joined = first[[*KEYS, "score"]].merge(second[[*KEYS, "score"]], on=KEYS, how=how, validate="1:1").set_index(KEYS)
    if joined.empty:
        raise ValueError("The two scores share no rows")
    ranks = joined.sort_index().groupby(level="datetime").rank(pct=True)
    return ranks.mean(axis=1).rename("score").reset_index()


def idea_scores(base: pd.DataFrame, five: pd.DataFrame, neutral: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return {"base": base, "mix5d": percentile_mix(base, five), "sizeneutral": neutral}


def judge_main(base: pd.Series, idea: pd.Series) -> dict[str, float | bool]:
    """Both rules for an idea on the main board, from the two runs' daily net returns."""
    diff = idea - base
    after, before = diff[diff.index >= OUT_OF_SAMPLE], diff[diff.index < OUT_OF_SAMPLE]
    t = newey_west_t(after)
    return {
        "diff_2022": float(after.mean() * 252),
        "t_2022": t,
        "diff_before": float(before.mean() * 252),
        "passed": bool(t >= T_MAIN and before.mean() > 0),
    }


def judge_live(pairs: list[tuple[pd.Series, pd.Series]]) -> dict[str, float | bool | list[float]]:
    """The live rule: the seeds' (base, idea) daily net return differences, averaged over the seeds."""
    diffs = pd.concat([idea - base for base, idea in pairs], axis=1)
    diffs = diffs[diffs.index >= OUT_OF_SAMPLE]
    t = newey_west_t(diffs.mean(axis=1))
    return {
        "diff_2022": float(diffs.mean(axis=1).mean() * 252),
        "t_2022": t,
        "seeds": [float(value) for value in diffs.mean() * 252],
        "passed": bool(t >= T_LIVE),
    }


def check_member(name: str, manifest: dict, kind: str, seed: int) -> None:
    """Refuse a run that is not ``kind``'s model with ``seed``; older manifests lack the two new keys."""
    wanted = {"universe": UNIVERSE, "factor_set": FACTOR_SET, "model": "lgb", "seed": seed, **KINDS[kind]}
    found = {"size_neutral_label": False, **manifest}
    wrong = {key: found.get(key) for key, value in wanted.items() if found.get(key) != value}
    if wrong:
        raise SystemExit(f"{name} is not the {kind} run of seed {seed}: {wrong}")


def _predictions(run_dir: Path) -> pd.DataFrame:
    frame = pd.read_parquet(run_dir / "predictions.parquet", columns=[*KEYS, "score"]).dropna(subset=["score"])
    frame["datetime"] = pd.to_datetime(frame["datetime"])
    return frame


def _net(run_dir: Path) -> pd.Series:
    port = pd.read_parquet(run_dir / "portfolio.parquet")
    port = port.set_index(pd.to_datetime(port["datetime"]))
    return (port["return"] - port["cost"]).astype(float)


def _backtest(target: Path, predictions: pd.DataFrame, source: dict, command: list[str]) -> None:
    """Write ``target`` and run ``command`` (a script and its arguments) on it, unless it is complete."""
    if _complete(target):
        print(f"done already: {target.name}", flush=True)
        return
    target.mkdir(parents=True, exist_ok=True)
    predictions.to_parquet(target / "predictions.parquet", index=False)
    manifest = {"status": "complete", "kind": "label-idea", "universe": UNIVERSE, "horizon": "1d", **source}
    (target / "walk_forward.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    with (target / "backtest.log").open("w", encoding="utf-8") as log:
        subprocess.run([sys.executable, *command], check=True, stdout=log, stderr=subprocess.STDOUT)
    print(f"finished: {target.name}", flush=True)


def _main(args: argparse.Namespace) -> None:
    root = Path(args.root).resolve()
    runs = root / "runs" / "walk-forward"
    out = root / "runs" / "rules" / f"ideas-{args.tag}"
    members = {kind: getattr(args, kind) for kind in KINDS}
    averages = {}
    for kind, names in members.items():
        for name, seed in zip(names, SEEDS, strict=True):
            manifest = json.loads((runs / name / "walk_forward.json").read_text(encoding="utf-8"))
            check_member(name, manifest, kind, seed)
        averages[kind] = blend([_predictions(runs / name) for name in names])
    out.mkdir(parents=True, exist_ok=True)
    (out / "members.json").write_text(json.dumps(members, indent=2), encoding="utf-8")
    net = {}
    for name, scores in idea_scores(**averages).items():
        target = runs / f"ideas-{args.tag}-main-{name}"
        command = [str(HERE / "rule_strategies.py"), "one", "--root", str(root), "--run-dir", str(target)]
        _backtest(target, scores, {"signal": name, "members": members}, [*command, "--setup", "top50-drop5"])
        net[name] = _net(target)
    verdicts = {idea: judge_main(net["base"], net[idea]) for idea in IDEAS}
    (out / "main.json").write_text(json.dumps(verdicts, indent=2), encoding="utf-8")
    lines = [f"# 两个标签想法，沪深主板（{args.tag}，5 个种子平均，top50 每天最多换 5）", ""]
    lines += ["| 版本 | 2015 年以后 | 2020 年以后 | 2022 年以后 |", "| --- | --- | --- | --- |"]
    for name, series in net.items():
        cells = []
        for start in ("2015-01-01", "2020-01-01", OUT_OF_SAMPLE):
            row = window_metrics(series[series.index >= start])
            cells.append(f"{row['annual']:.1%}/{row['sharpe']:.2f}/{row['max_drawdown']:.1%}")
        lines.append(f"| {IDEAS.get(name, '基准')} | " + " | ".join(cells) + " |")
    lines += ["", f"通过要两条都满足：2022 年以后日净收益差 t ≥ {T_MAIN}，2015 至 2021 年的差大于 0。", ""]
    for idea, row in verdicts.items():
        lines.append(
            f"- {IDEAS[idea]}：2022 年以后每年 {row['diff_2022']:+.1%}（t {row['t_2022']:.2f}），"
            f"2015 至 2021 年每年 {row['diff_before']:+.1%}，{'通过' if row['passed'] else '没通过'}"
        )
    _write(out / "main.md", lines)


def _live(args: argparse.Namespace) -> None:
    root = Path(args.root).resolve()
    runs = root / "runs" / "walk-forward"
    out = root / "runs" / "rules" / f"ideas-{args.tag}"
    members = json.loads((out / "members.json").read_text(encoding="utf-8"))
    verdicts = json.loads((out / "main.json").read_text(encoding="utf-8"))
    passed = [idea for idea, row in verdicts.items() if row["passed"]]
    if not passed:
        print("主板上没有想法通过，不用比实盘口径")
        return
    gru = _predictions(runs / args.gru)
    seeds = {kind: [_predictions(runs / name) for name in names] for kind, names in members.items()}
    reference = _predictions(runs / args.reference)
    end = reference["datetime"].max()
    first = pd.Timestamp(LIVE_START) - pd.DateOffset(years=LOOKBACK_YEARS)
    panels = load_panels(root / "data" / "canonical", first, end)
    close = panels["close"]
    base = tradable_base(panels["member"], panels["raw_close"], panels["amount"], RuleParams())

    def in_pool(lgb: pd.DataFrame) -> pd.DataFrame:
        model = _pivot(percentile_mix(gru, lgb, how="left"), "score", close.index, close.columns)
        score = pool_scores(model, base, panels["total_mv"], LIVE_POOL)
        return score.loc[(score.index >= LIVE_START) & (score.index <= end)]

    ours = top_n(in_pool(blend(seeds["base"])), SETUP["topk"])
    theirs = top_n(_pivot(reference, "score", ours.index, ours.columns), SETUP["topk"])
    same = float((ours == theirs).all(axis=1).mean())
    print(f"每天前 {SETUP['topk']} 名和 {args.reference} 完全相同的天数：{same:.1%}", flush=True)
    if same < SAME_DAYS:
        raise SystemExit("五个种子平均的基准和参照版本选股不同，先查原因（GRU 的 run、缺失行的处理）")
    net: dict[str, list[pd.Series]] = {name: [] for name in ("base", *passed)}
    for position, seed in enumerate(SEEDS):
        scores = idea_scores(**{kind: frames[position] for kind, frames in seeds.items()})
        for name in net:
            target = runs / f"ideas-{args.tag}-live-{name}-{seed}"
            command = [str(HERE / "impact_cost.py"), "one", "--root", str(root), "--run-dir", str(target)]
            command += ["--capital", str(LIVE_CAPITAL), "--coefficient", str(LIVE_IMPACT)]
            predictions = scores_to_predictions(in_pool(scores[name]), LIVE_START, end)
            _backtest(target, predictions, {"signal": name, "seed": seed, "gru": args.gru}, command)
            net[name].append(_net(target))
    verdicts = {idea: judge_live(list(zip(net["base"], net[idea], strict=True))) for idea in passed}
    (out / "live.json").write_text(json.dumps(verdicts, indent=2), encoding="utf-8")
    setup = f"最小 {LIVE_POOL} 只、20 万、Y = {LIVE_IMPACT:g}，GRU 占一半"
    lines = [f"# 两个标签想法，新版实盘口径（{args.tag}，{setup}）", ""]
    lines += [f"通过要满足：2022 年以后 5 对种子的日净收益差取平均，t ≥ {T_LIVE:g}。", ""]
    for idea, row in verdicts.items():
        each = "、".join(f"{value:+.1%}" for value in row["seeds"])
        lines.append(
            f"- {IDEAS[idea]}：每年 {row['diff_2022']:+.1%}（t {row['t_2022']:.2f}），"
            f"各种子 {each}，{'通过' if row['passed'] else '没通过'}"
        )
    _write(out / "live.md", lines)


def _write(path: Path, lines: list[str]) -> None:
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
