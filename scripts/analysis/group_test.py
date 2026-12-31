"""Does a group of factors add to a factor set? Paired comparison of two walk-forwards trained with the same seeds.

Usage, from the project root (each run is a folder under ``runs/walk-forward``):

    python scripts/analysis/group_test.py --group NAME --base RUN [RUN ...] --new RUN [RUN ...]
        [--base-blend RUN --new-blend RUN] [--label-days 1] [--output runs/factor_sets/<name>/group_test]

``--base`` and ``--new`` list the runs without and with the group, in the same seed order. Their predictions are
averaged as ``blend_runs.py`` does. Each day, on the stocks both averages score that have a label (next open to the
open after, no costs; stocks without one are dropped before the top is chosen), two numbers are taken for each side:
the Rank IC, and the mean label of the ``TOP_SHARE`` highest scores. The verdicts use the daily differences, new minus
base, and their Newey-West t; see ``docs/group-test.md``. For models trained on the 5- or 20-day label,
``--label-days`` judges them on that label, with twice as many Newey-West lags because the labels overlap:

* new rule (since 2026-12-24): both differences are above zero in 2015-2021; from 2022 on, looked at once, both have
  t >= 2, and the Rank IC's t also passes Bonferroni over every group ever tried (the rows of
  ``docs/group-trials.csv``, where ``--group`` must be entered before its runs start);
* old rule (needs ``--base-blend`` and ``--new-blend``, reported top50/drop5 like every seed run): from 2022 on the net
  annual return is higher for every seed pair, and the blends' daily net return difference has t >= 2.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blend_runs import KEYS, blend  # noqa: E402
from multiple_testing import LEDGER, bonferroni_t, tried_groups  # noqa: E402

NW_LAG = 5
TOP_SHARE = 0.10
MIN_SEEDS = 5
# Settings every run of a comparison shares. The thread count changes LightGBM's summation order, so its results too.
SETTINGS = {
    "universe": lambda m: m["universe"],
    "horizon": lambda m: m["horizon"],
    "model": lambda m: {**m["model_config"].get("kwargs", {}), "seed": None},
    "train years": lambda m: m["train_years"],
    "first and last day": lambda m: [m["windows"][i]["segments"]["test"][i] for i in (0, -1)],
}
MIN_STOCKS = 100
WINDOWS = {"2015-2021": ("2015-01-01", "2021-12-31"), "2017-2021": ("2017-01-01", "2021-12-31"),
           "2022+": ("2022-01-01", "2100-01-01")}


def newey_west(series: pd.Series, lag: int = NW_LAG) -> tuple[float, float, float]:
    """Mean, Newey-West (Bartlett) standard error and t of the mean of a daily series."""
    values = series.dropna().to_numpy(dtype=np.float64)
    if len(values) <= lag + 1:
        return float("nan"), float("nan"), float("nan")
    centred = values - values.mean()
    variance = centred @ centred / len(values)
    for step in range(1, lag + 1):
        variance += 2.0 * (1.0 - step / (lag + 1)) * (centred[step:] @ centred[:-step]) / len(values)
    error = math.sqrt(max(variance, 0.0) / len(values))
    mean = float(values.mean())
    return mean, error, mean / error if error > 0 else float("nan")


def daily_metrics(base: pd.DataFrame, new: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """Per day, the Rank IC and top-share mean label of both score frames on the labelled rows both score."""
    rows = base.merge(new, on=KEYS, suffixes=("_base", "_new")).merge(labels, on=KEYS).dropna()
    result = {}
    for day, frame in rows.groupby("datetime"):
        if len(frame) < MIN_STOCKS:
            continue
        count = max(1, round(len(frame) * TOP_SHARE))
        label_rank = frame["label"].rank()
        row = {}
        for side in ("base", "new"):
            score = frame.sort_values("instrument")[f"score_{side}"]
            row[f"rank_ic_{side}"] = score.rank().corr(label_rank)
            top = score.sort_values(ascending=False, kind="stable").index[:count]
            row[f"top_{side}"] = frame.loc[top, "label"].mean()
        result[day] = row
    return pd.DataFrame.from_dict(result, orient="index").sort_index()


def differences(daily: pd.DataFrame, label_days: int = 1) -> pd.DataFrame:
    """Mean, standard error and t of new minus base in every window; label means are annualised by 252 days."""
    lag = max(NW_LAG, 2 * label_days)
    table = []
    for metric, scale in (("rank_ic", 1.0), ("top", 252.0 / label_days)):
        gap = daily[f"{metric}_new"] - daily[f"{metric}_base"]
        for window, (start, end) in WINDOWS.items():
            mean, error, t = newey_west(gap.loc[start:end], lag)
            table.append({"metric": metric, "window": window, "difference": mean * scale, "se": error * scale, "t": t})
    return pd.DataFrame(table).set_index(["metric", "window"])


def new_rule(table: pd.DataFrame, tests: int) -> bool:
    """``tests``: how many groups were tried in all, this one included."""
    return bool(
        table.loc[("rank_ic", "2015-2021"), "difference"] > 0
        and table.loc[("top", "2015-2021"), "difference"] > 0
        and table.loc[("rank_ic", "2022+"), "t"] >= max(2.0, bonferroni_t(tests))
        and table.loc[("top", "2022+"), "t"] >= 2
    )


def unpaired(base: list[dict], new: list[dict]) -> list[str]:
    """What keeps the runs (their ``walk_forward.json``) from being a fair test of a group, in words."""
    problems = []
    for index, (before, after) in enumerate(zip(base, new, strict=True), 1):
        if before.get("seed") != after.get("seed"):
            problems.append(f"pair {index} has seeds {before.get('seed')} and {after.get('seed')}")
    for side, manifests in (("--base", base), ("--new", new)):
        seeds = {manifest.get("seed") for manifest in manifests}
        if len(seeds) < MIN_SEEDS:
            problems.append(f"{side} has {len(seeds)} different seeds, not {MIN_SEEDS}")
        if len({manifest["factor_set"] for manifest in manifests}) > 1:
            problems.append(f"{side} mixes factor sets")
    first = base[0]
    for field, value in SETTINGS.items():
        expected = value(first)
        different = [m for m in (*base, *new) if value(m) != expected]
        if different:
            problems.append(f"{field} differs: {expected} and {value(different[0])}")
    if first["universe"] != "main":
        problems.append(f"universe is {first['universe']}, not main")
    return problems


def net_returns(run: Path) -> pd.Series:
    portfolio = pd.read_parquet(run / "portfolio.parquet")
    index = pd.DatetimeIndex(pd.to_datetime(portfolio["datetime"]))
    return pd.Series((portfolio["return"] - portfolio["cost"]).to_numpy(dtype=np.float64), index=index).sort_index()


def annual(net: pd.Series) -> float:
    return float((1.0 + net).prod() ** (252 / len(net)) - 1.0)


def net_comparison(base: list[Path], new: list[Path], base_blend: Path, new_blend: Path) -> tuple[pd.DataFrame, bool]:
    """Net returns from 2022 on: each seed pair, the mean of the pairs and the blends, and the old rule's verdict."""
    start, end = WINDOWS["2022+"]
    pairs = [(net_returns(b).loc[start:end], net_returns(n).loc[start:end]) for b, n in zip(base, new, strict=True)]
    blends = (net_returns(base_blend).loc[start:end], net_returns(new_blend).loc[start:end])
    rows = {}
    for name, (without, with_group) in {**{f"pair {i}": p for i, p in enumerate(pairs, 1)}, "blend": blends}.items():
        mean, error, t = newey_west(with_group - without)
        rows[name] = {"annual_base": annual(without), "annual_new": annual(with_group),
                      "daily_diff_x252": mean * 252, "se": error * 252, "t": t}
    mean, error, t = newey_west(pd.concat([n - b for b, n in pairs], axis=1).mean(axis=1))
    rows["mean of pairs"] = {"annual_base": float("nan"), "annual_new": float("nan"),
                             "daily_diff_x252": mean * 252, "se": error * 252, "t": t}
    table = pd.DataFrame(rows).T
    seeds = table[table.index.str.startswith("pair ")]
    passed = bool((seeds["annual_new"] > seeds["annual_base"]).all() and table.loc["blend", "t"] >= 2)
    return table, passed


def load_labels(root: Path, years: range, days: int = 1) -> pd.DataFrame:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "factor_selection"))
    from rolling_screen import load_targets

    canonical = root / "data" / "canonical"
    parts = [load_targets(canonical, year, days)[[*KEYS, "label"]] for year in years
             if (canonical / "bars" / f"year={year}" / "bars.parquet").exists()]
    return pd.concat(parts, ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default=".")
    parser.add_argument("--group", required=True, help="the group's name in docs/group-trials.csv")
    parser.add_argument("--base", nargs="+", required=True)
    parser.add_argument("--new", nargs="+", required=True)
    parser.add_argument("--base-blend")
    parser.add_argument("--new-blend")
    parser.add_argument("--label-days", type=int, default=1, choices=(1, 5, 20))
    parser.add_argument("--output")
    parser.add_argument("--allow-unpaired", action="store_true",
                        help="judge runs that differ in more than the group (say so with the result)")
    args = parser.parse_args()
    if len(args.base) != len(args.new):
        parser.error("--base and --new must list the same seeds")
    if bool(args.base_blend) != bool(args.new_blend):
        parser.error("--base-blend and --new-blend go together")
    root = Path(args.root).resolve()
    tried = tried_groups(root)
    if args.group not in set(tried["group"]):
        parser.error(f"enter {args.group} in {LEDGER.as_posix()} first, so that it counts as tried")
    runs = root / "runs" / "walk-forward"
    base, new = [runs / run for run in args.base], [runs / run for run in args.new]
    problems = unpaired(*([json.loads((run / "walk_forward.json").read_text(encoding="utf-8")) for run in side]
                          for side in (base, new)))
    if problems and not args.allow_unpaired:
        parser.error("the runs cannot be compared: " + "; ".join(problems))
    scores = []
    for side in (base, new):
        frames = [pd.read_parquet(run / "predictions.parquet", columns=[*KEYS, "score"]) for run in side]
        frame = blend(frames) if len(frames) > 1 else frames[0].assign(datetime=pd.to_datetime(frames[0]["datetime"]))
        scores.append(frame)
    years = scores[0]["datetime"].dt.year
    daily = daily_metrics(*scores, load_labels(root, range(years.min(), years.max() + 1), args.label_days))
    table = differences(daily, args.label_days)
    bar = max(2.0, bonferroni_t(len(tried)))
    lines = [f"days {len(daily)}, {daily.index[0].date()} to {daily.index[-1].date()}", table.to_string(),
             f"{len(tried)} groups tried, so the Rank IC needs t >= {bar:.2f} from 2022 on",
             f"NEW RULE: {'PASS' if new_rule(table, len(tried)) else 'FAIL'}"]
    if args.base_blend:
        net, passed = net_comparison(base, new, runs / args.base_blend, runs / args.new_blend)
        lines += [net.to_string(), f"OLD RULE: {'PASS' if passed else 'FAIL'}"]
    print("\n".join(lines))
    if args.output:
        output = root / args.output
        output.mkdir(parents=True, exist_ok=True)
        daily.to_csv(output / "daily.csv", index_label="datetime")
        (output / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
