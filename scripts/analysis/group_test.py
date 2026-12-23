"""Does a group of factors add to a factor set? Paired comparison of two walk-forwards trained with the same seeds.

Usage, from the project root (each run is a folder under ``runs/walk-forward``):

    python scripts/analysis/group_test.py --base RUN [RUN ...] --new RUN [RUN ...]
        [--base-blend RUN --new-blend RUN] [--preselected] [--output runs/factor_sets/<name>/group_test]

``--base`` and ``--new`` list the runs without and with the group, in the same seed order. Their predictions are
averaged as ``blend_runs.py`` does. Each day, on the stocks both averages score that have a label (next open to the
open after, no costs; stocks without one are dropped before the top is chosen), two numbers are taken for each side:
the Rank IC, and the mean label of the ``TOP_SHARE`` highest scores. The verdicts use the daily differences, new minus
base, and their Newey-West t; see ``docs/group-test.md``:

* new rule: in 2015-2021 the Rank IC difference has t >= 3 and the top-10% difference t >= 2; from 2022 on,
  looked at once, both differences are above zero;
* new rule with ``--preselected``, for factors picked on 2015-2021 results: those years do not count, and from 2022 on
  both differences have t >= 2;
* old rule (needs ``--base-blend`` and ``--new-blend``, reported top50/drop5 like every seed run): from 2022 on the net
  annual return is higher for every seed pair, and the blends' daily net return difference has t >= 2.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blend_runs import KEYS, blend  # noqa: E402

NW_LAG = 5
TOP_SHARE = 0.10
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


def differences(daily: pd.DataFrame) -> pd.DataFrame:
    """Mean, standard error and t of new minus base in every window; label means are annualised by 252 days."""
    table = []
    for metric, scale in (("rank_ic", 1.0), ("top", 252.0)):
        gap = daily[f"{metric}_new"] - daily[f"{metric}_base"]
        for window, (start, end) in WINDOWS.items():
            mean, error, t = newey_west(gap.loc[start:end])
            table.append({"metric": metric, "window": window, "difference": mean * scale, "se": error * scale, "t": t})
    return pd.DataFrame(table).set_index(["metric", "window"])


def new_rule(table: pd.DataFrame, preselected: bool = False) -> bool:
    early, late = "2015-2021", "2022+"
    if preselected:
        return bool(table.loc[("rank_ic", late), "t"] >= 2 and table.loc[("top", late), "t"] >= 2)
    return bool(
        table.loc[("rank_ic", early), "t"] >= 3
        and table.loc[("top", early), "t"] >= 2
        and table.loc[("rank_ic", late), "difference"] > 0
        and table.loc[("top", late), "difference"] > 0
    )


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


def load_labels(root: Path, years: range) -> pd.DataFrame:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "factor_selection"))
    from rolling_screen import load_targets

    canonical = root / "data" / "canonical"
    parts = [load_targets(canonical, year)[[*KEYS, "label"]] for year in years
             if (canonical / "bars" / f"year={year}" / "bars.parquet").exists()]
    return pd.concat(parts, ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default=".")
    parser.add_argument("--base", nargs="+", required=True)
    parser.add_argument("--new", nargs="+", required=True)
    parser.add_argument("--base-blend")
    parser.add_argument("--new-blend")
    parser.add_argument("--preselected", action="store_true", help="the factors were picked on 2015-2021 results")
    parser.add_argument("--output")
    args = parser.parse_args()
    if len(args.base) != len(args.new):
        parser.error("--base and --new must list the same seeds")
    if bool(args.base_blend) != bool(args.new_blend):
        parser.error("--base-blend and --new-blend go together")
    root = Path(args.root).resolve()
    runs = root / "runs" / "walk-forward"
    base, new = [runs / run for run in args.base], [runs / run for run in args.new]
    scores = []
    for side in (base, new):
        frames = [pd.read_parquet(run / "predictions.parquet", columns=[*KEYS, "score"]) for run in side]
        frame = blend(frames) if len(frames) > 1 else frames[0].assign(datetime=pd.to_datetime(frames[0]["datetime"]))
        scores.append(frame)
    years = scores[0]["datetime"].dt.year
    daily = daily_metrics(*scores, load_labels(root, range(years.min(), years.max() + 1)))
    table = differences(daily)
    lines = [f"days {len(daily)}, {daily.index[0].date()} to {daily.index[-1].date()}", table.to_string(),
             f"NEW RULE{' (preselected)' if args.preselected else ''}: "
             f"{'PASS' if new_rule(table, args.preselected) else 'FAIL'}"]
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
