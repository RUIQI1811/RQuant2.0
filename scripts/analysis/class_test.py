"""Which classes of a factor group do the work? Retrain without one class at a time and compare with the full set.

Usage, from the project root (runs are folders under ``runs/walk-forward``):

    python scripts/analysis/class_test.py plan [--seeds 42 43 44 45 46] [--drop CLASS[,CLASS] ...]
    python scripts/analysis/class_test.py judge --full RUN [RUN ...] --without RUN [RUN ...]
        [--output runs/factor_sets/<name>/class_test]

``plan`` prints one ``rquant walk-forward`` command per class and seed (``--drop`` prints the given classes instead,
several joined by a comma being left out together). ``judge`` reads which columns each run left out from its
``walk_forward.json``, averages the seeds of each class as ``blend_runs.py`` does, and takes the daily differences,
full set minus the set without the class, of the Rank IC and the top-10% mean label (``group_test.py``). The runs of
every class must have the seeds of ``--full``. The rule was fixed before any of these runs; see ``docs/group-test.md``:

* works: the Rank IC difference has t >= 3 over all days and t >= 2 from 2022 on, and the top-10% difference is above
  zero from 2022 on;
* faded: the Rank IC difference has t >= 3 in 2017-2021 but t < 2 from 2022 on;
* cannot tell: anything else;
* several classes left out together can go when, from 2022 on, the Rank IC difference is below 0.001 with t < 2 and the
  top-10% difference has t < 2.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blend_runs import KEYS, blend  # noqa: E402
from group_test import daily_metrics, load_labels, newey_west  # noqa: E402

FACTOR_SET = "jq240_paper_alpha"
# One-minute bars start in 2016-07, so 2017 is the first year every class can matter.
FIRST_YEAR = 2017
THROUGH = "2026-12-08"
WINDOWS = {"all": ("2017-01-01", "2100-01-01"), "2017-2021": ("2017-01-01", "2021-12-31"),
           "2022+": ("2022-01-01", "2100-01-01")}

# paper_alpha by what the column measures, from the papers' descriptions alone (2026-12-23, before any run).
PAPER_ALPHA_CLASSES: dict[str, tuple[str, ...]] = {
    "peers": ("code_nb_10", "code_nb_res_10", "peer_gap_1", "peer_gap_5", "peer_gap_21", "similar_ret_21"),
    "limits": ("up_close_20", "up_fail_20", "down_close_20", "up_hit_120", "limit_beta_120"),
    "salience": ("salience_20", "salience_chg_20", "ideal_amp_20"),
    "minute_price": ("apm_20", "signed_jump_20", "jump_mean_20", "jump_std_20", "amp_flip_20", "amp_cut_10"),
    "minute_surge": ("surge_vol_mean_20", "surge_vol_std_20", "surge_ret_mean_20", "surge_ret_std_20",
                     "tide_full_20", "tide_strong_20", "tide_weak_std_20"),
    "minute_flow": ("follow_mean_20", "follow_std_20", "goose_mean_20", "goose_std_20", "fog_20", "tree_20",
                    "frost_20"),
}


def class_columns(names: list[str]) -> list[str]:
    """The canonical columns of the named classes, in catalog order."""
    from rquant.factors.libraries.paper_alpha import PaperAlphaLibrary

    wanted = {source for name in names for source in PAPER_ALPHA_CLASSES[name]}
    return [spec.canonical_name for spec in PaperAlphaLibrary().specs if spec.source_name in wanted]


def commands(seeds: list[int], drops: list[list[str]]) -> list[str]:
    return [
        f"rquant --universe main walk-forward --model lgb --horizon 1d --factor-set {FACTOR_SET} "
        f"--first-year {FIRST_YEAR} --through {THROUGH} --seed {seed} --exclude-factors {','.join(class_columns(drop))}"
        for seed in seeds
        for drop in drops
    ]


def differences(daily: pd.DataFrame) -> pd.DataFrame:
    """Full minus without the class, per metric and window; label means are annualised by 252 days."""
    table = []
    for metric, scale in (("rank_ic", 1.0), ("top", 252.0)):
        gap = daily[f"{metric}_new"] - daily[f"{metric}_base"]
        for window, (start, end) in WINDOWS.items():
            mean, error, t = newey_west(gap.loc[start:end])
            table.append({"metric": metric, "window": window, "difference": mean * scale, "se": error * scale, "t": t})
    return pd.DataFrame(table).set_index(["metric", "window"])


def verdict(table: pd.DataFrame) -> str:
    """What leaving out one class shows."""
    late = table.loc[("rank_ic", "2022+"), "t"] >= 2
    if table.loc[("rank_ic", "all"), "t"] >= 3 and late and table.loc[("top", "2022+"), "difference"] > 0:
        return "works"
    if table.loc[("rank_ic", "2017-2021"), "t"] >= 3 and not late:
        return "faded"
    return "cannot tell"


def can_go(table: pd.DataFrame) -> bool:
    """Whether the classes left out together are not missed in recent years."""
    rank_ic = table.loc[("rank_ic", "2022+")]
    return bool(rank_ic["difference"] < 0.001 and rank_ic["t"] < 2 and table.loc[("top", "2022+"), "t"] < 2)


def read_run(path: Path) -> tuple[dict, pd.DataFrame]:
    manifest = json.loads((path / "walk_forward.json").read_text(encoding="utf-8"))
    frame = pd.read_parquet(path / "predictions.parquet", columns=[*KEYS, "score"])
    frame["datetime"] = pd.to_datetime(frame["datetime"])
    return manifest, frame[frame["datetime"] >= WINDOWS["all"][0]]


def grouped(paths: list[Path]) -> dict[tuple[str, ...], dict[int, pd.DataFrame]]:
    """Predictions by the classes a run left out (none for the full set) and seed."""
    result: dict[tuple[str, ...], dict[int, pd.DataFrame]] = {}
    for path in paths:
        manifest, frame = read_run(path)
        if manifest["factor_set"] != FACTOR_SET:
            raise SystemExit(f"{path.name} is a run of {manifest['factor_set']}, not of {FACTOR_SET}")
        excluded = manifest.get("excluded_factors") or []
        names = tuple(name for name in PAPER_ALPHA_CLASSES if set(class_columns([name])) <= set(excluded))
        if sorted(class_columns(list(names))) != sorted(excluded):
            raise SystemExit(f"{path.name} leaves out columns that are not whole classes")
        seeds = result.setdefault(names, {})
        if manifest["seed"] in seeds:
            raise SystemExit(f"Two runs without {names or 'nothing'} have seed {manifest['seed']}")
        seeds[manifest["seed"]] = frame
    return result


def average(seeds: dict[int, pd.DataFrame]) -> pd.DataFrame:
    frames = [seeds[seed] for seed in sorted(seeds)]
    return blend(frames) if len(frames) > 1 else frames[0]


def judge(args: argparse.Namespace) -> None:
    root = Path(args.root).resolve()
    runs = root / "runs" / "walk-forward"
    full = grouped([runs / run for run in args.full])
    if set(full) != {()}:
        raise SystemExit("--full must list runs that leave nothing out")
    without = grouped([runs / run for run in args.without])
    seeds = sorted(full[()])
    for names, frames in without.items():
        if not names or sorted(frames) != seeds:
            raise SystemExit(f"The runs without {names or 'nothing'} have seeds {sorted(frames)}, not {seeds}")
    reference = average(full[()])
    years = reference["datetime"].dt.year
    labels = load_labels(root, range(years.min(), years.max() + 1))
    lines, output = [], root / args.output if args.output else None
    if output:
        output.mkdir(parents=True, exist_ok=True)
    for names, frames in without.items():
        name = "+".join(names)
        daily = daily_metrics(average(frames), reference, labels)
        table = differences(daily)
        result = verdict(table) if len(names) == 1 else f"can go: {'yes' if can_go(table) else 'no'}"
        lines += [f"without {name} ({len(class_columns(list(names)))} columns, seeds {seeds}, days {len(daily)})",
                  table.to_string(), f"VERDICT {name}: {result}", ""]
        if output:
            daily.to_csv(output / f"daily-{name}.csv", index_label="datetime")
    print("\n".join(lines))
    if output:
        (output / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    subparsers = parser.add_subparsers(dest="command", required=True)
    plan = subparsers.add_parser("plan")
    plan.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    plan.add_argument("--drop", nargs="+", type=lambda value: value.split(","))
    judging = subparsers.add_parser("judge")
    judging.add_argument("--root", default=".")
    judging.add_argument("--full", nargs="+", required=True)
    judging.add_argument("--without", nargs="+", required=True)
    judging.add_argument("--output")
    args = parser.parse_args()
    if args.command == "plan":
        print("\n".join(commands(args.seeds, args.drop or [[name] for name in PAPER_ALPHA_CLASSES])))
    else:
        judge(args)


if __name__ == "__main__":
    main()
