"""Which way of choosing factors gives the better model? Walk-forward comparison, every choice made on past data only.

Usage, from the project root (rules and verdict: ``docs/selection-methods.md``):

    python scripts/factor_selection/rolling_screen.py stats --root . --tag m1 --first-year 2012 --stores <STORES>
    python scripts/factor_selection/compare_methods.py select --root . --tag m1
    python scripts/factor_selection/compare_methods.py train  --root . --tag m1

For prediction year Y every method chooses from the same columns and the same training years Y-3..Y-1 (the last two
trading days purged), and the chosen columns train the same LightGBM as ``rquant walk-forward``'s ``lgb``:

* ``fixed``: the columns in use now, jq240 and paper_alpha, the same every year (the baseline);
* ``all``: no selection, every column of every store;
* ``gate``: the single-factor screen of ``rolling_screen.py`` on Y-3..Y-1 (Rank IC, ICIR, sign, turnover, monotonic
  groups, then correlation above 0.7 keeps the higher |ICIR|);
* ``recent``: the same screen on Y-1 only, for factors that decay fast;
* ``contribution``: a model is trained on Y-3..Y-2 with every column, then used on Y-1, which it has not seen. Columns
  whose average correlation is above 0.7 form a cluster; a cluster is shuffled across the stocks of each day and stays
  when the model's daily Rank IC falls (mean above zero, t >= ``MIN_DROP_T``).

``select`` writes ``runs/factor_screen/<tag>/methods/<Y>.json``; ``train`` writes one run per method and seed,
``runs/walk-forward/screen-<tag>-<method>-s<seed>``, which ``rolling_screen.py backtest``, ``blend_runs.py`` and
``group_test.py`` read. Both skip what is already there, so they can run in ``scripts/ops/job_queue.py``; run one at a
time per tag.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rolling_screen as rs  # noqa: E402

from rquant.factors.rolling_screen import ScreenRules, greedy_dedup, screen, split_key, window_summary  # noqa: E402
from rquant.io import atomic_write_json  # noqa: E402

STORES = ("jq240", "qlib_alpha158", "wq_alpha101", "gtja191", "oap", "jkp153", "china_chars", "size_value_china",
          "barra_cne6", "hf_min", "alt_flow", "event_alpha", "paper_alpha", "paper_alpha2")
FIXED_STORES = ("jq240", "paper_alpha")
METHODS = ("fixed", "all", "gate", "recent", "contribution")
SEEDS = (42, 43, 44, 45, 46)
MAX_CORR = 0.7
CHUNK_ROWS = 20_000
EVAL_EVERY = 3  # of the trading days of Y-1, for the shuffles
MIN_DROP_T = 1.0


def single_factor_screen(stats: dict, mask: np.ndarray, keys: list[str], rules: ScreenRules) -> list[str]:
    corr = pd.DataFrame(stats["corr"], index=keys, columns=keys)
    summary = window_summary(stats["ic_ind"][mask], stats["quantiles_ind"][mask], stats["autocorr"][mask],
                             stats["dates"][mask].year, keys)
    summary = screen(summary, rules)
    passed = summary.index[summary["reason"] == ""].tolist()
    return greedy_dedup(passed, summary["icir"].abs(), corr, rules.max_corr)[0]


def clusters(corr: np.ndarray, max_corr: float = MAX_CORR) -> np.ndarray:
    """Cluster number of every column: average linkage on 1 - |correlation|, cut at 1 - ``max_corr``."""
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform

    distance = 1.0 - np.abs(np.nan_to_num(np.asarray(corr, dtype=np.float64), nan=0.0))
    distance = np.clip((distance + distance.T) / 2.0, 0.0, 1.0)
    np.fill_diagonal(distance, 0.0)
    return fcluster(linkage(squareform(distance, checks=False), method="average"), 1.0 - max_corr, "distance")


def shuffle_within_days(day_codes: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """A row order that only moves rows inside their day. ``day_codes`` is sorted."""
    return np.lexsort((rng.random(len(day_codes)), day_codes))


def daily_rank_ic(score: np.ndarray, label: np.ndarray, day_codes: np.ndarray) -> np.ndarray:
    frame = pd.DataFrame({"score": score, "label": label, "day": day_codes})
    ranks = frame.groupby("day")[["score", "label"]].rank()
    ranks -= ranks.groupby(frame["day"]).transform("mean")
    sums = pd.DataFrame({"xy": ranks["score"] * ranks["label"], "xx": ranks["score"] ** 2,
                         "yy": ranks["label"] ** 2}).groupby(frame["day"]).sum()
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.nan_to_num((sums["xy"] / np.sqrt(sums["xx"] * sums["yy"])).to_numpy(), nan=0.0)


def shuffle_drops(predict, x: np.ndarray, label: np.ndarray, day_codes: np.ndarray, groups: dict[int, np.ndarray],
                  rng: np.random.Generator) -> pd.DataFrame:
    """Mean daily fall in Rank IC, and its t, when the columns of each group are shuffled together within days."""
    base = daily_rank_ic(predict(x), label, day_codes)
    rows = {}
    for name, columns in groups.items():
        original = x[:, columns].copy()
        x[:, columns] = original[shuffle_within_days(day_codes, rng)]
        fall = base - daily_rank_ic(predict(x), label, day_codes)
        x[:, columns] = original
        error = fall.std(ddof=1) / np.sqrt(len(fall))
        rows[name] = {"drop": fall.mean(), "t": fall.mean() / error if error > 0 else 0.0}
    return pd.DataFrame.from_dict(rows, orient="index", columns=["drop", "t"])


@contextmanager
def window(root: Path, out: Path, year: int, keys: list[str], last_year: int) -> Iterator[tuple]:
    """Target rows and factor values of Y-3..``last_year``, as ``rolling_screen.load_window``. The values (13 GB for
    every column) live in a scratch file, not in memory, so that other jobs can run beside this one."""
    years = [y for y in range(year - rs.TRAIN_YEARS, last_year + 1)
             if (root / "data" / "canonical" / "bars" / f"year={y}" / "bars.parquet").exists()]
    frames = [rs.load_targets(root / "data" / "canonical", y) for y in years]
    for left_over in out.glob("scratch-*.dat"):  # of a run that was cut short; Windows keeps one still in use
        with suppress(PermissionError):
            left_over.unlink()
    scratch = out / f"scratch-{os.getpid()}.dat"
    x = np.memmap(scratch, dtype=np.float32, mode="w+", shape=(sum(map(len, frames)), len(keys)))
    try:
        first = 0
        for current, frame in zip(years, frames, strict=True):
            values = rs.load_block(root / "data" / f"factors-{rs.UNIVERSE}", current, frame, keys)
            x[first : first + len(frame)] = values
            del values
            first += len(frame)
        yield pd.concat(frames, ignore_index=True), x
    finally:
        x._mmap.close()  # Windows cannot delete a file that is still mapped
        scratch.unlink()


def standardise(x: np.ndarray, train: np.ndarray) -> None:
    """In place: z-score with the training rows' mean and std, missing values at the mean (as RQuant's processors)."""

    def sums(centre: np.ndarray | float, power: int) -> tuple[np.ndarray, np.ndarray]:
        total, count = np.zeros(x.shape[1]), np.zeros(x.shape[1])
        for first in range(0, len(x), CHUNK_ROWS):
            part = x[first : first + CHUNK_ROWS][train[first : first + CHUNK_ROWS]].astype(np.float64)
            known = np.isfinite(part)
            total += np.where(known, (part - centre) ** power, 0.0).sum(axis=0)
            count += known.sum(axis=0)
        return total, np.maximum(count, 1)

    with np.errstate(invalid="ignore"):
        total, count = sums(0.0, 1)
        mean = total / count
        total, count = sums(mean, 2)
        std = np.sqrt(total / count)
        std[~(std > 0)] = 1.0
        for first in range(0, len(x), CHUNK_ROWS):
            values = (x[first : first + CHUNK_ROWS] - mean) / std
            x[first : first + CHUNK_ROWS] = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)


def dataset(x: np.ndarray, label: np.ndarray, rows: np.ndarray, columns: np.ndarray, reference=None):
    """A LightGBM dataset of the labelled ``rows``, read in chunks so that no second copy of them is held."""
    import lightgbm as lgb

    rows = np.flatnonzero(rows & np.isfinite(label))

    class Rows(lgb.Sequence):
        batch_size = CHUNK_ROWS

        def __len__(self) -> int:
            return len(rows)

        def __getitem__(self, index):
            return np.asarray(x[rows[index]])[..., columns].astype(np.float64)

    return lgb.Dataset(Rows(), label=label[rows], reference=reference).construct()


def predict(model, x: np.ndarray, rows: np.ndarray, columns: np.ndarray) -> np.ndarray:
    return np.concatenate([model.predict(np.asarray(x[rows[first : first + CHUNK_ROWS]])[:, columns])
                           for first in range(0, len(rows), CHUNK_ROWS)])


def params(seed: int) -> dict:
    # force_col_wise: LightGBM otherwise also builds a row-wise copy of the bins to time both, and the trees only
    # differ by the order of floating-point sums. Every method gets the same setting.
    return {**rs.BASE_PARAMS, "seed": seed, "force_col_wise": True}


def early_stopped(params: dict, train, valid) -> tuple:
    import lightgbm as lgb

    model = lgb.train(params, train, num_boost_round=rs.MAX_ROUNDS, valid_sets=[valid],
                      callbacks=[lgb.early_stopping(rs.EARLY_STOPPING_ROUNDS, verbose=False)])
    return model, max(1, int(model.best_iteration or rs.MAX_ROUNDS))


def contribution(root: Path, out: Path, year: int, keys: list[str], corr: np.ndarray) -> tuple[list[str], pd.DataFrame]:
    """Columns of the clusters that the Y-3..Y-2 model needs on Y-1. Reads nothing of year Y."""
    with window(root, out, year, keys, last_year=year - 1) as (targets, x):
        calendar = pd.DatetimeIndex(sorted(targets["datetime"].unique()))
        inner = rs.window_dates(calendar, year - 1)
        day = targets["datetime"].to_numpy()
        train = day <= np.datetime64(inner["inner_end"])
        valid = (day >= np.datetime64(inner["valid_start"])) & (day <= np.datetime64(inner["train_end"]))
        standardise(x, train)
        label = rs.daily_zscore(targets["label"].to_numpy(dtype=np.float64), day)
        every = np.arange(len(keys))
        train_set = dataset(x, label, train, every)
        model, rounds = early_stopped(params(rs.BASE_PARAMS["seed"]), train_set,
                                      dataset(x, label, valid, every, train_set))
        del train_set
        evaluation = calendar[calendar >= pd.Timestamp(year - 1, 1, 1)][: -rs.PURGE_DAYS][::EVAL_EVERY]
        rows = np.flatnonzero(targets["datetime"].isin(evaluation).to_numpy() & np.isfinite(label))
        sample, day_codes = np.array(x[rows]), pd.factorize(day[rows])[0]
    gain = model.feature_importance("gain", iteration=rounds)
    number = clusters(corr)
    groups = {int(c): np.flatnonzero(number == c) for c in np.unique(number)}
    used = {c: members for c, members in groups.items() if gain[members].sum() > 0}
    table = shuffle_drops(lambda values: model.predict(values, num_iteration=rounds), sample, label[rows], day_codes,
                          used, np.random.default_rng(year))
    table["columns"] = [";".join(keys[i] for i in used[c]) for c in table.index]
    kept = table.index[(table["drop"] > 0) & (table["t"] >= MIN_DROP_T)]
    table["kept"] = table.index.isin(kept)
    return [keys[i] for i in sorted(i for c in kept for i in used[c])], table


def _select(args: argparse.Namespace) -> None:
    root = Path(args.root).resolve()
    out = rs._out(root, args.tag)
    keys = json.loads((out / "stats" / "columns.json").read_text(encoding="utf-8"))
    if {split_key(key)[0] for key in keys} != set(STORES):
        raise SystemExit("run stats with --stores " + " ".join(STORES))
    needed = range(args.first_year - rs.TRAIN_YEARS, args.last_year)
    missing = [y for y in needed if not (out / "stats" / f"year={y}" / "done.json").exists()]
    if missing:  # read_stats skips a missing year, which would quietly change what is chosen
        raise SystemExit(f"stats are not finished for {missing}")
    (out / "methods").mkdir(exist_ok=True)
    for year in range(args.first_year, args.last_year + 1):
        path = out / "methods" / f"{year}.json"
        if path.exists():
            continue
        began = time.time()
        rules = ScreenRules()
        stats = rs.read_stats(out, list(range(year - rs.TRAIN_YEARS, year)))
        chosen = {"fixed": [k for k in keys if split_key(k)[0] in FIXED_STORES], "all": keys,
                  "gate": single_factor_screen(stats, rs.training_mask(stats["dates"], year), keys, rules)}
        last = rs.read_stats(out, [year - 1])
        chosen["recent"] = single_factor_screen(last, rs.training_mask(last["dates"], year), keys,
                                                ScreenRules(min_sign_years=1))
        chosen["contribution"], table = contribution(root, out, year, keys, stats["corr"])
        table.to_csv(out / "methods" / f"{year}_contribution.csv", index_label="cluster", encoding="utf-8")
        atomic_write_json(path, chosen)
        print(year, {name: len(columns) for name, columns in chosen.items()}, f"{time.time() - began:.0f}s", flush=True)


def _train_year(year: int, targets: pd.DataFrame, x: np.ndarray, keys: list[str], chosen: dict, todo: dict) -> None:
    import lightgbm as lgb

    dates = rs.window_dates(pd.DatetimeIndex(sorted(targets["datetime"].unique())), year)
    day = targets["datetime"].to_numpy()
    train = day <= np.datetime64(dates["train_end"])
    inner = day <= np.datetime64(dates["inner_end"])
    valid = train & (day >= np.datetime64(dates["valid_start"]))
    test = np.flatnonzero(day >= np.datetime64(dates["test_start"]))
    standardise(x, train)
    label = rs.daily_zscore(targets["label"].to_numpy(dtype=np.float64), day)
    for method in METHODS:
        seeds = [s for s in SEEDS if (method, s) in todo]
        if not seeds:
            continue
        began = time.time()
        columns = np.array([keys.index(k) for k in chosen[method]])
        inner_set = dataset(x, label, inner, columns)
        valid_set = dataset(x, label, valid, columns, inner_set)
        tuned = {s: early_stopped(params(s), inner_set, valid_set)[1] for s in seeds}
        del inner_set, valid_set
        full_set = dataset(x, label, train, columns)
        for seed in seeds:
            model = lgb.train(params(seed), full_set, num_boost_round=tuned[seed])
            gains = dict(zip(chosen[method], model.feature_importance("gain").tolist(), strict=True))
            windows = todo[method, seed] / "windows"
            info = {"year": year, "rounds": tuned[seed], "features": chosen[method], "gains": gains,
                    **{k: str(v.date()) for k, v in dates.items()}}
            (windows / f"{year}.json").write_text(json.dumps(info, ensure_ascii=False), encoding="utf-8")
            prediction = targets.loc[test, ["datetime", "instrument"]].assign(score=predict(model, x, test, columns))
            partial = windows / f"{year}.parquet.partial"  # the finished file is what a later run skips
            prediction.to_parquet(partial, index=False)
            partial.replace(windows / f"{year}.parquet")
        del full_set
        print(f"{year} {method}: {len(columns)} columns, rounds {tuned}, {time.time() - began:.0f}s", flush=True)


def _train(args: argparse.Namespace) -> None:
    root = Path(args.root).resolve()
    out = rs._out(root, args.tag)
    keys = json.loads((out / "stats" / "columns.json").read_text(encoding="utf-8"))
    runs = {(m, s): root / "runs" / "walk-forward" / f"screen-{args.tag}-{m}-s{s}" for m in METHODS for s in SEEDS}
    for run in runs.values():
        (run / "windows").mkdir(parents=True, exist_ok=True)
    for year in range(args.first_year, args.last_year + 1):
        todo = {job: run for job, run in runs.items() if not (run / "windows" / f"{year}.parquet").exists()}
        if not todo:
            continue
        chosen = json.loads((out / "methods" / f"{year}.json").read_text(encoding="utf-8"))
        with window(root, out, year, keys, last_year=year) as (targets, x):
            _train_year(year, targets, x, keys, chosen, todo)
    for (method, seed), run in runs.items():
        rs._write_run(run, method, args.tag, {"seed": seed, "script": "scripts/factor_selection/compare_methods.py"})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("select", "train"):
        sub = commands.add_parser(name)
        sub.add_argument("--root", default=".")
        sub.add_argument("--tag", required=True)
        sub.add_argument("--first-year", type=int, default=2015)
        sub.add_argument("--last-year", type=int, default=2026)
    args = parser.parse_args()
    {"select": _select, "train": _train}[args.command](args)


if __name__ == "__main__":
    main()
