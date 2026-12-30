"""Combine every factor library into one rolling, walk-forward screened factor set and compare it with jq240.

Usage (from the project root, in the rquant environment; main universe only):

    python scripts/factor_selection/rolling_screen.py stats   --root . --tag s1 --first-year 2012 --workers 3
    python scripts/factor_selection/rolling_screen.py select  --root . --tag s1 --first-year 2015
    python scripts/factor_selection/rolling_screen.py train   --root . --tag s1 --variant all
    python scripts/factor_selection/rolling_screen.py linear  --root . --tag s1
    python scripts/factor_selection/rolling_screen.py stack   --root . --tag s1
    python scripts/factor_selection/rolling_screen.py backtest --root . --tag s1
    python scripts/factor_selection/rolling_screen.py compare --root . --tag s1 --baseline 20261211T224640Z-f1f25484

``stats`` reads every candidate library under ``data/factors-main`` (``CANDIDATE_STORES``; the selections built from
them and the RD-Agent stores, mined on 2020-2021 data, are left out) and writes per calendar year the daily rank IC
(industry-neutral and industry + size neutral), the five quantile-group means, the rank autocorrelation and the summed
correlation matrix of every column to ``runs/factor_screen/<tag>/stats/year=<Y>/`` (``rquant.factors.rolling_screen``).

``select`` screens, for every prediction year Y, on the days of Y-3..Y-1 only (the last two trading days of Y-1 are
purged, as walk-forward does), and writes ``selection/<Y>.json`` and per-factor tables. ``train`` fits one LightGBM per
window as ``rquant walk-forward`` does for ``lgb`` (early stopping on the last six training months, then a refit on the
whole window with that many rounds) and writes ``runs/walk-forward/screen-<tag>-<variant>/`` that ``rquant report``
and ``backtest`` read. ``linear`` scores the screened factors with rolling-ICIR weights; ``stack`` averages the daily
z-scores of the domain sub-models. ``backtest`` runs the research portfolio (1M CNY, top 50, daily drop 5) on each run;
``compare`` writes ``runs/factor_screen/<tag>/summary.md``.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from rquant.factors.rolling_screen import (
    DOMAINS,
    GROUPS,
    NEUTRALISATIONS,
    ScreenRules,
    column_key,
    correlation_sum,
    day_statistics,
    design_matrix,
    factor_domain,
    greedy_dedup,
    icir_weights,
    jq240_category_map,
    neutralise,
    noise_probe_keep,
    rank_autocorrelation,
    rank_pct,
    screen,
    split_key,
    window_summary,
)

UNIVERSE = "main"
CANDIDATE_STORES = (
    "jq240",
    "qlib_alpha158",
    "wq_alpha101",
    "gtja191",
    "oap",
    "jkp153",
    "china_chars",
    "size_value_china",
    "barra_cne6",
    "hf_min",
    "talib",
    "tushare_tech",
)
TRAIN_YEARS = 3
VALIDATION_MONTHS = 6
PURGE_DAYS = 2  # trading days between the last training label day and the test year (walk-forward's trunc_days 1d)
CORR_EVERY = 5  # trading days between correlation-matrix samples
LINEAR_LOOKBACK = 120
LINEAR_MIN_DAYS = 60

# rquant's built-in lgb workflow (src/rquant/workflow/workflows/lgb.yaml), passed to LightGBM as LGBModel does.
BASE_PARAMS = {
    "objective": "mse",
    "learning_rate": 0.0421,
    "colsample_bytree": 0.8879,
    "subsample": 0.8789,
    "lambda_l1": 205.6999,
    "lambda_l2": 580.9768,
    "max_depth": 8,
    "num_leaves": 210,
    "num_threads": 16,
    "seed": 42,
    "verbosity": -1,
}
# Strongly regularised: fewer leaves, large leaves, column and row sampling.
REG_PARAMS = {
    **BASE_PARAMS,
    "num_leaves": 31,
    "min_data_in_leaf": 1000,
    "colsample_bytree": 0.6,
    "subsample": 0.8,
    "bagging_freq": 1,
}
EARLY_STOPPING_ROUNDS = 50
MAX_ROUNDS = 1000

# variant -> (features, params, noise probe)
VARIANTS = {
    "jq240_base": ("jq240", BASE_PARAMS, False),
    "jq240_reg": ("jq240", REG_PARAMS, False),
    "screen_ind": ("ind", REG_PARAMS, True),
    "screen_ind_noprobe": ("ind", REG_PARAMS, False),
    "screen_ind_size": ("ind_size", REG_PARAMS, True),
    **{f"dom_{domain}": (f"ind:{domain}", REG_PARAMS, True) for domain in DOMAINS},
}
LABELS = {
    "baseline": "jq240 官方 walk-forward（基线）",
    "jq240_base": "jq240，本脚本，原参数",
    "jq240_reg": "jq240，强正则",
    "screen_ind": "滚动筛选（行业中性）+ 噪声探针",
    "screen_ind_noprobe": "滚动筛选（行业中性），不用探针",
    "screen_ind_size": "滚动筛选（行业 + 市值中性）+ 噪声探针",
    "screen_ind_linear": "滚动筛选（行业中性）+ 线性 ICIR 加权",
    "screen_ind_stack": "滚动筛选（行业中性）分域子模型等权",
    **{f"dom_{domain}": f"子模型：{domain}" for domain in DOMAINS},
}
RESEARCH_SETUP = {"initial_capital": 1_000_000.0, "topk": 50, "n_drop": 5, "rebalance_days": 1}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("stats", "select", "train", "linear", "stack", "backtest", "compare", "one"):
        sub = commands.add_parser(name)
        sub.add_argument("--root", default=".")
        sub.add_argument("--tag", required=name != "one")
        if name == "stats":
            sub.add_argument("--first-year", type=int, default=2012)
            sub.add_argument("--last-year", type=int)
            sub.add_argument("--workers", type=int, default=3)
            sub.add_argument("--stores", nargs="+", help="read exactly these stores instead of CANDIDATE_STORES")
        if name in ("select", "train", "linear"):
            sub.add_argument("--first-year", type=int, default=2015)
        if name == "train":
            sub.add_argument("--variant", action="append", required=True, help="variant name or 'all' (repeat)")
        if name == "backtest":
            sub.add_argument("--only", action="append")
        if name == "compare":
            sub.add_argument("--baseline", help="walk-forward run id of the official jq240 run (its -top50-drop5)")
        if name == "one":
            sub.add_argument("--run-dir", required=True)
    args = parser.parse_args()
    handlers = {
        "stats": _stats,
        "select": _select,
        "train": _train,
        "linear": _linear,
        "stack": _stack,
        "backtest": _backtest,
        "compare": _compare,
        "one": _one,
    }
    handlers[args.command](args)


# ------------------------------------------------------------------------------------------------------- loading


def _out(root: Path, tag: str) -> Path:
    return root / "runs" / "factor_screen" / tag


def available_columns(factor_root: Path, stores: Sequence[str] | None = None) -> list[str]:
    """Every candidate library column as ``store:column``, in store order (checked against each store's newest
    partition; every partition must have the same columns). ``stores`` replaces ``CANDIDATE_STORES`` and must all
    exist."""
    import pyarrow.parquet as pq

    keys = []
    for store in stores or CANDIDATE_STORES:
        paths = sorted((factor_root / store).glob("year=*/factors.parquet"))
        if not paths:
            if stores:
                raise SystemExit(f"no factor store {factor_root / store}")
            continue
        names = [n for n in pq.ParquetFile(paths[-1]).schema_arrow.names if n not in ("datetime", "instrument")]
        keys += [column_key(store, name) for name in names]
    return keys


def load_targets(canonical_root: Path, year: int, days: int = 1) -> pd.DataFrame:
    """The year's ``main`` member rows (sorted by date, instrument) with ``label`` (next open to the open ``days``
    trading days later, as walk-forward's 1d, 5d and 20d labels), ``sector`` and ``log_cap``."""
    from rquant.universe import on_board, universe_mask

    columns = ["instrument", "datetime", "open", "cap", "sector", "is_st", "listed_days"]
    frames = []
    for current in (year, year + 1):
        path = canonical_root / "bars" / f"year={current}" / "bars.parquet"
        if path.exists():
            frame = pd.read_parquet(path, columns=columns)
            frame["datetime"] = pd.to_datetime(frame["datetime"])
            frames.append(frame[on_board(frame["instrument"], UNIVERSE)])
    bars = pd.concat(frames, ignore_index=True)
    calendar = pd.DatetimeIndex(sorted(bars["datetime"].unique()))
    opens = bars.pivot_table(index="datetime", columns="instrument", values="open", aggfunc="last").reindex(calendar)
    label = (opens.shift(-1 - days) / opens.shift(-1) - 1.0).stack(future_stack=True).rename("label")
    bars = bars[bars["datetime"].dt.year == year].copy()
    bars = bars[universe_mask(bars, UNIVERSE).to_numpy(dtype=bool)]
    bars = bars.sort_values(["datetime", "instrument"], ignore_index=True)
    keys = pd.MultiIndex.from_arrays([bars["datetime"], bars["instrument"]])
    bars["label"] = label.reindex(keys).to_numpy()
    cap = pd.to_numeric(bars["cap"], errors="coerce")
    bars["log_cap"] = np.log(cap.where(cap > 0))
    return bars[["datetime", "instrument", "label", "sector", "log_cap"]]


def load_block(factor_root: Path, year: int, targets: pd.DataFrame, keys: list[str]) -> np.ndarray:
    """``len(targets) x len(keys)`` float32 values of the library columns ``keys`` on the target rows (NaN where a
    store has no row)."""
    import pyarrow.parquet as pq

    index = pd.MultiIndex.from_arrays([targets["datetime"], targets["instrument"]])
    block = np.full((len(targets), len(keys)), np.nan, dtype=np.float32)
    by_store: dict[str, list[tuple[int, str]]] = {}
    for position, key in enumerate(keys):
        store, column = split_key(key)
        by_store.setdefault(store, []).append((position, column))
    for store, members in by_store.items():
        path = factor_root / store / f"year={year}" / "factors.parquet"
        if not path.exists():
            continue
        frame = pd.read_parquet(path, columns=["datetime", "instrument"])
        rows = index.get_indexer(pd.MultiIndex.from_arrays([pd.to_datetime(frame["datetime"]), frame["instrument"]]))
        hit = rows >= 0
        parquet = pq.ParquetFile(path)
        for first in range(0, len(members), 32):
            chunk = members[first : first + 32]
            table = parquet.read(columns=[column for _, column in chunk])
            for position, column in chunk:
                values = table.column(column).to_numpy(zero_copy_only=False).astype(np.float32)
                values[~np.isfinite(values)] = np.nan
                block[rows[hit], position] = values[hit]
            del table
    return block


# -------------------------------------------------------------------------------------------------------- stats


def _stats(args: argparse.Namespace) -> None:
    root = Path(args.root).resolve()
    factor_root = root / "data" / f"factors-{UNIVERSE}"
    keys = available_columns(factor_root, args.stores)
    out = _out(root, args.tag) / "stats"
    out.mkdir(parents=True, exist_ok=True)
    (out / "columns.json").write_text(json.dumps(keys, ensure_ascii=False), encoding="utf-8")
    last = args.last_year or max(int(p.name[5:]) for p in (root / "data" / "canonical" / "bars").glob("year=*"))
    years = [y for y in range(args.first_year, last + 1) if not (out / f"year={y}" / "done.json").exists()]
    print(f"{len(keys)} columns from {sorted({split_key(k)[0] for k in keys})}; years {years}", flush=True)
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = [pool.submit(year_statistics, str(root), str(out), keys, year) for year in years]
        for future in futures:
            print(future.result(), flush=True)


def year_statistics(root: str, out: str, keys: list[str], year: int) -> str:
    began = time.time()
    root_path = Path(root)
    targets = load_targets(root_path / "data" / "canonical", year)
    block = load_block(root_path / "data" / f"factors-{UNIVERSE}", year, targets, keys)
    loaded = time.time() - began
    dates = pd.DatetimeIndex(targets["datetime"].unique())
    starts = np.searchsorted(targets["datetime"].to_numpy(), dates.to_numpy(), side="left")
    ends = np.r_[starts[1:], len(targets)]
    width = len(keys)
    ic = {name: np.full((len(dates), width), np.nan, dtype=np.float32) for name in NEUTRALISATIONS}
    quantiles = {name: np.full((len(dates), GROUPS, width), np.nan, dtype=np.float32) for name in NEUTRALISATIONS}
    autocorr = np.full((len(dates), width), np.nan, dtype=np.float32)
    corr = np.zeros((width, width))
    corr_count = np.zeros((width, width))
    previous = None
    instruments = targets["instrument"].to_numpy()
    labels = targets["label"].to_numpy(dtype=np.float64)
    for day, (first, stop) in enumerate(zip(starts, ends, strict=True)):
        values = block[first:stop].astype(np.float64)
        names = instruments[first:stop]
        if previous is not None:
            prior_values, prior_names = previous
            common, mine, theirs = np.intersect1d(names, prior_names, return_indices=True)
            if len(common) > 30:
                autocorr[day] = rank_autocorrelation(prior_values[theirs], values[mine])
        previous = (values, names)
        label = labels[first:stop]
        if np.isfinite(label).sum() < 100:
            continue
        stats = day_statistics(values, label, targets["sector"].to_numpy()[first:stop],
                               targets["log_cap"].to_numpy()[first:stop])
        for name in NEUTRALISATIONS:
            ic[name][day] = stats.ic[name]
            quantiles[name][day] = stats.quantiles[name]
        if day % CORR_EVERY == 0:
            matrix, present = correlation_sum(stats.residual_ind)
            corr += matrix
            corr_count += present
    directory = Path(out) / f"year={year}"
    directory.mkdir(parents=True, exist_ok=True)
    for name in NEUTRALISATIONS:
        np.save(directory / f"ic_{name}.npy", ic[name])
        np.save(directory / f"quantiles_{name}.npy", quantiles[name])
    np.save(directory / "autocorr.npy", autocorr)
    np.save(directory / "corr_sum.npy", corr)
    np.save(directory / "corr_count.npy", corr_count)
    (directory / "dates.json").write_text(json.dumps([str(d.date()) for d in dates]), encoding="utf-8")
    summary = {"year": year, "rows": len(targets), "days": len(dates), "load_s": round(loaded),
               "total_s": round(time.time() - began)}
    (directory / "done.json").write_text(json.dumps(summary), encoding="utf-8")
    return json.dumps(summary)


def read_stats(out: Path, years: list[int]) -> dict:
    """Concatenated daily statistics of ``years`` (missing years skipped)."""
    parts: dict[str, list] = {"dates": [], "autocorr": [], **{f"ic_{n}": [] for n in NEUTRALISATIONS},
                              **{f"quantiles_{n}": [] for n in NEUTRALISATIONS}}
    corr, count = None, None
    for year in years:
        directory = out / "stats" / f"year={year}"
        if not (directory / "done.json").exists():
            continue
        parts["dates"] += json.loads((directory / "dates.json").read_text(encoding="utf-8"))
        for name in list(parts):
            if name != "dates":
                parts[name].append(np.load(directory / f"{name}.npy"))
        c, n = np.load(directory / "corr_sum.npy"), np.load(directory / "corr_count.npy")
        corr = c if corr is None else corr + c
        count = n if count is None else count + n
    result = {name: (np.concatenate(v) if name != "dates" else pd.DatetimeIndex(v)) for name, v in parts.items()}
    with np.errstate(invalid="ignore", divide="ignore"):
        result["corr"] = corr / count
    return result


# ------------------------------------------------------------------------------------------------------- select


def training_mask(dates: pd.DatetimeIndex, year: int) -> np.ndarray:
    """Days of Y-3..Y-1 minus the last PURGE_DAYS trading days before Y."""
    inside = (dates.year >= year - TRAIN_YEARS) & (dates.year < year)
    positions = np.flatnonzero(inside)
    if len(positions) > PURGE_DAYS:
        inside[positions[-PURGE_DAYS:]] = False
    return inside


def _select(args: argparse.Namespace) -> None:
    root = Path(args.root).resolve()
    out = _out(root, args.tag)
    keys = json.loads((out / "stats" / "columns.json").read_text(encoding="utf-8"))
    rules = ScreenRules()
    last = max(int(p.name[5:]) for p in (out / "stats").glob("year=*") if (p / "done.json").exists())
    (out / "selection").mkdir(exist_ok=True)
    counts = []
    for year in range(args.first_year, last + 1):
        stats = read_stats(out, list(range(year - TRAIN_YEARS, year)))
        mask = training_mask(stats["dates"], year)
        corr = pd.DataFrame(stats["corr"], index=keys, columns=keys)
        train_days = stats["dates"][mask]
        result = {"year": year, "rules": rules.as_dict(), "train_days": int(mask.sum()),
                  "train_first": str(train_days[0].date()), "train_last": str(train_days[-1].date())}
        row = {"year": year}
        for name in NEUTRALISATIONS:
            summary = window_summary(stats[f"ic_{name}"][mask], stats[f"quantiles_{name}"][mask],
                                     stats["autocorr"][mask], stats["dates"][mask].year, keys)
            summary = screen(summary, rules)
            passed = summary.index[summary["reason"] == ""].tolist()
            kept, dropped = greedy_dedup(passed, summary["icir"].abs(), corr, rules.max_corr)
            summary.loc[list(dropped), "reason"] = "duplicate"
            summary["duplicate_of"] = pd.Series(dropped)
            summary["kept"] = summary.index.isin(kept)
            summary.to_csv(out / "selection" / f"{year}_{name}.csv", encoding="utf-8")
            signs = summary.loc[kept, "ic_mean"].apply(np.sign).astype(int).to_dict()
            result[name] = {"kept": kept, "sign": signs, "passed": len(passed),
                            "reasons": summary["reason"].replace("", "kept").value_counts().to_dict()}
            row[f"{name}_passed"] = len(passed)
            row[f"{name}_kept"] = len(kept)
            row[f"{name}_stores"] = json.dumps(pd.Series([split_key(k)[0] for k in kept]).value_counts().to_dict())
        (out / "selection" / f"{year}.json").write_text(json.dumps(result, ensure_ascii=False, indent=1),
                                                       encoding="utf-8")
        counts.append(row)
        print(row, flush=True)
    pd.DataFrame(counts).to_csv(out / "selection" / "counts.csv", index=False, encoding="utf-8")


# -------------------------------------------------------------------------------------------------------- train


def window_features(out: Path, keys: list[str], features: str, year: int, categories: dict[str, str]) -> list[str]:
    if features == "jq240":
        return [k for k in keys if split_key(k)[0] == "jq240"]
    neutralisation, _, domain = features.partition(":")
    kept = json.loads((out / "selection" / f"{year}.json").read_text(encoding="utf-8"))[neutralisation]["kept"]
    if domain:
        kept = [k for k in kept if factor_domain(k, categories) == domain]
    return kept


def window_dates(calendar: pd.DatetimeIndex, year: int) -> dict[str, pd.Timestamp]:
    """Walk-forward's 1d refit window for prediction year Y: train from Y-3 to PURGE_DAYS trading days before Y,
    validation from July 1 of Y-1 to the same day; the inner (early-stopping) train ends PURGE_DAYS trading days
    before the validation starts."""
    test_start = calendar[calendar >= pd.Timestamp(year, 1, 1)][0]
    position = calendar.get_loc(test_start)
    train_end = calendar[position - 1 - PURGE_DAYS]
    valid_start = calendar[calendar >= pd.Timestamp(year - 1, 13 - VALIDATION_MONTHS, 1)][0]
    inner_end = calendar[calendar.get_loc(valid_start) - 1 - PURGE_DAYS]
    return {"train_start": pd.Timestamp(year - TRAIN_YEARS, 1, 1), "inner_end": inner_end,
            "valid_start": valid_start, "train_end": train_end, "test_start": test_start,
            "test_end": pd.Timestamp(year, 12, 31)}


def load_window(root: Path, year: int, keys: list[str]) -> tuple[pd.DataFrame, np.ndarray]:
    targets, blocks = [], []
    for current in range(year - TRAIN_YEARS, year + 1):
        if not (root / "data" / "canonical" / "bars" / f"year={current}" / "bars.parquet").exists():
            continue
        frame = load_targets(root / "data" / "canonical", current)
        blocks.append(load_block(root / "data" / f"factors-{UNIVERSE}", current, frame, keys))
        targets.append(frame)
    return pd.concat(targets, ignore_index=True), np.concatenate(blocks)


def daily_zscore(values: np.ndarray, dates: np.ndarray) -> np.ndarray:
    frame = pd.Series(values).groupby(dates)
    mean, std = frame.transform("mean").to_numpy(), frame.transform("std").to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        return ((values - mean) / std).astype(np.float32)


def fit_predict(x: np.ndarray, targets: pd.DataFrame, dates: dict, params: dict, names: list[str]) -> tuple:
    """Early-stop on the inner split, refit on the whole window with the chosen rounds, predict the test year.
    Returns (test predictions, chosen rounds, gain by feature of the refit model)."""
    import lightgbm as lgb

    day = targets["datetime"].to_numpy()
    train = (day >= np.datetime64(dates["train_start"])) & (day <= np.datetime64(dates["train_end"]))
    inner = train & (day <= np.datetime64(dates["inner_end"]))
    valid = (day >= np.datetime64(dates["valid_start"])) & (day <= np.datetime64(dates["train_end"]))
    test = (day >= np.datetime64(dates["test_start"])) & (day <= np.datetime64(dates["test_end"]))
    # As RQuant's infer processors: z-score with the training window's mean and std, missing values at the mean.
    with np.errstate(invalid="ignore"):
        mean = np.nanmean(x[train], axis=0)
        std = np.nanstd(x[train], axis=0)
    std[~(std > 0)] = 1.0
    mean[~np.isfinite(mean)] = 0.0
    x = np.nan_to_num((x - mean) / std, nan=0.0).astype(np.float32)
    label = daily_zscore(targets["label"].to_numpy(dtype=np.float64), day)
    learn = np.isfinite(label)

    def dataset(rows: np.ndarray, reference: object = None) -> object:
        rows = rows & learn
        # LightGBM refuses ':' in feature names; the gains are mapped back to ``names`` below.
        return lgb.Dataset(x[rows], label=label[rows], feature_name=[f"f{i}" for i in range(len(names))],
                           reference=reference, free_raw_data=True)

    inner_set = dataset(inner)
    tuning = lgb.train(params, inner_set, num_boost_round=MAX_ROUNDS, valid_sets=[dataset(valid, inner_set)],
                       callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)])
    rounds = max(1, int(tuning.best_iteration or MAX_ROUNDS))
    model = lgb.train(params, dataset(train), num_boost_round=rounds)
    gains = dict(zip(names, model.feature_importance("gain").astype(float), strict=True))
    prediction = pd.DataFrame({"datetime": targets["datetime"][test].to_numpy(),
                               "instrument": targets["instrument"][test].to_numpy(),
                               "score": model.predict(x[test])})
    return prediction, rounds, gains


def _train(args: argparse.Namespace) -> None:
    root = Path(args.root).resolve()
    out = _out(root, args.tag)
    keys = json.loads((out / "stats" / "columns.json").read_text(encoding="utf-8"))
    categories = jq240_category_map()
    variants = list(VARIANTS) if "all" in args.variant else args.variant
    years = sorted(int(p.stem) for p in (out / "selection").glob("*.json") if int(p.stem) >= args.first_year)
    for variant in variants:
        features, params, probe = VARIANTS[variant]
        run_dir = root / "runs" / "walk-forward" / f"screen-{args.tag}-{variant}"
        windows = run_dir / "windows"
        windows.mkdir(parents=True, exist_ok=True)
        for year in years:
            if (windows / f"{year}.parquet").exists():
                continue
            began = time.time()
            chosen = window_features(out, keys, features, year, categories)
            if len(chosen) < 3:
                print(f"{variant} {year}: only {len(chosen)} features, skipped", flush=True)
                continue
            targets, block = load_window(root, year, chosen)
            calendar = pd.DatetimeIndex(sorted(targets["datetime"].unique()))
            dates = window_dates(calendar, year)
            info: dict = {"year": year, "candidates": len(chosen), **{k: str(v.date()) for k, v in dates.items()}}
            if probe:
                rng = np.random.default_rng(year)
                noise = [f"noise_{i}" for i in range(ScreenRules().noise_columns)]
                noisy = np.column_stack([block, rng.standard_normal((len(block), len(noise))).astype(np.float32)])
                _, probe_rounds, gains = fit_predict(noisy, targets, dates, params, chosen + noise)
                del noisy
                kept, threshold = noise_probe_keep(gains, noise)
                info.update(probe_rounds=probe_rounds, noise_gain=threshold, probe_gains=gains)
                if len(kept) < 3:
                    kept = sorted(chosen, key=lambda k: -gains[k])[:3]
                block = block[:, [chosen.index(k) for k in kept]]
                chosen = kept
            prediction, rounds, gains = fit_predict(block, targets, dates, params, chosen)
            info.update(features=chosen, rounds=rounds, gains=gains, seconds=round(time.time() - began))
            prediction.to_parquet(windows / f"{year}.parquet", index=False)
            (windows / f"{year}.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"{variant} {year}: {info['candidates']} -> {len(chosen)} features, {rounds} rounds, "
                  f"{info['seconds']}s", flush=True)
        _write_run(run_dir, variant, args.tag)


def _write_run(run_dir: Path, variant: str, tag: str, extra: dict | None = None) -> None:
    parts = sorted((run_dir / "windows").glob("*.parquet"))
    if not parts:
        return
    predictions = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
    predictions["datetime"] = pd.to_datetime(predictions["datetime"])
    predictions = predictions.dropna(subset=["score"]).sort_values(["datetime", "instrument"], ignore_index=True)
    predictions.to_parquet(run_dir / "predictions.parquet", index=False)
    manifest = {
        "status": "complete",
        "kind": "rolling-factor-screen",
        "variant": variant,
        "tag": tag,
        "universe": UNIVERSE,
        "horizon": "1d",
        "factor_set": f"screen-{variant}",
        "windows": [int(p.stem) for p in parts],
        "prediction_rows": len(predictions),
        "created": datetime.now(UTC).isoformat(),
        "script": "scripts/factor_selection/rolling_screen.py",
        **(extra or {}),
    }
    (run_dir / "walk_forward.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{run_dir.name}: {len(predictions)} rows", flush=True)


# ------------------------------------------------------------------------------------------- linear and stacking


def _linear(args: argparse.Namespace) -> None:
    """Score = sum over the screened factors (screen_ind after the noise probe) of rolling-ICIR weight x the day's
    industry-neutral rank. A weight on day t uses the daily ICs up to t - PURGE_DAYS only."""
    root = Path(args.root).resolve()
    out = _out(root, args.tag)
    keys = json.loads((out / "stats" / "columns.json").read_text(encoding="utf-8"))
    source = root / "runs" / "walk-forward" / f"screen-{args.tag}-screen_ind" / "windows"
    run_dir = root / "runs" / "walk-forward" / f"screen-{args.tag}-screen_ind_linear"
    (run_dir / "windows").mkdir(parents=True, exist_ok=True)
    for info_path in sorted(source.glob("*.json")):
        year = int(info_path.stem)
        if year < args.first_year or (run_dir / "windows" / f"{year}.parquet").exists():
            continue
        chosen = json.loads(info_path.read_text(encoding="utf-8"))["features"]
        columns = [keys.index(k) for k in chosen]
        stats = read_stats(out, [year - 1, year])
        history = pd.DataFrame(stats["ic_ind"][:, columns], index=stats["dates"])
        targets = load_targets(root / "data" / "canonical", year)
        block = load_block(root / "data" / f"factors-{UNIVERSE}", year, targets, chosen)
        rows = []
        for day, frame in targets.groupby("datetime", sort=True):
            known = history[history.index < day].iloc[: max(0, (history.index < day).sum() - PURGE_DAYS)]
            weight = icir_weights(known.to_numpy(), LINEAR_LOOKBACK, LINEAR_MIN_DAYS)
            z = rank_pct(block[frame.index.to_numpy()].astype(np.float64))
            residual = np.nan_to_num(neutralise(z, design_matrix(frame["sector"].to_numpy())), nan=0.0)
            rows.append(pd.DataFrame({"datetime": day, "instrument": frame["instrument"].to_numpy(),
                                      "score": residual @ weight}))
        pd.concat(rows, ignore_index=True).to_parquet(run_dir / "windows" / f"{year}.parquet", index=False)
        print(f"linear {year}: {len(chosen)} factors", flush=True)
    _write_run(run_dir, "screen_ind_linear", args.tag,
               {"linear": {"lookback": LINEAR_LOOKBACK, "min_days": LINEAR_MIN_DAYS, "purge": PURGE_DAYS}})


def _stack(args: argparse.Namespace) -> None:
    """Mean of the domain sub-models' daily z-scores over the sub-models that score the stock that day."""
    root = Path(args.root).resolve()
    walk_forward = root / "runs" / "walk-forward"
    columns = []
    for domain in DOMAINS:
        path = walk_forward / f"screen-{args.tag}-dom_{domain}" / "predictions.parquet"
        if not path.exists():
            continue
        frame = pd.read_parquet(path)
        frame["datetime"] = pd.to_datetime(frame["datetime"])
        score = frame.set_index(["datetime", "instrument"])["score"]
        days = score.groupby(level="datetime")
        columns.append(((score - days.transform("mean")) / days.transform("std")).rename(domain))
    if not columns:
        raise SystemExit("no domain sub-model has predictions; run train --variant dom_<domain> first")
    joined = pd.concat(columns, axis=1, join="outer").sort_index()
    blended = joined.mean(axis=1, skipna=True).rename("score").reset_index()
    run_dir = walk_forward / f"screen-{args.tag}-screen_ind_stack"
    (run_dir / "windows").mkdir(parents=True, exist_ok=True)
    for year, part in blended.groupby(blended["datetime"].dt.year):
        part.to_parquet(run_dir / "windows" / f"{year}.parquet", index=False)
    _write_run(run_dir, "screen_ind_stack", args.tag, {"stack": {"members": [c.name for c in columns]}})


# ---------------------------------------------------------------------------------------- backtest and compare


def _backtest(args: argparse.Namespace) -> None:
    root = Path(args.root).resolve()
    walk_forward = root / "runs" / "walk-forward"
    for source in sorted(walk_forward.glob(f"screen-{args.tag}-*")):
        if source.name.endswith("-top50-drop5") or not (source / "predictions.parquet").exists():
            continue
        variant = source.name.removeprefix(f"screen-{args.tag}-")
        if args.only and variant not in args.only:
            continue
        target = walk_forward / f"{source.name}-top50-drop5"
        manifest = target / "backtest.json"
        if manifest.exists() and json.loads(manifest.read_text(encoding="utf-8")).get("status") == "complete":
            continue
        target.mkdir(exist_ok=True)
        for file in ("predictions.parquet", "walk_forward.json"):
            shutil.copy2(source / file, target / file)
        print(f"backtest {target.name} ...", flush=True)
        subprocess.run([sys.executable, __file__, "one", "--root", str(root), "--run-dir", str(target)], check=True)


def _one(args: argparse.Namespace) -> None:
    from rquant.config import factor_root_for, load_config
    from rquant.reporting import build_report
    from rquant.workflow.backtest import PortfolioBacktestRunner, PortfolioConfig

    root = Path(args.root).resolve()
    backtest = load_config(root / "config" / "default.yaml").get("backtest", {})
    config = PortfolioConfig(
        **RESEARCH_SETUP,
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


PERIODS = (("2015+", "2015-01-01", None), ("2015-2021", "2015-01-01", "2021-12-31"),
           ("2020+", "2020-01-01", None), ("2022+", "2022-01-01", None))


def _metrics(net: pd.Series) -> dict:
    nav = (1.0 + net).cumprod()
    std = float(net.std(ddof=1))
    return {"annual": float(nav.iloc[-1] ** (252 / len(net)) - 1.0),
            "sharpe": float(net.mean() / std * np.sqrt(252)) if std > 0 else float("nan"),
            "max_drawdown": float((nav / nav.cummax() - 1.0).min())}


def _daily_rank_ic(run_dir: Path, root: Path, labels: pd.Series) -> pd.Series:
    predictions = pd.read_parquet(run_dir / "predictions.parquet")
    predictions["datetime"] = pd.to_datetime(predictions["datetime"])
    score = predictions.set_index(["datetime", "instrument"])["score"]
    joined = pd.concat([score, labels.reindex(score.index)], axis=1, keys=["score", "label"]).dropna()
    return joined.groupby(level="datetime").apply(lambda d: d["score"].rank().corr(d["label"].rank()))


def _compare(args: argparse.Namespace) -> None:
    root = Path(args.root).resolve()
    out = _out(root, args.tag)
    walk_forward = root / "runs" / "walk-forward"
    runs = {}
    if args.baseline:
        runs["baseline"] = walk_forward / f"{args.baseline}-top50-drop5"
    for directory in sorted(walk_forward.glob(f"screen-{args.tag}-*-top50-drop5")):
        runs[directory.name.removeprefix(f"screen-{args.tag}-").removesuffix("-top50-drop5")] = directory
    label_years = range(2015, 2027)
    labels = pd.concat([load_targets(root / "data" / "canonical", y).set_index(["datetime", "instrument"])["label"]
                        for y in label_years if (root / "data" / "canonical" / "bars" / f"year={y}").exists()])
    rows, yearly = [], {}
    for name, directory in runs.items():
        if not (directory / "portfolio.parquet").exists():
            continue
        port = pd.read_parquet(directory / "portfolio.parquet")
        port["datetime"] = pd.to_datetime(port["datetime"])
        net = (port.set_index("datetime")["return"] - port.set_index("datetime")["cost"]).astype(float)
        ic = _daily_rank_ic(directory, root, labels)
        row = {"variant": name, "label": LABELS.get(name, name)}
        for period, start, end in PERIODS:
            part = net[(net.index >= pd.Timestamp(start)) & (net.index <= pd.Timestamp(end or "2100-01-01"))]
            ic_part = ic[(ic.index >= pd.Timestamp(start)) & (ic.index <= pd.Timestamp(end or "2100-01-01"))]
            if len(part) > 20:
                metrics = _metrics(part)
                row.update({f"{period} {k}": v for k, v in metrics.items()})
                row[f"{period} rank_ic"] = float(ic_part.mean())
        rows.append(row)
        yearly[name] = (1.0 + net).groupby(net.index.year).prod() - 1.0
    table = pd.DataFrame(rows)
    table.to_csv(out / "summary.csv", index=False, encoding="utf-8")
    counts = pd.read_csv(out / "selection" / "counts.csv") if (out / "selection" / "counts.csv").exists() else None
    lines = [f"# 滚动因子筛选对比（{args.tag}，`main`，研究口径 100 万 top50 每天换 5）", ""]
    for period, _, _ in PERIODS:
        lines += [f"## {period}", "", "| 方案 | 年化 | Sharpe | 最大回撤 | Rank IC |", "|" + " --- |" * 5]
        for row in rows:
            if f"{period} sharpe" in row:
                lines.append(f"| {row['label']} | {row[f'{period} annual']:+.1%} | {row[f'{period} sharpe']:.2f} | "
                             f"{row[f'{period} max_drawdown']:.1%} | {row[f'{period} rank_ic']:.4f} |")
        lines.append("")
    years = pd.DataFrame(yearly).T
    lines += ["## 逐年收益", "", "| 方案 | " + " | ".join(str(y) for y in years.columns) + " |",
              "| --- | " + " | ".join("---" for _ in years.columns) + " |"]
    for name, values in years.iterrows():
        lines.append(f"| {LABELS.get(name, name)} | " + " | ".join(f"{v:+.1%}" for v in values) + " |")
    if counts is not None:
        lines += ["", "## 每个窗口留下的因子数", "", "| " + " | ".join(counts.columns) + " |",
                  "|" + " --- |" * len(counts.columns)]
        lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in counts.itertuples(index=False)]
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
