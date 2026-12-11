"""Build intraday features and train the walk-forward minute model of the T0 overlay (``rquant.workflow.t0_model``).

Usage (from the project root, in the rquant environment, after ``data sync-minutes`` and ``data build-minute-daily``):

    python scripts/analysis/t0_model.py features --root . --tag m1 --start 2017-01-01 --end 2026-10-21 \
        --book rules-r1-microcap_model-live200k --book rules-r1-microcap_model-top50-drop5 \
        --book rules-r1-model-live200k --workers 16
    python scripts/analysis/t0_model.py train --root . --tag m1 --first-year 2020
    python scripts/analysis/t0_overlay.py --root . --tag m1 --predictions runs/t0/m1/predictions.parquet --only-model \
        --book live200k=rules-r1-microcap_model-live200k ...

``features`` writes ``runs/t0/<tag>/features/month=YYYYMM/data.parquet``: one row per stock-day and decision minute
for the daily pool (the 300 smallest main-board stocks that pass the live pool's screens) and every stock-day held
overnight by a ``--book`` run. ``train`` fits one LightGBM per test year on the pool rows of the three years before it
(the last 10% of those days for early stopping) and writes ``predictions.parquet`` (out-of-sample forecasts of every
row of the test years) and ``diagnostics.md``.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from rquant.universe import on_board, universe_mask
from rquant.workflow.t0 import day_grids, limit_prices, overnight_shares, price_paths
from rquant.workflow.t0_model import (
    DAILY_FIELDS,
    DECISION_SLOTS,
    FEATURES,
    HORIZON,
    MODEL_RULES,
    add_market_features,
    intraday_features,
    microcap_pool,
)

UNIVERSE = "main"
LGB_PARAMS = {
    "objective": "regression",
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_data_in_leaf": 2000,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 10.0,
    "num_threads": 16,
    "verbosity": -1,
    "seed": 0,
}
MAX_ROUNDS = 2000
EARLY_STOP = 100
TRAIN_YEARS = 3


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    features = commands.add_parser("features")
    features.add_argument("--root", default=".")
    features.add_argument("--tag", required=True)
    features.add_argument("--start", default="2017-01-01")
    features.add_argument("--end", default="2026-10-21")
    features.add_argument("--book", action="append", default=[], help="run dir under runs/walk-forward")
    features.add_argument("--workers", type=int, default=8)
    train = commands.add_parser("train")
    train.add_argument("--root", default=".")
    train.add_argument("--tag", required=True)
    train.add_argument("--first-year", type=int, default=2020)
    args = parser.parse_args()
    {"features": _features, "train": _train}[args.command](args)


# ---------------------------------------------------------------------------------------------------- features
def _features(args: argparse.Namespace) -> None:
    root = Path(args.root).resolve()
    began = time.time()
    out = root / "runs" / "t0" / args.tag / "features"
    out.mkdir(parents=True, exist_ok=True)
    canonical = root / "data" / "canonical"
    start, end = pd.Timestamp(args.start), pd.Timestamp(args.end)
    panels = _panels(canonical, start - pd.DateOffset(months=3), end)
    pool = microcap_pool(panels)
    pool = pool.loc[(pool.index >= start) & (pool.index <= end)]
    rows = pool.stack()
    rows = rows[rows].reset_index()[["datetime", "instrument"]]
    rows["in_pool"] = True
    for run in args.book:
        held = overnight_shares(pd.read_parquet(root / "runs" / "walk-forward" / run / "positions.parquet"))
        held = held[(held["datetime"] >= start) & (held["datetime"] <= end)][["datetime", "instrument"]]
        rows = pd.concat([rows, held.assign(in_pool=False)], ignore_index=True)
    rows = rows.groupby(["datetime", "instrument"], as_index=False)["in_pool"].max()
    print(f"{len(rows)} stock-days ({int(rows['in_pool'].sum())} in the pool), {time.time() - began:.0f}s", flush=True)

    daily = _daily_inputs(canonical, panels, rows)
    rows = rows.merge(daily, on=["datetime", "instrument"], how="left")
    rows["month"] = rows["datetime"].dt.strftime("%Y%m")
    index = pd.read_parquet(root / "data" / "raw" / "stk_mins_index.parquet")
    index["instrument"] = index["instrument"].astype(str).str.upper()
    index = index.set_index(["instrument", "month"])["path"]
    jobs = []
    for month, part in rows.groupby("month", sort=True):
        target = out / f"month={month}" / "data.parquet"
        if target.exists():
            continue
        keys = sorted(set(part["instrument"]))
        paths = [index.get((key, month)) for key in keys]
        jobs.append((str(root / "data" / "raw"), [p for p in paths if p is not None], part, str(target)))
    print(f"{len(jobs)} months to build", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool_executor:
        for done, result in enumerate(pool_executor.map(_feature_month, jobs), start=1):
            print(f"  {done}/{len(jobs)} {result}, {time.time() - began:.0f}s", flush=True)
    print(f"features done in {time.time() - began:.0f}s -> {out}", flush=True)


def _panels(canonical: Path, start: pd.Timestamp, end: pd.Timestamp) -> dict[str, pd.DataFrame]:
    columns = ["instrument", "datetime", "raw_close", "raw_amount", "raw_volume", "is_st", "listed_days"]
    frames = []
    for year in range(start.year, end.year + 1):
        frame = pd.read_parquet(canonical / "bars" / f"year={year}" / "bars.parquet", columns=columns)
        frame["datetime"] = pd.to_datetime(frame["datetime"])
        frame = frame[(frame["datetime"] >= start) & (frame["datetime"] <= end)]
        frame = frame[on_board(frame["instrument"], UNIVERSE)]
        frame["member"] = universe_mask(frame, UNIVERSE).to_numpy(dtype=bool)
        frame["instrument"] = frame["instrument"].astype(str).str.upper()
        frames.append(frame.drop(columns=["is_st", "listed_days"]))
    bars = pd.concat(frames, ignore_index=True)
    basics = []
    for year in range(start.year, end.year + 1):
        path = canonical / "reference" / "daily_basic" / f"year={year}" / "data.parquet"
        frame = pd.read_parquet(path, columns=["datetime", "instrument", "total_mv"])
        frame["datetime"] = pd.to_datetime(frame["datetime"])
        frame["instrument"] = frame["instrument"].astype(str).str.upper()
        basics.append(frame)
    basic = pd.concat(basics, ignore_index=True)

    def pivot(frame: pd.DataFrame, column: str) -> pd.DataFrame:
        unique = frame.drop_duplicates(["datetime", "instrument"], keep="last")
        return unique.set_index(["datetime", "instrument"])[column].unstack()

    panels = {
        "member": pivot(bars, "member").fillna(False).astype(bool),
        "raw_close": pivot(bars, "raw_close"),
        "amount": pivot(bars, "raw_amount"),
        "volume": pivot(bars, "raw_volume"),
    }
    index, columns_ = panels["member"].index, panels["member"].columns
    panels = {name: panel.reindex(index=index, columns=columns_) for name, panel in panels.items()}
    panels["member"] = panels["member"].fillna(False).astype(bool)
    panels["total_mv"] = pivot(basic, "total_mv").reindex(index=index, columns=columns_)
    return panels


def _daily_inputs(canonical: Path, panels: dict[str, pd.DataFrame], rows: pd.DataFrame) -> pd.DataFrame:
    """Per needed stock-day: previous raw close, ST flag, rv20, adv20, previous day's minute stats and log size."""
    instruments = sorted(set(rows["instrument"]))
    years = sorted(set(rows["datetime"].dt.year))
    bars = []
    for year in years:
        frame = pd.read_parquet(
            canonical / "bars" / f"year={year}" / "bars.parquet",
            columns=["instrument", "datetime", "raw_pre_close", "is_st"],
        )
        frame["instrument"] = frame["instrument"].astype(str).str.upper()
        bars.append(frame[frame["instrument"].isin(instruments)])
    out = pd.concat(bars, ignore_index=True)
    out["datetime"] = pd.to_datetime(out["datetime"])

    adv20 = panels["volume"].reindex(columns=instruments).where(lambda v: v > 0).rolling(20, min_periods=10).mean()
    log_mv = np.log(panels["total_mv"].reindex(columns=instruments).where(lambda v: v > 0))
    extra = pd.DataFrame(
        {"adv20": adv20.shift(1).stack(future_stack=True), "log_mv": log_mv.shift(1).stack(future_stack=True)}
    )
    extra.index.names = ["datetime", "instrument"]
    out = out.merge(extra.reset_index(), on=["datetime", "instrument"], how="left")

    first_month = (rows["datetime"].min() - pd.DateOffset(months=2)).strftime("%Y%m")
    stats = []
    for path in sorted((canonical / "minute_daily").glob("month=*/data.parquet")):
        if path.parent.name.split("=")[1] < first_month:
            continue
        frame = pd.read_parquet(path, columns=["instrument", "datetime", *DAILY_FIELDS])
        frame["instrument"] = frame["instrument"].astype(str).str.upper()
        stats.append(frame[frame["instrument"].isin(instruments)])
    stat = pd.concat(stats, ignore_index=True)
    stat["datetime"] = pd.to_datetime(stat["datetime"])
    stat = stat.sort_values(["instrument", "datetime"])
    grouped = stat.groupby("instrument", sort=False)
    prev = pd.DataFrame({"datetime": stat["datetime"], "instrument": stat["instrument"]})
    for name in DAILY_FIELDS:
        prev[f"prev_{name}"] = grouped[name].shift(1)
    prev["rv20"] = grouped["rv"].transform(lambda v: v.shift(1).rolling(20, min_periods=10).mean())
    # A stock-day without minute bars has no row here; its next trading day's "previous" values come from the last
    # day with bars, which is still before it.
    return out.merge(prev, on=["datetime", "instrument"], how="left")


def _feature_month(job: tuple[str, list[str], pd.DataFrame, str]) -> str:
    raw_root, paths, rows, target = job
    frames = [pd.read_parquet(Path(raw_root) / path) for path in paths]
    frames = [frame for frame in frames if not frame.empty]
    if not frames:
        return f"{Path(target).parent.name}: no minute bars"
    keys, close, volume, amount = day_grids(pd.concat(frames, ignore_index=True))
    keys["row"] = np.arange(len(keys))
    rows = rows.merge(keys, on=["datetime", "instrument"], how="inner").reset_index(drop=True)
    pick = rows["row"].to_numpy()
    close, volume, amount = close[pick], volume[pick], amount[pick]
    bar_vwap, cum_vwap = price_paths(close, volume, amount)
    pre = rows["raw_pre_close"].to_numpy(dtype=float)
    up, down = limit_prices(pre, rows["is_st"].fillna(False).to_numpy())
    rv20 = rows["rv20"].to_numpy(dtype=float)
    adv20 = rows["adv20"].to_numpy(dtype=float)
    features, label = intraday_features(close, volume, bar_vwap, cum_vwap, pre, up, down, rv20, adv20)
    n_slots = len(DECISION_SLOTS)
    frame = pd.DataFrame(
        {
            "datetime": np.repeat(rows["datetime"].to_numpy(), n_slots),
            "instrument": np.repeat(rows["instrument"].to_numpy(), n_slots),
            "slot": np.tile(DECISION_SLOTS, len(rows)).astype(np.int16),
            "in_pool": np.repeat(rows["in_pool"].to_numpy(dtype=bool), n_slots),
        }
    )
    for name, values in features.items():
        frame[name] = values.reshape(-1)
    for name in (*(f"prev_{field}" for field in DAILY_FIELDS), "rv20", "log_mv"):
        frame[name] = np.repeat(rows[name].to_numpy(dtype=np.float32), n_slots)
    frame["label"] = label.reshape(-1)
    frame = add_market_features(frame)
    for name in FEATURES:
        frame[name] = frame[name].astype(np.float32)
    path = Path(target)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    frame.to_parquet(temporary, index=False)
    temporary.replace(path)
    return f"{path.parent.name}: {len(rows)} stock-days"


# ---------------------------------------------------------------------------------------------------- train
def _train(args: argparse.Namespace) -> None:
    import lightgbm as lgb

    root = Path(args.root).resolve()
    began = time.time()
    base = root / "runs" / "t0" / args.tag
    months = sorted(path.parent.name.split("=")[1] for path in (base / "features").glob("month=*/data.parquet"))
    last_year = int(months[-1][:4])
    columns = ["datetime", "instrument", "slot", "in_pool", *FEATURES, "label"]

    def load(years: range) -> pd.DataFrame:
        parts = [
            pd.read_parquet(base / "features" / f"month={month}" / "data.parquet", columns=columns)
            for month in months
            if int(month[:4]) in years
        ]
        return pd.concat(parts, ignore_index=True)

    predictions = []
    report = []
    for year in range(args.first_year, last_year + 1):
        train = load(range(year - TRAIN_YEARS, year))
        train = train[train["in_pool"] & train["label"].notna()]
        days = np.sort(train["datetime"].unique())
        cut = days[int(len(days) * 0.9)]
        fit, valid = train[train["datetime"] < cut], train[train["datetime"] >= cut]
        booster = lgb.train(
            LGB_PARAMS,
            lgb.Dataset(fit[list(FEATURES)], fit["label"]),
            num_boost_round=MAX_ROUNDS,
            valid_sets=[lgb.Dataset(valid[list(FEATURES)], valid["label"])],
            callbacks=[lgb.early_stopping(EARLY_STOP, verbose=False)],
        )
        del train, fit, valid
        test = load(range(year, year + 1))
        test["forecast"] = booster.predict(test[list(FEATURES)], num_iteration=booster.best_iteration).astype(
            np.float32
        )
        predictions.append(test[["datetime", "instrument", "slot", "in_pool", "forecast", "label"]])
        row = _diagnose(test[test["in_pool"] & test["label"].notna()])
        row.update({"year": year, "trees": booster.best_iteration})
        importance = pd.Series(booster.feature_importance("gain"), index=list(FEATURES))
        row["top_features"] = ", ".join(importance.sort_values(ascending=False).index[:6])
        report.append(row)
        print(
            f"{year}: {json.dumps({k: v for k, v in row.items()}, default=str)}  {time.time() - began:.0f}s", flush=True
        )
        del test
    frame = pd.concat(predictions, ignore_index=True)
    frame.to_parquet(base / "predictions.parquet", index=False)
    (base / "diagnostics.md").write_text(_diagnostics_markdown(report), encoding="utf-8")
    print(_diagnostics_markdown(report))
    print(f"train done in {time.time() - began:.0f}s", flush=True)


def _diagnose(frame: pd.DataFrame) -> dict[str, object]:
    forecast, label = frame["forecast"], frame["label"]
    row: dict[str, object] = {
        "rows": len(frame),
        "ic": float(np.corrcoef(forecast, label)[0, 1]),
        "rank_ic_by_minute": float(
            frame.groupby(["datetime", "slot"])[["forecast", "label"]]
            .apply(lambda g: g["forecast"].rank().corr(g["label"].rank()))
            .mean()
        ),
    }
    deciles = pd.qcut(forecast.rank(method="first"), 10, labels=False)
    means = label.groupby(deciles).mean() * 1e4
    row["decile_bp"] = " / ".join(f"{value:.1f}" for value in means)
    for rule in MODEL_RULES:
        if rule.sides != "both":
            continue
        chosen = forecast.abs() > rule.threshold
        edge = (np.sign(forecast[chosen]) * label[chosen]).mean() * 1e4 if chosen.any() else math.nan
        row[f"c{int(rule.threshold * 1e4)}"] = f"{chosen.mean() * 100:.2f}% rows, {edge:.1f} bp"
    return row


def _diagnostics_markdown(report: list[dict[str, object]]) -> str:
    lines = [
        "# 分钟模型诊断（样本外，池内行）",
        "",
        f"标签：下一分钟 VWAP 到 {HORIZON} 分钟后（最晚 14:55）的 VWAP 的对数收益，未扣成本。",
        "decile_bp：按预测分 10 组，每组平均标签（bp，从最低到最高）。",
        "cN：|预测| > N bp 的行占比和按预测方向的平均毛收益。",
        "",
    ]
    if not report:
        return "\n".join(lines)
    keys = list(report[0])
    lines.append("| " + " | ".join(keys) + " |")
    lines.append("| " + " | ".join("---" for _ in keys) + " |")
    for row in report:
        cells = [f"{row[k]:.4f}" if isinstance(row[k], float) else str(row[k]) for k in keys]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
