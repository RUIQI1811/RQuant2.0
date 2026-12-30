"""Score the main board with a GRU over each day's 48 five-minute bars, next to a LightGBM walk-forward run.

``build`` turns the Tushare one-minute bars under ``data/raw/stk_mins`` into ``data/minute_bars_5min/month=YYYYMM.npz``
(``five_minute_bars``; months already written are skipped, except the newest, which may have grown).
``score <base_run> <work_dir>`` trains, for every prediction year of ``base_run`` (default from 2020, the first year
with three earlier years of minute bars), the GRU on that
window's train segment: each seed first finds its epoch count by early stopping on the inner validation segment, then
is retrained on the whole train segment. It writes ``<work_dir>/year=YYYY.parquet`` with the label, ``gru_static`` (the
seeds' mean) and ``gru_online_<lr>`` (the same models updated every day, from labels up to t-2). Labels and rows come
from ``runs/online_update/scores`` (the base run's own label rows), so both models are scored on the same stock-days.
``collect`` adds ``lgb_static`` and the 50/50 blend of the GRU's and LightGBM's daily percentile ranks, prints the
Rank IC by year and writes each variant as ``<base_run>-gru-<variant>`` for ``rquant report``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

KEYS = ["datetime", "instrument"]
SEEDS = range(3)
MAX_EPOCHS = 30
LEARNING_RATES = (3e-5, 1e-4, 3e-4, 1e-3)
FIRST_YEAR = 2020
UNIVERSE = "main"
BARS_DIR = "minute_bars_5min"
LABELS = Path("runs/online_update/scores")


# ------------------------------------------------------------------------------------------------------------ build
def build_month(raw: str, canonical: str, output: str, month: str, codes: list[str]) -> str:
    from rquant.universe import on_board
    from rquant.workflow.minute_gru import BAR_CHANNELS, five_minute_bars

    frames = []
    for code in codes:
        path = Path(raw) / f"freq=1min/ts_code={code}/month={month}/data.parquet"
        if path.exists():
            frames.append(pd.read_parquet(path))
    frames = [frame for frame in frames if len(frame)]
    if not frames:
        return f"{month}: no minute bars"
    daily = pd.read_parquet(Path(canonical) / f"bars/year={month[:4]}/bars.parquet",
                            columns=["instrument", "datetime", "raw_pre_close", "raw_close"])
    daily = daily[on_board(daily["instrument"], UNIVERSE)]
    daily["datetime"] = pd.to_datetime(daily["datetime"])
    daily = daily.set_index(KEYS[::-1])
    keys, bars = five_minute_bars(pd.concat(frames, ignore_index=True), daily["raw_pre_close"])
    close = daily["raw_close"].reindex(pd.MultiIndex.from_frame(keys[KEYS[::-1]])).to_numpy(float)
    pre_close = daily["raw_pre_close"].reindex(pd.MultiIndex.from_frame(keys[KEYS[::-1]])).to_numpy(float)
    day_return = np.log(close / pre_close)
    matched = np.abs(bars[:, -1, BAR_CHANNELS.index("cum")] - day_return) < 2e-3
    temporary = Path(output) / f".month={month}.npz"
    with temporary.open("wb") as handle:
        np.savez(handle, instrument=keys["instrument"].to_numpy(str), datetime=keys["datetime"].to_numpy(),
                 bars=bars)
    temporary.replace(Path(output) / f"month={month}.npz")
    return f"{month}: {len(keys)} stock-days, close matches the daily close on {matched.mean():.4f}"


def build(root: Path, workers: int) -> None:
    raw, output = root / "data/raw/stk_mins", root / "data" / BARS_DIR
    output.mkdir(parents=True, exist_ok=True)
    codes = sorted(entry.name.split("=", 1)[1] for entry in os.scandir(raw / "freq=1min") if entry.is_dir())
    months = sorted({entry.name.split("=", 1)[1] for code in codes
                     for entry in os.scandir(raw / f"freq=1min/ts_code={code}") if entry.is_dir()})
    written = [month for month in months if (output / f"month={month}.npz").exists()]
    todo = [month for month in months if month not in written[:-1]]
    print(f"{len(codes)} stocks, {len(months)} months, {len(todo)} to build", flush=True)
    with ProcessPoolExecutor(workers) as pool:
        futures = [pool.submit(build_month, str(raw), str(root / "data/canonical"), str(output), month, codes)
                   for month in todo]
        for future in futures:
            print(f"{time.strftime('%H:%M:%S')} {future.result()}", flush=True)


# ------------------------------------------------------------------------------------------------------------ score
def load_bars(root: Path, start: pd.Timestamp, end: pd.Timestamp) -> tuple[pd.DataFrame, np.ndarray]:
    keys, blocks = [], []
    for month in pd.period_range(start, end, freq="M"):
        path = root / "data" / BARS_DIR / f"month={month.strftime('%Y%m')}.npz"
        if not path.exists():
            continue
        with np.load(path, allow_pickle=False) as data:
            keys.append(pd.DataFrame({"instrument": data["instrument"], "datetime": data["datetime"]}))
            blocks.append(data["bars"])
    frame = pd.concat(keys, ignore_index=True)
    frame["datetime"] = pd.to_datetime(frame["datetime"])
    return frame, np.concatenate(blocks)


def mean_amounts(root: Path, start: pd.Timestamp, end: pd.Timestamp) -> pd.Series:
    from rquant.universe import on_board
    from rquant.workflow.minute_gru import prior_mean

    frames = []
    for year in range(start.year - 1, end.year + 1):
        path = root / f"data/canonical/bars/year={year}/bars.parquet"
        if path.exists():
            frame = pd.read_parquet(path, columns=["instrument", "datetime", "raw_amount"])
            frames.append(frame[on_board(frame["instrument"], UNIVERSE) & (frame["raw_amount"] > 0)])
    frame = pd.concat(frames, ignore_index=True).rename(columns={"raw_amount": "amount"})
    frame["datetime"] = pd.to_datetime(frame["datetime"])
    return prior_mean(frame, "amount").set_index(KEYS)["amount"]


def window_data(root: Path, window: dict[str, Any]) -> tuple[pd.DataFrame, np.ndarray]:
    """The window's label rows that have minute bars, sorted by day, and their ``FEATURES``."""
    start = pd.Timestamp(window["inner_segments"]["train"][0])
    end = pd.Timestamp(window["segments"]["test"][1])
    labels = pd.concat(
        [pd.read_parquet(root / LABELS / f"year={year}.parquet", columns=[*KEYS, "label"])
         for year in range(start.year, end.year + 1)], ignore_index=True)
    labels["datetime"] = pd.to_datetime(labels["datetime"])
    return row_features(root, labels[labels["datetime"].between(start, end)], start, end)


def row_features(root: Path, wanted: pd.DataFrame, start: pd.Timestamp,
                 end: pd.Timestamp) -> tuple[pd.DataFrame, np.ndarray]:
    """The rows of ``wanted`` (``KEYS`` and any other columns, dated in [start, end]) that have minute bars, sorted by
    day, and their ``FEATURES``. The market channels are means over a day's rows: pass the whole universe."""
    from rquant.workflow.minute_gru import FEATURES, day_features

    keys, bars = load_bars(root, start, end)
    keys["position"] = np.arange(len(keys))
    rows = wanted.merge(keys, on=KEYS, how="inner").sort_values(KEYS).reset_index(drop=True)
    amount = mean_amounts(root, start, end).reindex(pd.MultiIndex.from_frame(rows[KEYS])).to_numpy()
    x = np.empty((len(rows), bars.shape[1], len(FEATURES)), dtype=np.float32)
    days = rows["datetime"].to_numpy()
    starts = np.r_[0, np.flatnonzero(days[1:] != days[:-1]) + 1, len(rows)]
    positions = rows["position"].to_numpy()
    for first, last in zip(starts[:-1], starts[1:], strict=True):
        x[first:last] = day_features(bars[positions[first:last]], amount[first:last])
    del bars
    return rows.drop(columns="position"), x


def score_window(root: Path, window: dict[str, Any], lag: int, *, save: Path | None = None,
                 online: bool = True) -> pd.DataFrame:
    """Scores of the window's test rows; with ``save``, each seed's weights (``seed<k>.npz``, the PyTorch state dict)
    and the training mean and std of the features (``scaling.npz``) go there and each seed's scores are kept as
    ``gru_seed<k>``. ``online=False`` skips the daily-update copies."""
    import torch

    from rquant.workflow.lgb_window import Segment, segment_rows
    from rquant.workflow.minute_gru import FEATURES, DailyGRU
    from rquant.workflow.online import online_scores

    rows, x = window_data(root, window)
    dates = rows["datetime"].to_numpy()
    y = rows["label"].to_numpy(np.float32)
    segments = window["segments"]

    def labelled(segment: list[str]) -> np.ndarray:
        positions = np.arange(len(y))[segment_rows(dates, Segment(*segment))]
        return positions[np.isfinite(y[positions])]

    train = labelled(segments["train"])
    mean = x[train].mean(axis=(0, 1))
    std = x[train].std(axis=(0, 1))
    std = np.where(std > 0, std, 1.0)
    x -= mean
    x /= std
    if save is not None:
        save.mkdir(parents=True, exist_ok=True)
        np.savez(save / "scaling.npz", mean=mean, std=std, features=np.array(FEATURES))
    inner, valid = labelled(window["inner_segments"]["train"]), labelled(window["inner_segments"]["valid"])
    test = segment_rows(dates, Segment(*segments["test"]))
    after = slice(segment_rows(dates, Segment(*segments["train"])).stop, test.stop)
    walk = {"x": x[after], "y": y[after], "dates": dates[after], "train_end": np.datetime64(segments["train"][1]),
            "test_start": np.datetime64(segments["test"][0]), "lag": lag}
    frame = rows.iloc[test][[*KEYS, "label"]].reset_index(drop=True)
    print(f"  rows: train {len(train)}, inner {len(inner)}, valid {len(valid)}, test {len(frame)}", flush=True)
    totals: dict[str, Any] = {}
    epochs = []
    for seed in SEEDS:
        began = time.time()
        tuning = DailyGRU(len(FEATURES), seed=seed)
        best = tuning.fit(x[inner], y[inner], dates[inner], epochs=MAX_EPOCHS, valid=(x[valid], y[valid], dates[valid]))
        del tuning
        torch.cuda.empty_cache()
        model = DailyGRU(len(FEATURES), seed=seed)
        model.fit(x[train], y[train], dates[train], epochs=best)
        epochs.append(best)
        outputs = {"gru_static": model.predict(x[test])}
        if save is not None:
            np.savez(save / f"seed{seed}.npz", epochs=best,
                     **{name: value.detach().cpu().numpy() for name, value in model.net.state_dict().items()})
            frame[f"gru_seed{seed}"] = outputs["gru_static"]
        for lr in LEARNING_RATES if online else ():
            outputs[f"gru_online_{lr:g}"] = online_scores(model.online_copy(lr), **walk)
        for name, values in outputs.items():
            totals[name] = totals.get(name, 0.0) + values / len(SEEDS)
        del model
        torch.cuda.empty_cache()
        print(f"  {time.strftime('%H:%M:%S')} seed {seed}: {best} epochs, {time.time() - began:.0f}s", flush=True)
    for name, values in totals.items():
        frame[name] = values
    print(f"  epochs {epochs}", flush=True)
    return frame


# ---------------------------------------------------------------------------------------------------------- collect
def daily_rank_ic(scores: pd.DataFrame, variants: list[str]) -> pd.DataFrame:
    labelled = scores.dropna(subset=["label"])
    ranks = labelled.groupby("datetime")[["label", *variants]].rank()
    ranks["datetime"] = labelled["datetime"]
    return pd.DataFrame(
        {day: group[variants].corrwith(group["label"]) for day, group in ranks.groupby("datetime")}
    ).T.rename_axis("datetime")


def blend(scores: pd.DataFrame, first: str, second: str) -> pd.Series:
    """The mean of the two scores' percentile ranks within each day."""
    ranks = scores.groupby("datetime")[[first, second]].rank(pct=True)
    return ranks.mean(axis=1)


def write_runs(scores: pd.DataFrame, variants: list[str], run: Path) -> list[str]:
    manifest = json.loads((run / "walk_forward.json").read_text(encoding="utf-8"))
    for key in ("windows", "mlflow_tracking_uri", "model_config"):
        manifest.pop(key, None)
    names = []
    for variant in variants:
        output = run.with_name(f"{run.name}-gru-{variant}")
        output.mkdir()
        scores[[*KEYS, variant]].rename(columns={variant: "score"}).to_parquet(output / "predictions.parquet",
                                                                                index=False)
        entry = {**manifest, "model": variant, "prediction_rows": len(scores),
                 "minute_gru": {"base_run": run.name, "variant": variant}}
        (output / "walk_forward.json").write_text(json.dumps(entry, ensure_ascii=False, indent=2), encoding="utf-8")
        names.append(output.name)
    return names


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("build", "score", "collect"))
    parser.add_argument("base_run", nargs="?")
    parser.add_argument("work_dir", nargs="?", type=Path)
    parser.add_argument("--root", type=Path, default=Path("."), help="Project root with data/ and runs/")
    parser.add_argument("--years", type=int, nargs="*")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--save-models", type=Path, help="score: keep each seed's weights and scores here")
    parser.add_argument("--static-only", action="store_true", help="score: skip the daily-update copies")
    args = parser.parse_args()
    root = args.root.resolve()
    if args.action == "build":
        build(root, args.workers)
        return
    if not args.base_run or not args.work_dir:
        parser.error("score and collect need base_run and work_dir")
    run = root / "runs" / "walk-forward" / args.base_run
    manifest = json.loads((run / "walk_forward.json").read_text(encoding="utf-8"))
    if manifest["universe"] != UNIVERSE or manifest["horizon"] != "1d":
        raise SystemExit("The GRU is set up for the main universe's 1d label")
    work = root / args.work_dir if not args.work_dir.is_absolute() else args.work_dir
    work.mkdir(parents=True, exist_ok=True)
    if args.action == "score":
        from rquant.workflow.tasks import TRUNC_DAYS

        windows = {int(window["window"]): window for window in manifest["windows"]}
        for year in args.years or [year for year in sorted(windows) if year >= FIRST_YEAR]:
            output = work / f"year={year}.parquet"
            if output.exists():
                continue
            began = time.time()
            print(f"{time.strftime('%H:%M:%S')} {year}", flush=True)
            save = None if args.save_models is None else args.save_models / f"year={year}"
            frame = score_window(root, windows[year], TRUNC_DAYS["1d"], save=save, online=not args.static_only)
            frame.to_parquet(output, index=False)
            print(f"{time.strftime('%H:%M:%S')} {year} done in {(time.time() - began) / 60:.1f} min", flush=True)
        return
    scores = pd.concat([pd.read_parquet(path) for path in sorted(work.glob("year=*.parquet"))], ignore_index=True)
    scores["datetime"] = pd.to_datetime(scores["datetime"])
    lgb = pd.concat([pd.read_parquet(path, columns=[*KEYS, "lgb_static"]) for path in sorted((root / LABELS).glob(
        "year=*.parquet"))], ignore_index=True)
    lgb["datetime"] = pd.to_datetime(lgb["datetime"])
    scores = scores.merge(lgb, on=KEYS, how="left")
    scores["blend_static"] = blend(scores, "gru_static", "lgb_static")
    variants = [name for name in scores.columns if name not in (*KEYS, "label")]
    daily = daily_rank_ic(scores, variants)
    daily.to_parquet(work / "rank_ic.parquet")
    table = daily.groupby(daily.index.year).mean()
    for label, first in (("2020+", "2020"), ("2022+", "2022")):
        table.loc[label] = daily[first:].mean()
    table.loc["2020-21"] = daily[:"2021-12-31"].mean()
    pd.set_option("display.width", 250)
    print(table.T.round(4).to_string())
    print("runs:", ", ".join(write_runs(scores, [name for name in variants if name != "lgb_static"], run)))


if __name__ == "__main__":
    sys.exit(main())
