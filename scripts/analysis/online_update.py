"""Compare yearly models that stay fixed with the same models updated every trading day (``docs/online-update.md``).

Usage, from the project root:

    python scripts/analysis/online_update.py score <base_run> <work_dir> [--years 2015 2016 ...]
    python scripts/analysis/online_update.py collect <base_run> <work_dir>

``base_run`` is a finished ``rquant walk-forward --model lgb`` folder under ``runs/walk-forward``. ``score`` reads its
windows and saved boosters and, for every prediction year, writes ``<work_dir>/year=<year>.parquet`` with the scores of

- ``lgb_static``: the saved booster as it is. It must reproduce the run's own predictions, otherwise ``score`` stops;
- ``lgb_refit_<decay>``: its leaf values refitted before every day (``rquant.workflow.online.LeafRefit``);
- ``mlp_static``: a small neural network trained on the same window, the mean of ``SEEDS`` networks. Each picks its
  number of epochs on the window's validation months, then trains that many epochs on the whole window;
- ``mlp_online_<lr>``: the same networks with one gradient step before every day.

Years already written are skipped. Memory grows from year to year within one process, so on a large universe run one
process per year (``--years``). ``collect`` prints the Rank IC of every variant by year and writes each variant as
``<base_run>-online-<variant>``, which ``rquant report`` can read. With ``--only main`` it keeps only the rows of that
universe, for models trained on more stocks than are traded, and writes ``<base_run>-online-<variant>-in-main``.

``--data-root`` names another data folder under the project root (as ``project.data_root`` in the configuration).
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

KEYS = ["datetime", "instrument"]
# 0.997 and 1e-3 were added after the first trial year (2015), where the best values sat on the edge of the grid.
DECAY_RATES = (0.9, 0.97, 0.99, 0.997)
LEARNING_RATES = (3e-5, 1e-4, 3e-4, 1e-3)
SEEDS = range(5)
MAX_EPOCHS = 30
SELECTION_END = "2021-12-31"  # settings are chosen on the years up to here only


def score_window(data: Path, run: Path, window: dict[str, Any], manifest: dict[str, Any]) -> pd.DataFrame:
    from rquant.config import factor_root_for
    from rquant.qlib_ext.loader import KunQuantDataLoader
    from rquant.workflow.lgb_window import Segment, process_panel, segment_rows
    from rquant.workflow.online import DailyMLP, LeafRefit, online_scores
    from rquant.workflow.tasks import TRUNC_DAYS

    horizon, universe = manifest["horizon"], manifest["universe"]
    segments = window["segments"]
    loader = KunQuantDataLoader(str(factor_root_for(data, universe)), manifest["factor_set"], horizon)
    panel = loader.load(universe, segments["train"][0], segments["test"][1])
    label, _ = process_panel(panel, fit_start=segments["train"][0], fit_end=segments["train"][1])
    index, y = panel.index, label.to_numpy()
    dates = index.get_level_values("datetime").to_numpy()
    x = panel.to_numpy()[:, :-1]
    del panel, label

    test = segment_rows(dates, Segment(*segments["test"]))
    after = slice(segment_rows(dates, Segment(*segments["train"])).stop, test.stop)  # every day after training ended
    walk = {
        "x": np.ascontiguousarray(x[after]),
        "y": y[after],
        "dates": dates[after],
        "train_end": np.datetime64(segments["train"][1]),
        "test_start": np.datetime64(segments["test"][0]),
        "lag": TRUNC_DAYS[horizon],
    }
    x_test = np.ascontiguousarray(x[test])
    frame = index[test].to_frame(index=False)
    frame["label"] = y[test]

    with next(run.glob(f"mlruns/{window['recorder_id']}/artifacts/params.pkl")).open("rb") as handle:
        booster = pickle.load(handle).model
    frame["lgb_static"] = booster.predict(x_test)
    _check_base_scores(frame, run, window["window"])

    def rows(segment: list[str]) -> Any:
        positions = np.arange(len(y))[segment_rows(dates, Segment(*segment))]
        return positions[np.isfinite(y[positions])]

    train = rows(segments["train"])
    for decay in DECAY_RATES:
        model = LeafRefit(booster, decay_rate=decay, train_rows=len(train))
        frame[f"lgb_refit_{decay}"] = online_scores(model, **walk)
        print(f"  {time.strftime('%H:%M:%S')} lgb_refit_{decay}", flush=True)

    inner, valid = rows(window["inner_segments"]["train"]), rows(window["inner_segments"]["valid"])
    totals: dict[str, Any] = {}
    epochs = []
    for seed in SEEDS:
        tuning = DailyMLP(x.shape[1], seed=seed)
        best = tuning.fit(
            x[inner], y[inner], dates[inner], epochs=MAX_EPOCHS, valid=(x[valid], y[valid], dates[valid])
        )
        epochs.append(best)
        model = DailyMLP(x.shape[1], seed=seed)
        model.fit(x[train], y[train], dates[train], epochs=best)
        outputs = {"mlp_static": model.predict(x_test)}
        for lr in LEARNING_RATES:
            outputs[f"mlp_online_{lr:g}"] = online_scores(model.online_copy(lr), **walk)
        for name, values in outputs.items():
            totals[name] = totals.get(name, 0.0) + values / len(SEEDS)
    print(f"  {time.strftime('%H:%M:%S')} mlp epochs {epochs}", flush=True)
    for name, values in totals.items():
        frame[name] = values
    return frame


def _check_base_scores(frame: pd.DataFrame, run: Path, window: str) -> None:
    saved = pd.read_parquet(run / f"year={window}" / "predictions.parquet")
    saved["datetime"] = pd.to_datetime(saved["datetime"])
    merged = frame[[*KEYS, "lgb_static"]].merge(saved, on=KEYS, how="outer", indicator=True)
    worst = (merged["lgb_static"] - merged["score"]).abs().max()
    if not (merged["_merge"] == "both").all() or worst > 1e-6:
        raise SystemExit(f"{window}: the saved booster does not reproduce {run.name} (max difference {worst})")
    print(f"  base predictions reproduced on {len(merged)} rows, max difference {worst:.1e}", flush=True)


def daily_rank_ic(scores: pd.DataFrame, variants: list[str]) -> pd.DataFrame:
    """Spearman correlation of every variant with the label, one row per day that has labels."""
    labelled = scores.dropna(subset=["label"])
    ranks = labelled.groupby("datetime")[["label", *variants]].rank()
    ranks["datetime"] = labelled["datetime"]
    return pd.DataFrame(
        {day: group[variants].corrwith(group["label"]) for day, group in ranks.groupby("datetime")}
    ).T.rename_axis("datetime")


def keep_members(scores: pd.DataFrame, instruments: Path) -> pd.DataFrame:
    """The rows whose stock is, on that day, inside one of its spans in a Qlib ``instruments`` file."""
    spans = pd.read_csv(instruments, sep="\t", names=["instrument", "start", "end"], parse_dates=["start", "end"])
    rows = scores[["datetime", "instrument"]].reset_index(drop=True).rename_axis("row").reset_index()
    inside = rows.merge(spans, on="instrument")
    inside = inside[inside["datetime"].between(inside["start"], inside["end"])]
    return scores.iloc[np.sort(inside["row"].unique())]


def write_runs(scores: pd.DataFrame, variants: list[str], run: Path, *, traded: str | None = None) -> list[str]:
    """Write every variant as a run folder next to ``run`` and return the folder names.

    ``traded`` names the universe ``scores`` were cut to when it is not the one ``run`` was trained on.
    """
    manifest = json.loads((run / "walk_forward.json").read_text(encoding="utf-8"))
    for key in ("windows", "mlflow_tracking_uri", "model_config"):
        manifest.pop(key, None)
    names = []
    for variant in variants:
        output = run.with_name(f"{run.name}-online-{variant}" + (f"-in-{traded}" if traded else ""))
        output.mkdir()
        scores[[*KEYS, variant]].rename(columns={variant: "score"}).to_parquet(
            output / "predictions.parquet", index=False
        )
        entry = {
            **manifest,
            "model": variant,
            "prediction_rows": len(scores),
            "online_update": {"base_run": run.name, "variant": variant},
        }
        if traded:
            entry["online_update"]["trained_on"] = manifest["universe"]
            entry["universe"] = traded
        (output / "walk_forward.json").write_text(json.dumps(entry, ensure_ascii=False, indent=2), encoding="utf-8")
        names.append(output.name)
    return names


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("score", "collect"))
    parser.add_argument("base_run")
    parser.add_argument("work_dir", type=Path)
    parser.add_argument("--root", type=Path, default=Path("."), help="Project root with data/ and runs/")
    parser.add_argument("--data-root", type=Path, default=Path("data"), help="Data folder under the project root")
    parser.add_argument("--years", type=int, nargs="*")
    parser.add_argument("--only", metavar="UNIVERSE", help="collect: keep only this universe's rows")
    args = parser.parse_args()
    root = args.root.resolve()
    data = root / args.data_root
    run = root / "runs" / "walk-forward" / args.base_run
    manifest = json.loads((run / "walk_forward.json").read_text(encoding="utf-8"))

    if args.action == "score":
        import qlib
        from qlib.constant import REG_CN

        from rquant.qlib_ext.runtime import qlib_init_kwargs

        qlib.init(provider_uri=str(data / "qlib"), region=REG_CN, **qlib_init_kwargs())
        args.work_dir.mkdir(parents=True, exist_ok=True)
        for window in manifest["windows"]:
            path = args.work_dir / f"year={window['window']}.parquet"
            if path.exists() or (args.years and window["prediction_year"] not in args.years):
                continue
            started = time.time()
            print(f"{window['window']}:", flush=True)
            score_window(data, run, window, manifest).to_parquet(path, index=False)
            print(f"  done in {(time.time() - started) / 60:.1f} min", flush=True)
        return

    scores = pd.concat([pd.read_parquet(path) for path in sorted(args.work_dir.glob("year=*.parquet"))])
    if args.only:
        scores = keep_members(scores, data / "qlib" / "instruments" / f"{args.only}.txt")
    variants = [name for name in scores.columns if name not in (*KEYS, "label")]
    daily = daily_rank_ic(scores, variants)
    daily.to_parquet(args.work_dir / (f"rank_ic-in-{args.only}.parquet" if args.only else "rank_ic.parquet"))
    table = daily.groupby(daily.index.year).mean()
    table.loc[f"to {SELECTION_END[:4]}"] = daily[:SELECTION_END].mean()
    table.loc["after"] = daily[daily.index > SELECTION_END].mean()
    print(table.T.round(4).to_string())
    print("\n".join(write_runs(scores, variants, run, traded=args.only)))


if __name__ == "__main__":
    main()
