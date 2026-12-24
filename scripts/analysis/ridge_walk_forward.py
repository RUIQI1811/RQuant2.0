"""Walk a Ridge regression forward over the windows of a finished LightGBM run, as a plain linear comparison.

Usage: python scripts/analysis/ridge_walk_forward.py <project_root> <base_run> <name>

For every prediction year of ``<base_run>`` it loads the same factor store, processes it as the LightGBM model got it
(z-scores of the train segment, missing values filled, label z-scored within the day) and clips the factors at
+-``CLIP``, because a linear model, unlike trees, follows outliers. The penalty is picked from ``PENALTIES`` by the
mean daily Rank IC on the last months of the train segment, fitted on the days before them; the model is then fitted
on the whole train segment and scores the test year. No test year is used for any choice.

``runs/walk-forward/<name>`` gets ``predictions.parquet`` and ``walk_forward.json``, which ``rquant report`` and
``blend_runs.py`` read. Finished years are kept in ``year=YYYY.parquet`` and skipped when it is started again.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

KEYS = ["datetime", "instrument"]
# Added to the diagonal of the factors' mean cross-product, whose own diagonal is about 1 for z-scored factors.
PENALTIES = (0.001, 0.01, 0.1, 1.0, 10.0)
CLIP = 3.0
CHUNK = 200_000


def cross_products(x: np.ndarray, y: np.ndarray, rows: slice) -> tuple[np.ndarray, np.ndarray, int]:
    """X'X, X'y and the row count over the ``rows`` that have a label, in float64 and a chunk at a time."""
    xx, xy, count = np.zeros((x.shape[1], x.shape[1])), np.zeros(x.shape[1]), 0
    for start in range(rows.start, rows.stop, CHUNK):
        part = slice(start, min(start + CHUNK, rows.stop))
        keep = np.isfinite(y[part])
        block, label = x[part][keep].astype(np.float64), y[part][keep].astype(np.float64)
        xx += block.T @ block
        xy += block.T @ label
        count += len(label)
    return xx, xy, count


def coefficients(xx: np.ndarray, xy: np.ndarray, count: int, penalty: float) -> np.ndarray:
    # No intercept: the label has a zero mean every day, and a constant would not change a day's ranking.
    return np.linalg.solve(xx / count + penalty * np.eye(len(xy)), xy / count)


def rank_ic(score: np.ndarray, label: np.ndarray, dates: np.ndarray) -> float:
    """Mean daily Spearman correlation over the rows that have a label."""
    frame = pd.DataFrame({"score": score, "label": label, "date": dates}).dropna()
    ranks = frame.groupby("date")[["score", "label"]].rank()
    ranks -= ranks.groupby(frame["date"]).transform("mean")
    sums = pd.DataFrame(
        {"xy": ranks["score"] * ranks["label"], "xx": ranks["score"] ** 2, "yy": ranks["label"] ** 2}
    ).groupby(frame["date"]).sum()
    return float((sums["xy"] / np.sqrt(sums["xx"] * sums["yy"])).mean())


def fit_window(
    x: np.ndarray, y: np.ndarray, dates: np.ndarray, inner: slice, valid: slice, train: slice
) -> tuple[np.ndarray, float, dict[float, float]]:
    """The coefficients fitted on ``train`` with the penalty that ranks ``valid`` best after fitting on ``inner``."""
    if not (train.start == inner.start and inner.stop <= valid.start and valid.stop <= train.stop):
        raise ValueError("inner and valid must follow each other inside train")
    first = cross_products(x, y, inner)
    found = {p: rank_ic(x[valid] @ coefficients(*first, p), y[valid], dates[valid]) for p in PENALTIES}
    best = max(found, key=found.__getitem__)
    rest = cross_products(x, y, slice(inner.stop, train.stop))
    whole = [a + b for a, b in zip(first, rest, strict=True)]
    return coefficients(whole[0], whole[1], int(whole[2]), best), best, found


def score_year(data: Path, manifest: dict[str, Any], window: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    from rquant.config import factor_root_for
    from rquant.qlib_ext.loader import KunQuantDataLoader
    from rquant.workflow.lgb_window import Segment, process_panel, segment_rows

    segments, universe = window["segments"], manifest["universe"]
    loader = KunQuantDataLoader(str(factor_root_for(data, universe)), manifest["factor_set"], manifest["horizon"])
    panel = loader.load(universe, segments["train"][0], segments["test"][1])
    label, _ = process_panel(panel, fit_start=segments["train"][0], fit_end=segments["train"][1])
    index, y = panel.index, label.to_numpy()
    dates = index.get_level_values("datetime").to_numpy()
    x = panel.to_numpy()[:, :-1]
    del panel, label
    for column in range(x.shape[1]):
        np.clip(x[:, column], -CLIP, CLIP, out=x[:, column])
    inner, valid, train, test = (
        segment_rows(dates, Segment(*segment))
        for segment in (window["inner_segments"]["train"], segments["valid"], segments["train"], segments["test"])
    )
    weights, penalty, found = fit_window(x, y, dates, inner, valid, train)
    frame = index[test].to_frame(index=False)
    frame["score"] = x[test] @ weights
    return frame, {"window": window["window"], "penalty": penalty, "valid_rank_ic": found, "segments": segments}


def main() -> None:
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    import qlib
    from qlib.constant import REG_CN

    from rquant.qlib_ext.runtime import qlib_init_kwargs

    root, walk_forward = Path(sys.argv[1]), Path(sys.argv[1]) / "runs" / "walk-forward"
    base, output = walk_forward / sys.argv[2], walk_forward / sys.argv[3]
    manifest = json.loads((base / "walk_forward.json").read_text(encoding="utf-8"))
    output.mkdir(exist_ok=True)
    qlib.init(provider_uri=str(root / "data" / "qlib"), region=REG_CN, **qlib_init_kwargs())
    frames, windows = [], []
    for window in manifest["windows"]:
        scores, note = output / f"year={window['window']}.parquet", output / f"year={window['window']}.json"
        if not note.exists():
            frame, entry = score_year(root / "data", manifest, window)
            base_rows = pd.read_parquet(base / f"year={window['window']}" / "predictions.parquet", columns=KEYS)
            if len(frame) != len(base_rows) or any((frame[k].to_numpy() != base_rows[k].to_numpy()).any() for k in KEYS):
                raise SystemExit(f"{window['window']}: the scored rows are not those of {base.name}")
            frame.to_parquet(scores, index=False)
            note.write_text(json.dumps(entry, indent=2), encoding="utf-8")
        frames.append(pd.read_parquet(scores))
        windows.append(json.loads(note.read_text(encoding="utf-8")))
        entry = windows[-1]
        print(time.strftime("%H:%M:%S"), entry["window"], entry["penalty"], entry["valid_rank_ic"], flush=True)
    predictions = pd.concat(frames, ignore_index=True)
    predictions.to_parquet(output / "predictions.parquet", index=False)
    kept = {key: value for key, value in manifest.items() if key not in ("mlflow_tracking_uri", "model_config", "seed")}
    kept |= {"model": "ridge", "prediction_rows": len(predictions), "windows": windows}
    kept["ridge"] = {"base_run": base.name, "penalties": PENALTIES, "clip": CLIP}
    (output / "walk_forward.json").write_text(json.dumps(kept, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
