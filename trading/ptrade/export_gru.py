"""Export the 5-minute GRU's live window for PTrade and the parity data of one day.

Reads the weights ``scripts/analysis/minute_gru.py score --save-models`` kept for one prediction year
(``<save>/year=YYYY/seed<k>.npz`` and ``scaling.npz``) and writes:

* ``trading/ptrade/models/gru_minute_<year>.json``: the training mean and std of the features and each seed's weights
  as float16 (zlib + base64), for ``trading/ptrade/runtime/gru_core.py``;
* ``tests/data/gru_parity_<day>.parquet``: RQuant's scores of ``--day`` (``jq240`` from the live jq240 run, ``gru``
  from the exported seeds, ``blend`` as the live strategy blends them) and ``tests/data/microcap_pool_<day>.txt`` (the
  backtest's micro-cap pool of that day), for the research parity file.

The numpy forward pass on the decoded float16 weights is checked against PyTorch's scores of ``--day`` from the same
seeds (``<scores>/year=YYYY.parquet``, columns ``gru_seed<k>``) and the result is stored under ``verify``.

Usage: ``python trading/ptrade/export_gru.py --root F:/项目/RQuant2.0``.
"""

from __future__ import annotations

import argparse
import base64
import importlib.util
import json
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
BASE_RUN = "20261211T224640Z-f1f25484"
JQ240_RUN = "20261119T182443Z-30e72d4e-to20261208"
POOL_RUN = "rules-mc-live-microcap_model"  # the pool does not depend on the score
KEYS = ["datetime", "instrument"]


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def pack(array: np.ndarray) -> list:
    data = np.ascontiguousarray(array, dtype=np.float16).tobytes()
    return [list(array.shape), base64.b64encode(zlib.compress(data, 9)).decode("ascii")]


def runtime():
    """gru_core.py's functions, with numpy, pandas and time in scope."""
    import time

    scope = {"np": np, "pd": pd, "time": time}
    exec((ROOT / "trading/ptrade/runtime/gru_core.py").read_text(encoding="utf-8"), scope)
    return scope


def export(root: Path, save: Path, scores: Path, year: int, day: str, seeds: int | None) -> dict:
    script = _load(ROOT / "scripts/analysis/minute_gru.py", "minute_gru_script")
    manifest = json.loads((root / "runs/walk-forward" / BASE_RUN / "walk_forward.json").read_text(encoding="utf-8"))
    window = {int(item["window"]): item for item in manifest["windows"]}[year]
    folder = save / f"year={year}"
    scaling = np.load(folder / "scaling.npz")
    files = sorted(folder.glob("seed*.npz"))[:seeds]
    model = {"format": "rquant-gru-minute-1", "run": BASE_RUN, "prediction_year": year,
             "fit_period": window["segments"]["train"], "features": [str(name) for name in scaling["features"]],
             "mean": scaling["mean"].astype(float).tolist(), "std": scaling["std"].astype(float).tolist(),
             "clip": 5.0, "seeds": []}
    for path in files:
        weights = np.load(path)
        params = {name: pack(weights[name]) for name in weights.files if name != "epochs"}
        model["seeds"].append({"seed": int(path.stem[4:]), "epochs": int(weights["epochs"]), "params": params})

    # One day's features as the backtest built them, scored by the decoded float16 weights.
    at = pd.Timestamp(day)
    rows, x = script.window_data(root, {"inner_segments": {"train": [day, day]}, "segments": {"test": [day, day]}})
    core = runtime()
    mine = pd.Series(core["gru_scores"](model, x), index=rows["instrument"].to_numpy())
    model.pop("_decoded", None)
    torch_scores = pd.read_parquet(scores / f"year={year}.parquet")
    torch_scores = torch_scores[pd.to_datetime(torch_scores["datetime"]) == at].set_index("instrument")
    seed_columns = [f"gru_seed{entry['seed']}" for entry in model["seeds"]]
    theirs = torch_scores[seed_columns].mean(axis=1).reindex(mine.index)
    model["verify"] = {"date": day, "rows": int(len(mine)),
                       "rank_corr_vs_torch": float(mine.rank().corr(theirs.rank())),
                       "max_abs_vs_torch": float((mine - theirs).abs().max()),
                       "top50_overlap_vs_torch": len(set(mine.nlargest(50).index) & set(theirs.nlargest(50).index))}
    return model, mine


def parity_data(root: Path, gru: pd.Series, day: str) -> tuple[pd.DataFrame, list[str]]:
    core = runtime()
    wf = root / "runs/walk-forward"
    at = pd.Timestamp(day)
    jq = pd.read_parquet(wf / JQ240_RUN / "predictions.parquet")
    jq = jq[pd.to_datetime(jq["datetime"]) == at].set_index("instrument")["score"]
    blend = core["gru_blend"](gru, jq)
    frame = pd.DataFrame({"jq240": jq.reindex(blend.index), "gru": gru.reindex(blend.index), "blend": blend})
    frame = frame.rename_axis("instrument").reset_index()
    frame.insert(0, "datetime", at)
    pool = pd.read_parquet(wf / POOL_RUN / "predictions.parquet")
    pool = sorted(pool.loc[pd.to_datetime(pool["datetime"]) == at, "instrument"])
    return frame, pool


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True, help="Project root with data/ and runs/")
    parser.add_argument("--save", type=Path, help="default <root>/runs/minute_gru/export")
    parser.add_argument("--scores", type=Path, help="default <root>/runs/minute_gru/export_scores")
    parser.add_argument("--year", type=int, default=2026)
    parser.add_argument("--day", default="2026-12-08")
    parser.add_argument("--seeds", type=int, help="export only the first N seeds (default all)")
    args = parser.parse_args()
    root = args.root.resolve()
    sys.path.insert(0, str(ROOT / "src"))
    model, gru = export(root, args.save or root / "runs/minute_gru/export", args.scores or
                        root / "runs/minute_gru/export_scores", args.year, args.day, args.seeds)
    suffix = "" if args.seeds is None else f"-{args.seeds}seed"
    output = ROOT / "trading/ptrade/models" / f"gru_minute_{args.year}{suffix}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(model, separators=(",", ":")), encoding="ascii")
    print(f"wrote {output.relative_to(ROOT)} ({output.stat().st_size / 1e6:.1f} MB): {len(model['seeds'])} seeds,",
          "verify", model["verify"])
    if args.seeds is None:
        frame, pool = parity_data(root, gru, args.day)
        stamp = args.day.replace("-", "")
        frame.to_parquet(ROOT / "tests/data" / f"gru_parity_{stamp}.parquet", index=False)
        (ROOT / "tests/data" / f"microcap_pool_{stamp}.txt").write_text("\n".join(pool) + "\n", encoding="utf-8")
        print(f"parity data: {len(frame)} stocks, pool {len(pool)}")


if __name__ == "__main__":
    main()
