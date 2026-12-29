"""Export the jq240 + paper_alpha LightGBM seeds for PTrade and the parity data of one day.

Reads the walk-forward runs a ``scripts/analysis/blend_runs.py`` blend averages and the factor store they were trained
on, and writes:

* ``trading/ptrade/models/lgb_paper_<year>.json``: the window's normalisation and each seed's trees (as
  ``trading/qmt/export_model.py`` exports one run), for ``trading/ptrade/runtime/paper_core.py``;
* ``tests/data/paper_parity_<day>.parquet``: RQuant's values of ``--day`` for the research parity file: ``union`` (the
  blend run's scores), ``gru`` (from ``tests/data/gru_parity_<day>.parquet``), ``blend`` (as the live strategy blends
  them) and the 34 paper_alpha columns of the store;
* ``tests/data/microcap_pool1000_<day>.txt``: the day's pool, the stocks ``--pool-run`` scored.

It checks itself: every seed is scored with numpy and compared with its booster and its saved predictions, and the
seeds' mean with the blend run's scores. Exit code 1 when a gap is too large.

Usage: ``python trading/ptrade/export_paper.py --root F:/项目/RQuant2.0``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "trading" / "qmt"))
sys.path.insert(0, str(ROOT / "trading" / "ptrade"))

import build_microcap_paper as build  # noqa: E402
import export_model  # noqa: E402

BLEND_RUN = "blend5-jq240_paper_alpha-seeds42-46"
POOL_RUN = "poolsize-pool1-gru_paper-1000"
KEYS = ("features", "mean", "std")


def export(root: Path, blend: str, store: Path, year: int, day: str) -> dict:
    folder = root / "runs" / "walk-forward"
    members = json.loads((folder / blend / "walk_forward.json").read_text(encoding="utf-8"))["blend"]
    out: dict = {"format": "rquant-lgb-seeds-1", "run": blend, "prediction_year": year, "seeds": [], "verify": {}}
    for run, seed in zip(members["runs"], members["seeds"], strict=True):
        model = export_model.export(folder / run, year, store, day)
        if out["seeds"]:
            differing = [key for key in (*KEYS, "fit_period") if model[key] != out[key]]
            if differing:
                raise ValueError(f"{run} differs from the first seed in {differing}")
        else:
            out.update({key: model[key] for key in (*KEYS, "fit_period", "fit_rows")})
        out["seeds"].append({"seed": seed, "run": run, "trees": model["trees"]})
        out["verify"][run] = {"trees": model["iterations"], **model["verify"]}
        print(run, json.dumps(out["verify"][run]))
    return out


def parity_data(root: Path, model: dict, store: Path, day: str) -> tuple[pd.DataFrame, float]:
    """The day's RQuant scores and factor values, and the largest gap of the numpy seeds' mean to the blend run."""
    core = build.runtime()
    at = pd.Timestamp(day)
    saved = pd.read_parquet(root / "runs" / "walk-forward" / model["run"] / "predictions.parquet")
    union = saved[pd.to_datetime(saved["datetime"]) == at].set_index("instrument")["score"].sort_index()
    rows = export_model.load_panel(store, day, day, model["features"])
    rows.index = rows.index.get_level_values("instrument").astype(str)
    rows = rows.loc[union.index]
    gap = float(np.max(np.abs(core["paper_seed_mean"](model, rows.to_numpy()) - union.to_numpy())))
    gru = pd.read_parquet(ROOT / "tests" / "data" / f"gru_parity_{at:%Y%m%d}.parquet").set_index("instrument")["gru"]
    frame = pd.DataFrame({"union": union, "gru": gru.reindex(union.index),
                          "blend": core["gru_blend"](gru, union).reindex(union.index)})
    frame = frame.join(rows[list(build.FACTORS)].astype("float32")).rename_axis("instrument").reset_index()
    return frame, gap


def pool_codes(root: Path, run: str, day: str) -> list[str]:
    saved = pd.read_parquet(root / "runs" / "walk-forward" / run / "predictions.parquet")
    codes = sorted(saved.loc[pd.to_datetime(saved["datetime"]) == pd.Timestamp(day), "instrument"])
    if len(codes) != build.POOL_SIZE:
        raise ValueError(f"{run} has {len(codes)} stocks on {day}, not {build.POOL_SIZE}")
    return codes


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True, help="Project root with data/ and runs/")
    parser.add_argument("--blend", default=BLEND_RUN)
    parser.add_argument("--store", type=Path, help="default <root>/data/factors-main/jq240_paper_alpha")
    parser.add_argument("--pool-run", default=POOL_RUN)
    parser.add_argument("--year", type=int, default=2026)
    parser.add_argument("--day", default="2026-12-08")
    args = parser.parse_args()
    store = args.store or args.root / "data" / "factors-main" / "jq240_paper_alpha"
    model = export(args.root, args.blend, store, args.year, args.day)
    frame, gap = parity_data(args.root, model, store, args.day)
    model["verify"]["max_abs_vs_blend_run"] = gap
    path = ROOT / "trading" / "ptrade" / "models" / f"lgb_paper_{args.year}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(model), encoding="ascii")
    data = ROOT / "tests" / "data" / f"paper_parity_{args.day.replace('-', '')}.parquet"
    frame.to_parquet(data, index=False)
    pool = pool_codes(args.root, args.pool_run, args.day)
    build.PARITY_POOL.write_text("\n".join(pool) + "\n", encoding="ascii", newline="\n")
    seeds = [value for value in model["verify"].values() if isinstance(value, dict)]
    good = gap < 1e-5 and all(item["max_abs_vs_booster"] < 1e-9 and item["max_abs_vs_saved"] < 1e-6 for item in seeds)
    print(f"{path.relative_to(ROOT)} {path.stat().st_size / 1e6:.2f} MB, seeds' mean vs {args.blend}: {gap:.2g}")
    print(f"{data.relative_to(ROOT)} {len(frame)} stocks, {int(frame['gru'].notna().sum())} with a GRU score")
    print(f"{build.PARITY_POOL.relative_to(ROOT)} {len(pool)} stocks of {args.pool_run}")
    print("OK" if good else "MISMATCH")
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
