"""Which columns of a new factor set repeat an existing column, or each other? Looks at correlations only.

Usage, from the project root (``main`` universe; every store must be built):

    python scripts/factor_selection/dedup_new_columns.py --new oap --old jq240 paper_alpha
        --output runs/factor_sets/<name>/dedup [--first-year 2015] [--last-year 2021]

On every fifth trading day, each column is ranked over the ``main`` members and every pair of columns is correlated
over the stocks where both have a value (at least 100 of them); a pair's correlation is the mean over those days.
Going through the new columns from the one with the most values to the one with the fewest, a column is dropped when
the absolute correlation reaches 0.7 with an old column or with a new column already kept. Old columns always stay.

Unlike ``compare_pairs.py`` a missing value is not counted as the median, so a column that copies an old one on part
of the stocks only (a signal defined for young or for heavily traded stocks) is seen as the repeat it is.

Writes ``columns.csv`` (one row per new column: coverage, closest old column, what it repeats, kept or not) and
``correlation.parquet`` (new columns by all columns).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rolling_screen import UNIVERSE, available_columns, load_block, load_targets  # noqa: E402

from rquant.factors.rolling_screen import rank_pct  # noqa: E402

MAX_CORRELATION = 0.7
EVERY = 5
MIN_STOCKS = 100


def pairwise_correlation(ranks: np.ndarray, new: int) -> np.ndarray:
    """One day's correlation of the first ``new`` columns with every column, over the rows where both have a value;
    NaN below ``MIN_STOCKS`` such rows or without variance."""
    mask = np.isfinite(ranks).astype(np.float64)
    value = np.where(mask > 0, ranks, 0.0)
    a, b, ma, mb = value[:, :new], value, mask[:, :new], mask
    n = ma.T @ mb
    with np.errstate(invalid="ignore", divide="ignore"):
        sa, sb = a.T @ mb, ma.T @ b
        covariance = a.T @ b - sa * sb / n
        variance = ((a * a).T @ mb - sa * sa / n) * (ma.T @ (b * b) - sb * sb / n)
        result = covariance / np.sqrt(variance)
    result[(n < MIN_STOCKS) | ~(variance > 1e-12)] = np.nan
    return result


def deduplicate(correlation: np.ndarray, coverage: np.ndarray, new: list[str], old: list[str]) -> pd.DataFrame:
    """One row per new column, in the order judged. ``correlation`` is new by new + old."""
    size = np.nan_to_num(np.abs(correlation), nan=0.0)
    names = [*new, *old]
    kept: list[int] = []
    rows = []
    for i in np.argsort(-np.asarray(coverage), kind="stable"):
        closest = len(new) + int(size[i, len(new):].argmax())
        rivals = [closest, *kept]
        rival = rivals[int(size[i, rivals].argmax())]
        keep = size[i, rival] < MAX_CORRELATION
        rows.append({
            "column": new[i], "coverage": coverage[i], "closest_old": names[closest],
            "closest_old_correlation": correlation[i, closest], "closest": names[rival],
            "closest_correlation": correlation[i, rival], "kept": bool(keep),
        })
        if keep:
            kept.append(int(i))
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default=".")
    parser.add_argument("--new", required=True, help="factor set with the new columns")
    parser.add_argument("--old", nargs="+", required=True, help="factor sets with the columns already used")
    parser.add_argument("--first-year", type=int, default=2015)
    parser.add_argument("--last-year", type=int, default=2021)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    root = Path(args.root).resolve()
    factor_root = root / "data" / f"factors-{UNIVERSE}"
    new, old = available_columns(factor_root, [args.new]), available_columns(factor_root, args.old)
    keys = [*new, *old]
    total, days = np.zeros((len(new), len(keys))), np.zeros((len(new), len(keys)))
    filled, members = np.zeros(len(new)), 0
    for year in range(args.first_year, args.last_year + 1):
        targets = load_targets(root / "data" / "canonical", year)
        sampled = targets["datetime"].isin(targets["datetime"].unique()[::EVERY]).to_numpy()
        targets = targets[sampled].reset_index(drop=True)
        block = load_block(factor_root, year, targets, keys)
        filled += np.isfinite(block[:, : len(new)]).sum(axis=0)
        members += len(block)
        for rows in targets.groupby("datetime").indices.values():
            matrix = pairwise_correlation(rank_pct(block[rows]), len(new))
            total += np.nan_to_num(matrix, nan=0.0)
            days += np.isfinite(matrix)
        print(f"{year}: {len(targets)} rows", flush=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        correlation = total / days
    table = deduplicate(correlation, filled / members, new, old)
    output = root / args.output
    output.mkdir(parents=True, exist_ok=True)
    table.to_csv(output / "columns.csv", index=False)
    pd.DataFrame(correlation, index=new, columns=keys).to_parquet(output / "correlation.parquet")
    print(table.to_string(index=False))
    repeats_old = (table["closest_old_correlation"].abs() >= MAX_CORRELATION).sum()
    print(f"{table['kept'].sum()} of {len(new)} columns kept; {repeats_old} repeat an old column, "
          f"{(~table['kept']).sum() - repeats_old} repeat only another new column")


if __name__ == "__main__":
    main()
