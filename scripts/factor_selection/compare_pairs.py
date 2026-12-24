"""When a new factor nearly repeats an old one, which of the two should stay?

Usage, from the project root (``main`` universe; both stores must be built):

    python scripts/factor_selection/compare_pairs.py --new rdagent_screen --old jq240 paper_alpha
        [--first-year 2015] [--last-year 2021] [--output runs/factor_sets/<name>/pairs.csv]

A pair is a new and an old column whose daily cross-sectional rank correlation averages at least 0.7 in absolute value
on every fifth trading day. Only the years up to ``--last-year`` are read, so 2022 on stays unseen for the backtest
that must follow. For each pair, both columns' daily Rank IC with the next-open to open-after return is signed by the
column's own mean, and the difference, new minus old, is taken day by day. The new column is a candidate to replace
the old one when all of these hold (fixed on 2026-12-23, see ``docs/group-test.md``):

* it passes the coarse screen on its own: |mean Rank IC| >= 0.01, at most one year with the other sign;
* the mean difference is above zero with a Newey-West t >= 3, or more when over 18 pairs are compared
  (Bonferroni);
* the difference over the last three of the years is above zero;
* it has a value on at least 95% of the member rows on which the old column has one.

A new column paired with several old ones must beat all of them. Anything else keeps the old column.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
from group_test import newey_west  # noqa: E402
from multiple_testing import bonferroni_t  # noqa: E402
from rolling_screen import UNIVERSE, load_block, load_targets  # noqa: E402

from rquant.factors.rolling_screen import column_key, correlation_sum, masked_pearson, rank_pct  # noqa: E402

MAX_CORRELATION = 0.7
CORRELATION_EVERY = 5
MIN_RANK_IC = 0.01
MAX_FLIPPED_YEARS = 1
MIN_T = 3.0
RECENT_YEARS = 3
MIN_RELATIVE_COVERAGE = 0.95
MIN_STOCKS = 100


def year_table(targets: pd.DataFrame, block: np.ndarray, new: int) -> tuple[pd.DataFrame, np.ndarray, np.ndarray,
                                                                          np.ndarray]:
    """One year's daily Rank IC of every column, the summed new-by-old rank correlation with its day count, and the
    rows where the new column has a value among those where the old one has (last axis: both, old)."""
    dates = targets["datetime"].to_numpy()
    days = np.unique(dates)
    starts = np.r_[np.searchsorted(dates, days), len(dates)]
    label = targets["label"].to_numpy(dtype=np.float64)
    width = block.shape[1]
    ic = np.full((len(days), width), np.nan)
    total, count = np.zeros((new, width - new)), np.zeros((new, width - new))
    finite = np.isfinite(block)
    both = finite[:, :new].T.astype(np.float64) @ finite[:, new:].astype(np.float64)
    coverage = np.stack([both, np.broadcast_to(finite[:, new:].sum(axis=0), both.shape)], axis=-1)
    for day in range(len(days)):
        rows = slice(starts[day], starts[day + 1])
        ranks = rank_pct(block[rows])
        if day % CORRELATION_EVERY == 0:
            matrix, present = correlation_sum(ranks)
            total += matrix[:new, new:]
            count += present[:new, new:]
        known = np.isfinite(label[rows])
        if known.sum() >= MIN_STOCKS:
            ic[day] = masked_pearson(rank_pct(block[rows][known]), rank_pct(label[rows][known]))
    return pd.DataFrame(ic, index=pd.DatetimeIndex(days)), total, count, coverage


def judge_pairs(ic: pd.DataFrame, correlation: np.ndarray, coverage: np.ndarray, new: list[str],
                old: list[str]) -> pd.DataFrame:
    """One row per pair at or above ``MAX_CORRELATION``, with ``better``: the new column meets every condition."""
    last = ic.index.year.max()
    signed = ic * np.sign(ic.mean())
    yearly = signed.groupby(signed.index.year).mean()
    strong = (signed.mean() >= MIN_RANK_IC) & ((yearly <= 0).sum() <= MAX_FLIPPED_YEARS)
    pairs = list(zip(*np.nonzero(np.abs(correlation) >= MAX_CORRELATION), strict=True))
    min_t = max(MIN_T, bonferroni_t(max(len(pairs), 1)))
    rows = []
    for i, j in pairs:
        a, b = signed[new[i]], signed[old[j]]
        gap = (a - b).dropna()
        mean, _, t = newey_west(gap)
        recent = gap[gap.index.year > last - RECENT_YEARS].mean()
        share = coverage[i, j]
        rows.append({
            "new": new[i], "old": old[j], "correlation": correlation[i, j], "rank_ic_new": a.mean(),
            "rank_ic_old": b.mean(), "difference": mean, "t": t, "recent_difference": recent,
            "relative_coverage": share, "new_passes_screen": bool(strong[new[i]]),
            "better": bool(strong[new[i]] and mean > 0 and t >= min_t and recent > 0
                           and share >= MIN_RELATIVE_COVERAGE),
        })
    table = pd.DataFrame(rows, columns=["new", "old", "correlation", "rank_ic_new", "rank_ic_old", "difference", "t",
                                        "recent_difference", "relative_coverage", "new_passes_screen", "better"])
    # A new column replaces its old ones only when it beats every one of them.
    table["replace"] = table.groupby("new")["better"].transform("all").astype(bool)
    return table.sort_values(["replace", "new", "old"], ascending=[False, True, True], ignore_index=True)


def main() -> None:
    import pyarrow.parquet as pq

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default=".")
    parser.add_argument("--new", required=True, help="factor set with the new columns")
    parser.add_argument("--old", nargs="+", required=True, help="factor sets with the columns already used")
    parser.add_argument("--first-year", type=int, default=2015)
    parser.add_argument("--last-year", type=int, default=2021)
    parser.add_argument("--output")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    factor_root = root / "data" / f"factors-{UNIVERSE}"

    def columns(store: str) -> list[str]:
        path = sorted((factor_root / store).glob("year=*/factors.parquet"))[-1]
        names = pq.ParquetFile(path).schema_arrow.names
        return [column_key(store, name) for name in names if name not in ("datetime", "instrument")]

    new = columns(args.new)
    own = {key.split(":", 1)[1] for key in new}
    old = [key for store in args.old for key in columns(store) if key.split(":", 1)[1] not in own]
    parts, total, count, coverage = [], 0.0, 0.0, 0.0
    for year in range(args.first_year, args.last_year + 1):
        targets = load_targets(root / "data" / "canonical", year)
        block = load_block(factor_root, year, targets, [*new, *old])
        ic, t, c, v = year_table(targets, block, len(new))
        parts.append(ic)
        total, count, coverage = total + t, count + c, coverage + v
        print(f"{year}: {len(targets)} rows", flush=True)
    ic = pd.concat(parts)
    ic.columns = [*new, *old]
    with np.errstate(invalid="ignore", divide="ignore"):
        table = judge_pairs(ic, total / count, coverage[..., 0] / coverage[..., 1], new, old)
    print(table.to_string(index=False))
    print(f"{len(table)} pairs, {table.loc[table['replace'], 'new'].nunique()} new columns may replace old ones")
    if args.output:
        output = root / args.output
        output.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(output, index=False)


if __name__ == "__main__":
    main()
