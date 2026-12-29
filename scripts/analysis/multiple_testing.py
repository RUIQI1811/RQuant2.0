"""Corrections for having tried many things. Which one goes with which decision is fixed in ``docs/group-test.md``.

Usage, from the project root:

    python scripts/analysis/multiple_testing.py bh FILE [FILE ...] [--output runs/factor_sets/<name>/bh.csv]
    python scripts/analysis/multiple_testing.py bonferroni [--tests N]
    python scripts/analysis/multiple_testing.py reality-check --base RUN --candidates RUN [RUN ...] [--start 2022-01-01]

* ``bh``: Benjamini-Hochberg over single factors. Each file lists every factor whose Rank IC was measured, the rejected
  ones too: RD-Agent's ``rquant_ic_log.jsonl`` or a CSV with a column ``t`` (Newey-West t of the mean daily Rank IC).
  Files of several rounds on the same years are judged together. ``q_by`` is the Benjamini-Yekutieli value, which holds
  under any dependence between the factors; it is only reported.
* ``bonferroni``: the |t| a factor group needs when ``--tests`` groups (default: the rows of ``docs/group-trials.csv``)
  were tried in all.
* ``reality-check``: White's Reality Check (2000). ``--candidates`` must list every variant that was tried, not only
  the good ones. The p value says how often the best of them would beat ``--base`` by this much in daily net return if
  none were better. Runs are folders with ``portfolio.parquet``, under ``runs/walk-forward`` or given from the root.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

ALPHA = 0.05
LEDGER = Path("docs") / "group-trials.csv"
BLOCK_DAYS = 10
DRAWS = 5000


def p_value(t: np.ndarray | float) -> np.ndarray:
    """Two-sided normal p of t."""
    return np.vectorize(lambda value: math.erfc(abs(value) / math.sqrt(2.0)), otypes=[float])(t)


def bonferroni_t(tests: int, alpha: float = ALPHA) -> float:
    """The |t| each of ``tests`` two-sided tests needs so that all of them together err with probability ``alpha``."""
    return NormalDist().inv_cdf(1.0 - alpha / tests / 2.0)


def benjamini_hochberg(p: np.ndarray) -> np.ndarray:
    """q value of every test: it is a discovery at false discovery rate a when q <= a."""
    p = np.asarray(p, dtype=np.float64)
    if not np.isfinite(p).all():
        raise ValueError("every test needs a p value")
    order = np.argsort(p)
    scaled = p[order] * len(p) / np.arange(1, len(p) + 1)
    q = np.empty(len(p))
    q[order] = np.minimum(np.minimum.accumulate(scaled[::-1])[::-1], 1.0)
    return q


def judge_factors(factors: pd.DataFrame, alpha: float = ALPHA) -> pd.DataFrame:
    result = factors.assign(p=p_value(factors["t"].to_numpy(dtype=np.float64)))
    result["q"] = benjamini_hochberg(result["p"].to_numpy())
    harmonic = (1.0 / np.arange(1, len(result) + 1)).sum()
    result["q_by"] = np.minimum(result["q"] * harmonic, 1.0)
    result["bh_pass"] = result["q"] <= alpha
    return result.sort_values("q", ignore_index=True)


def reality_check(gaps: pd.DataFrame, draws: int = DRAWS, block: int = BLOCK_DAYS, seed: int = 0) -> float:
    """p of the best mean among the columns (daily gains over the baseline), by the stationary bootstrap."""
    values = gaps.to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("every variant needs a value on every day")
    days = len(values)
    rng = np.random.default_rng(seed)
    row = rng.integers(days, size=draws)
    total = values[row].copy()
    for _ in range(days - 1):
        row = np.where(rng.random(draws) < 1.0 / block, rng.integers(days, size=draws), (row + 1) % days)
        total += values[row]
    mean = values.mean(axis=0)
    best = (total / days - mean).max(axis=1)
    return float((1 + (best >= mean.max()).sum()) / (draws + 1))


def tried_groups(root: Path) -> pd.DataFrame:
    return pd.read_csv(root / LEDGER)


def read_factors(path: Path) -> pd.DataFrame:
    frame = pd.read_json(path, lines=True) if path.suffix == ".jsonl" else pd.read_csv(path)
    if "t" not in frame:
        raise SystemExit(f"{path} has no column t")
    # A factor with too few days has no Rank IC, so it was not tested.
    return frame[frame["t"].notna()].assign(file=path.name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default=".")
    commands = parser.add_subparsers(dest="command", required=True)
    bh = commands.add_parser("bh")
    bh.add_argument("files", nargs="+", type=Path)
    bh.add_argument("--output", type=Path)
    bonferroni = commands.add_parser("bonferroni")
    bonferroni.add_argument("--tests", type=int)
    check = commands.add_parser("reality-check")
    check.add_argument("--base", required=True)
    check.add_argument("--candidates", nargs="+", required=True)
    check.add_argument("--start", default="2022-01-01")
    check.add_argument("--end", default="2100-01-01")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    if args.command == "bh":
        table = judge_factors(pd.concat([read_factors(path) for path in args.files], ignore_index=True))
        print(f"{len(table)} factors tested, {table['bh_pass'].sum()} pass at q <= {ALPHA}, "
              f"{(table['q_by'] <= ALPHA).sum()} under any dependence")
        if args.output:
            output = root / args.output
            output.parent.mkdir(parents=True, exist_ok=True)
            table.to_csv(output, index=False)
    elif args.command == "bonferroni":
        tests = args.tests or len(tried_groups(root))
        print(f"{tests} groups tried: |t| >= {bonferroni_t(tests):.2f}")
    else:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from group_test import net_returns, newey_west

        def load(run: str) -> pd.Series:
            nested = root / "runs" / "walk-forward" / run
            return net_returns(nested if nested.exists() else root / run).loc[args.start : args.end]

        base = load(args.base)
        gaps = pd.DataFrame({run: load(run) - base for run in args.candidates})
        rows = {run: newey_west(gaps[run]) for run in gaps}
        table = pd.DataFrame({run: {"annual_gain": mean * 252, "t": t} for run, (mean, _, t) in rows.items()}).T
        print(table.sort_values("annual_gain", ascending=False).to_string())
        print(f"days {len(gaps)}, {len(gaps.columns)} variants, best {gaps.mean().idxmax()}: "
              f"reality check p = {reality_check(gaps):.4f}")


if __name__ == "__main__":
    main()
