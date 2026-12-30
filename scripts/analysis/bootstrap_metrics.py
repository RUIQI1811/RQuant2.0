"""How much finished runs' metrics could move by luck: a block bootstrap of the saved daily returns (no retraining).

Usage: python scripts/analysis/bootstrap_metrics.py <runs_root> <start> [end] base=run_dir [label=run_dir ...]

Reads the same ``portfolio.parquet`` files as ``window_metrics.py`` (net daily return = return - cost). Blocks of
``BLOCK`` consecutive days are drawn with replacement until the window is full again, ``TIMES`` times, which keeps the
fat tails and the short-term dependence of the returns. Every run is resampled on the same days, so the difference to
the first run (``base``) is paired. Printed per metric: the observed value and the middle 95% of the resampled ones.
A difference is outside the noise only when its 95% interval leaves out zero.

``cvar5`` is the mean return of the worst 5% of days. The intervals cover sampling luck only: not a changed market,
not market impact, and not that a run was picked after looking at the same years. The drawdown interval is what
reshuffled months would have given, so it says how deep a drawdown to be ready for.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

BLOCK = 20
TIMES = 5000


def metrics(net: np.ndarray) -> np.ndarray:
    """Annual return, Sharpe, max drawdown and CVaR 5% of each column of daily net returns, one row per metric."""
    days = len(net)
    nav = np.cumprod(1 + net, axis=0)
    worst = np.sort(net, axis=0)[: max(1, round(days * 0.05))]
    return np.array(
        [
            nav[-1] ** (252 / days) - 1,
            net.mean(axis=0) / net.std(axis=0, ddof=1) * np.sqrt(252),
            (nav / np.maximum.accumulate(nav, axis=0) - 1).min(axis=0),
            worst.mean(axis=0),
        ]
    )


NAMES = ["annual", "sharpe", "max_drawdown", "cvar5"]


def bootstrap(net: pd.DataFrame, block: int = BLOCK, times: int = TIMES, seed: int = 0) -> pd.DataFrame:
    """Observed value and 95% interval of every metric per column, then of each column minus the first one."""
    values, days = net.to_numpy(), len(net)
    if np.isnan(values).any() or days < 2 * block:
        raise ValueError(f"Need at least {2 * block} days without gaps, got {days}")
    rng = np.random.default_rng(seed)
    drawn = np.empty((times, len(NAMES), values.shape[1]))
    for i in range(times):
        starts = rng.integers(0, days, -(-days // block))
        drawn[i] = metrics(values[((starts[:, None] + np.arange(block)) % days).ravel()[:days]])
    observed = metrics(values)
    rows = {}
    for column, label in enumerate(net.columns):
        rows[label] = (observed[:, column], drawn[:, :, column])
    for column, label in enumerate(net.columns[1:], 1):
        rows[f"{label} - {net.columns[0]}"] = (
            observed[:, column] - observed[:, 0],
            drawn[:, :, column] - drawn[:, :, 0],
        )
    table = []
    for label, (value, sample) in rows.items():
        low, high = np.percentile(sample, [2.5, 97.5], axis=0)
        above = (sample > 0).mean(axis=0)
        table += [
            {"run": label, "metric": name, "value": value[k], "low": low[k], "high": high[k], "p_above_0": above[k]}
            for k, name in enumerate(NAMES)
        ]
    return pd.DataFrame(table).set_index(["run", "metric"])


def load_net(run_dir: Path, start: str, end: str) -> pd.Series:
    port = pd.read_parquet(run_dir / "portfolio.parquet", columns=["datetime", "return", "cost"])
    port = port.set_index(pd.to_datetime(port["datetime"])).sort_index().loc[start:end]
    return port["return"] - port["cost"]


def main() -> None:
    if len(sys.argv) < 4:
        raise SystemExit(__doc__)
    runs_root, start = Path(sys.argv[1]), sys.argv[2]
    rest = sys.argv[3:]
    end = rest.pop(0) if "=" not in rest[0] else "2100-01-01"
    runs = dict(item.split("=", 1) for item in rest)
    # A run that covers fewer days leaves gaps here, which bootstrap() refuses: the pairs must share their days.
    net = pd.DataFrame({label: load_net(runs_root / "walk-forward" / run, start, end) for label, run in runs.items()})
    table = bootstrap(net)
    percent = table.index.get_level_values("metric") != "sharpe"
    shown = table[["value", "low", "high"]].map("{:+.2f}".format)
    shown[percent] = (table.loc[percent, ["value", "low", "high"]] * 100).map("{:+.1f}%".format)
    shown["p_above_0"] = table["p_above_0"].map("{:.1%}".format)
    pd.set_option("display.width", 250)
    print(f"window {net.index[0]:%Y-%m-%d} .. {net.index[-1]:%Y-%m-%d}, {len(net)} days, {TIMES} x {BLOCK}-day blocks")
    print(shown.to_string())


if __name__ == "__main__":
    main()
