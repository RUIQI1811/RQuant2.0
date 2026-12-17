"""Walk-forward screening of every factor library into one factor set, using only each window's training years.

The steps follow a common practitioner recipe, with every threshold applied inside each walk-forward window:

1. **Daily single-factor statistics** (``day_statistics``), computed once for every trading day and every column of
   every library. Each factor is turned into its daily cross-sectional percentile rank and regressed on industry
   dummies (``ind``), or on industry dummies and the rank of log market cap (``ind_size``); the residual is the
   neutralised factor. For it the day stores the rank IC with the next-open label, the mean label of its five
   quantile groups, and (once per day, not neutralised) the rank autocorrelation with the previous day. Every few
   days the cross-sectional correlation matrix of the neutralised factors is added up per calendar year.
2. **Window screen** (``window_summary`` and ``screen``): for prediction year Y only the days of the training years
   Y-3..Y-1, ending ``purge`` trading days before Y, are aggregated. A factor stays when its IC is available on
   enough days, its mean IC and daily ICIR pass their floors, its IC has the window's sign in enough of the training
   years, its rank autocorrelation is not so low that the signal turns over daily, and its five groups are monotonic.
   The survivors are de-duplicated greedily by |ICIR|: a factor is dropped when its mean correlation with one already
   kept exceeds ``max_corr``.
3. **Noise probe** (``noise_probe_keep``): LightGBM is trained on the survivors plus a few pure-noise columns, and a
   factor whose split gain is not above the best noise column is dropped.

Nothing here looks at a test year; the screen is re-run for every window.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

NEUTRALISATIONS = ("ind", "ind_size")
GROUPS = 5

# Logical domains of the libraries, for domain sub-models. jq240 mixes both and is split by its own categories.
PRICE_VOLUME_STORES = frozenset(
    {"qlib_alpha158", "qlib_alpha360", "wq_alpha101", "gtja191", "talib", "tushare_tech"}
)
FUNDAMENTAL_STORES = frozenset({"oap", "jkp153", "china_chars", "size_value_china", "barra_cne6"})
MINUTE_STORES = frozenset({"hf_min"})
JQ240_PRICE_VOLUME_CATEGORIES = frozenset({"emotion", "momentum", "technical", "risk"})
DOMAINS = ("price_volume", "fundamental", "minute")


def column_key(store: str, column: str) -> str:
    """The name a library column gets in the combined panel: libraries may reuse a column name."""
    return f"{store}:{column}"


def split_key(key: str) -> tuple[str, str]:
    store, _, column = key.partition(":")
    return store, column


def factor_domain(key: str, jq240_categories: dict[str, str] | None = None) -> str:
    store, column = split_key(key)
    if store in MINUTE_STORES:
        return "minute"
    if store in PRICE_VOLUME_STORES:
        return "price_volume"
    if store in FUNDAMENTAL_STORES:
        return "fundamental"
    if store == "jq240":
        category = (jq240_categories or jq240_category_map()).get(column)
        return "price_volume" if category in JQ240_PRICE_VOLUME_CATEGORIES else "fundamental"
    return "price_volume"


def jq240_category_map() -> dict[str, str]:
    """``jq_001`` -> ``quality`` and so on, from the jq240 library's definition table."""
    from rquant.factors.libraries.jq240 import JQ240

    return {f"jq_{ordinal:03d}": row[1] for ordinal, row in enumerate(JQ240, start=1)}


# --------------------------------------------------------------------------------------------- daily statistics


def rank_pct(values: Any) -> Any:
    """Each column's centred percentile rank in (-0.5, 0.5), ties averaged; NaN stays NaN."""
    from scipy.stats import rankdata

    values = np.asarray(values, dtype=np.float64)
    if values.ndim == 1:
        return rank_pct(values[:, None])[:, 0]
    finite = np.isfinite(values)
    ranks = rankdata(np.where(finite, values, np.nan), axis=0, nan_policy="omit")
    count = finite.sum(axis=0).astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        result = (ranks - 0.5) / count - 0.5
    return np.where(finite, result, np.nan)


def design_matrix(sector: Sequence[Any], log_cap: Any | None = None) -> Any:
    """Industry dummies (a missing industry is its own group), plus the centred rank of log cap when given."""
    codes = np.asarray(["" if value is None or value != value else str(value) for value in sector], dtype=object)
    _, groups = np.unique(codes, return_inverse=True)
    dummies = np.zeros((len(codes), int(groups.max()) + 1 if len(codes) else 0), dtype=np.float64)
    dummies[np.arange(len(codes)), groups] = 1.0
    if log_cap is None:
        return dummies
    size = rank_pct(np.asarray(log_cap, dtype=np.float64))
    return np.column_stack([dummies, np.nan_to_num(size, nan=0.0)])


def neutralise(z: Any, x: Any) -> Any:
    """Residual of every column of ``z`` regressed on ``x`` by least squares; missing entries count as the median
    (zero) in the fit and stay missing in the result."""
    z = np.asarray(z, dtype=np.float64)
    missing = ~np.isfinite(z)
    filled = np.where(missing, 0.0, z)
    beta, *_ = np.linalg.lstsq(x, filled, rcond=None)
    residual = filled - x @ beta
    residual[missing] = np.nan
    return residual


def masked_pearson(a: Any, b: Any) -> Any:
    """Pearson correlation of each column of ``a`` with ``b`` (a vector, or a matrix column by column) over the rows
    where both are finite; NaN with fewer than three such rows or no variance."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if b.ndim == 1:
        b = np.broadcast_to(b[:, None], a.shape)
    mask = np.isfinite(a) & np.isfinite(b)
    a0 = np.where(mask, a, 0.0)
    b0 = np.where(mask, b, 0.0)
    n = mask.sum(axis=0).astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        sa, sb = a0.sum(axis=0), b0.sum(axis=0)
        cov = (a0 * b0).sum(axis=0) - sa * sb / n
        va = (a0 * a0).sum(axis=0) - sa * sa / n
        vb = (b0 * b0).sum(axis=0) - sb * sb / n
        result = cov / np.sqrt(va * vb)
    result[(n < 3) | ~(va > 1e-12) | ~(vb > 1e-12)] = np.nan
    return result


def quantile_means(residual: Any, label: Any, groups: int = GROUPS) -> Any:
    """``groups x columns``: the mean of ``label`` (demeaned over the rows each column scores) in each quantile group
    of each column, group 0 holding the lowest values."""
    residual = np.asarray(residual, dtype=np.float64)
    label = np.asarray(label, dtype=np.float64)
    valid = np.isfinite(residual) & np.isfinite(label)[:, None]
    count = valid.sum(axis=0)
    order = np.argsort(np.where(valid, residual, np.inf), axis=0, kind="stable")
    position = np.empty_like(order)
    rows = np.arange(len(residual))[:, None]
    position[order, np.arange(residual.shape[1])[None, :]] = rows
    with np.errstate(invalid="ignore", divide="ignore"):
        group = np.floor(position * groups / np.maximum(count, 1)).astype(np.int64)
    group[~valid] = -1
    y = np.where(valid, label[:, None], 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        y = y - np.where(valid, y.sum(axis=0) / np.maximum(count, 1), 0.0)
    result = np.full((groups, residual.shape[1]), np.nan)
    for g in range(groups):
        members = group == g
        size = members.sum(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            result[g] = np.where(size > 0, (y * members).sum(axis=0) / size, np.nan)
    result[:, count < groups * 3] = np.nan
    return result


def correlation_sum(residual: Any) -> tuple[Any, Any]:
    """The cross-sectional correlation matrix of the columns (missing entries as zero after standardising) and a
    matrix that is 1 where both columns had any data, for averaging over days."""
    residual = np.asarray(residual, dtype=np.float64)
    finite = np.isfinite(residual)
    filled = np.where(finite, residual, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        filled = filled - filled.sum(axis=0) / np.maximum(finite.sum(axis=0), 1)
        filled = np.where(finite, filled, 0.0)
        norm = np.sqrt((filled * filled).sum(axis=0))
        filled = np.where(norm > 1e-12, filled / norm, 0.0)
    present = (norm > 1e-12).astype(np.float64)
    return filled.T @ filled, np.outer(present, present)


@dataclass
class DayStatistics:
    ic: dict[str, Any]  # neutralisation -> rank IC per column
    quantiles: dict[str, Any]  # neutralisation -> groups x columns
    residual_ind: Any  # rows x columns, for the correlation matrix


def day_statistics(
    values: Any, label: Any, sector: Sequence[Any], log_cap: Any, *, min_coverage: float = 0.5
) -> DayStatistics:
    """One day's statistics of every column of ``values`` (stocks x factors) against the 1-day ``label``."""
    z = rank_pct(values)
    coverage = np.isfinite(z).mean(axis=0)
    z[:, coverage < min_coverage] = np.nan
    label_rank = rank_pct(np.asarray(label, dtype=np.float64))
    clipped = np.clip(np.asarray(label, dtype=np.float64), -0.2, 0.2)
    ic, quantiles, residual_ind = {}, {}, None
    for name in NEUTRALISATIONS:
        x = design_matrix(sector, log_cap if name == "ind_size" else None)
        residual = neutralise(z, x)
        ic[name] = masked_pearson(residual, label_rank)
        quantiles[name] = quantile_means(residual, clipped)
        if name == "ind":
            residual_ind = residual
    return DayStatistics(ic=ic, quantiles=quantiles, residual_ind=residual_ind)


def rank_autocorrelation(previous: Any, current: Any) -> Any:
    """Per column, the correlation of yesterday's and today's ranks of the stocks present on both days."""
    return masked_pearson(rank_pct(previous), rank_pct(current))


# ------------------------------------------------------------------------------------------------ window screen


@dataclass(frozen=True)
class ScreenRules:
    """Thresholds of the window screen. Fixed before any 2022+ result is seen; see docs/rolling-factor-screen.md."""

    min_coverage: float = 0.8  # share of the window's days with an IC
    min_abs_ic: float = 0.005  # |mean daily rank IC|
    min_abs_icir: float = 0.10  # |mean / std of daily rank IC|
    min_sign_years: int = 2  # training years whose mean IC has the window's sign
    min_autocorr: float = 0.2  # mean daily rank autocorrelation; below it the signal turns over almost daily
    min_monotonic: float = 0.8  # Spearman of group number with group mean, signed by the IC
    max_corr: float = 0.7  # de-duplication threshold on |mean daily correlation|
    noise_columns: int = 10

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def monotonicity(group_means: Any) -> Any:
    """Spearman correlation of the group number (0..groups-1) with each column's group mean (``groups x columns``)."""
    group_means = np.asarray(group_means, dtype=np.float64)
    groups = group_means.shape[0]
    ranks = np.argsort(np.argsort(group_means, axis=0), axis=0).astype(np.float64)
    position = np.arange(groups, dtype=np.float64)[:, None]
    d2 = ((ranks - position) ** 2).sum(axis=0)
    result = 1.0 - 6.0 * d2 / (groups * (groups * groups - 1))
    result[~np.isfinite(group_means).all(axis=0)] = np.nan
    return result


def window_summary(
    ic: Any, group_means: Any, autocorr: Any, years: Any, columns: Sequence[str]
) -> Any:
    """Per-column statistics of one window. ``ic`` and ``autocorr`` are days x columns, ``group_means`` is
    days x groups x columns, ``years`` the calendar year of each day."""
    import pandas as pd

    ic = np.asarray(ic, dtype=np.float64)
    finite = np.isfinite(ic)
    days = max(len(ic), 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.nanmean(np.where(finite, ic, np.nan), axis=0)
        std = np.nanstd(np.where(finite, ic, np.nan), axis=0, ddof=1)
        icir = mean / std
        sign = np.sign(mean)
        years = np.asarray(years)
        agree = np.zeros(ic.shape[1])
        for year in np.unique(years):
            yearly = np.nanmean(ic[years == year], axis=0)
            agree += (np.sign(yearly) == sign) & np.isfinite(yearly)
        groups = np.nanmean(np.asarray(group_means, dtype=np.float64), axis=0)
        mono = monotonicity(groups) * sign
        spread = (groups[-1] - groups[0]) * sign
        auto = np.nanmean(np.asarray(autocorr, dtype=np.float64), axis=0)
    return pd.DataFrame(
        {
            "coverage": finite.sum(axis=0) / days,
            "ic_mean": mean,
            "ic_std": std,
            "icir": icir,
            "sign_years": agree,
            "autocorr": auto,
            "monotonic": mono,
            "long_short": spread,
        },
        index=pd.Index(list(columns), name="factor"),
    )


def screen(summary: Any, rules: ScreenRules) -> Any:
    """Add a ``reason`` column to ``summary``: empty for a factor that passes every single-factor rule, otherwise
    the first rule it fails."""
    summary = summary.copy()
    checks = [
        ("coverage", summary["coverage"] >= rules.min_coverage),
        ("ic", summary["ic_mean"].abs() >= rules.min_abs_ic),
        ("icir", summary["icir"].abs() >= rules.min_abs_icir),
        ("sign_years", summary["sign_years"] >= rules.min_sign_years),
        ("turnover", summary["autocorr"] >= rules.min_autocorr),
        ("monotonic", (summary["monotonic"] >= rules.min_monotonic) & (summary["long_short"] > 0)),
    ]
    reason = np.full(len(summary), "", dtype=object)
    for name, passed in checks:
        reason[(reason == "") & ~passed.fillna(False).to_numpy()] = name
    summary["reason"] = reason
    return summary


def greedy_dedup(candidates: Sequence[str], score: Any, correlation: Any, max_corr: float) -> tuple[list[str], dict]:
    """Keep ``candidates`` in descending ``score`` order unless |correlation| with an already kept one exceeds
    ``max_corr``. ``correlation`` is a DataFrame indexed by factor; returns the kept list and dropped -> kept-by."""
    order = sorted(candidates, key=lambda name: -float(score[name]))
    kept: list[str] = []
    dropped: dict[str, str] = {}
    matrix = correlation.loc[order, order].to_numpy()
    position = {name: i for i, name in enumerate(order)}
    kept_rows: list[int] = []
    for name in order:
        i = position[name]
        if kept_rows:
            values = np.abs(matrix[i, kept_rows])
            worst = int(np.nanargmax(values)) if np.isfinite(values).any() else -1
            if worst >= 0 and values[worst] > max_corr:
                dropped[name] = order[kept_rows[worst]]
                continue
        kept.append(name)
        kept_rows.append(i)
    return kept, dropped


def noise_probe_keep(gains: dict[str, float], noise: Iterable[str]) -> tuple[list[str], float]:
    """The factors whose gain is above every noise column's, and that best noise gain."""
    noise = set(noise)
    threshold = max((gains.get(name, 0.0) for name in noise), default=0.0)
    kept = [name for name, gain in gains.items() if name not in noise and gain > threshold]
    return kept, float(threshold)


def icir_weights(ic_history: Any, lookback: int, min_days: int) -> Any:
    """Linear weights per column: mean / std of the last ``lookback`` daily ICs (rows), 0 with fewer than
    ``min_days`` of them."""
    window = np.asarray(ic_history, dtype=np.float64)[-lookback:]
    finite = np.isfinite(window)
    with np.errstate(invalid="ignore", divide="ignore"):
        weight = np.nanmean(window, axis=0) / np.nanstd(window, axis=0, ddof=1)
    weight[(finite.sum(axis=0) < min_days) | ~np.isfinite(weight)] = 0.0
    return weight
