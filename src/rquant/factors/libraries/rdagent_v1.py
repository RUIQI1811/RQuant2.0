"""rdagent_v1: three factors RD-Agent found on minute data, re-implemented in KunQuant for an out-of-sample test.

Source: RD-Agent 1.0.0 ``fin_factor`` run ``main_v1`` (2026-12-11, DeepSeek v4-pro, ``main`` universe, minute
statistics and half-hour bars from Tushare ``stk_mins``; ``docs/rdagent.md``). RD-Agent kept four factors by their
2020-2021 test-segment results, so 2020-2021 is in-sample for them and only 2022 onwards is a fair test. The fourth
(a rolling ridge regression on twelve features that predicts the next day's return) is a model, not a factor, and is
left out. The formulas below follow the pandas code RD-Agent wrote; the code itself was not copied.

Factors (missing on days without a quote):

* ``vol_bar_asym_rank_z20``: the day's ``bar_vol_asym`` (``rquant.data.minutes``: volume-weighted half-hour bar return
  of the 3 highest-volume bars minus that of the 3 lowest-volume ones), ranked across the day's universe members, then
  z-scored against the stock's last 20 trading days (all 20 present);
* ``gap_prev_range_10``: the opening gap over the previous trading day's range, ``(open - previous close) /
  (previous high - previous low)`` (missing when the range is 0), averaged over the last 10 trading days (all present);
* ``corr_rv_absr_diff_z20``: the day's ``corr_rv - corr_absr_v`` (correlation of minute volume with the signed minus
  with the absolute minute return), z-scored against the stock's last 20 trading days (all present).

Z-scores use the sample standard deviation and are missing when it is 0. Prices are canonical backward-adjusted.
No factor was chosen by this library; RD-Agent's choice is the selection, and it is in-sample before 2022.
"""

from __future__ import annotations

import importlib
import inspect
from collections.abc import Mapping
from typing import Any

from rquant.factors.extensions import kunquant_panel as k
from rquant.factors.libraries.base import FactorLibrary, FactorSpec
from rquant.io import stable_hash

MINUTE_STATISTICS = ("bar_vol_asym", "corr_rv", "corr_absr_v")

# (source name, window, description).
RDAGENT_V1: tuple[tuple[str, int, str], ...] = (
    ("vol_bar_asym_rank_z20", 20,
     "20-day z-score of the cross-sectional rank of the half-hour bar volume-return asymmetry"),
    ("gap_prev_range_10", 11, "10-day mean of the opening gap over the previous day's high-low range"),
    ("corr_rv_absr_diff_z20", 20,
     "20-day z-score of the minute volume's correlation with the signed minus the absolute minute return"),
)
RDAGENT_V1_NAMES = tuple(row[0] for row in RDAGENT_V1)


def trading_window(value: Any, trading: Any, window: int, statistic: str) -> Any:
    """``statistic`` (``mean`` or ``zscore`` of the newest value) over the stock's last ``window`` trading rows.

    The window advances only on trading rows, like a pandas ``rolling(window, min_periods=window)`` on the stock's own
    quotes, so every one of the ``window`` values must be present. Missing on rows that are not trading rows.
    """
    if statistic == "mean":
        result = "y = total / count;"
    elif statistic == "zscore":
        result = (
            "const {T} mean = total / count; {T} squares = 0; bool flat = true; "
            f"for (int i = 0; i < {window}; ++i) {{ squares += (s.ring[i] - mean) * (s.ring[i] - mean); "
            "flat = flat && s.ring[i] == s.ring[0]; } "
            # A constant window has no z-score; rounding in the mean would otherwise leave a tiny deviation.
            "const {T} sd = std::sqrt(squares / (count - 1)); y = (!flat && sd > 0) ? (x0 - mean) / sd : NAN;"
        )
    else:
        raise ValueError(f"Unknown window statistic: {statistic}")
    return k.cpp_state(
        [value, k.indicator(trading)],
        f"if (x1 > 0) {{ s.ring[s.next] = x0; s.next = (s.next + 1) % {window}; }} "
        "{T} total = 0; int count = 0; "
        f"for (int i = 0; i < {window}; ++i) if (!std::isnan(s.ring[i])) {{ total += s.ring[i]; ++count; }} "
        f"if (x1 <= 0 || count < {window}) {{ y = NAN; }} else {{ {result} }}",
        members=f"{{T}} ring[{window}]; int next;",
        init=f"for (int i = 0; i < {window}; ++i) s.ring[i] = NAN; s.next = 0;",
    )


def gap_over_previous_range(open_: Any, close: Any, high: Any, low: Any) -> Any:
    """``(open - previous close) / (previous high - previous low)`` against the stock's previous trading row."""
    return k.cpp_state(
        [open_, close, high, low],
        "if (std::isnan(x1)) { y = NAN; } else { "
        "const {T} range = s.high - s.low; "
        "y = (std::isnan(range) || range == 0 || std::isnan(s.close)) ? NAN : (x0 - s.close) / range; "
        "s.close = x1; s.high = x2; s.low = x3; }",
        members="{T} close; {T} high; {T} low;",
        init="s.close = NAN; s.high = NAN; s.low = NAN;",
    )


class RDAgentV1Library(FactorLibrary):
    """RD-Agent's minute-data factors of run ``main_v1``, evaluated in KunQuant on the calendar grid."""

    family = "rdagent_v1"
    required_inputs = ("open", "high", "low", "close")
    reference_inputs = (*(f"mf_{name}" for name in MINUTE_STATISTICS), "universe")
    strict_float = True

    @property
    def specs(self) -> tuple[FactorSpec, ...]:
        return tuple(
            FactorSpec(
                canonical_name=f"rda1_{ordinal:03d}",
                source_name=name,
                family=self.family,
                ordinal=ordinal,
                formula=description,
                max_lookback=window,
                implementation=f"rquant.factors.libraries.rdagent_v1.{name}",
                catalog_version=1,
            )
            for ordinal, (name, window, description) in enumerate(RDAGENT_V1, 1)
        )

    @property
    def implementation_fingerprint(self) -> str:
        """Also pin the minute statistics' definitions, which live in ``rquant.data.minutes``."""
        return stable_hash(
            {
                "module": super().implementation_fingerprint,
                "minute_statistics": inspect.getsource(importlib.import_module("rquant.data.minutes")),
            }
        )

    def load_reference_inputs(self, canonical_root: Any, dates: Any, instruments: Any) -> tuple[dict[str, Any], dict]:
        from rquant.data.minutes import minute_daily_panels

        return minute_daily_panels(canonical_root, dates, instruments, MINUTE_STATISTICS)

    def build(self, inputs: Mapping[str, Any]) -> Mapping[str, Any]:
        trading = k.notna(inputs["close"])
        members = k.all_of(trading, k.eq(inputs["universe"], 1.0))
        asymmetry = k.rank(k.mask(inputs["mf_bar_vol_asym"], members))
        gap = gap_over_previous_range(inputs["open"], inputs["close"], inputs["high"], inputs["low"])
        difference = k.mask(inputs["mf_corr_rv"] - inputs["mf_corr_absr_v"], trading)
        outputs = {
            "vol_bar_asym_rank_z20": trading_window(asymmetry, trading, 20, "zscore"),
            "gap_prev_range_10": trading_window(gap, trading, 10, "mean"),
            "corr_rv_absr_diff_z20": trading_window(difference, trading, 20, "zscore"),
        }
        return {name: k.mask(k.replace_inf(value), trading) for name, value in outputs.items()}
