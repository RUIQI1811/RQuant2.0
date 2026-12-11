"""hf_min: daily stock characteristics from one-minute bars ("high-frequency factors at low frequency").

Source: the factor families of Chinese broker research on one-minute A-share bars and of the 2026 high-frequency
factor competitions on BigQuant (蝶威杯 2026 高频因子大赛, 高顿 CFA 2026 高频因子大赛), which all turn a day of intraday
bars into one value per stock and day: realised moments (Amaya, Christoffersen, Jacobs and Vasquez, JFE 2015),
downside and jump variation (bipower variation, Barndorff-Nielsen and Shephard 2004), intraday return segments, the
intraday volume profile, the price-volume correlation (东吴证券 "CPV"), the "smart money" VWAP ratio (开源证券), returns
of high-volume minutes (长江证券 structured reversal) and minute-level illiquidity. Definitions were written
independently from these public descriptions (accessed 2026-12-09); no code was copied.

Inputs: ``rquant data build-minute-daily`` computes one row of intraday statistics per stock and trading day from
Tushare ``stk_mins`` bars (``rquant.data.minutes.MINUTE_DAILY_FIELDS``); this library reads the original 26 of
them (``HF_MIN_STATISTICS``) as reference panels ``mf_<field>``. Every statistic of day t uses only day t's bars, so
it is known at t's close, like the daily bar.

Factors (all evaluated in KunQuant on the daily grid, missing on days without a quote):

* ``<field>_20``: mean of the statistic over the last 20 trading rows, with at least 10 present values;
* ``<field>_5``: the same over 5 rows (at least 3) for the fast-moving statistics;
* ``<field>_1``: the day's own value for a few statistics;
* ``<field>_std20``: sample standard deviation over 20 rows (at least 10), as in the CPV construction;
* ``rv_shock``: the day's realised volatility over its 20-row mean.

No factor was chosen by its returns; the list is fixed by the families above.
"""

from __future__ import annotations

import importlib
import inspect
from collections.abc import Mapping
from typing import Any

from rquant.data.minutes import HF_MIN_STATISTICS, MINUTE_DAILY_FIELDS
from rquant.factors.extensions import kunquant_panel as k
from rquant.factors.libraries.base import FactorLibrary, FactorSpec
from rquant.io import stable_hash

LONG, LONG_MIN = 20, 10
SHORT, SHORT_MIN = 5, 3
DESCRIPTIONS = dict(MINUTE_DAILY_FIELDS)
FAST = ("ret_close30", "ret_high_vol", "smart_q", "corr_pv")
DAILY = ("rv", "rskew", "corr_pv", "smart_q", "ret_close30", "vwap_gap", "ret_high_vol", "vol_close30_share",
         "efficiency")
SPREAD = ("corr_pv", "ret_close30", "rskew", "smart_q")

# (source name, statistic, transform, window, minimum present values, description).
HF_MIN: tuple[tuple[str, str, str, int, int, str], ...] = (
    *((f"{name}_20", name, "mean", LONG, LONG_MIN, f"20-day mean of {DESCRIPTIONS[name]}") for name in
      HF_MIN_STATISTICS),
    *((f"{name}_5", name, "mean", SHORT, SHORT_MIN, f"5-day mean of {DESCRIPTIONS[name]}") for name in FAST),
    *((f"{name}_1", name, "day", 1, 1, f"the day's {DESCRIPTIONS[name]}") for name in DAILY),
    *((f"{name}_std20", name, "std", LONG, LONG_MIN, f"20-day standard deviation of {DESCRIPTIONS[name]}") for name
      in SPREAD),
    ("rv_shock", "rv", "shock", LONG, LONG_MIN, "the day's realised volatility over its 20-day mean"),
)
HF_MIN_NAMES = tuple(row[0] for row in HF_MIN)
REFERENCE_INPUTS = tuple(f"mf_{name}" for name in HF_MIN_STATISTICS)


def rolling_nan_mean(value: Any, window: int, minimum: int) -> Any:
    """Mean of the present values among the newest ``window`` rows; missing with fewer than ``minimum`` of them."""
    return k.cpp_state(
        [value],
        f"s.ring[s.next] = x0; s.next = (s.next + 1) % {window}; "
        "{T} total = 0; int count = 0; "
        f"for (int i = 0; i < {window}; ++i) if (!std::isnan(s.ring[i])) {{ total += s.ring[i]; ++count; }} "
        f"y = count >= {minimum} ? total / count : NAN;",
        members=f"{{T}} ring[{window}]; int next;",
        init=f"for (int i = 0; i < {window}; ++i) s.ring[i] = NAN; s.next = 0;",
    )


class HFMinLibrary(FactorLibrary):
    """Daily characteristics from one-minute bars, evaluated in KunQuant on the calendar grid."""

    family = "hf_min"
    required_inputs = ("close",)
    reference_inputs = REFERENCE_INPUTS
    strict_float = True

    @property
    def specs(self) -> tuple[FactorSpec, ...]:
        return tuple(
            FactorSpec(
                canonical_name=f"hfm_{ordinal:03d}",
                source_name=name,
                family=self.family,
                ordinal=ordinal,
                formula=description,
                max_lookback=window,
                implementation=f"rquant.factors.libraries.hf_min.{name}",
                catalog_version=1,
            )
            for ordinal, (name, _, _, window, _, description) in enumerate(HF_MIN, 1)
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

        return minute_daily_panels(canonical_root, dates, instruments, HF_MIN_STATISTICS)

    def build(self, inputs: Mapping[str, Any]) -> Mapping[str, Any]:
        trading = k.notna(inputs["close"])
        outputs: dict[str, Any] = {}
        for name, field, transform, window, minimum, _ in HF_MIN:
            # A statistic on a day without a quote is not a trading observation.
            value = k.mask(inputs[f"mf_{field}"], trading)
            if transform == "mean":
                result = rolling_nan_mean(value, window, minimum)
            elif transform == "day":
                result = value
            elif transform == "std":
                result = k.rolling_nan_std(value, window, minimum)
            else:
                result = k.safe_div(value, rolling_nan_mean(value, window, minimum))
            outputs[name] = k.mask(k.replace_inf(result), trading)
        return outputs
