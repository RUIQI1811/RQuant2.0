"""rdagent_v2: the eight factors RD-Agent kept in run ``main_v2``, re-implemented in KunQuant for an out-of-sample test.

Source: RD-Agent 1.0.0 ``fin_factor`` run ``main_v2`` (2026-12-11/12, DeepSeek v4-pro, ``main`` universe, jq240 as the
baseline features of its backtests, minute statistics from Tushare ``stk_mins``; ``docs/rdagent.md``). RD-Agent kept
these factors by their 2020-2021 test-segment results, so 2020-2021 is in-sample for them and only 2022 onwards is a
fair test. The formulas follow the pandas code RD-Agent wrote; the code itself was not copied.

Inputs are the day's ``minute_daily`` statistics (``rquant.data.minutes``) and canonical backward-adjusted prices.
Every window runs over the stock's own trading days and needs all of its values present, like a pandas
``rolling(window, min_periods=window)`` on the stock's quotes. Correlations and betas are missing when a variance in
the window is 0; z-scores use the sample standard deviation and are missing when it is 0.

* ``corr_high_vol_close30_20``: 20-day correlation of ``ret_high_vol`` (return of the 24 highest-volume minutes) with
  ``ret_close30`` (return of the last 30 minutes);
* ``corr_corr_rv_corr_pv_20``: 20-day correlation of ``corr_rv`` (minute return with volume) with ``corr_pv`` (minute
  close with volume);
* ``smart_q_change_10``: ``smart_q`` minus its value 10 trading days earlier;
* ``beta_intraday_overnight_20``: 20-day regression beta of the intraday log return ``log(close / open)`` on the
  overnight log return ``log(open / previous close)``;
* the four above times the 20-day z-score of ``vol_hhi`` (minute volume concentration), ``efficiency`` (day return
  over the summed absolute minute returns), ``vol_hhi`` and ``efficiency`` respectively.
"""

from __future__ import annotations

import importlib
import inspect
from collections.abc import Mapping
from typing import Any

from rquant.factors.extensions import kunquant_panel as k
from rquant.factors.libraries.base import FactorLibrary, FactorSpec
from rquant.factors.libraries.rdagent_v1 import trading_window
from rquant.io import stable_hash

MINUTE_STATISTICS = ("ret_high_vol", "ret_close30", "corr_rv", "corr_pv", "smart_q", "vol_hhi", "efficiency")

# (source name, window, description).
RDAGENT_V2: tuple[tuple[str, int, str], ...] = (
    ("corr_high_vol_close30_20", 20, "20-day correlation of the high-volume minutes' return with the last 30 minutes'"),
    ("corr_corr_rv_corr_pv_20", 20, "20-day correlation of the minute return-volume and close-volume correlations"),
    ("smart_q_change_10", 11, "smart_q minus its value 10 trading days earlier"),
    ("beta_intraday_overnight_20", 21, "20-day beta of the intraday log return on the overnight log return"),
    ("corr_high_vol_close30_20_x_z_vol_hhi", 20,
     "corr_high_vol_close30_20 times the 20-day z-score of the minute volume concentration"),
    ("corr_corr_rv_corr_pv_20_x_z_efficiency", 20,
     "corr_corr_rv_corr_pv_20 times the 20-day z-score of the intraday path efficiency"),
    ("smart_q_change_10_x_z_vol_hhi", 20,
     "smart_q_change_10 times the 20-day z-score of the minute volume concentration"),
    ("beta_intraday_overnight_20_x_z_efficiency", 21,
     "beta_intraday_overnight_20 times the 20-day z-score of the intraday path efficiency"),
)
RDAGENT_V2_NAMES = tuple(row[0] for row in RDAGENT_V2)


def trading_pair_window(left: Any, right: Any, trading: Any, window: int, statistic: str) -> Any:
    """``corr`` of ``left`` with ``right`` or ``beta`` of ``left`` on ``right`` over the last ``window`` trading rows.

    Both values must be present on every row of the window; missing on rows that are not trading rows and where a
    variance in the window is 0.
    """
    if statistic == "corr":
        result = "const {T} d = std::sqrt(vx * vy); y = d > 0 ? cov / d : NAN;"
    elif statistic == "beta":
        result = "y = vy > 0 ? cov / vy : NAN;"
    else:
        raise ValueError(f"Unknown pair statistic: {statistic}")
    return k.cpp_state(
        [left, right, k.indicator(trading)],
        f"if (x2 > 0) {{ s.x[s.next] = x0; s.y[s.next] = x1; s.next = (s.next + 1) % {window}; }} "
        "int count = 0; {T} mx = 0, my = 0; "
        f"for (int i = 0; i < {window}; ++i) if (!std::isnan(s.x[i]) && !std::isnan(s.y[i])) "
        "{ mx += s.x[i]; my += s.y[i]; ++count; } "
        f"if (x2 <= 0 || count < {window}) {{ y = NAN; }} else {{ "
        "mx /= count; my /= count; {T} cov = 0, vx = 0, vy = 0; bool fx = true, fy = true; "
        f"for (int i = 0; i < {window}; ++i) {{ const {{T}} dx = s.x[i] - mx, dy = s.y[i] - my; "
        "cov += dx * dy; vx += dx * dx; vy += dy * dy; fx = fx && s.x[i] == s.x[0]; fy = fy && s.y[i] == s.y[0]; } "
        # A constant series has zero variance; rounding in the mean would otherwise leave a tiny one.
        "if (fx) vx = 0; if (fy) vy = 0; "
        f"{result} }}",
        members=f"{{T}} x[{window}]; {{T}} y[{window}]; int next;",
        init=f"for (int i = 0; i < {window}; ++i) {{ s.x[i] = NAN; s.y[i] = NAN; }} s.next = 0;",
    )


def trading_change(value: Any, trading: Any, lag: int) -> Any:
    """``value`` minus its value ``lag`` trading rows earlier; missing on rows that are not trading rows."""
    size = lag + 1
    return k.cpp_state(
        [value, k.indicator(trading)],
        f"if (x1 > 0) {{ s.ring[s.next] = x0; s.next = (s.next + 1) % {size}; ++s.seen; }} "
        f"y = (x1 <= 0 || s.seen < {size}) ? NAN : x0 - s.ring[s.next];",
        members=f"{{T}} ring[{size}]; int next; int seen;",
        init=f"for (int i = 0; i < {size}; ++i) s.ring[i] = NAN; s.next = 0; s.seen = 0;",
    )


def overnight_log_return(open_: Any, close: Any) -> Any:
    """``log(open / previous close)`` against the stock's previous trading row."""
    return k.cpp_state(
        [open_, close],
        "if (std::isnan(x1)) { y = NAN; } else { "
        "y = (s.close > 0 && x0 > 0) ? std::log(x0 / s.close) : NAN; s.close = x1; }",
        members="{T} close;",
        init="s.close = NAN;",
    )


class RDAgentV2Library(FactorLibrary):
    """RD-Agent's factors of run ``main_v2``, evaluated in KunQuant on the calendar grid."""

    family = "rdagent_v2"
    required_inputs = ("open", "close")
    reference_inputs = tuple(f"mf_{name}" for name in MINUTE_STATISTICS)
    strict_float = True

    @property
    def specs(self) -> tuple[FactorSpec, ...]:
        return tuple(
            FactorSpec(
                canonical_name=f"rda2_{ordinal:03d}",
                source_name=name,
                family=self.family,
                ordinal=ordinal,
                formula=description,
                max_lookback=window,
                implementation=f"rquant.factors.libraries.rdagent_v2.{name}",
                catalog_version=1,
            )
            for ordinal, (name, window, description) in enumerate(RDAGENT_V2, 1)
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
        minute = {name: k.mask(inputs[f"mf_{name}"], trading) for name in MINUTE_STATISTICS}
        open_, close = inputs["open"], inputs["close"]
        intraday = k.mask(k.replace_inf(k.log(k.safe_div(close, open_))), k.all_of(k.gt(open_, 0.0), k.gt(close, 0.0)))
        overnight = overnight_log_return(open_, close)
        base = {
            "corr_high_vol_close30_20": trading_pair_window(
                minute["ret_high_vol"], minute["ret_close30"], trading, 20, "corr"
            ),
            "corr_corr_rv_corr_pv_20": trading_pair_window(minute["corr_rv"], minute["corr_pv"], trading, 20, "corr"),
            "smart_q_change_10": trading_change(minute["smart_q"], trading, 10),
            "beta_intraday_overnight_20": trading_pair_window(intraday, overnight, trading, 20, "beta"),
        }
        z_hhi = trading_window(minute["vol_hhi"], trading, 20, "zscore")
        z_efficiency = trading_window(minute["efficiency"], trading, 20, "zscore")
        outputs = {
            **base,
            "corr_high_vol_close30_20_x_z_vol_hhi": base["corr_high_vol_close30_20"] * z_hhi,
            "corr_corr_rv_corr_pv_20_x_z_efficiency": base["corr_corr_rv_corr_pv_20"] * z_efficiency,
            "smart_q_change_10_x_z_vol_hhi": base["smart_q_change_10"] * z_hhi,
            "beta_intraday_overnight_20_x_z_efficiency": base["beta_intraday_overnight_20"] * z_efficiency,
        }
        return {name: k.mask(k.replace_inf(value), trading) for name, value in outputs.items()}
