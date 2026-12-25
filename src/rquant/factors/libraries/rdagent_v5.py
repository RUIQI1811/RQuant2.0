"""rdagent_v5: three factors from RD-Agent run ``main_v5``, re-implemented in KunQuant to test them beside jq240.

Source: RD-Agent 1.0.0 ``fin_factor`` run ``main_v5`` (2026-12-21, DeepSeek v4-pro, ``main`` universe,
``--decision standalone``: a factor was kept on its own 2019-2021 IC and Rank IC; ``docs/rdagent.md`` 1.6). The run
kept ``overnight_intraday_gap_5d`` and ``up_down_share_diff_10d``. ``lhb_count_intensity_20d`` was rejected there (its
IC on every exported row was too small) but passes the same bar on the main board's members. All three were chosen
after looking at their single-factor IC on 2019-2021 and on 2022 onwards (``runs/rdagent/main_v5/summary.md``), so no
period is a clean out-of-sample test for them. The formulas follow the pandas code RD-Agent wrote, with its windows
unchanged; the code itself was not copied.

RD-Agent's ``daily_pv`` has a row for every trading day of a stock's listed span, empty while it is suspended, and its
code rolls over those rows; KunQuant's calendar grid has the same rows, so the price windows here are plain row windows
that need every value present. ``minute_daily`` has a row only on days with minute bars, so that window advances only
where the day's minute statistics exist (``traded_share`` is present on every such row).

* ``overnight_intraday_gap_5d``: 5-day mean of the overnight log return ``log(open / previous row's close)`` minus the
  5-day mean of the intraday log return ``log(close / open)``;
* ``up_down_share_diff_10d``: 10-day mean of ``up_share`` (share of rising minutes among the minutes that moved) minus
  ``down_share`` (share of the realised variance from falling minutes), as RD-Agent wrote it;
* ``lhb_count_intensity_20d``: entries on the Dragon-Tiger list in the last 20 rows (0 on days off the list) over the
  turnover of those rows, in CNY. The list is published on the evening of the trading day, so day t's value is known
  before the next open, as in ``alt_flow``.
"""

from __future__ import annotations

import importlib
import inspect
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from rquant.factors.extensions import kunquant_panel as k
from rquant.factors.libraries.base import FactorLibrary, FactorSpec
from rquant.factors.libraries.hf_min import rolling_nan_mean
from rquant.factors.libraries.rdagent_v1 import trading_window
from rquant.io import stable_hash

MINUTE_STATISTICS = ("up_share", "down_share", "traded_share")

# (source name, lookback in rows, description).
RDAGENT_V5: tuple[tuple[str, int, str], ...] = (
    ("overnight_intraday_gap_5d", 6, "5-day mean overnight log return minus 5-day mean intraday log return"),
    ("up_down_share_diff_10d", 10, "10-day mean of the rising-minute share minus the falling-minute variance share"),
    ("lhb_count_intensity_20d", 20, "Dragon-Tiger list entries in 20 days over the turnover of those days"),
)
RDAGENT_V5_NAMES = tuple(row[0] for row in RDAGENT_V5)


class RDAgentV5Library(FactorLibrary):
    """Three factors of RD-Agent's run ``main_v5``, evaluated in KunQuant on the calendar grid."""

    family = "rdagent_v5"
    required_inputs = ("open", "close", "amount")
    reference_inputs = (*(f"mf_{name}" for name in MINUTE_STATISTICS), "alt_lhb_entries")
    strict_float = True

    @property
    def specs(self) -> tuple[FactorSpec, ...]:
        return tuple(
            FactorSpec(
                canonical_name=f"rda5_{ordinal:03d}",
                source_name=name,
                family=self.family,
                ordinal=ordinal,
                formula=description,
                max_lookback=lookback,
                implementation=f"rquant.factors.libraries.rdagent_v5.{name}",
                catalog_version=1,
            )
            for ordinal, (name, lookback, description) in enumerate(RDAGENT_V5, 1)
        )

    @property
    def implementation_fingerprint(self) -> str:
        """Also pin the minute statistics and how the Dragon-Tiger panel is dated and filled."""
        return stable_hash(
            {
                "module": super().implementation_fingerprint,
                "minute_statistics": inspect.getsource(importlib.import_module("rquant.data.minutes")),
                "alt_daily": inspect.getsource(importlib.import_module("rquant.data.alt_daily")),
            }
        )

    def load_reference_inputs(self, canonical_root: Any, dates: Any, instruments: Any) -> tuple[dict[str, Any], dict]:
        from rquant.data.alt_daily import alt_daily_panels
        from rquant.data.minutes import minute_daily_panels

        minutes, minute_hashes = minute_daily_panels(canonical_root, dates, instruments, MINUTE_STATISTICS)
        # ``rquant data sync-alt`` writes under the raw root, the canonical root's sibling (``RQuantPaths``).
        raw_root = Path(canonical_root).parent / "raw"
        lists, list_hashes = alt_daily_panels(raw_root, dates, instruments, ("alt_lhb_entries",))
        return {**minutes, **lists}, {**minute_hashes, **list_hashes}

    def build(self, inputs: Mapping[str, Any]) -> Mapping[str, Any]:
        open_, close, amount = inputs["open"], inputs["close"], inputs["amount"]
        trading = k.notna(close)
        positive = k.all_of(k.gt(open_, 0.0), k.gt(close, 0.0))
        intraday = k.mask(k.log(k.safe_div(close, open_)), positive)
        before = k.delay(close, 1)
        overnight = k.mask(k.log(k.safe_div(open_, before)), k.all_of(positive, k.gt(before, 0.0)))
        gap = rolling_nan_mean(overnight, 5, 5) - rolling_nan_mean(intraday, 5, 5)

        minute_row = k.notna(inputs["mf_traded_share"])
        shares = inputs["mf_up_share"] - inputs["mf_down_share"]
        up_down = k.mask(trading_window(shares, minute_row, 10, "mean"), minute_row)

        # RD-Agent filled every row without a list entry with 0, the days before the synced data included.
        entries = k.select(k.notna(inputs["alt_lhb_entries"]), inputs["alt_lhb_entries"], 0.0)
        intensity = k.safe_div(rolling_nan_mean(entries, 20, 20), rolling_nan_mean(amount, 20, 20))

        outputs = {
            "overnight_intraday_gap_5d": gap,
            "up_down_share_diff_10d": up_down,
            "lhb_count_intensity_20d": intensity,
        }
        return {name: k.mask(k.replace_inf(outputs[name]), trading) for name in RDAGENT_V5_NAMES}
