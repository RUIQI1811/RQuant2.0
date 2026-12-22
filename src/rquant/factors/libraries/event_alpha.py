"""event_alpha: earnings previews, holder events, unlocks, block trades, institution seats and Stock Connect holdings.

Source: the standard event constructions of Chinese broker research and the post-earnings-announcement-drift,
insider-trading, repurchase, lock-up expiry, shareholder-concentration, institutional-seat and northbound-flow
literature. The definitions below were written independently for this repository (2026-12-17) and the list was fixed
before any backtest of it; no factor was chosen by its returns. No code was copied.

Why this set exists: the user asked to try every Tushare data set their account can read and the project has not
used. Before spending on RD-Agent, this hand-written set tests whether the new data adds anything to jq240.

Inputs are the panels of ``rquant.data.event_panels`` (Tushare ``forecast``, ``express``, ``stk_holdernumber``,
``stk_holdertrade``, ``repurchase``, ``share_float``, ``block_trade``, ``top_inst``, ``hk_hold``, ``pledge_stat`` from
2015-01-01, ``rquant data sync-events``), dated by when they became public, plus the canonical ``amount`` and ``cap``.

* ``fc_pchg``, ``fc_type``: the latest earnings preannouncement's net-profit change (mid of its range, signed log)
  and its type (+1 good, -1 bad), for 180 days; ``fc_event_20``: types of preannouncements in 20 trading days;
* ``ex_yoy``: the latest flash report's net-profit growth (signed log), for 180 days;
* ``hn_chg``, ``hn_chg2``: shareholder count over the previous report's / two reports earlier, minus 1, for 200 days;
* ``ht_net_90``, ``ht_exec_180``: net increase by all holders / by executives in percent of shares, announced in
  90 / 180 days; ``ht_event_20``: increase minus decrease announcements in 20 trading days;
* ``rp_count_180``: repurchase announcements in 180 days; ``rp_amount_cap``: the largest repurchase amount announced
  in 180 days over market value;
* ``sf_next_30``, ``sf_last_30``: shares (percent) unlocking in the next 30 days as announced / unlocked in the last 30;
* ``bt_amount_20``: block-trade amount over turnover, 20 days; ``bt_days_20``: days with a block trade in 20;
* ``ti_net_20``: institution seats' net buying on the Dragon-Tiger list over turnover, 20 days;
* ``hk_ratio``: Stock Connect holdings in percent of shares (0 when not held; quarterly from 2024-08);
  ``hk_ratio_chg_20``: its change over 20 rows;
* ``pl_ratio``: pledged shares in percent of total shares.

Missing on days without a quote and before the data starts.
"""

from __future__ import annotations

import importlib
import inspect
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from rquant.data.event_panels import EVENT_PANELS
from rquant.factors.extensions import kunquant_panel as k
from rquant.factors.libraries.alt_flow import ratio_of_sums
from rquant.factors.libraries.base import FactorLibrary, FactorSpec
from rquant.factors.libraries.rdagent_v1 import trading_window
from rquant.io import stable_hash

# (source name, lookback in rows, description).
EVENT_ALPHA: tuple[tuple[str, int, str], ...] = (
    ("fc_pchg", 1, "latest preannounced net-profit change, signed log, 180 days"),
    ("fc_type", 1, "latest preannouncement type, +1 good / -1 bad, 180 days"),
    ("fc_event_20", 20, "preannouncement types in 20 trading days"),
    ("ex_yoy", 1, "latest flash report's net-profit growth, signed log, 180 days"),
    ("hn_chg", 1, "shareholder count over the previous report's, minus 1"),
    ("hn_chg2", 1, "shareholder count over the count two reports earlier, minus 1"),
    ("ht_net_90", 1, "holders' net increase in percent of shares, announced in 90 days"),
    ("ht_exec_180", 1, "executives' net increase in percent of shares, announced in 180 days"),
    ("ht_event_20", 20, "increase minus decrease announcements in 20 trading days"),
    ("rp_count_180", 1, "repurchase announcements in 180 days"),
    ("rp_amount_cap", 1, "largest repurchase amount announced in 180 days over market value"),
    ("sf_next_30", 1, "shares unlocking in the next 30 days, percent"),
    ("sf_last_30", 1, "shares unlocked in the last 30 days, percent"),
    ("bt_amount_20", 20, "block-trade amount over turnover, 20 days"),
    ("bt_days_20", 20, "days with a block trade in 20 trading days"),
    ("ti_net_20", 20, "institution seats' Dragon-Tiger net buying over turnover, 20 days"),
    ("hk_ratio", 1, "Stock Connect holdings, percent of shares"),
    ("hk_ratio_chg_20", 21, "20-row change of Stock Connect holdings"),
    ("pl_ratio", 1, "pledged shares, percent of total shares"),
)
EVENT_ALPHA_NAMES = tuple(row[0] for row in EVENT_ALPHA)
# Panels passed through unchanged (``ev_<name>``).
PASS_THROUGH = ("fc_pchg", "fc_type", "ex_yoy", "hn_chg", "hn_chg2", "ht_net_90", "ht_exec_180", "rp_count_180",
                "sf_next_30", "sf_last_30", "hk_ratio", "pl_ratio")


class EventAlphaLibrary(FactorLibrary):
    """Event and holder factors, evaluated in KunQuant on the calendar grid."""

    family = "event_alpha"
    required_inputs = ("close", "amount", "cap")
    reference_inputs = EVENT_PANELS
    strict_float = True

    @property
    def specs(self) -> tuple[FactorSpec, ...]:
        return tuple(
            FactorSpec(
                canonical_name=f"evta_{ordinal:03d}",
                source_name=name,
                family=self.family,
                ordinal=ordinal,
                formula=description,
                max_lookback=lookback,
                implementation=f"rquant.factors.libraries.event_alpha.{name}",
                catalog_version=1,
            )
            for ordinal, (name, lookback, description) in enumerate(EVENT_ALPHA, 1)
        )

    @property
    def implementation_fingerprint(self) -> str:
        """Also pin how the panels are dated and filled, which lives in ``rquant.data.event_panels``."""
        return stable_hash(
            {
                "module": super().implementation_fingerprint,
                "event_panels": inspect.getsource(importlib.import_module("rquant.data.event_panels")),
            }
        )

    def load_reference_inputs(self, canonical_root: Any, dates: Any, instruments: Any) -> tuple[dict[str, Any], dict]:
        from rquant.data.event_panels import event_panels

        # ``rquant data sync-events`` writes under the raw root, the canonical root's sibling (``RQuantPaths``).
        return event_panels(Path(canonical_root).parent / "raw", dates, instruments)

    def build(self, inputs: Mapping[str, Any]) -> Mapping[str, Any]:
        trading = k.notna(inputs["close"])
        amount = k.mask(inputs["amount"], k.all_of(trading, k.gt(inputs["amount"], 0.0)))

        def count_20(name: str) -> Any:
            return trading_window(inputs[name], trading, 20, "mean") * 20.0

        outputs = {name: inputs[f"ev_{name}"] for name in PASS_THROUGH}
        outputs.update(
            {
                "fc_event_20": count_20("ev_fc_event"),
                "ht_event_20": count_20("ev_ht_event"),
                "bt_days_20": count_20("ev_bt_day"),
                "rp_amount_cap": k.safe_div(inputs["ev_rp_amount_180"], inputs["cap"]),
                "bt_amount_20": ratio_of_sums(inputs["ev_bt_amount"], amount, trading, 20, 10),
                "ti_net_20": ratio_of_sums(inputs["ev_ti_net"], amount, trading, 20, 10),
                "hk_ratio_chg_20": k.delta(inputs["ev_hk_ratio"], 20),
            }
        )
        return {name: k.mask(k.replace_inf(outputs[name]), trading) for name in EVENT_ALPHA_NAMES}
