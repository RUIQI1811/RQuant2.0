"""alt_flow: money flow by order size, margin trading and the Dragon-Tiger list as daily factors.

Source: the standard constructions of Chinese broker research on these three public data sets (资金流向: net buying of
large orders over turnover; 融资融券: balance changes and financing buys over turnover; 龙虎榜: seats' net buying and
listing counts). The definitions below were written independently for this repository (2026-12-16) and the list was
fixed before any backtest of it; no factor was chosen by its returns. No code was copied.

Why this set exists: RD-Agent's run ``main_v4`` mined the same data and kept nothing, but 13 of its 20 rounds lost
their backtest, so it could not say whether the data itself adds anything to jq240. This is the direct test.

Inputs are Tushare ``moneyflow``, ``margin_detail`` and ``top_list`` from 2015-01-05 (``rquant data sync-alt``,
``rquant.data.alt_daily.alt_daily_panels``), all in CNY, plus the canonical ``amount`` and ``cap``. Orders are small
(below 50,000 CNY), medium, large (200,000 to 1,000,000) and extra large (1,000,000 and more); "main" is large plus
extra large. Every buy has a seller, so net buying summed over all four sizes is 0 and ``net_mf_amount`` is Tushare's
separate figure signed by who initiated the trade.

Money flow and the Dragon-Tiger list (windows over the stock's own trading days):

* ``elg_net_{1,5,20}``, ``main_net_{1,5,20}``: net buying of extra-large / main orders over turnover, both summed
  over the window;
* ``main_small_gap_5``: main minus small-order net buying over turnover, 5 days;
* ``main_net_z20``: the day's main net buying over turnover as a z-score of its last 20 days;
* ``active_net_5``: ``net_mf_amount`` over turnover, 5 days;
* ``lhb_net_20``: net buying of the listed seats over turnover, 20 days (0 on days off the list);
* ``lhb_entries_20``: entries on the list in 20 days. Both list factors are 0 for most stocks on most days; trees can
  split on that, a rank correlation says little about them.

Margin trading (windows over calendar rows, since balances exist while a stock is suspended):

* ``fin_balance_chg_{5,20}``, ``short_balance_chg_{5,20}``: change of the financing / short-selling balance over the
  20-day mean turnover. 0 when the balance is 0 at either end, so joining or leaving the eligible list is not a flow;
* ``fin_buy_{5,20}``: financing buys over turnover of the same days;
* ``fin_balance_cap``: financing balance over total market value.

Exchanges publish a day's margin figures the next morning, so the value on day t describes day t-1 and is divided by
day t-1's turnover or market value. Stocks that are not eligible have 0.

A 5-row window needs 3 present values and a 20-row window 10; counts and z-scores need all 20. Missing on days without
a quote and before the data starts.
"""

from __future__ import annotations

import importlib
import inspect
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from rquant.data.alt_daily import ALT_PANELS
from rquant.factors.extensions import kunquant_panel as k
from rquant.factors.libraries.base import FactorLibrary, FactorSpec
from rquant.factors.libraries.hf_min import rolling_nan_mean
from rquant.factors.libraries.rdagent_v1 import trading_window
from rquant.io import stable_hash

MINIMUM = {1: 1, 5: 3, 20: 10}

# (source name, lookback in rows, description).
ALT_FLOW: tuple[tuple[str, int, str], ...] = (
    ("elg_net_1", 1, "extra-large orders' net buying over turnover, the day"),
    ("elg_net_5", 5, "extra-large orders' net buying over turnover, 5 days"),
    ("elg_net_20", 20, "extra-large orders' net buying over turnover, 20 days"),
    ("main_net_1", 1, "large and extra-large orders' net buying over turnover, the day"),
    ("main_net_5", 5, "large and extra-large orders' net buying over turnover, 5 days"),
    ("main_net_20", 20, "large and extra-large orders' net buying over turnover, 20 days"),
    ("main_small_gap_5", 5, "main minus small orders' net buying over turnover, 5 days"),
    ("main_net_z20", 20, "20-day z-score of the day's main net buying over turnover"),
    ("active_net_5", 5, "Tushare's net inflow by trade initiator over turnover, 5 days"),
    ("fin_balance_chg_5", 21, "5-day change of the financing balance over 20-day mean turnover"),
    ("fin_balance_chg_20", 21, "20-day change of the financing balance over 20-day mean turnover"),
    ("fin_buy_5", 6, "financing buys over turnover, 5 days"),
    ("fin_buy_20", 21, "financing buys over turnover, 20 days"),
    ("fin_balance_cap", 2, "financing balance over total market value"),
    ("short_balance_chg_5", 21, "5-day change of the short-selling balance over 20-day mean turnover"),
    ("short_balance_chg_20", 21, "20-day change of the short-selling balance over 20-day mean turnover"),
    ("lhb_net_20", 20, "Dragon-Tiger seats' net buying over turnover, 20 days"),
    ("lhb_entries_20", 20, "entries on the Dragon-Tiger list in 20 days"),
)
ALT_FLOW_NAMES = tuple(row[0] for row in ALT_FLOW)


def ratio_of_sums(numerator: Any, denominator: Any, advance: Any, window: int, minimum: int) -> Any:
    """Sum of ``numerator`` over sum of ``denominator`` across the last ``window`` rows where ``advance`` holds.

    Only rows with both values present count; missing with fewer than ``minimum`` of them, when the denominators do not
    sum to a positive number, and on rows where ``advance`` does not hold.
    """
    return k.cpp_state(
        [numerator, denominator, k.indicator(advance)],
        f"if (x2 > 0) {{ s.x[s.next] = x0; s.y[s.next] = x1; s.next = (s.next + 1) % {window}; }} "
        "int count = 0; {T} top = 0, bottom = 0; "
        f"for (int i = 0; i < {window}; ++i) if (!std::isnan(s.x[i]) && !std::isnan(s.y[i])) "
        "{ top += s.x[i]; bottom += s.y[i]; ++count; } "
        f"y = (x2 > 0 && count >= {minimum} && bottom > 0) ? top / bottom : NAN;",
        members=f"{{T}} x[{window}]; {{T}} y[{window}]; int next;",
        init=f"for (int i = 0; i < {window}; ++i) {{ s.x[i] = NAN; s.y[i] = NAN; }} s.next = 0;",
    )


def balance_change(balance: Any, periods: int) -> Any:
    """``balance`` minus its value ``periods`` rows earlier, 0 when either is 0."""
    before = k.delay(balance, periods)
    change = k.select(k.all_of(k.gt(balance, 0.0), k.gt(before, 0.0)), balance - before, 0.0)
    return k.mask(change, k.valid(balance, before))


class AltFlowLibrary(FactorLibrary):
    """Money flow, margin trading and Dragon-Tiger list factors, evaluated in KunQuant on the calendar grid."""

    family = "alt_flow"
    required_inputs = ("close", "amount", "cap")
    reference_inputs = tuple(ALT_PANELS)
    strict_float = True

    @property
    def specs(self) -> tuple[FactorSpec, ...]:
        return tuple(
            FactorSpec(
                canonical_name=f"altf_{ordinal:03d}",
                source_name=name,
                family=self.family,
                ordinal=ordinal,
                formula=description,
                max_lookback=lookback,
                implementation=f"rquant.factors.libraries.alt_flow.{name}",
                catalog_version=1,
            )
            for ordinal, (name, lookback, description) in enumerate(ALT_FLOW, 1)
        )

    @property
    def implementation_fingerprint(self) -> str:
        """Also pin how the panels are dated and filled, which lives in ``rquant.data.alt_daily``."""
        return stable_hash(
            {
                "module": super().implementation_fingerprint,
                "alt_daily": inspect.getsource(importlib.import_module("rquant.data.alt_daily")),
            }
        )

    def load_reference_inputs(self, canonical_root: Any, dates: Any, instruments: Any) -> tuple[dict[str, Any], dict]:
        from rquant.data.alt_daily import alt_daily_panels

        # ``rquant data sync-alt`` writes under the raw root, the canonical root's sibling (``RQuantPaths``).
        return alt_daily_panels(Path(canonical_root).parent / "raw", dates, instruments)

    def build(self, inputs: Mapping[str, Any]) -> Mapping[str, Any]:
        trading = k.notna(inputs["close"])
        amount = k.mask(inputs["amount"], k.all_of(trading, k.gt(inputs["amount"], 0.0)))
        extra_large = inputs["alt_buy_elg"] - inputs["alt_sell_elg"]
        main = extra_large + (inputs["alt_buy_lg"] - inputs["alt_sell_lg"])
        small = inputs["alt_buy_sm"] - inputs["alt_sell_sm"]

        def flow(value: Any, window: int) -> Any:
            return ratio_of_sums(value, amount, trading, window, MINIMUM[window])

        # Margin figures on row t describe the previous row.
        every_row = k.always()
        amount_before = k.delay(amount, 1)
        mean_turnover = rolling_nan_mean(amount_before, 20, MINIMUM[20])
        outputs = {
            **{f"elg_net_{window}": flow(extra_large, window) for window in (1, 5, 20)},
            **{f"main_net_{window}": flow(main, window) for window in (1, 5, 20)},
            "main_small_gap_5": flow(main - small, 5),
            "main_net_z20": trading_window(k.safe_div(main, amount), trading, 20, "zscore"),
            "active_net_5": flow(inputs["alt_net_mf"], 5),
            **{
                f"{label}_balance_chg_{window}": k.safe_div(balance_change(inputs[field], window), mean_turnover)
                for label, field in (("fin", "alt_rzye"), ("short", "alt_rqye"))
                for window in (5, 20)
            },
            **{
                f"fin_buy_{window}": ratio_of_sums(
                    inputs["alt_rzmre"], amount_before, every_row, window, MINIMUM[window]
                )
                for window in (5, 20)
            },
            "fin_balance_cap": k.safe_div(inputs["alt_rzye"], k.delay(inputs["cap"], 1)),
            "lhb_net_20": flow(inputs["alt_lhb_net"], 20),
            "lhb_entries_20": trading_window(inputs["alt_lhb_entries"], trading, 20, "mean") * 20.0,
        }
        return {name: k.mask(k.replace_inf(outputs[name]), trading) for name in ALT_FLOW_NAMES}
