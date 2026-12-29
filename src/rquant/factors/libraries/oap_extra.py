"""oap_extra: nine Open Source Asset Pricing predictors that ``oap`` left out for lack of data.

Source: the signal documentation of Open Source Asset Pricing (Chen and Zimmermann, openassetpricing.com, see
``rquant.factors.libraries.oap``) and the papers named below. Independent re-implementation from the published
definitions; no upstream code or data is used. The list is every skipped signal that the project's Tushare account can
build without a substitute definition; nothing was chosen by its returns. The 13 analyst signals are in
``oap_analyst``, because their data takes weeks to download. The ``oap`` module and its 142 columns are unchanged, so
its built stores stay current; ``OAP_STILL_SKIPPED`` lists what remains out of reach.

Daily adaptation, conventions and operators are those of ``oap`` (21-day months, statements from their announcement
day, cross-sections over the day's universe members, missing without a quote). In addition:

* ``MomSeason11YrPlus``, ``MomOffSeason11YrPlus``, ``MomSeason16YrPlus``, ``MomOffSeason16YrPlus`` (Heston and Sadka
  2008): average return in the same calendar month, and in the other months, of years 11-15 and 16-20. Months that
  start before a stock's first canonical quote come from separately synced prices back to 1993
  (``rquant.data.oap_extra.early_season_panels``), also when the stock was suspended when the bars start.
* ``ShortInterest`` (Dechow et al. 2001): the short-selling balance over market value, both at the previous close, which
  equals shares borrowed over shares outstanding. Missing for stocks with no margin or short balance, which are the
  ones not eligible.
* ``ShareRepurchase`` (Ikenberry, Lakonishok and Vermaelen 1995): 1 with a repurchase reported as under way or finished
  within a year. Upstream reads the cash-flow statement, which has no such line in China. Buying back shares from
  departed incentive-plan staff counts too; Tushare does not mark it.
* ``BetaLiquidityPS`` (Pastor and Stambaugh 2003): 60-month beta on innovations in market liquidity next to the three
  factors. A stock's liquidity is the slope of its abnormal return on the previous day's signed turnover (in 100
  million CNY) over a month. The innovation is the residual of the change in average liquidity on its previous change
  and level, fitted on the trailing 60 months only, where the original fits the whole sample.
* ``DelDRC`` (Prakash and Sinha 2013): one-year change of deferred revenue over average assets. Deferred revenue is
  advance receipts plus contract liabilities, which replaced most of them between 2018 and 2020. Missing with
  non-positive book equity or no deferred revenue in either year.
* ``AgeIPO`` (Ritter 1991): years since the company was founded, for stocks listed 3 to 36 months ago.
"""

from __future__ import annotations

import importlib
import inspect
from collections.abc import Iterable, Mapping
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from rquant.data.oap_extra import OLD_MONTHS
from rquant.factors.extensions import kunquant_oap as op
from rquant.factors.extensions import kunquant_oap_extra as extra_op
from rquant.factors.extensions.kunquant_oap import g, ratio
from rquant.factors.libraries.base import CANONICAL_INPUT_FIELDS, FactorSpec
from rquant.factors.libraries.oap import (
    MARKET_FACTORS,
    MONTH,
    OAP_SKIPPED,
    YEAR,
    OAPLibrary,
    OAPSignals,
    lag,
    shift_rows,
)
from rquant.io import stable_hash

YUAN_100M = 1e8
# Fixed scale of the market value that turns liquidity into a comparable cost over time. It only sets the unit of the
# innovation, chosen so that the beta regression is well conditioned next to daily factor returns.
MARKET_VALUE_UNIT = 1e10

# (OAP acronym, data category, description, maximum lookback in trading days). Order is the stable column order.
OAP_EXTRA: tuple[tuple[str, str, str, int], ...] = (
    ("MomSeason11YrPlus", "price", "average same-month return in years 11-15", 15 * YEAR),
    ("MomOffSeason11YrPlus", "price", "average other-month return in years 11-15", 15 * YEAR),
    ("MomSeason16YrPlus", "price", "average same-month return in years 16-20", 20 * YEAR),
    ("MomOffSeason16YrPlus", "price", "average other-month return in years 16-20", 20 * YEAR),
    ("ShortInterest", "trading", "short-selling balance over market value, the previous close", 2),
    ("ShareRepurchase", "event", "1 if a repurchase was under way or finished within a year", 1),
    ("BetaLiquidityPS", "price", "beta on market-liquidity innovations next to FF3, 60 months", 123 * MONTH),
    ("DelDRC", "accounting", "one-year change of deferred revenue over average assets", 1),
    ("AgeIPO", "event", "years since founding, for stocks listed 3 to 36 months ago", 1),
)
OAP_EXTRA_NAMES = tuple(row[0] for row in OAP_EXTRA)
# The analyst signals (``oap_analyst``): column order and description.
OAP_ANALYST: tuple[tuple[str, str, str, int], ...] = (
    ("AnalystRevision", "analyst", "mean profit forecast over the same year's forecast a month ago", MONTH),
    ("ChangeInRecommendation", "analyst", "improvement of the mean rating over a month", MONTH),
    ("ChForecastAccrual", "analyst", "1 if the forecast rose over a month, 0 if it fell, high-accrual half", MONTH),
    ("ChNAnalyst", "analyst", "1 if fewer brokers forecast the stock than three months ago", 3 * MONTH),
    ("FEPS", "analyst", "mean forecast earnings per share", 1),
    ("ForecastDispersion", "analyst", "standard deviation over absolute mean of the profit forecasts", 1),
    ("REV6", "analyst", "sum of six monthly forecast revisions over price", 7 * MONTH),
    ("sfe", "analyst", "mean profit forecast over market value", 1),
    ("ConsRecomm", "analyst", "1 if the mean rating is worse than hold, 0 if close to strong buy", 1),
    ("DownRecomm", "analyst", "1 if the mean rating got worse over a month", MONTH),
    ("UpRecomm", "analyst", "1 if the mean rating got better over a month", MONTH),
    ("EarningsStreak", "analyst", "annual earnings surprise over price when it repeats last year's sign", 320),
    ("Recomm_ShortInterest", "analyst", "1 if little shorted and best rated quintile, 0 if the reverse", 2),
)
OAP_ANALYST_NAMES = tuple(row[0] for row in OAP_ANALYST)
OAP_STILL_SKIPPED = {
    name: reason for name, reason in OAP_SKIPPED.items() if name not in {*OAP_EXTRA_NAMES, *OAP_ANALYST_NAMES}
}


class OAPShortInterest(OAPSignals):
    """The ``oap`` expressions plus short interest, which both new libraries read."""

    def short_interest(self):
        short, financed = self._array("alt_rqye"), self._array("alt_rzye")
        return g.where((short > 0) | (financed > 0), ratio(short, shift_rows(self.cap_filled, 1)), g.nan)


class OAPExtraSignals(OAPShortInterest):
    def _old_month_mean(self, signal):
        """Mean return of the signal's ``OLD_MONTHS``; the months the bars cannot give come summed up in a panel."""
        lags, minimum = OLD_MONTHS[signal]
        # The shift up to the start of the five years is shared, because each shift keeps its own history.
        base = MONTH * ((lags[0] - 1) // 60 * 60)
        old = self._memo(f"old_months:{base}", lambda: shift_rows(self.monthly_returns, base))
        values = [shift_rows(old, MONTH * (j - 1) - base) for j in lags]
        total = sum((g.where(g.isfinite(v), v, 0.0) for v in values), self._array(f"early_sum_{signal}"))
        count = sum((g.isfinite(v) for v in values), self._array(f"early_count_{signal}"))
        return g.where(count >= minimum, total / count, g.nan)

    def _s_MomSeason11YrPlus(self):
        return self._old_month_mean("MomSeason11YrPlus")

    def _s_MomOffSeason11YrPlus(self):
        return self._old_month_mean("MomOffSeason11YrPlus")

    def _s_MomSeason16YrPlus(self):
        return self._old_month_mean("MomSeason16YrPlus")

    def _s_MomOffSeason16YrPlus(self):
        return self._old_month_mean("MomOffSeason16YrPlus")

    def _s_ShortInterest(self):
        return self.short_interest()

    def _s_ShareRepurchase(self):
        return self._array("repurchase_year")

    def liquidity_innovation(self):
        abnormal = self.returns - self._series("mkt")
        signed_turnover = g.sign(abnormal) * self.amount / YUAN_100M
        regressors = [shift_rows(signed_turnover, 1), shift_rows(self.returns, 1)]
        gamma = op.regression(abnormal, regressors, MONTH, 15, "kBeta")
        level = extra_op.market(gamma, self.universe, "mean")
        change = extra_op.market(gamma - shift_rows(gamma, MONTH), self.universe, "mean")
        value = shift_rows(extra_op.market(self.cap, self.universe, "sum"), MONTH) / MARKET_VALUE_UNIT
        scaled = value * change
        previous = [shift_rows(scaled, MONTH), shift_rows(value * level, MONTH)]
        return extra_op.last_residual(scaled, previous, 60, 24, MONTH)

    def _s_BetaLiquidityPS(self):
        factors = [self.liquidity_innovation(), *(self._factor_month(name) for name in MARKET_FACTORS)]
        return op.regression(self.monthly_returns, factors, 60, 36, "kBeta", MONTH)

    def _s_DelDRC(self):
        assets = self.b("at")
        advances = self.grid.value("adv_receipts")
        advances = g.where(g.isfinite(advances), advances, g.where(g.isfinite(assets), 0.0, g.nan))
        deferred = advances + self.grid.value("contract_liab")
        some = (deferred != 0) | (lag(deferred, 4) != 0)
        change = ratio(deferred - lag(deferred, 4), self.avg_at())
        return self.p(g.where(some & (self.be() > 0), change, g.nan))

    def _s_AgeIPO(self):
        recent = (self.age_months >= 3) & (self.age_months <= 36)
        years = (self._array("calendar_day") - self._array("founded_day")) / 365.25
        return g.where(recent & (years >= 0), years, g.nan)


def graph_inputs(expressions: Iterable[Any]) -> tuple[str, ...]:
    """Sorted names of the inputs the expressions read."""
    names, seen, pending = set(), set(), list(expressions)
    while pending:
        expression = pending.pop()
        if not isinstance(expression, op.Expr) or id(expression) in seen:
            continue
        seen.add(id(expression))
        if expression.kind == "input":
            names.add(expression.args[0])
        pending.extend(expression.args)
    return tuple(sorted(names))


class OAPAdditionLibrary(OAPLibrary):
    """``oap``'s loading, statement grid and operators for another catalog of signals."""

    catalog: tuple[tuple[str, str, str, int], ...]
    prefix: str
    signals: type[OAPSignals]

    @classmethod
    @cache
    def definitions(cls) -> tuple[dict[str, Any], dict[str, Any]]:
        """The daily factor expressions and the statement results they read."""
        graph = cls.signals()
        outputs = {}
        for name, *_ in cls.catalog:
            value = getattr(graph, "_s_" + name)()
            outputs[name] = g.where(g.isfinite(value) & graph.trading, value, g.nan)
        return outputs, graph.statements

    @property
    def specs(self) -> tuple[FactorSpec, ...]:
        return tuple(
            FactorSpec(
                canonical_name=f"{self.prefix}_{ordinal:03d}",
                source_name=name,
                family=self.family,
                ordinal=ordinal,
                formula=f"[{category}] {description}",
                max_lookback=lookback,
                implementation=f"{self.signals.__module__}.{self.signals.__name__}.{name}",
                catalog_version=1,
            )
            for ordinal, (name, category, description, lookback) in enumerate(self.catalog, 1)
        )

    @property
    def implementation_fingerprint(self) -> str:
        """Also pin the shared signals and how the new panels are dated and filled."""
        modules = ("rquant.factors.libraries.oap", __name__, "rquant.data.oap_extra", "rquant.data.event_panels",
                   "rquant.data.alt_daily")
        sources = {name: inspect.getsource(importlib.import_module(name)) for name in modules}
        return stable_hash({"library": super().implementation_fingerprint, "sources": sources})

    @property
    def required_inputs(self) -> tuple[str, ...]:
        names = graph_inputs(self.definitions()[0].values())
        return tuple(name for name in CANONICAL_INPUT_FIELDS if name in names)

    @property
    def reference_inputs(self) -> tuple[str, ...]:
        names = graph_inputs(self.definitions()[0].values())
        return tuple(name for name in names if name not in CANONICAL_INPUT_FIELDS)

    @property
    def statement_outputs(self) -> tuple[str, ...]:
        return tuple(self.definitions()[1])

    @property
    def statement_fields(self) -> tuple[str, ...]:
        return tuple(name for name in graph_inputs(self.definitions()[1].values()) if name != "fiscal_quarter")

    def build_statements(self, inputs: Mapping[str, Any]) -> Mapping[str, Any]:
        memo: dict[int, Any] = {}
        return {name: op.lower(expression, inputs, memo) for name, expression in self.definitions()[1].items()}

    def build(self, inputs: Mapping[str, Any]) -> Mapping[str, Any]:
        memo: dict[int, Any] = {}
        return {name: op.lower(expression, inputs, memo) for name, expression in self.definitions()[0].items()}

    def load_panels(
        self, canonical_root: Path, raw_root: Path, fundamentals: pd.DataFrame, dates: Any, instruments: Any
    ) -> tuple[dict[str, Any], dict[str, str]]:
        """The inputs ``oap`` does not load, and the hashes of the files read."""
        raise NotImplementedError

    def load_reference_inputs(self, canonical_root: Any, dates: Any, instruments: Any) -> tuple[dict[str, Any], dict]:
        from rquant.data.alt_daily import alt_daily_panels

        inputs, hashes = super().load_reference_inputs(canonical_root, dates, instruments)
        # The new data sits under the raw root, the canonical root's sibling (``RQuantPaths``).
        raw_root = Path(canonical_root).parent / "raw"
        margin, margin_hashes = alt_daily_panels(raw_root, dates, instruments, ("alt_rqye", "alt_rzye"))
        panels, panel_hashes = self.load_panels(canonical_root, raw_root, inputs["fundamentals"], dates, instruments)
        loaded = {**inputs, **margin, **panels}
        kept = {name: loaded[name] for name in (*self.reference_inputs, "fundamentals") if name in loaded}
        hashes = {name.replace("oap_", f"{self.family}_", 1): value for name, value in hashes.items()}
        extra = {f"{self.family}_{name}": value for name, value in {**margin_hashes, **panel_hashes}.items()}
        return kept, {**hashes, **extra}


class OAPExtraLibrary(OAPAdditionLibrary):
    """The nine predictors whose data takes hours, not weeks, to download."""

    family = "oap_extra"
    prefix = "oapx"
    catalog = OAP_EXTRA
    signals = OAPExtraSignals

    def load_panels(
        self, canonical_root: Path, raw_root: Path, fundamentals: pd.DataFrame, dates: Any, instruments: Any
    ) -> tuple[dict[str, Any], dict[str, str]]:
        from rquant.data import oap_extra as data

        prices, price_entry = data.load_part(raw_root, "early_prices")
        contracts, contract_entry = data.load_part(raw_root, "contract_liab")
        founding, founding_entry = data.load_part(raw_root, "founding")
        repurchases, repurchase_hash = data.repurchase_year(raw_root, dates, instruments)
        founded = founding.set_index("instrument")["founded"].reindex(instruments).to_numpy()
        days = (founded - np.datetime64("1970-01-01")) / np.timedelta64(1, "D")
        return (
            {
                **data.early_season_panels(canonical_root, raw_root, prices, dates, instruments),
                "repurchase_year": repurchases,
                "founded_day": np.broadcast_to(days, (len(dates), len(instruments))).copy(),
                "fundamentals": data.with_contract_liabilities(fundamentals, contracts),
            },
            {
                "early_prices": data.part_hash(price_entry),
                "contract_liab": data.part_hash(contract_entry),
                "founding": data.part_hash(founding_entry),
                "repurchase": repurchase_hash,
            },
        )
