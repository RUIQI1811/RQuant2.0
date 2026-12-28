"""oap_analyst: thirteen Open Source Asset Pricing predictors built from sell-side forecasts and ratings.

Source: the signal documentation of Open Source Asset Pricing (see ``rquant.factors.libraries.oap``), re-implemented
independently from the published definitions. The list is fixed by data (every skipped signal that needs only
short-term forecasts or ratings), not by returns. ``oap_extra`` describes how the skipped signals were split.

The upstream signals read IBES consensus data. Here the consensus comes from Tushare ``report_rc``
(``rquant.data.oap_extra.forecast_panels``): each broker's newest net-profit forecast, valid for at most 180 days and
usable the trading day after the report. The forecast year is the first one without a published annual report.

* Forecasts are net profit instead of earnings per share, so splits do not look like revisions; ``FEPS`` divides by
  current shares, ``sfe`` and ``REV6`` by market value instead of price.
* A revision always compares forecasts of the same fiscal year, also right after an annual report moves the forecast
  year on.
* Ratings use the 1 (strong buy) to 5 (sell) scale. Chinese brokers almost never rate below hold, so ``ConsRecomm`` is
  nearly always 0 or missing. ``UpRecomm`` and ``DownRecomm`` follow Barber et al. (2001) in reading ratings.
* ``ChNAnalyst`` covers every stock; the published test looks at small firms.
* ``EarningsStreak`` uses annual surprises (reported profit minus the mean forecast the day before the report), because
  Chinese brokers do not forecast quarters. It keeps the value until the next annual report, for at most 320 days.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from rquant.factors.extensions import kunquant_oap as op
from rquant.factors.extensions.kunquant_oap import cross_bucket, g, ratio
from rquant.factors.libraries.oap import MONTH, flag, positive, shift_rows
from rquant.factors.libraries.oap_extra import OAP_ANALYST, OAPAdditionLibrary, OAPShortInterest

STREAK_DAYS = 320


class OAPAnalystSignals(OAPShortInterest):
    @property
    def forecast(self):
        return self._array("an_np")

    @property
    def revision(self):
        """Change of the mean forecast for the same fiscal year over a month."""
        return self.forecast - self._array("an_np_before")

    @property
    def rating(self):
        return self._array("an_rating")

    @property
    def rating_change(self):
        """Positive when the mean rating got better over a month."""
        return shift_rows(self.rating, MONTH) - self.rating

    def _s_AnalystRevision(self):
        return ratio(self.forecast, positive(self._array("an_np_before")))

    def _s_ChangeInRecommendation(self):
        return self.rating_change

    def _s_ChForecastAccrual(self):
        high = cross_bucket(self._s_Accruals(), self.universe, 2) == 2
        return g.where(high & (self.revision != 0), flag(self.revision > 0, g.isfinite(self.revision)), g.nan)

    def _s_ChNAnalyst(self):
        brokers = positive(self._array("an_brokers"))
        before = shift_rows(brokers, 3 * MONTH)
        return flag(brokers < before, g.isfinite(brokers) & g.isfinite(before))

    def _s_FEPS(self):
        return ratio(self.forecast, positive(self._array("basic_total_share")))

    def _s_ForecastDispersion(self):
        return ratio(self._array("an_np_std"), g.abs(self.forecast))

    def _s_REV6(self):
        monthly = ratio(self.revision, shift_rows(self.cap_filled, MONTH))
        return sum(shift_rows(monthly, MONTH * j) for j in range(6))

    def _s_sfe(self):
        return self.forecast / self.cap

    def _s_ConsRecomm(self):
        return g.where(self.rating > 3, 1.0, g.where(self.rating <= 1.5, 0.0, g.nan))

    def _s_DownRecomm(self):
        return flag(self.rating_change < 0, g.isfinite(self.rating_change))

    def _s_UpRecomm(self):
        return flag(self.rating_change > 0, g.isfinite(self.rating_change))

    def _s_EarningsStreak(self):
        surprise = ratio(self._array("an_surprise"), shift_rows(self.cap_filled, 1))
        return op.state(
            [surprise],
            f"""
    ++s.row;
    const bool alive = s.reported >= 0 && s.row - s.reported <= {STREAK_DAYS};
    if (std::isfinite(x0)) {{
        s.streak = alive && x0 * s.last > 0;
        s.last = x0;
        s.reported = s.row;
    }}
    y = s.reported >= 0 && s.row - s.reported <= {STREAK_DAYS} && s.streak ? s.last : NAN;""",
            "double last; int row, reported; bool streak;",
            "s.last=NAN;s.row=-1;s.reported=-1;s.streak=false;",
        )

    def _s_Recomm_ShortInterest(self):
        rated = g.isfinite(self.rating)
        shorted = cross_bucket(g.where(rated, self.short_interest(), g.nan), self.universe, 5)
        rating = cross_bucket(g.where(g.isfinite(self.short_interest()), self.rating, g.nan), self.universe, 5)
        result = g.where((shorted == 1) & (rating == 1), 1.0, g.nan)
        return g.where((shorted == 5) & (rating == 5), 0.0, result)


class OAPAnalystLibrary(OAPAdditionLibrary):
    """The predictors that need Tushare ``report_rc``."""

    family = "oap_analyst"
    prefix = "oapa"
    catalog = OAP_ANALYST
    signals = OAPAnalystSignals

    def load_panels(
        self, canonical_root: Path, raw_root: Path, fundamentals: pd.DataFrame, dates: Any, instruments: Any
    ) -> tuple[dict[str, Any], dict[str, str]]:
        from rquant.data import oap_extra as data

        reports, entry = data.load_part(raw_root, "forecasts")
        panels = data.forecast_panels(reports, entry["first"], fundamentals, dates, instruments)
        return panels, {"forecasts": data.part_hash(entry)}
