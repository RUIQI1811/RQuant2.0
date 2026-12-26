from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any

import pandas as pd

from rquant.errors import DataContractError

STAMP_TAX_CHANGE_DATE = date(2023, 8, 28)


@dataclass(frozen=True)
class AshareCostModel:
    commission_rate: float = 0.0003
    minimum_commission: float = 5.0
    stamp_tax_before: float = 0.001
    stamp_tax_after: float = 0.0005

    def commission(self, trade_value: float) -> float:
        if trade_value <= 0:
            return 0.0
        return max(self.minimum_commission, trade_value * self.commission_rate)

    def stamp_tax(self, trade_value: float, trade_date: date, *, is_sell: bool) -> float:
        if not is_sell or trade_value <= 0:
            return 0.0
        rate = self.stamp_tax_after if trade_date >= STAMP_TAX_CHANGE_DATE else self.stamp_tax_before
        return trade_value * rate

    def total(self, trade_value: float, trade_date: date, *, is_sell: bool) -> float:
        return self.commission(trade_value) + self.stamp_tax(trade_value, trade_date, is_sell=is_sell)


IMPACT_WINDOW = 20
# Known before the trade date's open: the standard deviation of daily returns and the mean CNY turnover of the last
# IMPACT_WINDOW trading days. Qlib skips suspended days inside the window.
IMPACT_FIELDS = {
    "volatility": f"Ref(Std($close/Ref($close,1)-1,{IMPACT_WINDOW}),1)",
    "turnover": f"Ref(Mean($amount,{IMPACT_WINDOW}),1)",
}


class SquareRootImpact:
    """One-way cost ratio ``coefficient * volatility * sqrt(trade value / mean daily turnover)``.

    ``volatility`` and ``turnover`` are date x instrument frames of ``IMPACT_FIELDS``. A stock without a usable value
    (back from a long suspension) takes its last known one, else the day's median across stocks.
    """

    def __init__(self, coefficient: float, volatility: pd.DataFrame, turnover: pd.DataFrame) -> None:
        self.coefficient = coefficient
        self.volatility = _fill(volatility)
        self.turnover = _fill(turnover.where(turnover > 0))

    def ratio(self, instrument: str, trade_date: Any, trade_value: float) -> float:
        day = pd.Timestamp(trade_date).normalize()
        volatility = float(self.volatility.at[day, instrument])
        turnover = float(self.turnover.at[day, instrument])
        if not (math.isfinite(volatility) and math.isfinite(turnover)):
            raise DataContractError(f"No volatility or turnover before {day:%Y-%m-%d} to charge {instrument}'s impact")
        return self.coefficient * volatility * math.sqrt(trade_value / turnover)


def _fill(panel: pd.DataFrame) -> pd.DataFrame:
    filled = panel.sort_index().ffill()
    medians = panel.median(axis=1).ffill()
    return filled.apply(lambda column: column.fillna(medians))


try:
    from qlib.backtest.decision import Order
    from qlib.backtest.exchange import Exchange
except ImportError:
    Order = None  # type: ignore[assignment]
    Exchange = object  # type: ignore[assignment,misc]


class AshareExchange(Exchange):  # type: ignore[misc,valid-type]
    """Qlib Exchange with commission minimum and date-aware sell stamp tax."""

    def __init__(
        self,
        *args: Any,
        cost_model: AshareCostModel | dict[str, float] | None = None,
        impact: SquareRootImpact | None = None,
        **kwargs: Any,
    ) -> None:
        """``cost_model`` may be the fields of an ``AshareCostModel``, as a workflow file gives them.
        ``impact`` adds square-root market impact to every trade's cost."""
        if isinstance(cost_model, dict):
            cost_model = AshareCostModel(**cost_model)
        self.cost_model = cost_model or AshareCostModel()
        self.impact = impact
        kwargs.setdefault("open_cost", self.cost_model.commission_rate)
        kwargs.setdefault("close_cost", self.cost_model.commission_rate + self.cost_model.stamp_tax_before)
        kwargs.setdefault("min_cost", self.cost_model.minimum_commission)
        kwargs.setdefault("trade_unit", 100)
        kwargs.setdefault("deal_price", "$open")
        kwargs.setdefault("limit_threshold", ("$limit_buy", "$limit_sell"))
        super().__init__(*args, **kwargs)

    def _calc_trade_info_by_order(self, order: Any, position: Any, dealt_order_amount: dict[Any, Any]) -> Any:
        trade_price, trade_value, _ = self._deal_with_impact_reserved(order, position, dealt_order_amount)
        value = abs(float(trade_value))
        if value <= 1e-5:
            # Qlib charges nothing for an order that did not deal.
            return trade_price, trade_value, 0.0
        trade_date = _as_date(order.start_time)
        is_sell = bool(order.direction == Order.SELL)
        cost = self.cost_model.total(value, trade_date, is_sell=is_sell)
        cost += value * self._impact_ratio(order, float(trade_price), value)
        if self.impact is not None:
            cost += value * self.impact.ratio(order.stock_id, order.start_time, value)
        return trade_price, trade_value, cost

    def _deal_with_impact_reserved(self, order: Any, position: Any, dealt_order_amount: dict[Any, Any]) -> Any:
        """Qlib's fill, sizing a buy so that the cash also covers the impact of the full order."""
        if self.impact is None or order.direction != Order.BUY:
            return super()._calc_trade_info_by_order(order, position, dealt_order_amount)
        price = self.get_deal_price(order.stock_id, order.start_time, order.end_time, direction=order.direction)
        wanted = float(order.amount) * float(price)
        open_cost = self.open_cost
        self.open_cost = open_cost + self.impact.ratio(order.stock_id, order.start_time, wanted)
        try:
            return super()._calc_trade_info_by_order(order, position, dealt_order_amount)
        finally:
            self.open_cost = open_cost

    def _impact_ratio(self, order: Any, trade_price: float, trade_value: float) -> float:
        """Qlib's quadratic market-impact ratio, re-applied because the base cost is replaced above."""
        if not self.impact_cost:
            return 0.0
        volume = self.get_volume(order.stock_id, order.start_time, order.end_time)
        daily_value = float(volume) * trade_price if volume is not None else float("nan")
        if not daily_value or daily_value != daily_value:
            return float(self.impact_cost)
        return float(self.impact_cost) * (trade_value / daily_value) ** 2


def _as_date(value: Any) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    try:
        return value.to_pydatetime().date()
    except AttributeError:
        return datetime.fromisoformat(str(value)).date()


def round_buy_shares(shares: float, trade_unit: int = 100) -> int:
    if shares <= 0:
        return 0
    return int(shares // trade_unit * trade_unit)


def is_open_limit_blocked(raw_open: float, limit_price: float, *, buy: bool) -> bool:
    if raw_open != raw_open or limit_price != limit_price:
        return True
    return round(raw_open, 2) >= round(limit_price, 2) if buy else round(raw_open, 2) <= round(limit_price, 2)
