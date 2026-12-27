"""Qlib's enhanced-indexing portfolio construction on RQuant data.

``EnhancedIndexingStrategy`` follows ``qlib.contrib.strategy.EnhancedIndexingStrategy`` step for step and solves the
same ``EnhancedIndexingOptimizer`` problem (maximise benchmark-relative expected return minus ``lamb`` times the
tracking variance, long only, fully invested, per-stock benchmark deviation and total turnover limits). Two inputs
come from RQuant instead of files Qlib expects to be prepared beforehand:

- The risk model is Qlib's ``StructuredCovEstimator`` (10 PCA statistical factors) fitted, on each signal date, to
  the trailing ``lookback`` daily returns of that date's universe, as ``examples/portfolio/prepare_riskdata.py``
  prepares Qlib's risk data: returns clipped per stock at their 2.5% and 97.5% quantiles.
- The benchmark is the universe's own float-cap-weighted index on the signal date (Tushare ``circ_mv``), so the same
  construction works for csi300, main and sh_main; Qlib reads a ``$<market>_weight`` provider field instead.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from rquant.errors import DataContractError

try:
    from qlib.contrib.strategy.signal_strategy import BaseSignalStrategy as _BaseSignalStrategy
    from qlib.contrib.strategy.signal_strategy import TopkDropoutStrategy as _TopkDropoutStrategy
    from qlib.contrib.strategy.signal_strategy import WeightStrategyBase as _WeightStrategyBase
except ImportError:  # pragma: no cover - Qlib is a locked dependency

    class _WeightStrategyBase:  # type: ignore[no-redef]
        pass

    class _TopkDropoutStrategy:  # type: ignore[no-redef]
        pass

    class _BaseSignalStrategy:  # type: ignore[no-redef]
        pass


class RiskModelData:
    """Daily prices, volumes and float caps behind the risk model, benchmark weights and tradability on a date."""

    def __init__(
        self,
        *,
        close: Any,
        volume: Any,
        float_cap: Any,
        lookback: int = 240,
        num_factors: int = 10,
    ) -> None:
        """``close`` (adjusted), ``volume`` and ``float_cap`` are frames of dates by instruments."""
        if lookback < 2:
            raise ValueError("lookback must be at least 2 trading days")
        if num_factors < 1:
            raise ValueError("num_factors must be at least 1")
        self.close = close.sort_index()
        self.volume = volume.reindex(index=self.close.index, columns=self.close.columns)
        self.float_cap = float_cap.reindex(index=self.close.index, columns=self.close.columns)
        self.lookback = lookback
        self.num_factors = num_factors
        self._cache: dict[Any, tuple[Any, Any, Any]] = {}

    def risk(self, date: Any, codes: list[str]) -> tuple[Any, Any, Any]:
        """Return factor exposures (codes x factors), factor covariance and specific volatility for ``codes``.

        The window is the ``lookback`` price rows ending on ``date``. Prices are carried over suspensions, so a
        suspended day returns zero and the move across it lands on the day trading resumes.
        """
        key = (date, tuple(codes))
        if key in self._cache:
            return self._cache[key]
        import numpy as np
        from qlib.model.riskmodel import StructuredCovEstimator

        position = self.close.index.get_indexer([date])[0]
        if position < 0:
            raise DataContractError(f"No prices on {date}")
        if position + 1 < self.lookback:
            raise DataContractError(f"Fewer than {self.lookback} price rows end on {date}")
        price = self.close.iloc[position + 1 - self.lookback : position + 1].reindex(columns=codes)
        returns = price.ffill().pct_change(fill_method=None)
        returns = returns.clip(returns.quantile(0.025), returns.quantile(0.975), axis=1)
        exposures, factor_cov, specific_var = StructuredCovEstimator(num_factors=self.num_factors).predict(
            returns, is_price=False, return_decomposed_components=True
        )
        result = (exposures, factor_cov, np.sqrt(specific_var))
        self._cache = {key: result}
        return result

    def benchmark_weight(self, date: Any, codes: list[str]) -> Any:
        """Float-cap weights of ``codes`` on ``date``, summing to one; a code without a cap weighs zero."""
        caps = self.float_cap.loc[date].reindex(codes)
        caps = caps.where(caps > 0).fillna(0.0)
        total = float(caps.sum())
        if total <= 0:
            raise DataContractError(f"No float market cap for the universe on {date}")
        return (caps / total).to_numpy(dtype=float)

    def tradable(self, date: Any, codes: list[str]) -> Any:
        """Whether each code traded on ``date`` (positive volume), Qlib's test for a stock it may rebalance."""
        return self.volume.loc[date].reindex(codes).gt(0).to_numpy()


class OptimizationLog:
    """Rows ``EnhancedIndexingStrategy`` appends per rebalance. Qlib copies the lists and dicts of a strategy config
    before building the strategy, so a log the caller reads back afterwards has to be an object of its own."""

    def __init__(self) -> None:
        self.rows: list[dict[str, Any]] = []


class EnhancedIndexingStrategy(_WeightStrategyBase):  # type: ignore[misc,valid-type]
    """Qlib's enhanced-indexing strategy with an in-memory risk model and the universe's float-cap benchmark."""

    def __init__(
        self,
        *,
        risk_data: RiskModelData,
        optimizer_kwargs: dict[str, Any] | None = None,
        optimization_log: OptimizationLog | None = None,
        **kwargs: Any,
    ):
        from qlib.contrib.strategy.optimizer import EnhancedIndexingOptimizer

        super().__init__(**kwargs)
        self.risk_data = risk_data
        self.optimizer = EnhancedIndexingOptimizer(**(optimizer_kwargs or {}))
        self.optimization_log = optimization_log or OptimizationLog()
        self.optimizations = self.optimization_log.rows

    def generate_target_weight_position(
        self, score: Any, current: Any, trade_start_time: Any, trade_end_time: Any
    ) -> dict[str, float] | None:
        import numpy as np

        trade_step = self.trade_calendar.get_trade_step()
        signal_date, _ = self.trade_calendar.get_step_time(trade_step, shift=1)
        if hasattr(score, "columns"):
            score = score.iloc[:, 0]
        score = score.dropna()
        universe = sorted(set(score.index).intersection(self.risk_data.close.columns))
        if not universe:
            return None
        exposures, factor_cov, specific_risk = self.risk_data.risk(signal_date, universe)
        expected = score.reindex(universe).to_numpy(dtype=float)

        # A holding outside today's universe gets no target weight, so it is sold when it can be.
        held = current.get_stock_weight_dict(only_stock=False)
        current_weight = np.array([held.get(stock, 0.0) for stock in universe], dtype=float)
        current_weight = current_weight / self.get_risk_degree(trade_step)
        benchmark = self.risk_data.benchmark_weight(signal_date, universe)
        force_hold = ~self.risk_data.tradable(signal_date, universe)

        weight = self.optimizer(
            r=expected,
            F=exposures,
            cov_b=factor_cov,
            var_u=specific_risk**2,
            w0=current_weight,
            wb=benchmark,
            mfh=force_hold,
            mfs=np.zeros(len(universe), dtype=bool),
        )
        failed = not np.isfinite(weight).all() or weight.sum() <= 0
        if failed:
            # Qlib's optimiser returns the current weights when ECOS fails twice; on an empty book that is nothing to
            # hold, so the benchmark weights (feasible under every limit) stand in.
            weight = benchmark.copy()
        active = weight - benchmark
        exposure = active @ exposures
        names = getattr(self.risk_data, "factor_names", None)
        named = {}
        if names is not None:
            industries = [position for position, name in enumerate(names) if name.startswith("industry_")]
            named = {
                "max_industry_active": float(np.abs(exposure[industries]).max()),
                "size_active": float(exposure[names.index("size")]),
            }
        self.optimizations.append(
            {
                "datetime": trade_start_time,
                "universe": len(universe),
                "solved": not failed,
                "holdings": int((weight > 0).sum()),
                "turnover": float(np.abs(weight - current_weight).sum()),
                "active_share": float(np.abs(active).sum() / 2.0),
                "tracking_error": float(
                    np.sqrt(
                        max(
                            0.0,
                            exposure @ factor_cov @ exposure
                            + (specific_risk**2) @ (active**2),
                        )
                    )
                    / 100.0
                    * np.sqrt(252.0)
                ),
                **named,
            }
        )
        return {stock: float(value) for stock, value in zip(universe, weight, strict=True) if value > 0}


class RebalancingLiquidationMixin:
    """Trade every ``rebalance_days`` trading days and sell everything on the last step.

    Rebalancing keeps the signal of every ``rebalance_days``-th trading day from its first date: Qlib strategies place
    no orders on a step whose previous day has no signal, so the book stays untouched between rebalances. On the final
    step every holding held at least ``hold_thresh`` steps (one when the strategy has none) is sold if it can trade.
    """

    def __init__(self, *, rebalance_days: int = 1, **kwargs: Any) -> None:
        if rebalance_days < 1:
            raise ValueError(f"rebalance_days must be at least 1, got {rebalance_days}")
        if rebalance_days > 1 and hasattr(kwargs.get("signal"), "index"):
            kwargs["signal"] = keep_rebalance_dates(kwargs["signal"], rebalance_days)
        self.rebalance_days = rebalance_days
        super().__init__(**kwargs)

    def generate_trade_decision(self, execute_result: Any = None) -> Any:
        from qlib.backtest.decision import Order, OrderDir, TradeDecisionWO

        trade_step = self.trade_calendar.get_trade_step()
        if trade_step + 1 < self.trade_calendar.get_trade_len():
            return super().generate_trade_decision(execute_result)

        trade_start, trade_end = self.trade_calendar.get_step_time(trade_step)
        orders = []
        for stock in sorted(self.trade_position.get_stock_list()):
            held_steps = self.trade_position.get_stock_count(stock, bar=self.trade_calendar.get_freq())
            if held_steps < getattr(self, "hold_thresh", 1):
                continue
            if not self.trade_exchange.is_stock_tradable(
                stock_id=stock,
                start_time=trade_start,
                end_time=trade_end,
                direction=OrderDir.SELL,
            ):
                continue
            amount = self.trade_position.get_stock_amount(stock)
            order = Order(
                stock_id=stock,
                amount=amount,
                start_time=trade_start,
                end_time=trade_end,
                direction=Order.SELL,
            )
            if self.trade_exchange.check_order(order):
                orders.append(order)
        return TradeDecisionWO(orders, self)


def keep_rebalance_dates(signal: Any, every: int) -> Any:
    """The rows of ``signal`` (on a <datetime, instrument> index) dated on every ``every``-th trading day of the
    provider calendar, counted from the signal's first date."""
    import pandas as pd
    from qlib.data import D

    days = signal.index.get_level_values("datetime")
    calendar = D.calendar(start_time=days.min(), end_time=days.max(), freq="day")
    kept = signal[days.isin(pd.DatetimeIndex(pd.to_datetime(list(calendar))[::every]))]
    if len(kept) == 0:
        raise DataContractError("No predictions fall on a rebalance date")
    return kept


class LiquidatingTopkDropoutStrategy(RebalancingLiquidationMixin, _TopkDropoutStrategy):  # type: ignore[misc]
    """Qlib's ``TopkDropoutStrategy`` with a rebalance interval and a final liquidation."""


class _BuyBlockedSignal:
    """``signal`` without the day's ``blocked`` stocks, except those ``held()`` lists.

    A blocked stock is never a candidate to buy; one already held keeps its score, so it is ranked and sold like any
    other holding. (An exchange buy limit would not do: Qlib skips stocks with one when it picks what to sell.)
    """

    def __init__(self, signal: Any, blocked: Any, held: Callable[[], list[str]]) -> None:
        self.signal, self.held = signal, held
        self.blocked = {day: set(rows) for day, rows in blocked.groupby("datetime")["instrument"]}

    def get_signal(self, start_time: Any, end_time: Any) -> Any:
        scores = self.signal.get_signal(start_time=start_time, end_time=end_time)
        blocked = self.blocked.get(start_time.normalize())
        if scores is None or not blocked:
            return scores
        return scores[~scores.index.isin(blocked.difference(self.held()))]


class BuyBlockTopkDropoutStrategy(LiquidatingTopkDropoutStrategy):
    """``LiquidatingTopkDropoutStrategy`` that never buys the (``datetime`` of the signal, ``instrument``) rows of the
    ``no_buy`` frame."""

    def __init__(self, *, no_buy: Any, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.signal = _BuyBlockedSignal(self.signal, no_buy, lambda: self.trade_position.get_stock_list())


def daily_zscore(scores: Any) -> Any:
    """One day's scores minus their mean, over their standard deviation (zero when every score is the same)."""
    std = float(scores.std())
    if not std > 0:
        return scores * 0.0
    return (scores - scores.mean()) / std


class ScoreRulesMixin:
    """Two extra rules on top of ``TopkDropoutStrategy`` (``only_tradable``, sell the bottom, buy the top):

    - ``min_score_z``: buy a stock only when its score is at least this many standard deviations above the day's mean
      score. A skipped buy leaves its share of the cash uninvested; the empty slot is offered again the next day.
      The daily z-score keeps the line comparable across walk-forward windows, whose models score on different
      scales (a window with few trees has a narrow score range).
    - ``exit_rank_pct``: also sell every holding whose score ranks below the top ``exit_rank_pct`` of the day's
      scored stocks (0.2 = outside the top 20%), however many that is; each is replaced like a dropped stock.

    Everything else (which of the ``n_drop`` bottom holdings are sold, equal cash per buy, ``hold_thresh``, limit
    rules) is Qlib's ``TopkDropoutStrategy.generate_trade_decision``.
    """

    def __init__(
        self, *, min_score_z: float | None = None, exit_rank_pct: float | None = None, **kwargs: Any
    ) -> None:
        if exit_rank_pct is not None and not 0 < exit_rank_pct < 1:
            raise ValueError(f"exit_rank_pct must be in (0, 1), got {exit_rank_pct}")
        self.min_score_z = min_score_z
        self.exit_rank_pct = exit_rank_pct
        super().__init__(**kwargs)

    def generate_trade_decision(self, execute_result: Any = None) -> Any:
        if self.min_score_z is None and self.exit_rank_pct is None:
            return super().generate_trade_decision(execute_result)
        import copy

        import pandas as pd
        from qlib.backtest.decision import Order, OrderDir, TradeDecisionWO

        trade_step = self.trade_calendar.get_trade_step()
        trade_start, trade_end = self.trade_calendar.get_step_time(trade_step)
        pred_start, pred_end = self.trade_calendar.get_step_time(trade_step, shift=1)
        pred_score = self.signal.get_signal(start_time=pred_start, end_time=pred_end)
        if isinstance(pred_score, pd.DataFrame):
            pred_score = pred_score.iloc[:, 0]
        if pred_score is None:
            return TradeDecisionWO([], self)

        def tradable(code: str, direction: Any = None) -> bool:
            return bool(
                self.trade_exchange.is_stock_tradable(
                    stock_id=code, start_time=trade_start, end_time=trade_end, direction=direction
                )
            )

        def first_n(codes: Any, n: int) -> list[str]:
            chosen: list[str] = []
            for code in codes:
                if len(chosen) >= n:
                    break
                if tradable(code):
                    chosen.append(code)
            return chosen

        def last_n(codes: Any, n: int) -> list[str]:
            return first_n(list(codes)[::-1], n)[::-1]

        current = copy.deepcopy(self.trade_position)
        cash = current.get_cash()
        holdings = current.get_stock_list()
        last = pred_score.reindex(holdings).sort_values(ascending=False).index
        # Scored holdings outside the top exit_rank_pct, sold on top of the dropout. Unscored holdings already rank
        # last for the dropout, as in Qlib.
        forced: list[str] = []
        if self.exit_rank_pct is not None:
            rank = pred_score.rank(ascending=False, pct=True, method="max").reindex(last)
            forced = [code for code in last if rank[code] > self.exit_rank_pct and tradable(code)]
        today = first_n(
            pred_score[~pred_score.index.isin(last)].sort_values(ascending=False).index,
            self.n_drop + len(forced) + self.topk - len(last),
        )
        comb = pred_score.reindex(last.union(pd.Index(today))).sort_values(ascending=False).index
        dropped = set(last_n(comb, self.n_drop))
        sell = [code for code in last if code in dropped or code in forced]
        buy = today[: len(sell) + self.topk - len(last)]

        sell_orders = []
        for code in holdings:
            if code not in sell:
                continue
            if not tradable(code, None if self.forbid_all_trade_at_limit else OrderDir.SELL):
                continue
            if current.get_stock_count(code, bar=self.trade_calendar.get_freq()) < self.hold_thresh:
                continue
            order = Order(
                stock_id=code,
                amount=current.get_stock_amount(code=code),
                start_time=trade_start,
                end_time=trade_end,
                direction=Order.SELL,
            )
            if self.trade_exchange.check_order(order):
                sell_orders.append(order)
                trade_value, trade_cost, _ = self.trade_exchange.deal_order(order, position=current)
                cash += trade_value - trade_cost

        # Equal cash per intended buy; a buy below the score line keeps its share as cash.
        value = cash * self.risk_degree / len(buy) if buy else 0.0
        if self.min_score_z is not None and buy:
            z = daily_zscore(pred_score)
            buy = [code for code in buy if z[code] >= self.min_score_z]
        buy_orders = []
        for code in buy:
            if not tradable(code, None if self.forbid_all_trade_at_limit else OrderDir.BUY):
                continue
            price = self.trade_exchange.get_deal_price(
                stock_id=code, start_time=trade_start, end_time=trade_end, direction=OrderDir.BUY
            )
            factor = self.trade_exchange.get_factor(stock_id=code, start_time=trade_start, end_time=trade_end)
            amount = self.trade_exchange.round_amount_by_trade_unit(value / price, factor)
            buy_orders.append(
                Order(stock_id=code, amount=amount, start_time=trade_start, end_time=trade_end, direction=Order.BUY)
            )
        return TradeDecisionWO(sell_orders + buy_orders, self)


class ScoreRuleTopkDropoutStrategy(  # type: ignore[misc]
    RebalancingLiquidationMixin, ScoreRulesMixin, _TopkDropoutStrategy
):
    """``LiquidatingTopkDropoutStrategy`` with a buy score line and a rank exit (``ScoreRulesMixin``)."""


class ScoreLineEqualWeightStrategy(RebalancingLiquidationMixin, _BaseSignalStrategy):  # type: ignore[misc]
    """Hold every stock whose score is at least ``min_score_z`` daily standard deviations above the day's mean score,
    equally weighted and fully invested; hold cash on a day when no stock passes the line.

    Each day the target is ``risk_degree`` times the book value split equally over the stocks above the line. A
    holding below the line (or no longer scored) is sold. A stock above the line that is not held is bought at the
    target. A holding above the line is only resized when it is outside ``band`` of the target (0.5: below half or
    above one and a half times the target), so small drifts do not trade every day. When the cash after the sales
    does not cover every buy, the buys are scaled down together. Limit and suspension rules, T+1 (``hold_thresh``)
    and lot rounding are the exchange's, as in Qlib's ``TopkDropoutStrategy``.
    """

    def __init__(self, *, min_score_z: float, band: float = 0.5, hold_thresh: int = 1, **kwargs: Any) -> None:
        import math

        if not math.isfinite(min_score_z):
            raise ValueError(f"min_score_z must be a finite number, got {min_score_z}")
        if not 0 <= band < 1:
            raise ValueError(f"band must be in [0, 1), got {band}")
        self.min_score_z = min_score_z
        self.band = band
        self.hold_thresh = hold_thresh
        super().__init__(**kwargs)

    def generate_trade_decision(self, execute_result: Any = None) -> Any:
        import copy

        import pandas as pd
        from qlib.backtest.decision import Order, OrderDir, TradeDecisionWO

        trade_step = self.trade_calendar.get_trade_step()
        trade_start, trade_end = self.trade_calendar.get_step_time(trade_step)
        pred_start, pred_end = self.trade_calendar.get_step_time(trade_step, shift=1)
        pred_score = self.signal.get_signal(start_time=pred_start, end_time=pred_end)
        if isinstance(pred_score, pd.DataFrame):
            pred_score = pred_score.iloc[:, 0]
        if pred_score is None:
            return TradeDecisionWO([], self)
        pred_score = pred_score.dropna()

        def tradable(code: str, direction: Any) -> bool:
            return bool(
                self.trade_exchange.is_stock_tradable(
                    stock_id=code, start_time=trade_start, end_time=trade_end, direction=direction
                )
            )

        def price(code: str, direction: Any) -> float:
            return float(
                self.trade_exchange.get_deal_price(
                    stock_id=code, start_time=trade_start, end_time=trade_end, direction=direction
                )
            )

        def lots(code: str, value: float, direction: Any) -> float:
            factor = self.trade_exchange.get_factor(stock_id=code, start_time=trade_start, end_time=trade_end)
            return float(self.trade_exchange.round_amount_by_trade_unit(value / price(code, direction), factor))

        current = copy.deepcopy(self.trade_position)
        z = daily_zscore(pred_score)
        passing = list(z[z >= self.min_score_z].sort_values(ascending=False).index)
        target = current.calculate_value() * self.risk_degree / len(passing) if passing else 0.0
        low, high = (1 - self.band) * target, (1 + self.band) * target

        sell_orders = []
        cash = current.get_cash()
        for code in current.get_stock_list():
            # A suspended stock has no deal price, so tradability is checked before sizing the sale.
            if not tradable(code, OrderDir.SELL):
                continue
            amount = float(current.get_stock_amount(code=code))
            if code in passing:
                held_value = amount * float(current.get_stock_price(code))
                if held_value <= high:
                    continue
                amount = min(amount, lots(code, held_value - target, OrderDir.SELL))
            if amount <= 0:
                continue
            if current.get_stock_count(code, bar=self.trade_calendar.get_freq()) < self.hold_thresh:
                continue
            order = Order(
                stock_id=code, amount=amount, start_time=trade_start, end_time=trade_end, direction=Order.SELL
            )
            if self.trade_exchange.check_order(order):
                sell_orders.append(order)
                trade_value, trade_cost, _ = self.trade_exchange.deal_order(order, position=current)
                cash += trade_value - trade_cost

        wanted: dict[str, float] = {}
        held = set(current.get_stock_list())
        for code in passing:
            held_value = (
                float(current.get_stock_amount(code=code)) * float(current.get_stock_price(code))
                if code in held
                else 0.0
            )
            if code in held and held_value >= low:
                continue
            if tradable(code, OrderDir.BUY):
                wanted[code] = target - held_value
        scale = min(1.0, cash * self.risk_degree / sum(wanted.values())) if wanted else 0.0
        buy_orders = []
        for code, value in wanted.items():
            amount = lots(code, value * scale, OrderDir.BUY)
            if amount > 0:
                buy_orders.append(
                    Order(
                        stock_id=code, amount=amount, start_time=trade_start, end_time=trade_end, direction=Order.BUY
                    )
                )
        return TradeDecisionWO(sell_orders + buy_orders, self)


class LiquidatingEnhancedIndexingStrategy(RebalancingLiquidationMixin, EnhancedIndexingStrategy):  # type: ignore[misc]
    """``EnhancedIndexingStrategy`` with a rebalance interval and a final liquidation."""
