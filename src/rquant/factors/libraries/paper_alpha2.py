"""paper_alpha2: a second batch of published A-share factors, from the 2020-2026 literature search of 2026-12-22.

About 6,400 records (OpenAlex, arXiv, IDEAS, web search) were screened down to 273 papers. This list holds the ideas
that need only daily data the project already has and that no jq240 or paper_alpha column covers. It was fixed on
2026-12-22 before any column was computed or backtested; no factor was chosen by its returns in this project. The code
was written independently from the published descriptions; nothing was copied.

Overnight, intraday and momentum:

* ``intraday_20``: intraday returns reverse in the cross-section (Borsa Istanbul Review 2023);
* ``overnight_20``: high overnight returns predict low returns (International Review of Economics & Finance 2021);
* ``intraday_mom_240``, ``overnight_mom_240``: Bai, Wu and Ke (Journal of Finance and Economics [Caijing Yanjiu], 2020)
  and "The nexus of overnight trend and asset prices in China" (JEDC 2024): the two halves of 12-1 momentum;
* ``low_open_high_20``: Wang, Zhang and Zhu (China Journal of Economics 2022): share of days that open down and rise;
* ``mom_no_limit_240``: Liu, Wu and Zhu (Economic Modelling 2022): 12-1 momentum without the days touching the upper
  limit;
* ``same_weekday_60``: same-weekday momentum (International Review of Economics & Finance 2026). Here: the mean
  return over 60 rows of the weekday after today's, which is the next session's except before a holiday.

Turnover:

* ``turn_order_60``: chronological turnover ordering, CTO3 (International Review of Financial Analysis 2024);
* ``turn_reversal_20``: Yuanda Securities (2026-09-30): the month's daily returns weighted by turnover.

Peers and behaviour:

* ``dev_salience_20``: deviation salience (Pacific-Basin Finance Journal 2025). Here signed: the 20-day return minus
  its sector's mean over the sum of their absolute values and 0.1, the constant of salience theory;
* ``regret_sector_20``, ``regret_size_20``: investor regret (Global Finance Journal 2025; Atilgan et al., International
  Review of Financial Analysis 2025; after Arisoy, Bali and Tang 2024): the best 20-day return in the stock's sector,
  or in its twentieth of the universe by market value, minus its own;
* ``prospect_250``: prospect theory value (Borsa Istanbul Review 2026, after Barberis, Mukherjee and Wang 2016) of 250
  daily returns in excess of the market mean.

Tails and betas:

* ``imax_20``: the largest CH-3 residual (Applied Economics 2025) of 20 days, from a 60-day regression;
* ``es5_250``: mean of the worst 5% of 250 daily returns (Emerging Markets Finance and Trade 2026);
* ``tail_asym_250``: Pacific-Basin Finance Journal 2022, after Jiang, Wu, Zhou and Zhu (2020): share of days more than
  one standard deviation above the mean minus the share below it;
* ``beta_disp_250``: dispersion of beta estimates (International Review of Economics & Finance 2022). The paper uses 27
  estimates, this column 12: 60, 120 and 250 days, 1- and 5-day returns, equal- and value-weighted market.

Characteristics against their own past:

* ``dev_bp``, ``dev_sp``, ``dev_turn``, ``dev_vol``, ``dev_illiq``: Yang, Ge and Li (Peking University working paper
  C-2025-12-1): deviation of a characteristic from its long-run mean, here the log ratio to the 250-day mean;
* ``bp_chg_20``: change of book-to-market over a month (China Journal of Econometrics 2025, "risk perception").

The papers sort monthly; every column here is a rolling daily one, and for most English papers only the abstract could
be read, so the windows are this project's choice. Windows run over the stock's own quoted days except in
``same_weekday_60``. Cross-sectional means use the research universe's members of the day. Missing without a quote.
"""

from __future__ import annotations

import importlib
import inspect
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from rquant.factors.extensions import kunquant_panel as k
from rquant.factors.libraries.base import FactorLibrary, FactorSpec
from rquant.factors.libraries.paper_alpha import cross, market_mean, past_window, return_over, simple_return
from rquant.factors.libraries.rdagent_v1 import trading_window
from rquant.factors.libraries.rdagent_v2 import overnight_log_return
from rquant.io import stable_hash

MONTH = 20
YEAR = 240
LONG = 250
ORDER_WINDOW = 60
RESIDUAL_WINDOW = 60
SIZE_GROUPS = 20
SALIENCE_THETA = 0.1
WORST_DAYS = 12  # 5% of 250
# Tversky and Kahneman (1992).
GAIN_POWER, LOSS_AVERSION, GAIN_WEIGHT, LOSS_WEIGHT = 0.88, 2.25, 0.61, 0.69
BETA_WINDOWS = (60, 120, 250)
CH3 = ("mkt", "smb", "vmg")

# (source name, lookback in rows, description).
PAPER_ALPHA2: tuple[tuple[str, int, str], ...] = (
    ("intraday_20", 20, "mean open-to-close log return, 20 days"),
    ("overnight_20", 21, "mean previous-close-to-open log return, 20 days"),
    ("intraday_mom_240", 240, "mean open-to-close log return, days 240 to 21 back"),
    ("overnight_mom_240", 241, "mean previous-close-to-open log return, days 240 to 21 back"),
    ("low_open_high_20", 21, "share of 20 days with a negative overnight and a positive intraday return"),
    ("mom_no_limit_240", 241, "log return of days 240 to 21 back, leaving out days touching the upper limit"),
    ("same_weekday_60", 61, "mean log return of the next weekday's sessions within 60 calendar rows"),
    ("turn_order_60", 60, "correlation of the turnover rate with time, 60 days"),
    ("turn_reversal_20", 21, "turnover-weighted mean daily return, 20 days"),
    ("dev_salience_20", 21, "20-day return minus the sector mean, over the sum of both absolute values and 0.1"),
    ("regret_sector_20", 21, "highest 20-day return of the sector minus the own one"),
    ("regret_size_20", 21, "highest 20-day return of the market-value group minus the own one"),
    ("prospect_250", 251, "prospect theory value of 250 daily returns in excess of the market mean"),
    ("imax_20", 61, "largest residual of 20 days in a 60-day CH-3 regression"),
    ("es5_250", 251, "mean of the 12 lowest daily returns of 250"),
    ("tail_asym_250", 251, "share of 250 days above mean + 1 sd minus the share below mean - 1 sd"),
    ("beta_disp_250", 251, "standard deviation of 12 beta estimates"),
    ("dev_bp", 250, "log book-to-market over its 250-day mean"),
    ("dev_sp", 250, "log sales-to-price over its 250-day mean"),
    ("dev_turn", 269, "log 20-day mean turnover rate over its 250-day mean"),
    ("dev_vol", 270, "log 20-day return volatility over its 250-day mean"),
    ("dev_illiq", 270, "log 20-day Amihud illiquidity over its 250-day mean"),
    ("bp_chg_20", 21, "20-day change of book-to-market"),
)
PAPER_ALPHA2_NAMES = tuple(row[0] for row in PAPER_ALPHA2)

# Ideas from the same search left out, with the reason. Decided before any column was tested.
PAPER_ALPHA2_SKIPPED: dict[str, str] = {
    "contract_liabilities": "needs the contract_liab statement line, which is not synced; every statement set would "
                            "have to be rebuilt",
    "maturity_mismatch": "needs the cash received from disposing of long-term assets, which is not synced",
    "small_trade_share": "the paper's trade-size cut-offs could not be read, and Tushare's order sizes differ",
    "smart_money_3": "needs a new pass over the minute bars",
    "intraday_weighted_amihud": "needs a new pass over the minute bars and the exact time weights",
    "genetic_formulas": "Orient Securities' ten mined formulas have no economic argument",
    "firm_productivity": "a 2024 and a 2025 paper report opposite signs",
    "margin_buying_intensity": "two 2026 papers disagree, and alt_flow found nothing in margin data",
    "stock_ambiguity": "a 2024 and a 2026 paper report opposite signs",
    "growth_anchored_reversal": "a combination of two jq240 columns, which the trees can form",
    "price_conditional_momentum": "a combination of two jq240 columns, which the trees can form",
    "return_seasonality": "already in oap and jkp153 (same calendar month)",
    "consistent_belief_momentum": "the definition of the belief indicator could not be read",
    "extreme_correlation": "the exact estimator could not be read",
    "peer_links": "analyst, supply-chain, patent, news and co-search links need data this project has no access to",
}

def group_statistic(value: Any, label: Any, universe: Any, statistic: str) -> Any:
    """The ``mean`` or ``max`` of ``value`` over the members of the stock's ``label`` group, itself included."""
    update = {
        "mean": "g.first += v; g.second += 1;",
        "max": "g.first = g.second > 0 ? std::max(g.first, v) : v; g.second = 1;",
    }
    return cross(
        f"""
        std::vector<std::pair<long long, std::pair<double, double>>> groups;
        auto find = [&](double key) -> std::pair<double, double>& {{
            const long long wanted = std::llround(key);
            for (auto& entry : groups) if (entry.first == wanted) return entry.second;
            groups.push_back({{wanted, {{0.0, 0.0}}}});
            return groups.back().second;
        }};
        for (size_t j = 0; j < num_stocks; ++j)
            if (input_2[j] > 0 && std::isfinite(input_0[j]) && std::isfinite(input_1[j])) {{
                auto& g = find(input_1[j]); const double v = input_0[j]; {update[statistic]}
            }}
        for (size_t i = 0; i < num_stocks; ++i) {{
            output_0[i] = NAN;
            if (!std::isfinite(input_1[i])) continue;
            const auto& g = find(input_1[i]);
            if (g.second > 0) output_0[i] = {"g.first / g.second" if statistic == "mean" else "g.first"};
        }}""",
        value,
        label,
        universe,
    )


def quantile_group(value: Any, universe: Any, groups: int) -> Any:
    """The stock's group, 0 to ``groups - 1``, by the share of the universe's members with a lower ``value``."""
    return cross(
        f"""
        std::vector<double> sorted;
        for (size_t j = 0; j < num_stocks; ++j)
            if (input_1[j] > 0 && std::isfinite(input_0[j])) sorted.push_back(input_0[j]);
        std::sort(sorted.begin(), sorted.end());
        for (size_t i = 0; i < num_stocks; ++i) {{
            output_0[i] = NAN;
            if (sorted.empty() || !std::isfinite(input_0[i])) continue;
            const size_t below = std::lower_bound(sorted.begin(), sorted.end(), (double)input_0[i]) - sorted.begin();
            output_0[i] = std::min<size_t>(below * {groups} / sorted.size(), {groups - 1});
        }}""",
        value,
        universe,
    )


def same_weekday(value: Any, weekday: Any, rows: int, minimum: int) -> Any:
    """Mean ``value`` over the last ``rows`` calendar rows that fell on the weekday after the current row's."""
    return k.cpp_state(
        [value, weekday],
        f"s.value[s.next] = x0; s.day[s.next] = x1; s.next = (s.next + 1) % {rows}; "
        "const {T} target = x1 >= 4 ? 0 : x1 + 1; {T} total = 0; int count = 0; "
        f"for (int i = 0; i < {rows}; ++i) if (s.day[i] == target && std::isfinite(s.value[i])) "
        "{ total += s.value[i]; ++count; } "
        f"y = count >= {minimum} ? total / count : NAN;",
        members=f"{{T}} value[{rows}]; {{T}} day[{rows}]; int next;",
        init=f"for (int i = 0; i < {rows}; ++i) s.value[i] = s.day[i] = NAN; s.next = 0;",
    )


def early_mean(value: Any) -> Any:
    """Mean of ``value`` over the last ``YEAR`` days without the most recent ``MONTH``."""
    early = YEAR - MONTH
    return past_window([value], YEAR, f"y = 0; for (int i = 0; i < {early}; ++i) y += w0[i] / {early};")


def over_long_mean(value: Any) -> Any:
    """``log(value / its mean over LONG days)``."""
    return past_window(
        [value],
        LONG,
        f"double m = 0; for (int i = 0; i < {LONG}; ++i) m += w0[i] / {LONG}; "
        f"y = (m > 0 && w0[{LONG - 1}] > 0) ? std::log(w0[{LONG - 1}] / m) : NAN;",
    )


def _decision_weights(power: float) -> list[float]:
    """Weight of the i-th most extreme of ``LONG`` equally likely outcomes on one side."""

    def weight(p: float) -> float:
        return p**power / (p**power + (1 - p) ** power) ** (1 / power)

    return [weight((i + 1) / LONG) - weight(i / LONG) for i in range(LONG)]


def _array(values: list[float]) -> str:
    return "{" + ", ".join(repr(value) for value in values) + "}"


# Outcomes from the worst up: a loss is weighted by its distance from the worst, a gain from the best.
PROSPECT = f"""
    static const double gain[{LONG}] = {_array(_decision_weights(GAIN_WEIGHT))};
    static const double loss[{LONG}] = {_array(_decision_weights(LOSS_WEIGHT))};
    double x[{LONG}];
    for (int i = 0; i < {LONG}; ++i) x[i] = w0[i] - w1[i];
    std::sort(x, x + {LONG});
    double value = 0;
    for (int i = 0; i < {LONG}; ++i)
        value += x[i] < 0 ? -{LOSS_AVERSION} * std::pow(-x[i], {GAIN_POWER}) * loss[i]
                          : std::pow(x[i], {GAIN_POWER}) * gain[{LONG - 1} - i];
    y = value;"""

EXPECTED_SHORTFALL = f"""
    std::sort(w0, w0 + {LONG});
    double total = 0;
    for (int i = 0; i < {WORST_DAYS}; ++i) total += w0[i];
    y = total / {WORST_DAYS};"""

TAIL_ASYMMETRY = f"""
    double m = 0, squares = 0;
    for (int i = 0; i < {LONG}; ++i) m += w0[i] / {LONG};
    for (int i = 0; i < {LONG}; ++i) squares += (w0[i] - m) * (w0[i] - m);
    const double sd = std::sqrt(squares / ({LONG} - 1));
    int up = 0, down = 0;
    for (int i = 0; i < {LONG}; ++i) {{ up += w0[i] > m + sd; down += w0[i] < m - sd; }}
    if (sd > 0) y = double(up - down) / {LONG};"""

TURNOVER_ORDER = f"""
    const int n = {ORDER_WINDOW};
    double m = 0;
    for (int i = 0; i < n; ++i) m += w0[i] / n;
    double xy = 0, yy = 0, xx = 0;
    for (int i = 0; i < n; ++i) {{
        const double t = i - (n - 1) / 2.0, d = w0[i] - m; xy += t * d; yy += d * d; xx += t * t;
    }}
    if (yy > 1e-20 * m * m) y = xy / std::sqrt(xx * yy);"""

TURNOVER_REVERSAL = f"""
    double top = 0, bottom = 0;
    for (int i = 0; i < {MONTH}; ++i) {{ top += w0[i] * w1[i]; bottom += w1[i]; }}
    if (bottom > 0) y = top / bottom;"""

# OLS of w0 on a constant and w1..w3 by the normal equations of the demeaned series (Cramer's rule).
IDIOSYNCRATIC_MAX = f"""
    const int n = {RESIDUAL_WINDOW};
    const double* columns[4] = {{w0, w1, w2, w3}};
    double m[4] = {{0, 0, 0, 0}}, s[4][4] = {{{{0}}}};
    for (int a = 0; a < 4; ++a) for (int i = 0; i < n; ++i) m[a] += columns[a][i] / n;
    for (int a = 0; a < 4; ++a) for (int b = 0; b < 4; ++b) for (int i = 0; i < n; ++i)
        s[a][b] += (columns[a][i] - m[a]) * (columns[b][i] - m[b]);
    auto det = [](double a, double b, double c, double d, double e, double f, double g, double h, double k) {{
        return a * (e * k - f * h) - b * (d * k - f * g) + c * (d * h - e * g);
    }};
    const double all = det(s[1][1], s[1][2], s[1][3], s[2][1], s[2][2], s[2][3], s[3][1], s[3][2], s[3][3]);
    if (all > 1e-12 * s[1][1] * s[2][2] * s[3][3]) {{
        const double b1 = det(s[0][1], s[1][2], s[1][3], s[0][2], s[2][2], s[2][3], s[0][3], s[3][2], s[3][3]) / all;
        const double b2 = det(s[1][1], s[0][1], s[1][3], s[2][1], s[0][2], s[2][3], s[3][1], s[0][3], s[3][3]) / all;
        const double b3 = det(s[1][1], s[1][2], s[0][1], s[2][1], s[2][2], s[0][2], s[3][1], s[3][2], s[0][3]) / all;
        y = -INFINITY;
        for (int i = n - {MONTH}; i < n; ++i) {{
            const double e = w0[i] - m[0] - b1 * (w1[i] - m[1]) - b2 * (w2[i] - m[2]) - b3 * (w3[i] - m[3]);
            if (e > y) y = e;
        }}
    }}"""

# w0 the stock's return, w1 and w2 the two market returns; 5-day returns are sums that do not overlap.
BETA_DISPERSION = f"""
    double betas[{4 * len(BETA_WINDOWS)}]; int count = 0;
    const int windows[{len(BETA_WINDOWS)}] = {{{", ".join(str(window) for window in BETA_WINDOWS)}}};
    const double* markets[2] = {{w1, w2}};
    for (const int window : windows) for (const int step : {{1, 5}}) for (const double* market : markets) {{
        const int blocks = window / step;
        double sx = 0, sy = 0, xx = 0, xy = 0;
        for (int b = 0; b < blocks; ++b) {{
            double px = 0, py = 0;
            for (int i = 0; i < step; ++i) {{
                const int row = {LONG} - window + b * step + i; px += market[row]; py += w0[row];
            }}
            sx += px; sy += py; xx += px * px; xy += px * py;
        }}
        betas[count++] = (xy - sx * sy / blocks) / (xx - sx * sx / blocks);
    }}
    double m = 0, squares = 0;
    for (int i = 0; i < count; ++i) m += betas[i] / count;
    for (int i = 0; i < count; ++i) squares += (betas[i] - m) * (betas[i] - m);
    y = std::sqrt(squares / (count - 1));"""


class PaperAlpha2Library(FactorLibrary):
    """The second batch of published A-share factors, evaluated in KunQuant on the calendar grid."""

    family = "paper_alpha2"
    required_inputs = ("open", "close", "amount", "cap", "sector")
    reference_inputs = (
        "pp_up_hit",
        "p2_weekday",
        "basic_turnover_rate",
        "basic_pb",
        "basic_ps_ttm",
        *(f"ch4_{name}" for name in CH3),
        "universe",
    )
    strict_float = True

    @property
    def specs(self) -> tuple[FactorSpec, ...]:
        return tuple(
            FactorSpec(
                canonical_name=f"pp2_{ordinal:03d}",
                source_name=name,
                family=self.family,
                ordinal=ordinal,
                formula=description,
                max_lookback=lookback,
                implementation=f"rquant.factors.libraries.paper_alpha2.{name}",
                catalog_version=1,
            )
            for ordinal, (name, lookback, description) in enumerate(PAPER_ALPHA2, 1)
        )

    @property
    def implementation_fingerprint(self) -> str:
        """Also pin the borrowed operators and the price-limit flags, which live in other modules."""
        limit_panels = importlib.import_module("rquant.data.paper_panels").limit_panels
        borrowed = (cross, market_mean, past_window, return_over, simple_return, trading_window, overnight_log_return)
        return stable_hash(
            {
                "module": super().implementation_fingerprint,
                **{function.__name__: inspect.getsource(function) for function in (*borrowed, limit_panels)},
            }
        )

    def load_reference_inputs(self, canonical_root: Any, dates: Any, instruments: Any) -> tuple[dict[str, Any], dict]:
        import json

        import numpy as np
        import pandas as pd

        from rquant.data.paper_panels import limit_panels
        from rquant.data.reference import load_reference_manifest
        from rquant.errors import DataContractError
        from rquant.factors.daily_panels import daily_basic_panels
        from rquant.io import sha256_file

        canonical_root = Path(canonical_root)
        dates, instruments = pd.DatetimeIndex(dates), pd.Index(instruments)
        years = set(dates.year)
        root = canonical_root / "reference"
        files = load_reference_manifest(canonical_root)["files"]
        if "ch4_factors.parquet" not in files:
            raise DataContractError("paper_alpha2 needs CH-3 factor returns; run `rquant data build-reference`")
        daily_files = sorted(
            name for name in files if name.startswith("daily_basic/") and int(name.split("=")[1][:4]) in years
        )
        for name in (*daily_files, "ch4_factors.parquet"):
            if sha256_file(root / name) != files[name]:
                raise DataContractError(f"Reference file differs from its manifest: {root / name}")

        bars = []
        for year in sorted(years):
            path = canonical_root / "bars" / f"year={year}" / "bars.parquet"
            if path.exists():
                bars.append(
                    pd.read_parquet(
                        path,
                        columns=["instrument", "datetime", "raw_high", "raw_low", "raw_close"],
                        filters=[("instrument", "in", list(instruments))],
                    )
                )
        if not bars:
            raise DataContractError(f"No canonical bars for {min(years)}-{max(years)} under {canonical_root}")
        frame = pd.concat(bars, ignore_index=True)
        high, low, close = (
            frame.pivot(index="datetime", columns="instrument", values=name).reindex(index=dates, columns=instruments)
            for name in ("raw_high", "raw_low", "raw_close")
        )
        inputs = daily_basic_panels(
            [root / name for name in daily_files], ("turnover_rate", "pb", "ps_ttm"), dates, instruments
        )
        inputs["pp_up_hit"] = limit_panels(canonical_root.parent / "raw", high, low, close)["pp_up_hit"]
        weekday = np.repeat(dates.weekday.to_numpy(dtype=float)[:, None], len(instruments), axis=1)
        inputs["p2_weekday"] = pd.DataFrame(weekday, index=dates, columns=instruments)
        factors = pd.read_parquet(root / "ch4_factors.parquet").set_index("datetime").sort_index()
        for name in CH3:
            inputs[f"ch4_{name}"] = factors[name].reindex(dates)
        manifest = json.loads((canonical_root / "manifest.json").read_text(encoding="utf-8"))
        return inputs, {
            # The canonical manifest pins the raw sync, stk_limit included.
            "paper2_canonical": manifest["fingerprint"],
            "paper2_daily_basic": stable_hash({name: files[name] for name in daily_files}),
            "paper2_factors": files["ch4_factors.parquet"],
        }

    def build(self, inputs: Mapping[str, Any]) -> Mapping[str, Any]:
        open_, close, amount, cap, sector = (inputs[name] for name in self.required_inputs)
        universe = inputs["universe"]
        trading = k.notna(close)

        def positive(value: Any) -> Any:
            return k.mask(value, k.all_of(trading, k.gt(value, 0.0)))

        def monthly(value: Any) -> Any:
            return trading_window(value, trading, MONTH, "mean")

        simple = simple_return(close)
        log_daily = k.scalar_map("std::log1p(x0)", simple)
        intraday = k.log(close / positive(open_))
        overnight = overnight_log_return(open_, close)
        market = market_mean(simple, universe)
        month_return = return_over(close, MONTH)
        turnover = positive(inputs["basic_turnover_rate"])
        value_market = inputs["ch4_mkt"]

        rising = k.mask(
            k.indicator(k.all_of(k.lt(overnight, 0.0), k.gt(intraday, 0.0))), k.valid(overnight, intraday)
        )
        sector_mean = group_statistic(month_return, sector, universe, "mean")
        size_group = quantile_group(cap, universe, SIZE_GROUPS)
        book, sales = 1.0 / positive(inputs["basic_pb"]), 1.0 / positive(inputs["basic_ps_ttm"])
        volatility = past_window(
            [simple],
            MONTH,
            f"double m = 0, squares = 0; for (int i = 0; i < {MONTH}; ++i) m += w0[i] / {MONTH}; "
            f"for (int i = 0; i < {MONTH}; ++i) squares += (w0[i] - m) * (w0[i] - m); "
            f"y = std::sqrt(squares / {MONTH - 1});",
        )
        no_limit = (
            f"y = 0; for (int i = 0; i < {YEAR - MONTH}; ++i) if (w1[i] == 0) y += w0[i];"
        )
        outputs = {
            "intraday_20": monthly(intraday),
            "overnight_20": monthly(overnight),
            "intraday_mom_240": early_mean(intraday),
            "overnight_mom_240": early_mean(overnight),
            "low_open_high_20": monthly(rising),
            "mom_no_limit_240": past_window([log_daily, inputs["pp_up_hit"]], YEAR, no_limit),
            "same_weekday_60": same_weekday(log_daily, inputs["p2_weekday"], 60, 8),
            "turn_order_60": past_window([turnover], ORDER_WINDOW, TURNOVER_ORDER),
            "turn_reversal_20": past_window([simple, turnover], MONTH, TURNOVER_REVERSAL),
            "dev_salience_20": (month_return - sector_mean)
            / (k.absolute(month_return) + k.absolute(sector_mean) + SALIENCE_THETA),
            "regret_sector_20": group_statistic(month_return, sector, universe, "max") - month_return,
            "regret_size_20": group_statistic(month_return, size_group, universe, "max") - month_return,
            "prospect_250": past_window([simple, market], LONG, PROSPECT),
            "imax_20": past_window([simple, *(inputs[f"ch4_{name}"] for name in CH3)], RESIDUAL_WINDOW,
                                   IDIOSYNCRATIC_MAX),
            "es5_250": past_window([simple], LONG, EXPECTED_SHORTFALL),
            "tail_asym_250": past_window([simple], LONG, TAIL_ASYMMETRY),
            "beta_disp_250": past_window([simple, market, value_market], LONG, BETA_DISPERSION),
            "dev_bp": over_long_mean(book),
            "dev_sp": over_long_mean(sales),
            "dev_turn": over_long_mean(monthly(turnover)),
            "dev_vol": over_long_mean(volatility),
            "dev_illiq": over_long_mean(monthly(k.absolute(simple) / positive(amount))),
            "bp_chg_20": past_window([book], MONTH + 1, f"y = w0[{MONTH}] - w0[0];"),
        }
        return {name: k.mask(k.replace_inf(outputs[name]), trading) for name in PAPER_ALPHA2_NAMES}
