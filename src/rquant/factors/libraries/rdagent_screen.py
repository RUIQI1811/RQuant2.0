"""rdagent_screen: the 66 RD-Agent factors that pass the 2026-12-23 rescreen, re-implemented in KunQuant.

Source: the 268 different factors DeepSeek v4-pro wrote in RD-Agent 1.0.0 ``fin_factor`` runs ``main_v1`` to
``main_v5`` (2026-12-11 to 2026-12-21, ``docs/rdagent.md``). All of them went through the coarse rule of
``rquant.integrations.rdagent_novelty`` (the novelty and single-factor IC bar on the main board's 2015-2021 days). The
66 that passed were frozen before their numbers from 2022 onwards were computed; the list and those numbers are in
``runs/rdagent/rescreen_20261223``. They were picked by their 2015-2021 IC and RD-Agent mined them on 2016-2021, so
only 2022 onwards is out of sample, and that period has been looked at. The formulas follow the pandas code RD-Agent
wrote, with its windows and unit scales unchanged; the code itself was not copied.

RD-Agent's code rolls over the rows of the file it reads, so "the last 10 rows" depends on the file:

* ``daily_pv``: every trading day of the listed span, empty while suspended: the calendar grid (``EVERY``);
* ``minute_daily`` and ``intraday_bars``: only the stock-days with minute volume (``minute_row``), and ``moneyflow``:
  only those with a row (``flow_row``). The synced bars also hold flat bars without volume on many suspended days;
  RD-Agent's export left them out, so they are masked here;
* an inner join of two files: only the stock-days in both.

Differences from RD-Agent's values:

* Cross-sectional ranks, medians, means and standard deviations use the day's ``universe`` members (this repository's
  rule); RD-Agent used every row of its file. A stock outside the universe gets the rank it would have among the
  members, so windows over ranks stay complete when a stock enters or leaves.
* Every factor is missing on days without a quote.
* ``rds_041``: a morning whose first two half-hour returns cancel exactly is not weak; in RD-Agent's float32 it is weak
  or not by rounding.
* RD-Agent's prices are float32 and pandas updates rolling sums; the last digits differ.
"""

from __future__ import annotations

import importlib
import inspect
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from rquant.data.half_hour import BARS
from rquant.factors.extensions import kunquant_oap as op
from rquant.factors.extensions import kunquant_panel as k
from rquant.factors.libraries.base import FactorLibrary, FactorSpec
from rquant.factors.libraries.rdagent_v2 import trading_pair_window
from rquant.io import stable_hash

MINUTE_STATISTICS = (
    "traded_share", "efficiency", "rv", "rskew", "rkurt", "jump_share", "ret_open30", "ret_close30", "ret_pm",
    "auction_open_share", "auction_close_share", "vol_open30_share", "vol_close30_share", "vol_hhi", "corr_pv",
    "corr_rv", "corr_absr_v", "ret_high_vol", "ret_low_vol", "illiq", "max_ret", "min_ret", "bar_vol_asym",
)
BAR_FIELDS = (
    *(f"ret_{bar}" for bar in range(1, BARS + 1)), *(f"share_{bar}" for bar in range(1, BARS + 1)), "lunch_gap"
)
ORDER_SIZES = ("sm", "md", "lg", "elg")
FLOW_FIELDS = tuple(f"{side}_{size}" for size in ORDER_SIZES for side in ("buy", "sell"))
ALT_FIELDS = ("alt_lhb_entries", "alt_rzmre", "alt_rzye")
# Tushare reports money flow in 10,000 CNY; RD-Agent's code converts it in some factors and not in others.
CNY = 10_000.0

# (RD-Agent's name, its run and loop, lookback in rows, description), in the order of the frozen list.
RDAGENT_SCREEN: tuple[tuple[str, str, int, str], ...] = (
    ("efficiency_10d_change", "main_v1/0", 11, "efficiency minus its value 10 rows earlier"),
    ("on_minus_intraday_spread_5d_change", "main_v1/1", 7,
     "overnight minus intraday log return, minus the same 5 rows earlier"),
    ("Overnight_Intraday_MA10_Diff", "main_v1/0", 11, "10-day mean overnight minus 10-day mean intraday log return"),
    ("VolOpen30_IntradayRet_Corr5", "main_v1/0", 5, "5-day correlation of vol_open30_share with the intraday return"),
    ("Efficiency_Skew10", "main_v1/0", 10, "10-day population skewness of efficiency"),
    ("CorrRetVol_Change5", "main_v1/0", 6, "corr_rv minus its value 5 rows earlier"),
    ("overnight_intraday_spread_5d", "main_v1/0", 6, "5-day mean of the overnight minus the intraday return"),
    ("volume_weighted_return_asymmetry_10d", "main_v1/0", 10, "10-day mean of (ret_high_vol - ret_low_vol) / rv"),
    ("oi_spread_auction_interaction_20d", "main_v1/1", 21,
     "20-day z-score of the overnight minus intraday return times the 20-day z-score of auction_open_share"),
    ("intraday_volume_bar_return_asymmetry_rank_zscore_20d", "main_v1/2", 20,
     "20-day z-score of the daily rank of the 3 highest- minus the 3 lowest-volume half-hour bars' weighted return"),
    ("directional_volume_return_corr_diff_zscore_20d", "main_v1/2", 20, "20-day z-score of corr_rv - corr_absr_v"),
    ("confirm_weighted_intraday_volbar_asym_ewma20", "main_v1/3", 60,
     "span-20 exponential mean of the high- minus low-volume bars' return times the sign of the overnight return "
     "(recursive over the whole history)"),
    ("mag_volume_confirmed_overnight_dispersion_rank_zscore_20d", "main_v1/5", 30,
     "20-day z-score of the daily rank of the 10-day standard deviation of vol_hhi times |overnight return|"),
    ("jump_share_zscore_20d", "main_v1/8", 20, "20-day z-score of jump_share (at least 10 values)"),
    ("intraday_dispersion_conditioned_reversal_rank_60d", "main_v1/10", 60,
     "daily rank of the mean intraday return on the 60 days' top third by cross-sectional dispersion minus the bottom "
     "third"),
    ("auction_close_open_share_diff_zscore_20d", "main_v1/14", 20,
     "20-day z-score of auction_close_share - auction_open_share (at least 10 values)"),
    ("pm_open30_ret_diff_zscore_20d", "main_v1/14", 20,
     "20-day z-score of ret_pm - ret_open30 (at least 10 values)"),
    ("intraday_price_range_ratio_zscore_20d", "main_v1/14", 20,
     "20-day z-score of (max_ret - min_ret) / rv (at least 10 values)"),
    ("20d_spearman_corr_absr_v_vol_hhi", "main_v2/6", 20, "20-day rank correlation of corr_absr_v with vol_hhi"),
    ("20d_beta_overnight_lag1_jump_share_csorth", "main_v2/7", 21,
     "20-day beta of the overnight return on the previous day's jump_share, minus the day's median"),
    ("60d_rank_beta_overnight_lag1_jump_share_mktadj", "main_v2/8", 120,
     "60-day beta between the 60-day ranks of the overnight return and the previous day's jump_share, minus the day's "
     "mean"),
    ("20d_spearman_rskew_vol_hhi", "main_v2/11", 20, "20-day rank correlation of rskew with vol_hhi"),
    ("20d_corr_overnight_traded_share", "main_v2/12", 21,
     "20-day correlation of the overnight return with traded_share"),
    ("20d_corr_sq_overnight_auction_open_share", "main_v2/13", 21,
     "20-day correlation of the squared overnight return with auction_open_share"),
    ("5d_kurt_overnight_x_rank_illiq", "main_v2/14", 6,
     "5-day excess kurtosis of the overnight return times the daily rank of illiq"),
    ("MaxBarRet_VolumeShare", "main_v3/0", 1, "volume share of the half-hour bar with the highest return"),
    ("MinBarRet_VolumeShare", "main_v3/0", 1, "volume share of the half-hour bar with the lowest return"),
    ("Overnight_Magnitude_ExtremeBarSpread_10d", "main_v3/2", 11,
     "10-day mean of |overnight return| times the best minus the worst half-hour bar's volume share"),
    ("OrderFlow_CorrDiff_10d", "main_v3/7", 10, "10-day mean of corr_rv - corr_pv"),
    ("TailRisk_SkewKurt_10d", "main_v3/7", 10, "10-day mean of rskew times rkurt"),
    ("OvernightVolShift_10d", "main_v3/8", 10,
     "10-day mean of the sign of ret_pm - ret_open30 times vol_open30_share - vol_close30_share"),
    ("IntradayVolumePatternAutocorr_10d", "main_v3/9", 11,
     "10-day mean of the correlation of the day's half-hour volume shares with the previous day's"),
    ("Overnight_Asym_IntradayDeviation_10d", "main_v3/10", 30,
     "10-day mean of the sign of the overnight return times the distance of the day's half-hour returns from their "
     "medians over the previous 20 days"),
    ("CrossSec_LiqVol_FlowToxicity_10d", "main_v3/15", 60,
     "10-day mean over 60-day standard deviation of the daily rank of illiq / rv times corr_absr_v - corr_pv"),
    ("Overnight_Magnitude_HighLowVolReturn_LeadLag_10d", "main_v3/17", 61,
     "10-day mean over 60-day standard deviation of the previous day's |overnight return| times ret_high_vol - "
     "ret_low_vol"),
    ("OvernightSign_DispersionRank_IntradayRet_20d", "main_v3/19", 21,
     "20-day mean of the overnight sign times the daily rank of |overnight return| times the intraday return's "
     "deviation from the day's median over 1 + |intraday return|"),
    ("elg_netbuy_ratio_5d", "main_v4/0", 5, "extra-large orders' net buying over turnover, 5 days"),
    ("ovn_sign_open_close_ratio_spread_10d", "main_v4/0", 10,
     "vol_open30_share / vol_close30_share, mean over the 10 days' positive minus negative overnight returns"),
    ("elg_net_buy_amount_ratio", "main_v4/0", 1, "extra-large orders' net buying over turnover, the day"),
    ("first_last_30min_ret_gap", "main_v4/0", 1,
     "log return of the first two half-hour bars minus the last two bars'"),
    ("elg_netbuy_morning_weak_5d_vol20", "main_v4/1", 21,
     "5-day sum of the extra-large orders' net buying over turnover on days whose first hour fell, over the 20-day "
     "return volatility"),
    ("vol_hhi_ma10_5d_chg_std20", "main_v4/2", 20,
     "5-day change of the 10-day mean of vol_hhi over its 20-day standard deviation"),
    ("smart_minus_retail_order_imbalance_5d_ma_zscore_20d", "main_v4/6", 24,
     "20-day z-score of the 5-day mean of (large + extra-large) minus (small + medium) net buying over turnover"),
    ("vol_conditioned_return_gap_10d_ma_zscore_20d", "main_v4/6", 29,
     "20-day z-score of the 10-day mean of ret_high_vol - ret_low_vol"),
    ("bar_vol_asym_5d_chg_zscore_20d", "main_v4/8", 25, "20-day z-score of the 5-day change of bar_vol_asym"),
    ("corr_pv_ma10_ma20_diff_zscore_20d", "main_v4/8", 39,
     "20-day z-score of the 10-day minus the 20-day mean of corr_pv"),
    ("intraday_residual_5d_ma_zscore_20d", "main_v4/16", 33,
     "20-day z-score of the 5-day mean of the intraday return less its 10-day beta times the market's"),
    ("rank_avg_early_late_rv_gap_jump_5d_zscore_20d", "main_v4/19", 24,
     "20-day z-score of the 5-day mean of the average daily rank of (ret_open30 - ret_close30) / rv and jump_share"),
    ("elg_net_ratio_10d", "main_v5/0", 10, "extra-large orders' net buying over turnover, 10 days"),
    ("volume_open_close_shift_5d", "main_v5/0", 5, "5-day mean of vol_close30_share minus vol_open30_share"),
    ("efficiency_rv_corr_10d", "main_v5/1", 10, "10-day correlation of efficiency with rv"),
    ("lhb_count_intensity_20d", "main_v5/3", 20,
     "Dragon-Tiger list entries in 20 days over the turnover of those days"),
    ("vol_hhi_trend_10d", "main_v5/4", 10, "5-day mean of vol_hhi minus the mean of the 5 days before"),
    ("volume_lead_return_corr_10d", "main_v5/5", 10,
     "10-day mean of the day's correlation of a half-hour bar's volume share with the next bar's return"),
    ("large_minus_small_net_ratio_10d", "main_v5/6", 10,
     "(large + extra-large) minus small orders' net buying over turnover, 10 days"),
    ("price_volume_corr_trend_5_10", "main_v5/7", 10, "5-day minus 10-day mean of corr_pv"),
    ("order_size_absnet_hhi_10d", "main_v5/9", 10,
     "10-day mean Herfindahl index of the four order sizes' absolute net buying"),
    ("bar_vol_asym_trend_5_20", "main_v5/10", 20, "5-day minus 20-day mean of bar_vol_asym"),
    ("lunch_overnight_gap_5d", "main_v5/11", 6, "5-day mean lunch-break log return minus 5-day mean overnight one"),
    ("medium_net_ratio_10d", "main_v5/12", 10,
     "medium orders' net buying (10,000 CNY) over turnover (CNY), 10 days"),
    ("large_order_flow_skew_10d", "main_v5/14", 10,
     "10-day skewness of the extra-large orders' net buying over turnover"),
    ("large_order_flow_imbalance_10d", "main_v5/15", 10,
     "10-day mean of the extra-large orders' (buying - selling) / (buying + selling)"),
    ("intraday_bar_ret_dispersion_trend_5_20", "main_v5/15", 20,
     "5-day minus 20-day mean of the standard deviation of the day's half-hour log returns"),
    ("jump_share_skew_10d", "main_v5/16", 10, "10-day skewness of jump_share"),
    ("large_flow_highvol_ret_interact_10d", "main_v5/17", 10,
     "10-day mean of the extra-large orders' imbalance times ret_high_vol - ret_low_vol"),
    ("margin_flow_intraday_vol_interact_10d", "main_v5/17", 10,
     "10-day mean of financing buys over the financing balance (0 for ineligible stocks) times bar_vol_asym"),
)
RDAGENT_SCREEN_NAMES = tuple(row[0] for row in RDAGENT_SCREEN)

_MOMENTS = (
    "{T} m2 = 0, m3 = 0, m4 = 0; bool flat = true; for (int i = 0; i < count; ++i) { const {T} d = v[i] - mean; "
    "m2 += d * d; m3 += d * d * d; m4 += d * d * d * d; flat = flat && v[i] == v[0]; } "
)
# pandas reports exactly 0 for the deviation of a constant window; a division by it is missing.
_STATISTICS = {
    "mean": "y = mean;",
    "sum": "y = total;",
    "std": _MOMENTS + "if (count > 1) y = flat ? 0 : std::sqrt(m2 / (count - 1));",
    "zscore": _MOMENTS + "if (count > 1 && !flat) y = (x0 - mean) / std::sqrt(m2 / (count - 1));",
    "population_skew": _MOMENTS + "if (!flat) y = (m3 / count) / std::pow(m2 / count, 1.5);",
    # pandas' sample skewness: 0 for a constant window, missing for a variance within 1e-14 of 0.
    "skew": _MOMENTS + "if (flat) y = 0; else if (count > 2 && m2 / count > 1e-14) "
    "y = std::sqrt({T}(count) * (count - 1)) / (count - 2) * (m3 / count) / std::pow(m2 / count, 1.5);",
    "excess_kurtosis": _MOMENTS + "if (!flat) y = (m4 / count) / ((m2 / count) * (m2 / count)) - 3;",
    "median": "std::sort(v, v + count); y = (v[(count - 1) / 2] + v[count / 2]) / 2;",
    "rank": "if (!std::isnan(x0)) { int less = 0, equal = 0; for (int i = 0; i < count; ++i) "
    "{ less += v[i] < x0; equal += v[i] == x0; } y = (less + (equal + 1) / {T}(2)) / count; }",
}


def rolling(value: Any, rows: Any, window: int, statistic: str, minimum: int | None = None) -> Any:
    """``statistic`` of the present values among the last ``window`` rows where ``rows`` holds, like pandas
    ``rolling(window, min_periods=minimum)`` over a file with only those rows. Missing on other rows."""
    return k.cpp_state(
        [value, k.indicator(rows)],
        f"y = NAN; if (x1 > 0) {{ s.ring[s.next] = x0; s.next = (s.next + 1) % {window}; "
        f"{{T}} v[{window}]; {{T}} total = 0; int count = 0; "
        f"for (int i = 0; i < {window}; ++i) if (!std::isnan(s.ring[i])) {{ v[count++] = s.ring[i]; "
        "total += s.ring[i]; } "
        f"if (count >= {window if minimum is None else minimum}) {{ const {{T}} mean = total / count; (void)mean; "
        f"{_STATISTICS[statistic]} }} }}",
        members=f"{{T}} ring[{window}]; int next;",
        init=f"for (int i = 0; i < {window}; ++i) s.ring[i] = NAN; s.next = 0;",
    )


def earlier(value: Any, rows: Any, lag: int) -> Any:
    """The value ``lag`` rows earlier among the rows where ``rows`` holds."""
    return k.cpp_state(
        [value, k.indicator(rows)],
        f"y = NAN; if (x1 > 0) {{ y = s.ring[s.next]; s.ring[s.next] = x0; s.next = (s.next + 1) % {lag}; }}",
        members=f"{{T}} ring[{lag}]; int next;",
        init=f"for (int i = 0; i < {lag}; ++i) s.ring[i] = NAN; s.next = 0;",
    )


def rank_correlation(left: Any, right: Any, window: int) -> Any:
    """Spearman correlation (average ranks) over complete calendar windows; missing if either side is constant."""
    rank = " ".join(
        f"int l{side} = 0, e{side} = 0; for (int j = 0; j < {window}; ++j) "
        f"{{ l{side} += s.{side}[j] < s.{side}[i]; e{side} += s.{side}[j] == s.{side}[i]; }} "
        f"const {{T}} r{side} = l{side} + (e{side} + 1) / {{T}}(2) - {(window + 1) / 2!r};"
        for side in ("a", "b")
    )
    return k.cpp_state(
        [left, right],
        f"s.a[s.next] = x0; s.b[s.next] = x1; s.next = (s.next + 1) % {window}; bool full = true; "
        f"for (int i = 0; i < {window}; ++i) full = full && !std::isnan(s.a[i]) && !std::isnan(s.b[i]); "
        f"{{T}} aa = 0, bb = 0, ab = 0; if (full) for (int i = 0; i < {window}; ++i) {{ {rank} "
        "aa += ra * ra; bb += rb * rb; ab += ra * rb; } "
        "y = aa > 0 && bb > 0 ? ab / std::sqrt(aa * bb) : NAN;",
        members=f"{{T}} a[{window}]; {{T}} b[{window}]; int next;",
        init=f"for (int i = 0; i < {window}; ++i) {{ s.a[i] = NAN; s.b[i] = NAN; }} s.next = 0;",
    )


def exponential_mean(value: Any, span: int) -> Any:
    """pandas ``dropna().ewm(span, adjust=False).mean()``: advances, and is present, only where the value is."""
    alpha = 2.0 / (span + 1.0)
    return k.cpp_state(
        [value],
        "y = NAN; if (!std::isnan(x0)) { "
        f"s.mean = std::isnan(s.mean) ? x0 : {alpha!r} * x0 + {1.0 - alpha!r} * s.mean; y = s.mean; }}",
        members="{T} mean;",
        init="s.mean = NAN;",
    )


def dispersion_gap(value: Any, dispersion: Any, window: int, minimum: int) -> Any:
    """Mean of ``value`` over the window's days with ``dispersion`` in its top third minus the bottom third."""
    return k.cpp_state(
        [value, dispersion],
        f"s.a[s.next] = x0; s.b[s.next] = x1; s.next = (s.next + 1) % {window}; if (s.seen < {window}) ++s.seen; "
        f"y = NAN; {{T}} v[{window}]; int n = 0; "
        f"for (int i = 0; i < {window}; ++i) if (!std::isnan(s.b[i])) v[n++] = s.b[i]; "
        f"if (s.seen == {window} && n > 0) {{ std::sort(v, v + n); "
        "auto quantile = [&]({T} q) { const {T} at = q * (n - 1); const int low = (int)at; "
        "const int high = low + 1 < n ? low + 1 : low; return v[low] + (v[high] - v[low]) * (at - low); }; "
        "const {T} q1 = quantile({T}(1) / 3), q2 = quantile({T}(2) / 3); {T} top = 0, bottom = 0; int nt = 0, nb = 0; "
        f"for (int i = 0; i < {window}; ++i) if (!std::isnan(s.a[i])) {{ "
        "if (s.b[i] >= q2) { top += s.a[i]; ++nt; } if (s.b[i] <= q1) { bottom += s.a[i]; ++nb; } } "
        f"if (nt >= {minimum} && nb >= {minimum}) y = top / nt - bottom / nb; }}",
        members=f"{{T}} a[{window}]; {{T}} b[{window}]; int next; int seen;",
        init=f"for (int i = 0; i < {window}; ++i) {{ s.a[i] = NAN; s.b[i] = NAN; }} s.next = 0; s.seen = 0;",
    )


_MEMBERS = (
    "std::vector<double> v; for (size_t i = 0; i < num_stocks; ++i) "
    "if (input_1[i] > 0 && std::isfinite(input_0[i])) v.push_back(input_0[i]); double y = NAN; "
)
_CROSS = {
    "mean": "if (!v.empty()) { double total = 0; for (double x : v) total += x; y = total / v.size(); }",
    "median": "if (!v.empty()) { std::sort(v.begin(), v.end()); y = (v[(v.size() - 1) / 2] + v[v.size() / 2]) / 2; }",
    "std": "if (v.size() > 1) { double total = 0, squares = 0; for (double x : v) total += x; "
    "for (double x : v) squares += (x - total / v.size()) * (x - total / v.size()); "
    "y = std::sqrt(squares / (v.size() - 1)); }",
}


def across(value: Any, universe: Any, statistic: str) -> Any:
    """The day's ``statistic`` over the universe's members, for every stock."""
    body = f"{_MEMBERS} {_CROSS[statistic]} for (size_t i = 0; i < num_stocks; ++i) output_0[i] = y;"
    return op._cross_class(body, "", statistic)([value, universe])


def rank_across(value: Any, universe: Any, *, from_zero: bool = False) -> Any:
    """Percentile rank (average for ties) among the universe's members, a non-member counted as one more of them.

    ``from_zero`` scales to ``(rank - 1) / (count - 1)`` instead of ``rank / count``.
    """
    scaled = "count > 1 ? (rank - 1) / (count - 1) : 0.5" if from_zero else "rank / count"
    body = (
        f"{_MEMBERS} (void)y; std::sort(v.begin(), v.end()); for (size_t i = 0; i < num_stocks; ++i) {{ "
        "output_0[i] = NAN; if (!std::isfinite(input_0[i])) continue; const double x = input_0[i]; "
        "const auto low = std::lower_bound(v.begin(), v.end(), x), high = std::upper_bound(low, v.end(), x); "
        "const double other = input_1[i] > 0 ? 0 : 1, count = v.size() + other; "
        "const double rank = (low - v.begin()) + ((high - low) + other + 1) / 2; "
        f"output_0[i] = {scaled}; }}"
    )
    return op._cross_class(body, "", "rank")([value, universe])


def over_bars(body: str, *fields: list[Any]) -> Any:
    """A C++ statement on the day's half-hour bars; each field's eight values are the arrays ``a``, ``b``."""
    arrays = " ".join(
        f"const {{T}} {name}[{BARS}] = {{{', '.join(f'x{BARS * at + bar}' for bar in range(BARS))}}};"
        for at, name in zip(range(len(fields)), "ab", strict=False)
    )
    return k.cpp_state([value for field in fields for value in field], f"{arrays} y = NAN; {body}")


# Volume-weighted return of the 3 highest- minus the 3 lowest-volume bars; ties go to the earlier bar.
_BAR_ASYMMETRY = (
    "int order[8]; int n = 0; for (int i = 0; i < 8; ++i) if (!std::isnan(b[i])) order[n++] = i; "
    "auto weighted = [&](bool high) { std::stable_sort(order, order + n, [&](int l, int r) "
    "{ return high ? b[l] > b[r] : b[l] < b[r]; }); {T} top = 0, bottom = 0; "
    "for (int i = 0; i < std::min(n, 3); ++i) { const {T} x = b[order[i]] * a[order[i]]; "
    "if (!std::isnan(x)) top += x; bottom += b[order[i]]; } return top / bottom; }; "
    "if (n > 0) { const {T} high = weighted(true); std::sort(order, order + n); y = high - weighted(false); }"
)
_CORRELATION = (
    "{T} mx = 0, my = 0; for (int i = 0; i < N; ++i) { mx += X(i) / N; my += Y(i) / N; } "
    "{T} xx = 0, yy = 0, xy = 0; for (int i = 0; i < N; ++i) { const {T} dx = X(i) - mx, dy = Y(i) - my; "
    "xx += dx * dx; yy += dy * dy; xy += dx * dy; } y = xy / std::sqrt(xx * yy);"
)


def bar_correlation(count: int, left: str, right: str) -> str:
    """``_CORRELATION`` of two expressions in the bar number ``i``."""
    return (
        _CORRELATION.replace("X(i)", f"({left})").replace("Y(i)", f"({right})").replace("/ N", f"/ {count}")
        .replace("< N", f"< {count}")
    )


def extreme_bar_share(returns: list[Any], shares: list[Any], sign: str) -> Any:
    """Volume share of the first bar with the highest (``>``) or lowest (``<``) return."""
    return over_bars(
        f"int best = -1; for (int i = 0; i < 8; ++i) if (!std::isnan(a[i]) && (best < 0 || a[i] {sign} a[best])) "
        "best = i; if (best >= 0) y = b[best];",
        returns,
        shares,
    )


def sign(value: Any) -> Any:
    return k.scalar_map("std::isnan(x0) ? NAN : (x0 > 0) - (x0 < 0)", value)


class RDAgentScreenLibrary(FactorLibrary):
    """The RD-Agent factors that pass the 2026-12-23 rescreen, evaluated in KunQuant on the calendar grid."""

    family = "rdagent_screen"
    required_inputs = ("open", "close", "amount")
    reference_inputs = (
        "universe",
        *(f"mf_{name}" for name in MINUTE_STATISTICS),
        *(f"hh_{name}" for name in BAR_FIELDS),
        *(f"flow_{name}" for name in FLOW_FIELDS),
        *ALT_FIELDS,
    )
    strict_float = True

    @property
    def specs(self) -> tuple[FactorSpec, ...]:
        return tuple(
            FactorSpec(
                canonical_name=f"rds_{ordinal:03d}",
                source_name=name,
                family=self.family,
                ordinal=ordinal,
                formula=f"{description} [RD-Agent {loop}]",
                max_lookback=lookback,
                implementation=f"rquant.factors.libraries.rdagent_screen.{name}",
                catalog_version=1,
            )
            for ordinal, (name, loop, lookback, description) in enumerate(RDAGENT_SCREEN, 1)
        )

    @property
    def implementation_fingerprint(self) -> str:
        """Also pin the shared window operator and how the intraday, money-flow, margin and list data are made."""
        modules = ("factors.libraries.rdagent_v2", "data.minutes", "data.half_hour", "data.alt_daily")
        sources = {name: inspect.getsource(importlib.import_module(f"rquant.{name}")) for name in modules}
        return stable_hash({"module": super().implementation_fingerprint, **sources})

    def load_reference_inputs(self, canonical_root: Any, dates: Any, instruments: Any) -> tuple[dict[str, Any], dict]:
        from rquant.data.alt_daily import alt_daily_panels, load_alt_daily, load_alt_manifest
        from rquant.data.half_hour import half_hour_panels
        from rquant.data.minutes import minute_daily_panels

        # The engine passes in ``universe``. ``rquant data sync-alt`` writes under the raw root, the canonical root's
        # sibling (``RQuantPaths``).
        raw_root = Path(canonical_root).parent / "raw"
        panels, hashes = minute_daily_panels(canonical_root, dates, instruments, MINUTE_STATISTICS)
        for loaded, read in (
            half_hour_panels(canonical_root, dates, instruments, BAR_FIELDS),
            alt_daily_panels(raw_root, dates, instruments, ALT_FIELDS),
        ):
            panels |= loaded
            hashes |= read
        # ``alt_daily_panels`` has no medium orders; adding them there would make the alt_flow stores stale.
        calendar = [day.date() for day in dates]
        flow = load_alt_daily(raw_root, "moneyflow", instruments, calendar[0], calendar[-1], calendar)
        for name in FLOW_FIELDS:
            wide = flow[f"${name}_amount"].unstack("instrument")
            panels[f"flow_{name}"] = wide.reindex(index=dates, columns=instruments).astype("float64")
        hashes["alt_moneyflow"] = load_alt_manifest(raw_root)["endpoints"]["moneyflow"]["fingerprint"]
        return panels, hashes

    def build(self, inputs: Mapping[str, Any]) -> Mapping[str, Any]:
        open_, close, amount, universe = (inputs[name] for name in ("open", "close", "amount", "universe"))
        m = {name: inputs[f"mf_{name}"] for name in MINUTE_STATISTICS}
        every, trading = k.always(), k.notna(close)
        minute_row, flow_row = k.notna(m["traded_share"]), k.notna(inputs["flow_buy_elg"])
        bars = {name: k.mask(inputs[f"hh_{name}"], minute_row) for name in BAR_FIELDS}

        def filled(value: Any) -> Any:
            return k.select(k.notna(value), value, 0.0)

        # Daily returns: against the previous calendar row, as in RD-Agent's daily file.
        gross_night, gross_day = open_ / k.delay(close, 1), close / open_
        night, day = gross_night - 1.0, gross_day - 1.0
        log_night, log_day = k.log(gross_night), k.log(gross_day)
        size = k.absolute(night)
        # The same against the previous quote or the previous minute row.
        quoted_night = k.log(open_ / earlier(close, k.all_of(trading, k.notna(open_)), 1))
        minute_night = k.log(open_ / earlier(close, minute_row, 1))
        jump_before = earlier(m["jump_share"], minute_row, 1)
        volume_return = m["ret_high_vol"] - m["ret_low_vol"]

        returns = [bars[f"ret_{bar}"] for bar in range(1, BARS + 1)]
        shares = [bars[f"share_{bar}"] for bar in range(1, BARS + 1)]
        logs = [k.log(value + 1.0) for value in returns]
        bar_asymmetry = over_bars(_BAR_ASYMMETRY, returns, shares)
        best_share = extreme_bar_share(returns, shares, ">")
        worst_share = extreme_bar_share(returns, shares, "<")
        usual = [rolling(earlier(value, minute_row, 1), minute_row, 20, "median", 10) for value in returns]
        distance = over_bars(
            "{T} total = 0; for (int i = 0; i < 8; ++i) total += (a[i] - b[i]) * (a[i] - b[i]); y = std::sqrt(total);",
            returns, usual,
        )
        profile = over_bars(bar_correlation(8, "a[i]", "b[i]"), shares, [k.delay(value, 1) for value in shares])
        lead = over_bars(bar_correlation(7, "a[i]", "b[i + 1]"), shares, logs)
        spread = over_bars(
            "{T} mean = 0, total = 0; for (int i = 0; i < 8; ++i) mean += a[i] / 8; "
            "for (int i = 0; i < 8; ++i) total += (a[i] - mean) * (a[i] - mean); y = std::sqrt(total / 7);", logs,
        )

        net = {name: inputs[f"flow_buy_{name}"] - inputs[f"flow_sell_{name}"] for name in ORDER_SIZES}
        gross_elg = inputs["flow_buy_elg"] + inputs["flow_sell_elg"]
        imbalance = net["elg"] / (gross_elg + 1e-10)
        elg_ratio = net["elg"] * CNY / amount
        smart = net["lg"] + net["elg"]
        concentration = k.cpp_state(
            [net[name] for name in ORDER_SIZES],
            "const {T} v[4] = {x0, x1, x2, x3}; {T} total = 0, squares = 0; "
            "for ({T} x : v) if (!std::isnan(x)) { total += std::fabs(x); squares += x * x; } "
            "y = total > 0 ? squares / (total * total) : 0;",
        )
        morning = logs[0] + logs[1]
        # Two opposite moves cancel only up to rounding; the smallest real move is far above 1e-9.
        weak = k.mask(k.indicator(k.lt(morning, -1e-9)), k.notna(morning))

        def flow_ratio(value: Any, window: int) -> Any:
            return rolling(value, flow_row, window, "sum") / rolling(amount, flow_row, window, "sum")

        def zscore_of_mean(value: Any, rows: Any, window: int) -> Any:
            return rolling(rolling(value, rows, window, "mean"), rows, 20, "zscore")

        market_day = across(log_day, universe, "mean")
        market_present = k.mask(market_day, k.notna(log_day))
        residual = log_day - trading_pair_window(log_day, market_present, every, 10, "beta") * market_day
        jump_beta = trading_pair_window(k.mask(log_night, minute_row), jump_before, every, 20, "beta")
        rank_beta = trading_pair_window(
            rolling(minute_night, every, 60, "rank"), rolling(jump_before, every, 60, "rank"), every, 60, "beta"
        )
        dispersion = rolling(m["vol_hhi"] * size, every, 10, "std")
        liquidity = rank_across(k.replace_inf(m["illiq"] / m["rv"]), universe) * (m["corr_absr_v"] - m["corr_pv"])
        lead_lag = earlier(size, minute_row, 1) * volume_return
        surprise = sign(night) * rank_across(size, universe) * (day - across(day, universe, "median")) / (
            k.absolute(day) + 1.0
        )
        open_close = k.replace_inf(m["vol_open30_share"] / m["vol_close30_share"])
        hhi_mean = {window: rolling(m["vol_hhi"], minute_row, window, "mean") for window in (5, 10)}
        pv_mean = {window: rolling(m["corr_pv"], minute_row, window, "mean") for window in (5, 10, 20)}
        asymmetry_change = m["bar_vol_asym"] - earlier(m["bar_vol_asym"], minute_row, 5)
        early_late = rank_across((m["ret_open30"] - m["ret_close30"]) / (m["rv"] + 1e-8), universe)
        financing = filled(k.safe_div(filled(inputs["alt_rzmre"]), filled(inputs["alt_rzye"])))
        spread_day = log_night - log_day

        outputs = {
            "efficiency_10d_change": m["efficiency"] - earlier(m["efficiency"], minute_row, 10),
            "on_minus_intraday_spread_5d_change": spread_day - k.delay(spread_day, 5),
            "Overnight_Intraday_MA10_Diff": rolling(quoted_night, trading, 10, "mean")
            - rolling(log_day, trading, 10, "mean"),
            "VolOpen30_IntradayRet_Corr5": trading_pair_window(m["vol_open30_share"], log_day, minute_row, 5, "corr"),
            "Efficiency_Skew10": rolling(m["efficiency"], minute_row, 10, "population_skew"),
            "CorrRetVol_Change5": m["corr_rv"] - earlier(m["corr_rv"], minute_row, 5),
            "overnight_intraday_spread_5d": rolling(night - day, every, 5, "mean"),
            "volume_weighted_return_asymmetry_10d": rolling(
                k.replace_inf(volume_return / m["rv"]), minute_row, 10, "mean"
            ),
            "oi_spread_auction_interaction_20d": rolling(night - day, every, 20, "zscore")
            * rolling(m["auction_open_share"], minute_row, 20, "zscore"),
            "intraday_volume_bar_return_asymmetry_rank_zscore_20d": rolling(
                rank_across(bar_asymmetry, universe), minute_row, 20, "zscore"
            ),
            "directional_volume_return_corr_diff_zscore_20d": rolling(
                m["corr_rv"] - m["corr_absr_v"], minute_row, 20, "zscore"
            ),
            "confirm_weighted_intraday_volbar_asym_ewma20": exponential_mean(bar_asymmetry * sign(night), 20),
            "mag_volume_confirmed_overnight_dispersion_rank_zscore_20d": rolling(
                rank_across(dispersion, universe), every, 20, "zscore"
            ),
            "jump_share_zscore_20d": rolling(m["jump_share"], minute_row, 20, "zscore", 10),
            "intraday_dispersion_conditioned_reversal_rank_60d": rank_across(
                dispersion_gap(day, across(day, universe, "std"), 60, 10), universe, from_zero=True
            ),
            "auction_close_open_share_diff_zscore_20d": rolling(
                m["auction_close_share"] - m["auction_open_share"], minute_row, 20, "zscore", 10
            ),
            "pm_open30_ret_diff_zscore_20d": rolling(m["ret_pm"] - m["ret_open30"], every, 20, "zscore", 10),
            "intraday_price_range_ratio_zscore_20d": rolling(
                k.replace_inf((m["max_ret"] - m["min_ret"]) / m["rv"]), minute_row, 20, "zscore", 10
            ),
            "20d_spearman_corr_absr_v_vol_hhi": rank_correlation(m["corr_absr_v"], m["vol_hhi"], 20),
            "20d_beta_overnight_lag1_jump_share_csorth": jump_beta - across(jump_beta, universe, "median"),
            "60d_rank_beta_overnight_lag1_jump_share_mktadj": rank_beta - across(rank_beta, universe, "mean"),
            "20d_spearman_rskew_vol_hhi": rank_correlation(m["rskew"], m["vol_hhi"], 20),
            "20d_corr_overnight_traded_share": trading_pair_window(log_night, m["traded_share"], every, 20, "corr"),
            "20d_corr_sq_overnight_auction_open_share": trading_pair_window(
                log_night * log_night, m["auction_open_share"], every, 20, "corr"
            ),
            "5d_kurt_overnight_x_rank_illiq": rolling(log_night, k.notna(log_night), 5, "excess_kurtosis")
            * rank_across(m["illiq"], universe),
            "MaxBarRet_VolumeShare": best_share,
            "MinBarRet_VolumeShare": worst_share,
            "Overnight_Magnitude_ExtremeBarSpread_10d": rolling(
                size * (best_share - worst_share), every, 10, "mean"
            ),
            "OrderFlow_CorrDiff_10d": rolling(m["corr_rv"] - m["corr_pv"], minute_row, 10, "mean"),
            "TailRisk_SkewKurt_10d": rolling(m["rskew"] * m["rkurt"], minute_row, 10, "mean"),
            "OvernightVolShift_10d": rolling(
                sign(m["ret_pm"] - m["ret_open30"]) * (m["vol_open30_share"] - m["vol_close30_share"]),
                minute_row, 10, "mean",
            ),
            "IntradayVolumePatternAutocorr_10d": rolling(k.replace_inf(profile), every, 10, "mean"),
            "Overnight_Asym_IntradayDeviation_10d": rolling(sign(night) * distance, every, 10, "mean"),
            "CrossSec_LiqVol_FlowToxicity_10d": rolling(liquidity, minute_row, 10, "mean")
            / rolling(liquidity, minute_row, 60, "std", 2),
            "Overnight_Magnitude_HighLowVolReturn_LeadLag_10d": rolling(lead_lag, minute_row, 10, "mean")
            / rolling(lead_lag, minute_row, 60, "std", 30),
            "OvernightSign_DispersionRank_IntradayRet_20d": rolling(surprise, every, 20, "mean"),
            "elg_netbuy_ratio_5d": rolling(filled(net["elg"]), every, 5, "sum") * CNY
            / rolling(amount, every, 5, "sum"),
            "ovn_sign_open_close_ratio_spread_10d": rolling(
                k.mask(open_close, k.gt(log_night, 0.0)), minute_row, 10, "mean", 1
            )
            - rolling(k.mask(open_close, k.lt(log_night, 0.0)), minute_row, 10, "mean", 1),
            "elg_net_buy_amount_ratio": elg_ratio,
            "first_last_30min_ret_gap": morning - (logs[6] + logs[7]),
            "elg_netbuy_morning_weak_5d_vol20": rolling(elg_ratio * weak, every, 5, "sum")
            / rolling(k.log(close / k.delay(close, 1)), every, 20, "std"),
            "vol_hhi_ma10_5d_chg_std20": (hhi_mean[10] - earlier(hhi_mean[10], minute_row, 5))
            / rolling(m["vol_hhi"], minute_row, 20, "std"),
            "smart_minus_retail_order_imbalance_5d_ma_zscore_20d": zscore_of_mean(
                (smart - (net["sm"] + net["md"])) * CNY / amount, every, 5
            ),
            "vol_conditioned_return_gap_10d_ma_zscore_20d": zscore_of_mean(volume_return, minute_row, 10),
            "bar_vol_asym_5d_chg_zscore_20d": rolling(asymmetry_change, minute_row, 20, "zscore"),
            "corr_pv_ma10_ma20_diff_zscore_20d": rolling(pv_mean[10] - pv_mean[20], minute_row, 20, "zscore"),
            "intraday_residual_5d_ma_zscore_20d": zscore_of_mean(residual, every, 5),
            "rank_avg_early_late_rv_gap_jump_5d_zscore_20d": zscore_of_mean(
                (early_late + rank_across(m["jump_share"], universe)) / 2.0, minute_row, 5
            ),
            "elg_net_ratio_10d": flow_ratio(net["elg"] * CNY, 10),
            "volume_open_close_shift_5d": rolling(m["vol_close30_share"], minute_row, 5, "mean")
            - rolling(m["vol_open30_share"], minute_row, 5, "mean"),
            "efficiency_rv_corr_10d": trading_pair_window(m["efficiency"], m["rv"], minute_row, 10, "corr"),
            "lhb_count_intensity_20d": rolling(filled(inputs["alt_lhb_entries"]), every, 20, "sum")
            / rolling(amount, every, 20, "sum"),
            "vol_hhi_trend_10d": hhi_mean[5] - earlier(hhi_mean[5], minute_row, 5),
            "volume_lead_return_corr_10d": rolling(k.replace_inf(lead), minute_row, 10, "mean"),
            "large_minus_small_net_ratio_10d": flow_ratio((smart - net["sm"]) * CNY, 10),
            "price_volume_corr_trend_5_10": pv_mean[5] - pv_mean[10],
            "order_size_absnet_hhi_10d": rolling(concentration, flow_row, 10, "mean"),
            "bar_vol_asym_trend_5_20": rolling(m["bar_vol_asym"], minute_row, 5, "mean")
            - rolling(m["bar_vol_asym"], minute_row, 20, "mean"),
            "lunch_overnight_gap_5d": rolling(bars["lunch_gap"], every, 5, "mean")
            - rolling(log_night, every, 5, "mean"),
            "medium_net_ratio_10d": flow_ratio(net["md"], 10),
            "large_order_flow_skew_10d": rolling(k.replace_inf(net["elg"] / amount), flow_row, 10, "skew"),
            "large_order_flow_imbalance_10d": rolling(imbalance, flow_row, 10, "mean"),
            "intraday_bar_ret_dispersion_trend_5_20": rolling(spread, minute_row, 5, "mean")
            - rolling(spread, minute_row, 20, "mean"),
            "jump_share_skew_10d": rolling(m["jump_share"], minute_row, 10, "skew"),
            "large_flow_highvol_ret_interact_10d": rolling(
                imbalance * volume_return, k.all_of(flow_row, minute_row), 10, "mean"
            ),
            "margin_flow_intraday_vol_interact_10d": rolling(financing * m["bar_vol_asym"], every, 10, "mean"),
        }
        return {name: k.mask(k.replace_inf(outputs[name]), trading) for name in RDAGENT_SCREEN_NAMES}
