"""paper_alpha: factors with published A-share evidence that no other library of this project covers.

Requested on 2026-12-22 ("look through the papers, then mine"). The list below was fixed from the papers' and broker
reports' own evidence before any column was computed or backtested here; no factor was chosen by its returns in this
project. The code was written independently from the published descriptions; nothing was copied.

Cross-stock spillover (panels of ``rquant.data.paper_panels``):

* ``code_nb_10``, ``code_nb_res_10``: Chen, An, Wang and Yu, "Attention Spillover in Asset Pricing" (JF): the
  value-weighted ten-day return of the five stocks on either side by listing code, and its cross-sectional residual on
  the stock's own ten-day return;
* ``peer_gap_1/5/21``: Fan and Chen (2025), peer return gap in China, after Chen, Chen, Chen and Li (2019): beta times
  the return of the 50 most correlated stocks minus the stock's own return. The papers use 60 monthly returns and a
  one-month gap; here the peers come from 250 daily returns, chosen monthly, and two shorter gaps are added because
  this project trades daily;
* ``similar_ret_21``: He, Wang and Yu (2021), similar stocks: the value-weighted month return of the 50 nearest stocks
  by standardised price, size and book-to-market (the paper also uses profitability and investment).

Price limits and salience:

* ``up_close_20``, ``up_fail_20``, ``down_close_20``, ``up_hit_120``: Zeng, Wang and Tang (2024) and Chen, Gao, He,
  Jiang and Xiong (NBER w24014): share of days closing at the upper limit, touching it but closing below, closing at
  the lower limit, and touching the upper limit;
* ``limit_beta_120``: Lin, Qiu and Zheng (2023): absolute beta on the daily share of stocks touching a limit, next to
  the market return (the window and the market control are this project's choice);
* ``salience_20``, ``salience_chg_20``: Sun, Wang and Zhu (2023), Zhang et al. (2024), after Cosemans and Frehen: the
  salience-weighted minus the plain mean daily return (theta 0.1, delta 0.7), and its change over 20 rows;
* ``ideal_amp_20``: Kaiyuan Securities: mean amplitude of the five highest-close days minus the five lowest of 20.

Minute bars (``rquant.data.paper_minutes`` and ``rquant.data.minutes``):

* ``apm_20``: Kaiyuan Securities APM: t-statistic of overnight minus afternoon residuals against the market, made
  orthogonal to the 20-day return;
* ``signed_jump_20``: Chao, Liu and Guo (2017): the day's jump size with the sign of the open-to-close return;
* Founder Securities' minute series, each a 20-day mean or standard deviation of a daily statistic:
  ``surge_*`` (moderate risk-taking), ``tide_*`` (complete tide), ``follow_*`` (waiting for rescue), ``goose_*``
  (lone goose), ``fog_20`` / ``tree_20`` / ``frost_20`` (hidden flowers), ``jump_*`` and ``amp_flip_20`` (moth to the
  flame). The reports combine the pieces with equal weights; the model gets them separately;
* ``amp_cut_10``: Kaiyuan Securities intraday amplitude cut, 10-day mean.

Cross-sectional means use the research universe's members of the day. Missing on days without a quote.
"""

from __future__ import annotations

import importlib
import inspect
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from rquant.data.paper_minutes import PAPER_MINUTE_NAMES
from rquant.data.paper_panels import PAPER_PANELS
from rquant.factors.extensions import kunquant_oap as oap
from rquant.factors.extensions import kunquant_panel as k
from rquant.factors.libraries.base import FactorLibrary, FactorSpec
from rquant.factors.libraries.hf_min import rolling_nan_mean
from rquant.factors.libraries.rdagent_v1 import trading_window
from rquant.factors.libraries.rdagent_v2 import overnight_log_return
from rquant.io import stable_hash

MONTH = 20
NEIGHBOURS_PER_SIDE = 5
SIMILAR = 50
LIMIT_WINDOW = 120
IDEAL_DAYS = 5
SALIENCE_THETA, SALIENCE_DELTA = 0.1, 0.7
MINUTE_DAILY_FIELDS = ("ret_pm", "rv", "jump_share")

# (source name, lookback in rows, description).
PAPER_ALPHA: tuple[tuple[str, int, str], ...] = (
    ("code_nb_10", 11, "value-weighted 10-day return of the 10 nearest listing codes"),
    ("code_nb_res_10", 11, "code_nb_10, residual on the stock's own 10-day return"),
    ("peer_gap_1", 272, "beta x 1-day return of the 50 most correlated stocks minus the own return"),
    ("peer_gap_5", 272, "beta x 5-day return of the 50 most correlated stocks minus the own return"),
    ("peer_gap_21", 293, "beta x 21-day return of the 50 most correlated stocks minus the own return"),
    ("similar_ret_21", 22, "value-weighted 21-day return of the 50 stocks nearest in price, size and book-to-market"),
    ("up_close_20", 20, "share of 20 days closing at the upper limit"),
    ("up_fail_20", 20, "share of 20 days touching the upper limit and closing below it"),
    ("down_close_20", 20, "share of 20 days closing at the lower limit"),
    ("up_hit_120", 120, "share of 120 days touching the upper limit"),
    ("limit_beta_120", 121, "absolute 120-day beta on the share of stocks touching a limit, with the market return"),
    ("salience_20", 21, "salience-weighted minus plain mean daily return, 20 days"),
    ("salience_chg_20", 41, "20-row change of salience_20"),
    ("ideal_amp_20", 20, "amplitude on the 5 highest-close days minus the 5 lowest-close days of 20"),
    ("apm_20", 21, "t-statistic of overnight minus afternoon market residuals, residual on the 20-day return"),
    ("signed_jump_20", 20, "daily jump size with the sign of the open-to-close return, 20-day mean"),
    ("surge_vol_mean_20", 20, "volatility after volume surges, distance to the market mean, 20-day mean"),
    ("surge_vol_std_20", 20, "volatility after volume surges, distance to the market mean, 20-day deviation"),
    ("surge_ret_mean_20", 20, "return in volume-surge minutes, distance to the market mean, 20-day mean"),
    ("surge_ret_std_20", 20, "return in volume-surge minutes, distance to the market mean, 20-day deviation"),
    ("tide_full_20", 20, "price speed of the whole volume tide, 20-day mean"),
    ("tide_strong_20", 20, "price speed of the strong half of the volume tide, 20-day mean"),
    ("tide_weak_std_20", 20, "price speed of the weak half of the volume tide, 20-day deviation"),
    ("follow_mean_20", 20, "volume following the day's largest minutes, 20-day mean"),
    ("follow_std_20", 20, "volume following the day's largest minutes, 20-day deviation"),
    ("goose_mean_20", 20, "turnover correlation with other stocks in quiet market minutes, 20-day mean"),
    ("goose_std_20", 20, "turnover correlation with other stocks in quiet market minutes, 20-day deviation"),
    ("fog_20", 20, "dispersion of lagged-volume t-values in the minute regression, 20-day mean"),
    ("tree_20", 20, "absolute intercept t-value, negative on low-F days, 20-day mean"),
    ("frost_20", 20, "mean absolute correlation of 20 days of intercept t-values with other stocks"),
    ("jump_mean_20", 20, "minute jump degree, 20-day mean"),
    ("jump_std_20", 20, "minute jump degree, 20-day deviation"),
    ("amp_flip_20", 20, "daily amplitude, negative on days with a low jump degree, 20-day mean"),
    ("amp_cut_10", 10, "minute amplitude of the highest- minus the lowest-return minutes, 10-day mean"),
)
PAPER_ALPHA_NAMES = tuple(row[0] for row in PAPER_ALPHA)

# Published ideas left out, with the reason. Decided before any column was tested.
PAPER_ALPHA_SKIPPED: dict[str, str] = {
    "tug_of_war": "Cheema et al. (2022) find no predictive power of overnight/daytime reversals in China",
    "capital_gains_overhang": "arXiv 2505.20608 finds it insignificant in China (t 0.89)",
    "news_linked_peers": "Ge, Li and Zheng (2024) need news co-mentions, which this project has no access to",
    "firm_connection": "Wu, Huang, Liu and Meng need supply-chain, analyst and patent links",
    "trend_factor_china": "Liu, Zhou and Zhu fit a regression inside the factor; the model already does that",
    "ideal_reversal": "Kaiyuan's ideal reversal needs trade counts, which Tushare bars lack",
    "team_coin": "the exact Founder formula could not be read from a primary source",
    "climbing_peak": "the exact Founder formula could not be read from a primary source",
    "clouds_clearing": "the exact Founder formula could not be read from a primary source",
    "startled_grass": "the exact Founder formula could not be read from a primary source",
    "rapids": "the Founder formula is not published in readable text",
    "equal_treatment": "the Founder formula is not published in readable text",
    "long_short_game": "the Founder formula is not published in readable text",
    "drifting": "the description of the 20-day intraday-return threshold is ambiguous and its evidence the weakest",
}


def cross(body: str, *nodes: Any) -> Any:
    """A cross-sectional C++ operator over one day's ``num_stocks`` values: ``input_i`` in, ``output_0`` out."""
    names = [f"n{index}" for index in range(len(nodes))]
    return oap.lower(oap.cross(body, *(oap.input_(name) for name in names)), dict(zip(names, nodes, strict=True)))


def market_mean(value: Any, universe: Any) -> Any:
    """The day's mean of ``value`` over the universe's members, the same for every stock."""
    return cross(
        """
        double total = 0; size_t count = 0;
        for (size_t j = 0; j < num_stocks; ++j)
            if (input_1[j] > 0 && std::isfinite(input_0[j])) { total += input_0[j]; ++count; }
        for (size_t i = 0; i < num_stocks; ++i) output_0[i] = count ? total / count : NAN;""",
        value,
        universe,
    )


def cross_residual(y: Any, x: Any, universe: Any) -> Any:
    """Residual of ``y`` on ``x`` and a constant, fitted on the universe's members of the day."""
    return cross(
        """
        double sx = 0, sy = 0, count = 0;
        for (size_t j = 0; j < num_stocks; ++j)
            if (input_2[j] > 0 && std::isfinite(input_0[j]) && std::isfinite(input_1[j])) {
                sy += input_0[j]; sx += input_1[j]; ++count;
            }
        const double my = sy / count, mx = sx / count;
        double xx = 0, xy = 0;
        for (size_t j = 0; j < num_stocks; ++j)
            if (input_2[j] > 0 && std::isfinite(input_0[j]) && std::isfinite(input_1[j])) {
                const double dx = input_1[j] - mx; xx += dx * dx; xy += dx * (input_0[j] - my);
            }
        for (size_t i = 0; i < num_stocks; ++i)
            output_0[i] = (count > 2 && xx > 0) ? input_0[i] - my - xy / xx * (input_1[i] - mx) : NAN;""",
        y,
        x,
        universe,
    )


def code_neighbours(value: Any, weight: Any, code: Any) -> Any:
    """Weighted mean of ``value`` over the nearest codes on either side; at least half of them must exist."""
    side = NEIGHBOURS_PER_SIDE
    return cross(
        f"""
        std::vector<size_t> order;
        for (size_t j = 0; j < num_stocks; ++j) if (std::isfinite(input_2[j])) order.push_back(j);
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {{ return input_2[a] < input_2[b]; }});
        for (size_t i = 0; i < num_stocks; ++i) output_0[i] = NAN;
        const int n = (int)order.size();
        for (int p = 0; p < n; ++p) {{
            const size_t i = order[p];
            double total = 0, weights = 0; int found = 0;
            for (int step = -1; step <= 1; step += 2) {{
                int taken = 0;
                for (int q = p + step; q >= 0 && q < n && taken < {side}; q += step) {{
                    const size_t j = order[q];
                    if ((input_2[j] >= 1e7) != (input_2[i] >= 1e7)) break;
                    if (!std::isfinite(input_0[j]) || !std::isfinite(input_1[j])) continue;
                    total += input_0[j] * input_1[j]; weights += input_1[j]; ++taken; ++found;
                }}
            }}
            if (found >= {side} && weights > 0) output_0[i] = total / weights;
        }}""",
        value,
        weight,
        code,
    )


def similar_return(value: Any, weight: Any, traits: list[Any], universe: Any) -> Any:
    """Weighted mean of ``value`` over the ``SIMILAR`` members nearest in the standardised ``traits``."""
    count = len(traits)
    finite = " && ".join(f"std::isfinite(input_{index + 3}[j])" for index in range(count))
    load = " ".join(f"z[j * {count} + {index}] = input_{index + 3}[j];" for index in range(count))
    return cross(
        f"""
        std::vector<double> z(num_stocks * {count});
        std::vector<char> own(num_stocks), candidate(num_stocks);
        for (size_t j = 0; j < num_stocks; ++j) {{
            {load}
            own[j] = {finite};
            candidate[j] = own[j] && input_2[j] > 0 && std::isfinite(input_0[j]) && std::isfinite(input_1[j]);
        }}
        for (int c = 0; c < {count}; ++c) {{
            double total = 0, squares = 0, n = 0;
            for (size_t j = 0; j < num_stocks; ++j) {{
                const double v = z[j * {count} + c];
                if (input_2[j] > 0 && std::isfinite(v)) {{ total += v; ++n; }}
            }}
            const double mean = total / n;
            for (size_t j = 0; j < num_stocks; ++j) {{
                const double v = z[j * {count} + c];
                if (input_2[j] > 0 && std::isfinite(v)) squares += (v - mean) * (v - mean);
            }}
            const double sd = std::sqrt(squares / (n - 1));
            for (size_t j = 0; j < num_stocks; ++j) z[j * {count} + c] = (z[j * {count} + c] - mean) / sd;
        }}
        typedef std::pair<double, size_t> Near;
        std::vector<Near> near;
        for (size_t i = 0; i < num_stocks; ++i) {{
            output_0[i] = NAN;
            if (!own[i]) continue;
            near.clear();
            for (size_t j = 0; j < num_stocks; ++j) if (candidate[j] && j != i) {{
                double distance = 0;
                for (int c = 0; c < {count}; ++c) {{
                    const double d = z[j * {count} + c] - z[i * {count} + c]; distance += d * d;
                }}
                near.emplace_back(distance, j);
            }}
            if (near.size() < {SIMILAR}) continue;
            std::nth_element(near.begin(), near.begin() + {SIMILAR - 1}, near.end());
            // Sum in stock order, so the result does not depend on how the selection left them.
            std::sort(near.begin(), near.begin() + {SIMILAR},
                      [](const Near& a, const Near& b) {{ return a.second < b.second; }});
            double total = 0, weights = 0;
            for (int m = 0; m < {SIMILAR}; ++m) {{
                const size_t j = near[m].second; total += input_0[j] * input_1[j]; weights += input_1[j];
            }}
            if (weights > 0) output_0[i] = total / weights;
        }}""",
        value,
        weight,
        universe,
        *traits,
    )


def past_window(values: list[Any], window: int, body: str) -> Any:
    """Run ``body`` on the stock's last ``window`` rows where every one of ``values`` is present.

    ``body`` sees the rows oldest first as ``w0[i]``, ``w1[i]``, ... and assigns ``y``. Rows with a missing value are
    skipped, and the result is missing on them.
    """
    count = len(values)
    present = " && ".join(f"std::isfinite(x{index})" for index in range(count))
    store = " ".join(f"s.ring[{index}][s.next] = x{index};" for index in range(count))
    unroll = " ".join(
        f"double w{index}[{window}]; "
        f"for (int i = 0; i < {window}; ++i) w{index}[i] = s.ring[{index}][(s.next + i) % {window}];"
        for index in range(count)
    )
    return k.cpp_state(
        values,
        f"y = NAN; if ({present}) {{ {store} s.next = (s.next + 1) % {window}; "
        f"if (s.count < {window}) ++s.count; if (s.count == {window}) {{ {unroll} {body} }} }}",
        members=f"{{T}} ring[{count}][{window}]; int next; int count;",
        init="s.next = 0; s.count = 0;",
    )


def simple_return(close: Any) -> Any:
    """``close`` over the stock's previous quoted close, minus 1."""
    return k.cpp_state(
        [close],
        "if (std::isnan(x0)) { y = NAN; } else { y = x0 / s.close - 1; s.close = x0; }",
        members="{T} close;",
        init="s.close = NAN;",
    )


def return_over(close: Any, days: int) -> Any:
    """``close`` over the last quote known ``days`` rows ago, minus 1."""
    return k.cpp_state(
        [close],
        f"if (std::isfinite(x0)) s.last = x0; y = x0 / s.ring[s.next] - 1; "
        f"s.ring[s.next] = s.last; s.next = (s.next + 1) % {days};",
        members=f"{{T}} ring[{days}]; {{T}} last; int next;",
        init=f"for (int i = 0; i < {days}; ++i) s.ring[i] = NAN; s.last = NAN; s.next = 0;",
    )


def peer_gap(own: Any, peer: Any, beta: Any, days: int) -> Any:
    """``beta`` times the peers' return over ``days`` rows minus the stock's own log return over them.

    A suspended day has no own return (the next quote carries it); at least 60% of the days must be quoted.
    """
    minimum = max(1, round(0.6 * days))
    return k.cpp_state(
        [own, peer, beta],
        f"s.own[s.next] = x0; s.peer[s.next] = x1; s.next = (s.next + 1) % {days}; "
        "double own = 0, peer = 0; int quoted = 0; "
        f"for (int i = 0; i < {days}; ++i) {{ peer += s.peer[i]; "
        "if (std::isfinite(s.own[i])) { own += s.own[i]; ++quoted; } } "
        f"y = quoted >= {minimum} ? x2 * peer - own : NAN;",
        members=f"{{T}} own[{days}]; {{T}} peer[{days}]; int next;",
        init=f"for (int i = 0; i < {days}; ++i) s.own[i] = s.peer[i] = NAN; s.next = 0;",
    )


# |b2| of w0 = a + b1 w1 + b2 w2.
LIMIT_BETA = f"""
    const int n = {LIMIT_WINDOW};
    double m0 = 0, m1 = 0, m2 = 0;
    for (int i = 0; i < n; ++i) {{ m0 += w0[i] / n; m1 += w1[i] / n; m2 += w2[i] / n; }}
    double s11 = 0, s22 = 0, s12 = 0, s01 = 0, s02 = 0;
    for (int i = 0; i < n; ++i) {{
        const double a = w0[i] - m0, b = w1[i] - m1, c = w2[i] - m2;
        s11 += b * b; s22 += c * c; s12 += b * c; s01 += a * b; s02 += a * c;
    }}
    const double determinant = s11 * s22 - s12 * s12;
    if (determinant > 1e-12 * s11 * s22) y = std::fabs((s11 * s02 - s12 * s01) / determinant);"""

# Days ranked by |r - m| / (|r| + |m| + theta), most salient first; ties share their average rank.
SALIENCE = f"""
    double salience[{MONTH}], weighted = 0, weights = 0, plain = 0;
    for (int i = 0; i < {MONTH}; ++i)
        salience[i] = std::fabs(w0[i] - w1[i]) / (std::fabs(w0[i]) + std::fabs(w1[i]) + {SALIENCE_THETA});
    for (int i = 0; i < {MONTH}; ++i) {{
        double above = 0, equal = 0;
        for (int j = 0; j < {MONTH}; ++j) {{ above += salience[j] > salience[i]; equal += salience[j] == salience[i]; }}
        const double weight = std::pow({SALIENCE_DELTA}, above + (equal + 1) / 2);
        weighted += weight * w0[i]; weights += weight; plain += w0[i] / {MONTH};
    }}
    y = weighted / weights - plain;"""

IDEAL_AMPLITUDE = f"""
    int order[{MONTH}];
    for (int i = 0; i < {MONTH}; ++i) order[i] = i;
    std::stable_sort(order, order + {MONTH}, [&](int a, int b) {{ return w0[a] < w0[b]; }});
    y = 0;
    for (int i = 0; i < {IDEAL_DAYS}; ++i)
        y += (w1[order[{MONTH - 1} - i]] - w1[order[i]]) / {IDEAL_DAYS};"""

# Pooled regression of overnight (w0) and afternoon (w1) returns on the market's (w2, w3), then the t-statistic of the
# daily difference of the two residuals; the intercept cancels.
APM = f"""
    const int n = {MONTH};
    double mx = 0, my = 0;
    for (int i = 0; i < n; ++i) {{ my += (w0[i] + w1[i]) / (2 * n); mx += (w2[i] + w3[i]) / (2 * n); }}
    double xx = 0, xy = 0;
    for (int i = 0; i < n; ++i) {{
        xx += (w2[i] - mx) * (w2[i] - mx) + (w3[i] - mx) * (w3[i] - mx);
        xy += (w2[i] - mx) * (w0[i] - my) + (w3[i] - mx) * (w1[i] - my);
    }}
    if (xx > 0) {{
        double gap[{MONTH}], mean = 0, squares = 0;
        for (int i = 0; i < n; ++i) {{
            gap[i] = (w0[i] - w1[i]) - xy / xx * (w2[i] - w3[i]); mean += gap[i] / n;
        }}
        for (int i = 0; i < n; ++i) squares += (gap[i] - mean) * (gap[i] - mean);
        if (squares > 0) y = mean / std::sqrt(squares / (n - 1) / n);
    }}"""


class PaperAlphaLibrary(FactorLibrary):
    """Published A-share factors, evaluated in KunQuant on the calendar grid."""

    family = "paper_alpha"
    required_inputs = ("open", "high", "low", "close", "cap")
    reference_inputs = (
        *PAPER_PANELS,
        "basic_pb",
        *(f"mf_{name}" for name in MINUTE_DAILY_FIELDS),
        *(f"pm_{name}" for name in PAPER_MINUTE_NAMES),
        "pm_frost",
        "universe",
    )
    strict_float = True

    @property
    def specs(self) -> tuple[FactorSpec, ...]:
        return tuple(
            FactorSpec(
                canonical_name=f"ppr_{ordinal:03d}",
                source_name=name,
                family=self.family,
                ordinal=ordinal,
                formula=description,
                max_lookback=lookback,
                implementation=f"rquant.factors.libraries.paper_alpha.{name}",
                catalog_version=1,
            )
            for ordinal, (name, lookback, description) in enumerate(PAPER_ALPHA, 1)
        )

    @property
    def implementation_fingerprint(self) -> str:
        """Also pin the panels' and the minute statistics' definitions, which live in ``rquant.data``."""
        modules = ("rquant.data.paper_panels", "rquant.data.paper_minutes", "rquant.data.minutes")
        return stable_hash(
            {
                "module": super().implementation_fingerprint,
                **{name: inspect.getsource(importlib.import_module(name)) for name in modules},
            }
        )

    def load_reference_inputs(self, canonical_root: Any, dates: Any, instruments: Any) -> tuple[dict[str, Any], dict]:
        import pandas as pd

        from rquant.data.minutes import minute_daily_panels
        from rquant.data.paper_minutes import paper_minute_panels
        from rquant.data.paper_panels import paper_daily_panels, rolling_mean_abs_correlation
        from rquant.data.reference import load_reference_manifest
        from rquant.errors import DataContractError
        from rquant.factors.daily_panels import daily_basic_panels
        from rquant.io import sha256_file

        canonical_root = Path(canonical_root)
        inputs, hashes = paper_daily_panels(canonical_root, dates, instruments)
        for panels, read in (
            minute_daily_panels(canonical_root, dates, instruments, MINUTE_DAILY_FIELDS),
            paper_minute_panels(canonical_root, dates, instruments),
        ):
            inputs.update(panels)
            hashes.update({f"paper_{name}": value for name, value in read.items()})
        inputs["pm_frost"] = rolling_mean_abs_correlation(inputs["pm_reg_t0"], MONTH)

        root = canonical_root / "reference"
        files = load_reference_manifest(canonical_root)["files"]
        years = set(pd.DatetimeIndex(dates).year)
        daily_files = {
            name: digest for name, digest in files.items()
            if name.startswith("daily_basic/") and int(name.split("=")[1][:4]) in years
        }
        for name, digest in daily_files.items():
            if sha256_file(root / name) != digest:
                raise DataContractError(f"Reference file differs from its manifest: {root / name}")
        inputs.update(daily_basic_panels([root / name for name in sorted(daily_files)], ("pb",), dates, instruments))
        hashes["paper_daily_basic"] = stable_hash(daily_files)
        return inputs, hashes

    def build(self, inputs: Mapping[str, Any]) -> Mapping[str, Any]:
        open_, high, low, close, cap = (inputs[name] for name in self.required_inputs)
        universe = inputs["universe"]
        trading = k.notna(close)

        def positive(value: Any) -> Any:
            return k.mask(value, k.gt(value, 0.0))

        def quoted(name: str) -> Any:
            return k.mask(inputs[name], trading)

        def mean(value: Any, window: int = MONTH) -> Any:
            return rolling_nan_mean(k.mask(value, trading), window, window // 2)

        def deviation(value: Any) -> Any:
            return k.rolling_nan_std(k.mask(value, trading), MONTH, MONTH // 2)

        def distance(value: Any) -> Any:
            return k.absolute(value - market_mean(value, universe))

        def flipped(value: Any, by: Any) -> Any:
            """``value``, negative on days when ``by`` is below the market's mean."""
            return k.mask(k.select(k.lt(by, market_mean(by, universe)), value * -1.0, value), k.notna(by))

        daily = simple_return(close)
        market = market_mean(daily, universe)
        crowd = market_mean(inputs["pp_any_hit"], universe)
        own_10 = return_over(close, 10)
        neighbours = k.mask(code_neighbours(own_10, cap, inputs["pp_code"]), trading)
        log_daily = k.scalar_map("std::log1p(x0)", daily)
        salience = past_window([daily, market], MONTH, SALIENCE)
        amplitude = high / low - 1.0
        overnight = overnight_log_return(open_, close)
        afternoon = quoted("mf_ret_pm")
        apm = past_window(
            [overnight, afternoon, market_mean(overnight, universe), market_mean(afternoon, universe)], MONTH, APM
        )
        jump_size = k.sqrt(inputs["mf_jump_share"]) * inputs["mf_rv"]
        surge_vol, surge_ret = distance(quoted("pm_surge_vol")), distance(quoted("pm_surge_ret"))
        jump = quoted("pm_jump_degree")
        outputs = {
            "code_nb_10": neighbours,
            "code_nb_res_10": cross_residual(neighbours, own_10, universe),
            **{
                f"peer_gap_{days}": peer_gap(log_daily, inputs["pp_peer_ret"], inputs["pp_peer_beta"], days)
                for days in (1, 5, 21)
            },
            "similar_ret_21": similar_return(
                return_over(close, 21),
                cap,
                [k.log(positive(inputs["pp_price"])), k.log(positive(cap)), 1.0 / positive(inputs["basic_pb"])],
                universe,
            ),
            "up_close_20": trading_window(inputs["pp_up_close"], trading, MONTH, "mean"),
            "up_fail_20": trading_window(inputs["pp_up_fail"], trading, MONTH, "mean"),
            "down_close_20": trading_window(inputs["pp_down_close"], trading, MONTH, "mean"),
            "up_hit_120": trading_window(inputs["pp_up_hit"], trading, LIMIT_WINDOW, "mean"),
            "limit_beta_120": past_window([daily, market, crowd], LIMIT_WINDOW, LIMIT_BETA),
            "salience_20": salience,
            "salience_chg_20": salience - k.delay(salience, MONTH),
            "ideal_amp_20": past_window([close, amplitude], MONTH, IDEAL_AMPLITUDE),
            "apm_20": cross_residual(apm, return_over(close, MONTH), universe),
            "signed_jump_20": mean(k.sign(close / open_ - 1.0) * jump_size),
            "surge_vol_mean_20": mean(surge_vol),
            "surge_vol_std_20": deviation(surge_vol),
            "surge_ret_mean_20": mean(surge_ret),
            "surge_ret_std_20": deviation(surge_ret),
            "tide_full_20": mean(inputs["pm_tide_full"]),
            "tide_strong_20": mean(inputs["pm_tide_strong"]),
            "tide_weak_std_20": deviation(inputs["pm_tide_weak"]),
            "follow_mean_20": mean(inputs["pm_follow"]),
            "follow_std_20": deviation(inputs["pm_follow"]),
            "goose_mean_20": mean(inputs["pm_lone_goose"]),
            "goose_std_20": deviation(inputs["pm_lone_goose"]),
            "fog_20": mean(inputs["pm_fog_std"]),
            "tree_20": mean(flipped(k.absolute(quoted("pm_reg_t0")), quoted("pm_reg_f"))),
            "frost_20": inputs["pm_frost"],
            "jump_mean_20": mean(jump),
            "jump_std_20": deviation(jump),
            "amp_flip_20": mean(flipped(amplitude, jump)),
            "amp_cut_10": mean(inputs["pm_amp_cut"], 10),
        }
        return {name: k.mask(k.replace_inf(outputs[name]), trading) for name in PAPER_ALPHA_NAMES}
