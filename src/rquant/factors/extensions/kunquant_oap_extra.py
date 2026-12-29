"""Market-wide series for the OAP liquidity beta: a cross-sectional mean or sum, and a rolling regression residual."""

from __future__ import annotations

from rquant.factors.extensions import kunquant_oap as op


def market(values, universe, how, minimum=30):
    """Mean or sum of ``values`` over the day's universe members, given to every stock."""
    result = {"mean": "total / count", "sum": "total"}[how]
    return op.cross(
        f"""
    double total = 0; size_t count = 0;
    for (size_t i = 0; i < num_stocks; ++i)
        if (input_1[i] > 0 && std::isfinite(input_0[i])) {{ total += input_0[i]; ++count; }}
    for (size_t i = 0; i < num_stocks; ++i) output_0[i] = count >= {minimum} ? {result} : NAN;""",
        values,
        universe,
    )


def last_residual(target, regressors, window, minimum, stride=1):
    """The row's own residual from a regression with intercept over the last ``window`` rows ``stride`` apart."""
    count = len(regressors) + 1
    append = "".join(f"s.h{j}.push_back(x{j});" for j in range(count))
    known = " && ".join(f"std::isfinite(s.h{j}[i])" for j in range(count))
    gather = "".join(f"a.push_back(s.h{j}[i]);" for j in range(1, count))
    return op.state(
        [target, *regressors],
        f"""
    {append}
    const int t = (int)s.h0.size() - 1;
    std::vector<double> a, v;
    bool current = false;
    for (int i = t % {stride} + std::max(0, t / {stride} - {window - 1}) * {stride}; i <= t; i += {stride})
        if ({known}) {{ a.push_back(1); {gather} v.push_back(s.h0[i]); current = i == t; }}
    y = NAN;
    if (current && v.size() >= {minimum}) {{
        const auto beta = rq_oap::lstsq(a, v, (int)v.size(), {count});
        double fitted = 0;
        for (int j = 0; j < {count}; ++j) fitted += a[(v.size() - 1) * {count} + j] * beta[j];
        y = v.back() - fitted;
    }}""",
        "".join(f"std::vector<double> h{j};" for j in range(count)),
    )
