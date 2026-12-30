# Micro-cap pool + GRU/(jq240 + paper_alpha) live strategy (user's choice 2026-12-22): the GRU strategy above
# (gru_live.py) with the jq240 score replaced by the mean of the jq240 + paper_alpha LightGBM seeds (PAPER_MODEL).
# Backtest rules-pamc-gru-pa5-microcap_model-live200k-from2020; docs/factor-sets.md. microcap_live.py below keeps the
# scores of the day's smallest tradable stocks (1000, POOL_SIZE in build_microcap_paper.py).
#
# The paper factors need the 1-minute bars of the last 20 trading days of every quoted main-board stock. The first plan
# after a start fetches the past 19 days (paper_stats logs each) and keeps their statistics in memory; later plans only
# add the new session. A plan that runs into missing minute bars fails (logged) and the next planning time goes on from
# the days already done.


def plan_scores(inputs, last, clock):
    """The GRU/(jq240 + paper_alpha) blend's scores of the universe on ``last``."""
    day = last.strftime("%Y%m%d")
    quoted = inputs["close"].loc[last]
    codes = sorted(quoted.index[quoted.notna().values])
    minutes = collected_minutes(day) if GRU_MINUTE_SOURCE == "intraday" else {}  # noqa: F821
    if gru_finished(minutes, codes) < PAPER_MIN_SHARE * len(codes):  # noqa: F821
        minutes = fetch_session_minutes(codes, day, rq_log, today=day == clock[:8])  # noqa: F821
    found = gru_finished(minutes, codes)  # noqa: F821
    if found < PAPER_MIN_SHARE * len(codes):  # noqa: F821
        raise ValueError("whole-session minute bars of %s for %d of %d quoted stocks only" % (day, found, len(codes)))
    columns = paper_factors(inputs, last, minutes, _pt["cache"], rq_log)  # noqa: F821
    union = paper_model_scores(PAPER_MODEL, inputs, last, columns)  # noqa: F821
    gru = gru_day_scores(GRU_MODEL, inputs, last, minutes, rq_log)  # noqa: F821
    blend = gru_blend(gru, union)  # noqa: F821
    rq_log("live.model", "jq240+paper_alpha %s year=%s seeds=%d + GRU %s year=%s seeds=%d" % (  # noqa: F821
        PAPER_MODEL["run"], PAPER_MODEL["prediction_year"], len(PAPER_MODEL["seeds"]),  # noqa: F821
        GRU_MODEL["run"], GRU_MODEL["prediction_year"], len(GRU_MODEL["seeds"])))  # noqa: F821
    rq_log("live.top10_union", ",".join(to_rquant(code) for code in ranked(union)[:10]))  # noqa: F821
    rq_log("live.top10_gru", ",".join(to_rquant(code) for code in ranked(gru)[:10]))  # noqa: F821
    rq_log("live.blend_stocks", len(blend))  # noqa: F821
    return blend
