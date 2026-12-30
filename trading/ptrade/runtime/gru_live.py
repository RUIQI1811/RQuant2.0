# Micro-cap pool + GRU/jq240 live strategy (docs/minute-gru.md, user's choice 2026-12-21): the live strategy above
# (ptrade_live.py: top 50, at most 5 swaps a day, planned at LIVE_SNAPSHOT_AT from the closing snapshots, 09:21
# auction) scoring the day's main-board universe with the mean of the daily percentile ranks of the jq240 LightGBM
# window (MODEL) and the 5-minute GRU (GRU_MODEL); microcap_live.py below keeps the scores of the day's 300 smallest
# tradable stocks. Backtest rules-mc-grujqlive-microcap_model-live200k-from2020.
#
# Minute bars, GRU_MINUTE_SOURCE:
#   "after_close": at planning time, the planned session's 1-minute bars of every member (fetch_session_minutes);
#   "intraday": rq_gru_collect runs every five minutes of the session (GRU_COLLECT_AT) and keeps the bars it gets
#               from get_history; planning uses them when they are of the planned session, else falls back to
#               get_price.
# Without the whole session's minute bars for GRU_MIN_SHARE of the universe the plan fails (logged) and the shell
# retries at its next planning time, as for missing daily bars.
GRU_MINUTE_SOURCE = "after_close"
GRU_MIN_SHARE = 0.9
GRU_COLLECT_COUNT = 8  # 1-minute bars asked for at each collection (they overlap; later ones win)
GRU_COLLECT_AT = tuple("%02d:%02d" % (minute // 60, minute % 60) for minute in
                       list(range(9 * 60 + 35, 11 * 60 + 31, 5)) + list(range(13 * 60 + 5, 15 * 60 + 1, 5))) + ("15:02",)
_gru = {"day": None, "minutes": {}}


def rq_gru_collect(context):
    """Keep the latest 1-minute bars of every main-board stock (GRU_MINUTE_SOURCE "intraday")."""
    try:
        clock = beijing_clock()
        day = clock[:8]
        if _gru["day"] != day:
            _gru["day"], _gru["minutes"] = day, {}
        codes = main_codes(day)
        for first in range(0, len(codes), GRU_CHUNK):
            chunk = codes[first:first + GRU_CHUNK]
            data = get_history(GRU_COLLECT_COUNT, frequency="1m", field=GRU_FIELDS,  # noqa: F821
                               security_list=chunk, fq=None, include=True, is_dict=True)
            for code, bars in gru_minute_frames(data, day).items():
                kept = _gru["minutes"].setdefault(code, {})
                for row in zip(*bars):
                    kept[int(row[0])] = row[1:]
        rq_log("gru.collect", "%s %d stocks" % (clock[8:12], len(_gru["minutes"])))
    except Exception as exc:
        rq_log("live.error", "gru collect: %s" % _where(exc))


def collected_minutes(day):
    """The bars rq_gru_collect kept for ``day``, in get_price's layout, or {}."""
    if _gru["day"] != day:
        return {}
    out = {}
    for code, rows in _gru["minutes"].items():
        minutes = sorted(rows)
        fields = np.asarray([rows[minute] for minute in minutes], dtype=float)
        out[code] = (np.asarray(minutes, dtype=np.int64),) + tuple(fields[:, index] for index in range(len(GRU_FIELDS)))
    return gru_end_labels(out)


def plan_scores(inputs, last, clock):
    """The GRU/jq240 blend's scores of the universe on ``last``."""
    day = last.strftime("%Y%m%d")
    member = inputs["universe"].loc[last]
    codes = sorted(code for code, inside in zip(member.index, member.values) if inside)
    jq = daily_scores(inputs, pd.DatetimeIndex([last]))[last]
    minutes = collected_minutes(day) if GRU_MINUTE_SOURCE == "intraday" else {}
    if gru_finished(minutes, codes) < GRU_MIN_SHARE * len(codes):
        if GRU_MINUTE_SOURCE == "intraday":
            rq_log("gru.collected", "%d of %d stocks, asking again" % (len(minutes), len(codes)))
        minutes = fetch_session_minutes(codes, day, rq_log, today=day == clock[:8])
    found = gru_finished(minutes, codes)
    if found < GRU_MIN_SHARE * len(codes):
        raise ValueError("whole-session minute bars of %s for %d of %d universe members only" % (day, found, len(codes)))
    gru = gru_day_scores(GRU_MODEL, inputs, last, minutes, rq_log)
    blend = gru_blend(gru, jq)
    rq_log("live.model", "jq240 %s year=%s trees=%d + GRU %s year=%s seeds=%d" % (
        MODEL["run"], MODEL["prediction_year"], len(MODEL["trees"]), GRU_MODEL["run"], GRU_MODEL["prediction_year"],
        len(GRU_MODEL["seeds"])))
    rq_log("live.top10_jq240", ",".join(to_rquant(code) for code in ranked(jq)[:10]))
    rq_log("live.top10_gru", ",".join(to_rquant(code) for code in ranked(gru)[:10]))
    rq_log("live.blend_stocks", len(blend))
    return blend


_shell_initialize = initialize  # noqa: F821


def initialize(context):
    _shell_initialize(context)
    if GRU_MINUTE_SOURCE == "intraday":
        for moment in GRU_COLLECT_AT:
            run_daily(context, rq_gru_collect, time=moment)  # noqa: F821
