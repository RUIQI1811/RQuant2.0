# GRU/jq240 micro-cap parity run for PTrade's research notebook: builds the main-board inputs as of AS_OF from PTrade
# data, scores the day with the jq240 LightGBM window and the 5-minute GRU (from PTrade's 1-minute bars of AS_OF),
# blends them as the live strategy does, and compares the three scores, the micro-cap pool and the pool's top 50 with
# RQuant's backtest of that day (EXPECTED, EXPECTED_POOL). It also times the minute-bar fetch and the GRU. READ-ONLY:
# no orders. Results stay in RESULT.
AS_OF = "20261208"
DAYS = 1100
TOP_N = 50
TAG = "[RQ]"
OUT = []
RESULT = {}


def log(key, value=""):
    line = "%s %s=%s" % (TAG, key, value)
    OUT.append(line)
    print(line)


def run_gru_parity():
    began = time.time()
    cache = {}
    inputs = build_inputs(AS_OF, DAYS, log, codes=main_codes(AS_OF), cache=cache)
    RESULT["inputs"] = inputs
    last = inputs["close"].index[-1]
    day = last.strftime("%Y%m%d")
    member = inputs["universe"].loc[last]
    codes = sorted(code for code, inside in zip(member.index, member.values) if inside)
    log("parity.date", day)
    log("parity.universe", len(codes))
    log("parity.inputs_seconds", round(time.time() - began, 2))
    jq = daily_scores(inputs, pd.DatetimeIndex([last]))[last]
    minutes = fetch_session_minutes(codes, day, log)
    counts = pd.Series([len(minutes[code][0]) for code in minutes], dtype=int).value_counts().head(5)
    log("parity.minutes_per_stock", ",".join("%d:%d" % (bars, stocks) for bars, stocks in counts.items()))
    gru = gru_day_scores(GRU_MODEL, inputs, last, minutes, log)
    blend = gru_blend(gru, jq)
    RESULT.update(jq240=jq, gru=gru, blend=blend, minutes=minutes, cache=cache)
    log("score.top%d" % TOP_N, ",".join(to_rquant(code) for code in ranked(blend)[:TOP_N]))
    for name, mine in (("jq240", jq), ("gru", gru), ("blend", blend)):
        compare(name, mine, EXPECTED[name])
    compare_microcap(inputs, last, blend)
    log("parity.seconds", round(time.time() - began, 2))


log("parity", "start " + time.strftime("%Y-%m-%d %H:%M:%S"))
try:
    run_gru_parity()
except Exception as exc:
    log("parity.error", "%s: %s" % (type(exc).__name__, exc))
    raise
log("parity", "end " + time.strftime("%Y-%m-%d %H:%M:%S"))
