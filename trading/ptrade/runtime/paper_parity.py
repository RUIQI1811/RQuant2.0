# GRU/(jq240 + paper_alpha) micro-cap parity run for PTrade's research notebook: builds the main-board inputs as of
# AS_OF from PTrade data, computes the 34 paper_alpha columns from its daily bars, price limits and the 1-minute bars
# of 20 trading days, scores the day with the LightGBM seeds and the 5-minute GRU, blends them as the live strategy
# does, and compares every column, the three scores, the micro-cap pool and the pool's top 50 with RQuant's backtest
# of that day (EXPECTED, EXPECTED_FACTORS, EXPECTED_POOL). It also times the minute-bar fetch. READ-ONLY: no orders.
# Results stay in RESULT; running the cell again in the same session reuses the days already fetched.
AS_OF = "20261208"
DAYS = 1100
TOP_N = 50
TAG = "[RQ]"
OUT = []
RESULT = {}
PARITY_CACHE = {}


def log(key, value=""):
    line = "%s %s=%s" % (TAG, key, value)
    OUT.append(line)
    print(line)


def compare_factors(columns, codes):
    """One line per column: stocks with a value in ours, RQuant's and both, the rank correlation, and the share of
    stocks whose relative gap is below 1%."""
    mine = columns.loc[codes]
    mine = mine.set_axis([to_rquant(code) for code in mine.index], axis=0)
    names, values = expected_factors()
    index = [_rquant_code(code) for code in names]
    for position, name in enumerate(PAPER_NAMES):
        theirs = pd.Series(values[:, position], index=index).dropna()
        ours = mine[name].dropna()
        common = ours.index.intersection(theirs.index)
        if len(common) < 3:
            log("factor.%s" % name, "ours %d RQuant %d both %d" % (len(ours), len(theirs), len(common)))
            continue
        a, b = ours[common], theirs[common]
        close = ((a - b).abs() <= 0.01 * b.abs() + 1e-9).mean()
        log("factor.%s" % name, "ours %d RQuant %d both %d corr %.4f within1pct %.3f" % (
            len(ours), len(theirs), len(common), a.rank().corr(b.rank()), close))


def minute_labels(minutes, tag):
    """How PTrade labels the bars: Tushare has 241 a day labelled by their end (09:30 auction, 09:31-11:30,
    13:01-15:00). Labels by start would show 13:00 and lack 11:30 and 15:00."""
    if not minutes:
        return
    seen = [set(int(minute) for minute in bars[0]) for bars in minutes.values()]
    marks = (("0930", 570), ("0931", 571), ("1130", 690), ("1300", 780), ("1301", 781), ("1459", 899), ("1500", 900))
    log("%s.labels" % tag, " ".join("%s:%d" % (name, sum(1 for stock in seen if at in stock)) for name, at in marks))


def probe_latest_minutes():
    """Whether the newest session's 1-minute bars are there at the time of this run (a sample of 100 stocks)."""
    now = time.strftime("%Y%m%d%H%M", time.gmtime(time.time() + 8 * 3600))
    days = trading_calendar(now[:8])
    for day in days[-2:]:
        stamp = day.strftime("%Y%m%d")
        found = fetch_session_minutes(main_codes(stamp)[:100], stamp, lambda *args: None)
        lengths = [len(bars[0]) for bars in found.values()]
        log("probe.latest_minutes", "Beijing %s: %s has %d of 100 stocks, up to %d bars" % (
            now, stamp, len(found), max(lengths) if lengths else 0))


def run_paper_parity():
    began = time.time()
    inputs = build_inputs(AS_OF, DAYS, log, codes=main_codes(AS_OF), cache=PARITY_CACHE)
    RESULT["inputs"] = inputs
    last = inputs["close"].index[-1]
    day = last.strftime("%Y%m%d")
    member = inputs["universe"].loc[last]
    codes = sorted(code for code, inside in zip(member.index, member.values) if inside)
    quoted = inputs["close"].loc[last]
    log("parity.date", day)
    log("parity.universe", len(codes))
    log("parity.inputs_seconds", round(time.time() - began, 2))
    minutes = fetch_session_minutes(sorted(quoted.index[quoted.notna().values]), day, log)
    counts = pd.Series([len(minutes[code][0]) for code in minutes], dtype=int).value_counts().head(5)
    log("parity.minutes_per_stock", ",".join("%d:%d" % (bars, stocks) for bars, stocks in counts.items()))
    minute_labels(minutes, "parity.minutes")
    try:
        probe_latest_minutes()
    except Exception as exc:
        log("probe.error", "%s: %s" % (type(exc).__name__, exc))
    gru = gru_day_scores(GRU_MODEL, inputs, last, minutes, log)
    compare("gru", gru, EXPECTED["gru"])
    columns = paper_factors(inputs, last, minutes, PARITY_CACHE, log)
    RESULT.update(gru=gru, minutes=minutes, columns=columns, cache=PARITY_CACHE)
    compare_factors(columns, codes)
    union = paper_model_scores(PAPER_MODEL, inputs, last, columns)
    blend = gru_blend(gru, union)
    RESULT.update(union=union, blend=blend)
    compare("union", union, EXPECTED["union"])
    compare("blend", blend, EXPECTED["blend"])
    compare_microcap(inputs, last, blend)
    log("parity.seconds", round(time.time() - began, 2))


log("parity", "start " + time.strftime("%Y-%m-%d %H:%M:%S"))
try:
    run_paper_parity()
except Exception as exc:
    log("parity.error", "%s: %s" % (type(exc).__name__, exc))
    raise
log("parity", "end " + time.strftime("%Y-%m-%d %H:%M:%S"))
