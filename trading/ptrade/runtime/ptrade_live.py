# jq240 + LightGBM live trading in Guojin PTrade (the trading module: 量化 -> 交易). Paste the whole generated file
# (trading/ptrade/generated/jq240_ptrade_live.py) into a new PTrade strategy, daily frequency, and start a trade with it.
#
# PTrade runs the strategy on the broker's servers and leaves it running from day to day. Each trading day:
# * LIVE_PLAN_AT (21:00 the evening before, then from 08:00 to 09:42 Beijing) builds the jq240 inputs from PTrade's
#   data through the last finished session and scores sh_main with the exported LightGBM window, until it has a plan
#   for that session. PTrade's daily bars of a session come in only around 09:10 the next morning (2026-11-13 and
#   2026-11-17: missing at 09:05, in by 09:12), so a morning run first checks a sample of them (a second) and plans
#   only once they are in, every two minutes from 09:00. The 21:00 run plans the session before (its bars are in) and
#   so fills the cache: the per-day lookups, the market return and the statements stay in memory, and the morning run
#   takes about 4 minutes instead of 8 (the first run after a start, about 20). It also plans at once when the trade
#   is started, and at 09:10.
# * LIVE_AUCTION_AT (09:21, again at 09:23 if the plan came late) decides like the backtest's TopkDropoutStrategy
#   (top LIVE_TOPK, drop at most LIVE_N_DROP, and also sell every holding ranked outside the top LIVE_EXIT_RANK_PCT
#   of sh_main) against the real holdings and the previous close, and sends the sells at the limit-down price and the
#   buys at most LIVE_AUCTION_BUY above the previous close, so the opening auction fills both at the open. Buys only use the
#   cash on hand before the auction, so the account keeps about LIVE_N_DROP slots in cash for the next day.
# * If the plan was not ready for the auction: sells at the first of LIVE_SELL_AT it is ready for and buys at the
#   LIVE_BUY_AT a minute later, as marketable limit orders. Nothing is sent after 10:00.
# * The plan is also kept in PTrade's ``g``, which survives a server restart: a trade the broker restarts (as on
#   2026-11-16, after the weekend) trades on the plan it already had instead of planning again from cold (20 minutes,
#   which missed both the auction and the after-open orders).
# * With LIVE_SNAPSHOT_AT (the main-board blend, whose morning plan takes about 16 minutes and so missed the auction),
#   the session is planned the same afternoon from PTrade's closing snapshots, and the morning only trades.
# It trades at most once a day, and not at all on a day the account already has orders for sh_main stocks.
#
# LIVE_DRY_RUN = True (the default) sends nothing: it logs the orders it would send, once at start and then at each
# auction. Set it to False only after a dry run looks right. The account is the one the PTrade login trades; nothing
# about it is written here.
LIVE_DRY_RUN = True
LIVE_UNIVERSE = "sh_main"  # the board the strategy scores and trades: "sh_main" (60xxxx) or "main" (60xxxx + 00xxxx)
LIVE_CAPITAL = 0  # the most the strategy may hold (holdings at market plus cash); 0 = all its holdings and cash
LIVE_TOPK = 30
LIVE_N_DROP = 3
# Also sell every holding ranked outside the top 70% of the day's scored sh_main stocks (backtest x70, 2026-11-18:
# 2022+ at 200k 34.5% / Sharpe 1.17 against 32.7% / 1.12 without it; see docs/score-rules.md). None turns it off.
LIVE_EXIT_RANK_PCT = 0.7
LIVE_KEEP = set()  # sh_main codes the strategy must leave alone, e.g. set(["600000.SS"])
LIVE_AUCTION = True
LIVE_PLAN_AT = ("21:00", "08:00", "08:30", "09:00", "09:03", "09:06", "09:08", "09:12", "09:14", "09:16", "09:18",
                "09:20", "09:22", "09:25", "09:28", "09:35", "09:42")  # each run plans only if still needed
LIVE_AUCTION_AT = ("09:21", "09:23")  # orders sent from 09:20 on cannot be cancelled, so the auction keeps them
LIVE_BARS_SAMPLE = 40  # sh_main codes checked for the last session's daily bar before planning
LIVE_BARS_SHARE = 0.5  # planning starts once this share of the sample has the bar
LIVE_SELL_AT = ("09:31", "09:40", "09:50")  # after-open fallback: each sells only if nothing went out yet today
LIVE_BUY_AT = ("09:32", "09:41", "09:51")  # buys a minute after the sells, once
LIVE_AUCTION_BUY = 0.03  # auction buy limit above the previous close (the cash it ties up); above it, no fill at the open
LIVE_SLIP = 0.01  # after the open: limit price offset from the last price; capped at the daily limit
LIVE_MAX_ORDER = 2.5  # no single buy above this many equal slots (strategy money / LIVE_TOPK)
LIVE_FILL_MAX = 1.3  # idle cash tops today's buys up lot by lot, to at most this many slots each
LIVE_TOPUP = False  # False: only today's new buys get the idle cash; True: held names are topped up too
LIVE_FIRST_LOT_MAX = 1.5  # a new name whose one lot is above a slot is still bought if the lot is under this
LIVE_TOPUP_MIN = 0.2  # top-ups of a held name under this many slots are not sent (5 yuan minimum commission)
LIVE_DAYS = 1100  # trading days of history the factors are computed on (as the QMT strategy)
# Plan the session that just closed at these times (Beijing) from PTrade's closing snapshots, instead of waiting for
# its daily bars (published around 09:10 the next morning): the next morning's auction then trades on a plan made the
# afternoon before. Empty: plan only from daily bars. LIVE_SNAPSHOT_CHECK_AT compares the snapshot bars of a sample
# with the published daily bars the next morning and logs the largest gaps.
LIVE_SNAPSHOT_AT = ()
LIVE_SNAPSHOT_MIN_SHARE = 0.85  # snapshot planning needs this share of all A shares with a traded closing snapshot
LIVE_SNAPSHOT_CHECK_AT = "09:45"
LIVE_SNAPSHOT_SAMPLE = 40
LIVE_TAG = "[RQ]"
SNAPSHOT_CHUNK = 300
HALTED = ("HALT", "SUSP", "STOPT", "DELISTED")
_pt = {"context": None, "plan": None, "planning": False, "sold": None, "done": None, "dry": set(), "cache": {}}


def rq_log(key, value=""):
    log.info("%s %s=%s" % (LIVE_TAG, key, value))  # noqa: F821 - PTrade's logger


def beijing_clock():
    """Beijing wall-clock time as YYYYMMDDHHMMSS, whatever the server's time zone."""
    return time.strftime("%Y%m%d%H%M%S", time.gmtime(time.time() + 8 * 3600))


def _where(exc):
    """Where an exception came from, innermost last, without the standard traceback helpers (PTrade may refuse them)."""
    spots, frame = [], exc.__traceback__
    while frame is not None:
        spots.append("%s:%d" % (frame.tb_frame.f_code.co_name, frame.tb_lineno))
        frame = frame.tb_next
    return "%s: %s at %s" % (type(exc).__name__, exc, " > ".join(spots[-5:]))


def on_live_board(code):
    return on_main_board(code) if LIVE_UNIVERSE == "main" else (code.startswith("60") and code.endswith(".SS"))


def live_codes(end):
    return main_codes(end) if LIVE_UNIVERSE == "main" else sh_main_codes(end)


def managed(code):
    return on_live_board(code) and code not in LIVE_KEEP


def account_label():
    try:
        return str(get_user_name() or "ptrade")  # noqa: F821
    except Exception:
        return "ptrade"


def read_account(account):
    """(available cash, {code: (shares, sellable shares)}) for the strategy's board (LIVE_UNIVERSE)."""
    portfolio = _pt["context"].portfolio
    positions = {}
    for code, position in (portfolio.positions or {}).items():
        shares = int(getattr(position, "amount", 0) or 0)
        if shares > 0 and managed(code):
            positions[code] = (shares, int(getattr(position, "enable_amount", 0) or 0))
    return float(portfolio.cash), positions


def sent_today():
    """Today's orders in the account for the board's stocks (any source), as get_all_orders lists them."""
    rows = get_all_orders() or []  # noqa: F821
    return [row for row in rows if managed(str(row.get("symbol", "")))]


def tick_day(C, codes, st, auction=False):
    """paper.Day from PTrade's snapshots: open and last price in yuan, factor 1, open-limit flags, and the exchange's
    limit prices. In the auction the previous close stands for both prices and no code opens at a limit; outside
    trading hours (a dry run) a stock without a last price uses its previous close."""
    snaps = {}
    for chunk in _chunks(list(codes), SNAPSHOT_CHUNK):
        snaps.update(get_snapshot(chunk) or {})  # noqa: F821
    open_, last, factor, limit_buy, limit_sell, limits = {}, {}, {}, {}, {}, {}
    for code in codes:
        snap = snaps.get(code) or {}
        pre, price, opened = (float(snap.get(key) or 0.0) for key in ("preclose_px", "last_px", "open_px"))
        if auction or price <= 0:
            price = pre
        if auction or opened <= 0:
            opened = price
        factor[code] = 1.0
        if str(snap.get("trade_status", "")) in HALTED or price <= 0 or pre <= 0:
            last[code] = np.nan
            continue
        pct = 0.05 if code in st else 0.10
        up = float(snap.get("up_px") or 0.0) or float(limit_price(pre, 1 + pct))
        down = float(snap.get("down_px") or 0.0) or float(limit_price(pre, 1 - pct))
        open_[code], last[code], limits[code] = opened, price, (up, down)
        limit_buy[code] = (not auction) and round(opened, 2) >= round(up, 2)
        limit_sell[code] = (not auction) and round(opened, 2) <= round(down, 2)
    return Day(None, open_, last, factor, limit_buy, limit_sell), limits


def send(C, account, side, code, shares, price, tag):
    rq_log("live.%s" % ("dry_" + side if LIVE_DRY_RUN else side), "%s %d shares limit %.2f (about %.0f yuan)" % (
        code, shares, price, shares * price))
    if LIVE_DRY_RUN:
        return
    amount = -int(shares) if side == "sell" else int(shares)
    if order(code, amount, limit_price=round(float(price), 2)) is None:  # noqa: F821
        rq_log("live.order_failed", "%s %d" % (code, amount))


def previous_session(today):
    """The last trading day before ``today`` (YYYYMMDD), and whether ``today`` is a trading day."""
    days = trading_calendar(today)
    stamp = pd.Timestamp(today)
    before = days[days < stamp]
    return (before[-1] if len(before) else None), bool(len(days) and days[-1] == stamp)


def session_bars_in(day, clock):
    """Whether PTrade has the daily bars of ``day`` yet, from a sample of the board's codes (one quick lookup)."""
    codes = live_codes(clock[:8])
    sample = codes[::max(1, len(codes) // LIVE_BARS_SAMPLE)][:LIVE_BARS_SAMPLE]
    stamp = day.strftime("%Y%m%d")
    found = sum(1 for _, dates, _ in _bars(sample, ["close", "volume"], stamp, stamp, trading_calendar(clock[:8]))
                if day in dates)
    return found >= LIVE_BARS_SHARE * len(sample), found, len(sample)


def live_plan():
    """Scores of the last finished session, or None (logged) when the data is not current."""
    began = time.time()
    clock = beijing_clock()
    wanted = latest_session(clock)
    if wanted is not None and clock[8:12] < "1000":  # mornings only: an evening run warms the cache regardless
        ready, found, asked = session_bars_in(wanted, clock)
        if not ready:
            rq_log("live.wait", "daily bars of %s not in yet (%d of %d sampled) at %s" % (
                wanted.strftime("%Y%m%d"), found, asked, clock[8:12]))
            return None
    inputs = build_inputs(clock[:8], LIVE_DAYS, rq_log, codes=live_codes(clock[:8]), cache=_pt["cache"])
    listed = inputs["close"].index
    counts = inputs["close"].notna().sum(axis=1)
    rq_log("live.bars", ",".join("%s:%d" % (day.strftime("%Y%m%d"), counts[day]) for day in listed[-3:]))
    dates = complete_days(inputs, clock[:12])
    today = pd.Timestamp(clock[:8])
    if not len(dates):
        rq_log("live.error", "no trading day with daily bars")
        return None
    last = dates[-1]
    rq_log("live.data_through", last.strftime("%Y%m%d"))
    missing = listed[(listed > last) & (listed < today)]
    if len(missing):
        rq_log("live.error", "daily bars of %s are missing" % ",".join(day.strftime("%Y%m%d") for day in missing))
        return None
    scores = plan_scores(inputs, last, clock)
    rq_log("live.top%d" % LIVE_TOPK, ",".join(to_rquant(code) for code in ranked(scores)[:LIVE_TOPK]))
    rq_log("live.plan_seconds", round(time.time() - began, 2))
    return {"date": last, "scores": scores, "st": inputs["quotes"]["st"], "made": clock[:8]}


def plan_scores(inputs, last, clock):
    """The scores the plan trades on: the jq240 window's for ``last`` (the main-board blend bundle replaces this)."""
    scores = daily_scores(inputs, pd.DatetimeIndex([last]))[last]
    rq_log("live.model", "%s year=%s" % (MODEL["run"], MODEL["prediction_year"]))
    return scores


def keep_plan(plan):
    """Store the plan in g (PTrade pickles g and restores it after a restart) as plain values."""
    scores = plan["scores"]
    g.rq_plan = {"date": plan["date"].strftime("%Y%m%d"), "codes": [str(code) for code in scores.index],  # noqa: F821
                 "values": [float(value) for value in scores.values], "st": sorted(plan["st"]), "made": plan["made"]}


def restore_plan():
    """The plan kept in g, after a restart wiped the module's memory (logged), or None."""
    kept = getattr(g, "rq_plan", None)  # noqa: F821
    if not kept:
        return None
    plan = {"date": pd.Timestamp(kept["date"]), "scores": pd.Series(kept["values"], index=kept["codes"], dtype=float),
            "st": set(kept["st"]), "made": kept["made"]}
    rq_log("live.plan_restored", "%s, made %s" % (kept["date"], kept["made"]))
    return plan


def current_plan():
    """The plan in memory, else the one kept in g."""
    if _pt["plan"] is None:
        try:
            _pt["plan"] = restore_plan()
        except Exception as exc:
            rq_log("live.error", "kept plan unreadable: %s" % _where(exc))
    return _pt["plan"]


def latest_session(clock):
    """The last session whose daily bars should exist at ``clock``: today from 15:00 on a trading day, else the last
    trading day before today."""
    days = trading_calendar(clock[:8])
    if len(days) and days[-1] == pd.Timestamp(clock[:8]) and clock[8:12] < "1500":
        days = days[:-1]
    return days[-1] if len(days) else None


def plan_stands(plan, latest):
    """Whether ``plan`` already scores the latest finished session (the self-check bundle also asks for its check)."""
    return plan is not None and plan["date"] == latest


def rq_prepare(context):
    """Plan unless the plan in hand already scores the latest finished session (or another job is making one). With
    LIVE_SNAPSHOT_AT, a run after the close of a trading day (those times, 21:00, or a start in the evening) plans
    that day from its closing snapshots."""
    _pt["context"] = context
    if _pt["planning"]:
        return
    clock = beijing_clock()
    latest = latest_session(clock)
    plan = current_plan()
    if plan_stands(plan, latest):
        return
    _pt["planning"] = True
    try:
        snapped = False
        if LIVE_SNAPSHOT_AT and latest is not None and latest == pd.Timestamp(clock[:8]):
            bars = session_snapshot(latest)
            if bars is not None:
                SESSION_EXTRA.update(day=latest, bars=bars)
                keep_snapshot_sample(latest, bars)
                snapped = True
        made = live_plan()
        if made is not None:
            _pt["plan"] = made
            keep_plan(made)
            if snapped and made["date"] == latest:
                rq_log("live.snapshot_plan", "%s planned from the closing snapshots" % latest.strftime("%Y%m%d"))
    except Exception as exc:
        rq_log("live.error", _where(exc))
    finally:
        SESSION_EXTRA.clear()
        _pt["planning"] = False


def _ready_plan(today):
    """Today's plan when it scores the session before today, else None (logged)."""
    plan = current_plan()
    if plan is None:
        rq_log("live.skip", "no plan yet (still planning: %s)" % _pt["planning"])
        return None
    previous, trading = previous_session(today)
    if not trading:
        rq_log("live.skip", "%s is not a trading day" % today)
        return None
    if previous is None or plan["date"] != previous:
        rq_log("live.skip", "the plan scores %s, not the last session %s" % (
            plan["date"].strftime("%Y%m%d"), previous.strftime("%Y%m%d") if previous is not None else "?"))
        return None
    return plan


# PTrade snapshot field for each get_price daily-bar field (business_amount in shares, business_balance in yuan).
SNAPSHOT_BAR = (("open", "open_px"), ("high", "high_px"), ("low", "low_px"), ("close", "last_px"),
                ("volume", "business_amount"), ("money", "business_balance"), ("preclose", "preclose_px"))


def session_snapshot(day):
    """{code: daily bar} of every A share that traded in the session ``day`` (just closed), from get_snapshot; None
    (logged) when too few stocks have one or the volume and amount units are not shares and yuan."""
    codes = all_a_codes(day.strftime("%Y%m%d"))
    snaps = {}
    for chunk in _chunks(codes, SNAPSHOT_CHUNK):
        snaps.update(get_snapshot(chunk) or {})  # noqa: F821
    bars = {}
    for code in codes:
        snap = snaps.get(code) or {}
        if str(snap.get("trade_status", "")) in HALTED:
            continue
        try:
            bar = dict((field, float(snap.get(key) or 0.0)) for field, key in SNAPSHOT_BAR)
        except (TypeError, ValueError):
            continue
        if min(bar["open"], bar["close"], bar["preclose"], bar["volume"], bar["money"]) > 0:
            bars[code] = bar
    if len(bars) < LIVE_SNAPSHOT_MIN_SHARE * len(codes):
        rq_log("live.snapshot_error", "only %d of %d A shares have a traded snapshot" % (len(bars), len(codes)))
        return None
    # The day's average price over its close: about 1 when volume is in shares and the amount in yuan.
    ratio = float(np.median([bar["money"] / (bar["volume"] * bar["close"]) for bar in bars.values()]))
    if 50.0 < ratio < 200.0:
        for bar in bars.values():
            bar["volume"] *= 100.0  # in lots of 100 shares
    elif not 0.5 < ratio < 2.0:
        rq_log("live.snapshot_error", "amount / (volume x close) is %.4g: unknown units" % ratio)
        return None
    rq_log("live.snapshot", "%s: %d of %d A shares traded, amount / (volume x close) %.3f" % (
        day.strftime("%Y%m%d"), len(bars), len(codes), ratio))
    return bars


def keep_snapshot_sample(day, bars):
    """A sample of the board's snapshot bars in g, for rq_snapshot_check the next morning."""
    codes = sorted(code for code in bars if on_live_board(code))
    sample = codes[::max(1, len(codes) // LIVE_SNAPSHOT_SAMPLE)][:LIVE_SNAPSHOT_SAMPLE]
    g.rq_snapshot = {"day": day.strftime("%Y%m%d"), "checked": False,  # noqa: F821
                     "bars": dict((code, [bars[code][field] for field, _ in SNAPSHOT_BAR]) for code in sample)}


def rq_session_close(context):
    """LIVE_SNAPSHOT_AT: plan the session that just closed from its closing snapshots (rq_prepare does it after the
    close), so the next morning's auction does not wait for the daily bars."""
    rq_prepare(context)


def rq_snapshot_check(context):
    """Once the daily bars of a snapshot-planned session are in: the largest relative gaps between the sample's
    snapshot bars and PTrade's daily bars, per field (logged once)."""
    kept = getattr(g, "rq_snapshot", None)  # noqa: F821
    if not kept or kept.get("checked"):
        return
    try:
        day = pd.Timestamp(kept["day"])
        clock = beijing_clock()
        if day >= pd.Timestamp(clock[:8]):
            return
        fields = [field for field, _ in SNAPSHOT_BAR]
        gaps, compared = dict((field, 0.0) for field in fields), 0
        for code, dates, bars in _bars(sorted(kept["bars"]), fields, kept["day"], kept["day"],
                                       trading_calendar(clock[:8])):
            if day not in dates:
                continue
            at = list(dates).index(day)
            compared += 1
            for number, field in enumerate(fields):
                published = float(np.asarray(bars[field], dtype=float)[at])
                gap = abs(kept["bars"][code][number] - published) / max(abs(published), 1e-9)
                gaps[field] = max(gaps[field], gap)
        if not compared:
            return
        rq_log("live.snapshot_check", "%s %d codes, largest relative gap: %s" % (
            kept["day"], compared, " ".join("%s=%.2g" % (field, gaps[field]) for field in fields)))
        kept["checked"] = True
        g.rq_snapshot = kept  # noqa: F821
    except Exception as exc:
        rq_log("live.error", _where(exc))


def rq_trade(context, mode):
    """mode 'auction' (sells and buys at once), 'sell' (after the open) or 'dry' (log only, at start)."""
    _pt["context"] = context
    clock = beijing_clock()
    today = clock[:8]
    if _pt["done"] == today or getattr(g, "rq_done", None) == today:  # noqa: F821
        return
    if LIVE_DRY_RUN and ((today, mode) in _pt["dry"] or (mode == "sell" and (today, "auction") in _pt["dry"])):
        return
    if mode == "sell" and (_pt["sold"] is not None and _pt["sold"][0] == today or clock[8:12] >= "1000"):
        return  # an earlier after-open run sold already (its buy job follows), or it is too late in the day
    if mode != "dry":
        plan = _ready_plan(today)
    else:
        plan = current_plan()
    if plan is None:
        return
    if not LIVE_DRY_RUN:
        orders = sent_today()
        if orders:
            rq_log("live.skip", "the account already has %d %s orders today: no orders" % (len(orders), LIVE_UNIVERSE))
            _pt["done"] = g.rq_done = today  # noqa: F821
            return
    account = account_label()
    sold = live_sell(context, plan, account, today, mode == "auction")
    if sold is None:
        rq_log("live.error", "no quotes for the planned stocks")
        return
    if LIVE_DRY_RUN:
        _pt["dry"].add((today, mode))
    if mode == "sell" and not LIVE_DRY_RUN:
        _pt["sold"] = (today, sold)
        return
    live_buy(context, sold, account, today)
    rq_log("live.done", "dry run, nothing sent" if LIVE_DRY_RUN else "orders sent at %s" % clock[8:])
    if not LIVE_DRY_RUN:
        _pt["done"] = g.rq_done = today  # noqa: F821


def rq_auction(context):
    if LIVE_AUCTION:
        try:
            rq_trade(context, "auction")
        except Exception as exc:
            rq_log("live.error", _where(exc))


def rq_after_open_sell(context):
    try:
        rq_trade(context, "sell")
    except Exception as exc:
        rq_log("live.error", _where(exc))


def rq_after_open_buy(context):
    _pt["context"] = context
    today = beijing_clock()[:8]
    held = _pt["sold"]
    if held is None or held[0] != today or _pt["done"] == today:
        return
    try:
        live_buy(context, held[1], account_label(), today)
        rq_log("live.done", "orders sent after the open")
    except Exception as exc:
        rq_log("live.error", _where(exc))
    _pt["done"] = g.rq_done = today  # noqa: F821


def initialize(context):
    _pt["context"] = context
    rq_log("live", "start dry_run=%s universe=%s auction=%s topk=%d n_drop=%d exit_rank_pct=%s snapshot_at=%s" % (
        LIVE_DRY_RUN, LIVE_UNIVERSE, LIVE_AUCTION, LIVE_TOPK, LIVE_N_DROP, LIVE_EXIT_RANK_PCT,
        ",".join(LIVE_SNAPSHOT_AT) or "none"))
    for moment in LIVE_PLAN_AT:
        run_daily(context, rq_prepare, time=moment)  # noqa: F821
    for moment in LIVE_AUCTION_AT:
        run_daily(context, rq_auction, time=moment)  # noqa: F821
    for moment in LIVE_SELL_AT:
        run_daily(context, rq_after_open_sell, time=moment)  # noqa: F821
    for moment in LIVE_BUY_AT:
        run_daily(context, rq_after_open_buy, time=moment)  # noqa: F821
    for moment in LIVE_SNAPSHOT_AT:
        run_daily(context, rq_session_close, time=moment)  # noqa: F821
    if LIVE_SNAPSHOT_AT:
        run_daily(context, rq_snapshot_check, time=LIVE_SNAPSHOT_CHECK_AT)  # noqa: F821


def before_trading_start(context, data):
    """Runs when the trade starts and at 09:10 each day: plans if LIVE_PLAN_AT did not; a dry run logs its orders."""
    rq_prepare(context)
    if LIVE_DRY_RUN:
        moment = beijing_clock()[8:12]
        if not ("0915" <= moment < "0935"):  # the auction and after-open jobs log their own dry run
            try:
                rq_trade(context, "dry")
            except Exception as exc:
                rq_log("live.error", _where(exc))


def handle_data(context, data):
    """Once a day (14:50 for a daily trade): a heartbeat line, so a day without any log shows the trade did not run."""
    try:
        plan = current_plan()
        rq_log("live.alive", "%s plan %s done %s cash %.0f" % (
            beijing_clock()[:12], plan["date"].strftime("%Y%m%d") if plan is not None else "none",
            _pt["done"] or getattr(g, "rq_done", None), float(context.portfolio.cash)))  # noqa: F821
    except Exception as exc:
        rq_log("live.error", _where(exc))
