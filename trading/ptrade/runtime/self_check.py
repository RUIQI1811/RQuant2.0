# Start-up self-check of the micro-cap live strategies (user's choice 2026-12-25). Appended after microcap_live.py, it
# scores one past day (SELF_CHECK["day"]) with the same functions and PTrade data that plan the next trade, and
# compares the pool and the scores with RQuant's own of that day, which the builder put into SELF_CHECK. Until the
# check has passed the strategy plans and logs but sends no order. A pass is kept in g together with SELF_CHECK["id"],
# a digest of the models and the reference, so a restarted trade does not check again and a new file always does. A
# mismatch or an error is tried again at the next planning time, at most SELF_CHECK_TRIES times a Beijing day.
#
# The limits leave room for what PTrade is known to do differently (revised statements, missing fields): the parity
# runs of 2026-11-20 and 2026-12-09 had 300 of 300 pool stocks and 50 of 50 top stocks in common.
SELF_CHECK_POOL = 0.97  # share of RQuant's pool found again
SELF_CHECK_TOP = 0.90  # share of the top LIVE_TOPK in common
SELF_CHECK_CORR = 0.95  # rank correlation of the scores inside the pool
SELF_CHECK_TRIES = 3
_check = {"running": False, "day": None, "tries": 0}

_plain_log = rq_log  # noqa: F821
_checked_plan_scores = plan_scores  # noqa: F821
_plain_plan_stands = plan_stands  # noqa: F821
_ungated_trade = rq_trade  # noqa: F821


def rq_log(key, value=""):
    _plain_log("check." + key if _check["running"] else key, value)  # the past day's lines must not pass for today's


def self_check_passed():
    kept = getattr(g, "rq_self_check", None)  # noqa: F821
    return bool(kept) and kept.get("id") == SELF_CHECK["id"]  # noqa: F821


def self_check_due():
    today = beijing_clock()[:8]  # noqa: F821
    return not self_check_passed() and (_check["day"] != today or _check["tries"] < SELF_CHECK_TRIES)


def self_check_compare(scores):
    """(passed, text) of our pool ``scores`` against SELF_CHECK's."""
    ours = pd.Series(scores.values, index=[to_rquant(code) for code in scores.index], dtype=float)  # noqa: F821
    theirs = pd.Series(SELF_CHECK["scores"], dtype=float)  # noqa: F821
    common = ours.index.intersection(theirs.index)
    pool = len(common) / float(max(len(theirs), len(ours), 1))
    size = min(LIVE_TOPK, len(theirs))  # noqa: F821
    top = len(set(ranked(ours)[:size]) & set(ranked(theirs)[:size])) / float(max(size, 1))  # noqa: F821
    corr = float(ours[common].rank().corr(theirs[common].rank())) if len(common) > 2 else 0.0
    passed = pool >= SELF_CHECK_POOL and top >= SELF_CHECK_TOP and corr >= SELF_CHECK_CORR
    return passed, "%s pool %d of %d, top%d %d in common, rank corr %.4f" % (
        SELF_CHECK["day"], len(common), len(theirs), size, round(top * size), corr)  # noqa: F821


def self_check(inputs, clock):
    today = clock[:8]
    if _check["day"] != today:
        _check.update(day=today, tries=0)
    _check["tries"] += 1
    began = time.time()
    # Finished days keep their answers in the plan's cache, so the check shares those tables; what belongs to the day
    # being scored (the CH-4 bars' window, the minute statistics, of which only the latest days are kept) stays apart.
    cache = _pt["cache"]  # noqa: F821
    _pt["cache"] = dict((key, value) for key, value in cache.items() if key[0] != "paper_stats")  # noqa: F821
    _check["running"] = True
    try:
        scores = _checked_plan_scores(inputs, pd.Timestamp(SELF_CHECK["day"]), clock)  # noqa: F821
        passed, text = self_check_compare(scores)
    except Exception as exc:
        passed, text = False, "error %s" % _where(exc)  # noqa: F821
    finally:
        _check["running"] = False
        _pt["cache"] = cache  # noqa: F821
    if passed:
        g.rq_self_check = {"id": SELF_CHECK["id"], "passed": today}  # noqa: F821
    rq_log("live.self_check", "%s %s (%.0f s)" % ("passed" if passed else "FAILED", text, time.time() - began))


def plan_scores(inputs, last, clock):
    scores = _checked_plan_scores(inputs, last, clock)
    if self_check_due():
        self_check(inputs, clock)
    return scores


def plan_stands(plan, latest):
    return _plain_plan_stands(plan, latest) and not self_check_due()


def rq_trade(context, mode):
    if mode != "dry" and not self_check_passed():
        rq_log("live.skip", "the self-check has not passed: no orders")
        return
    _ungated_trade(context, mode)
