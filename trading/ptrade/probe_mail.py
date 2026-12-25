# RQuant2.0 PTrade probe for the automatic check of the live log (docs/live-review.md), run in PTrade's TRADING module
# as a strategy of its own next to the live one. It has no order function: it never places, changes or cancels an
# order. It answers: can a strategy here send mail, can it read and write a file in the research folder, and which
# fields do the day's order records have.
#
# How to run: PTrade -> new strategy -> paste this whole file -> save -> trade -> new trade with this strategy, daily
# bars. The first lines come at once, the rest within half an hour. Copy every line with [RQ] and send it back, then
# stop and delete this trade. The live strategy keeps running untouched.
#
# Without the mail settings of docs/live-review.md the probe sends nothing: it only tries to log in to the QQ mail
# server as 0@qq.com, which cannot exist. "Refused" then means the server can be reached; a name or connection error
# means the broker's machine has no way out. With the settings it sends one test mail each time it runs, three at most.
# It never prints the settings, an account number, a stock code or an amount.
import base64
import json
import time
import zlib

MAIL_FILE = "rq_mail.json"
PROBE_FILE = "rq_probe.txt"
_probe = {"mail": 0, "orders": 0}


def say(key, value=""):
    log.info("[RQ] probe.%s=%s" % (key, str(value).replace("\n", " | ")[:300]))  # noqa: F821


def probe_files():
    try:
        with open(get_research_path() + PROBE_FILE, "w") as handle:  # noqa: F821
            handle.write("ok")
        with open(get_research_path() + PROBE_FILE) as handle:  # noqa: F821
            say("file", handle.read())
    except Exception as exc:
        say("file.error", "%s: %s" % (type(exc).__name__, exc))
    packed = base64.b64encode(zlib.compress(json.dumps({"a": [1] * 1000}).encode("utf-8"), 9))
    say("packing", "ok, %d characters" % len(packed))


def probe_mail(where):
    if _probe["mail"] >= 3:
        return
    _probe["mail"] += 1
    try:
        with open(get_research_path() + MAIL_FILE) as handle:  # noqa: F821
            settings = json.load(handle)
    except Exception as exc:
        settings = None
        say("mail.settings", "none (%s)" % type(exc).__name__)
    began = time.time()
    try:
        if settings:
            send_email(settings["from"], [settings["to"]], settings["code"], info="test", subject="[RQ] probe")  # noqa: F821
        else:
            send_email("0@qq.com", ["0@qq.com"], "x", info="test", subject="test")  # noqa: F821
        answer = "returned without an error"
    except Exception as exc:
        answer = type(exc).__name__ if settings else "%s: %s" % (type(exc).__name__, exc)
    say("mail.%s" % where, "%s, %s settings, %.1f s" % (answer, "with" if settings else "without", time.time() - began))


def probe_orders():
    if _probe["orders"] >= 3:
        return
    _probe["orders"] += 1
    try:
        rows = get_all_orders() or []  # noqa: F821
        fields = sorted(rows[0]) if rows else []
        states = {}
        for row in rows:
            states[str(row.get("status"))] = states.get(str(row.get("status")), 0) + 1
        say("orders", "%d rows, fields %s, states %s" % (len(rows), fields, states))
    except Exception as exc:
        say("orders.error", type(exc).__name__)


def probe_job(context):
    probe_mail("job")
    probe_orders()


def initialize(context):
    set_universe("600000.SS")  # noqa: F821
    say("start", time.strftime("%Y-%m-%d %H:%M:%S"))
    for hour in range(24):
        for minute in (5, 35):
            run_daily(context, probe_job, time="%02d:%02d" % (hour, minute))  # noqa: F821


def before_trading_start(context, data):
    probe_files()
    probe_mail("start")


def handle_data(context, data):
    pass
