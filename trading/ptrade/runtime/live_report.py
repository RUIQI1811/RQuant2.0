# The day's report of the live strategies, for the automatic check of the live log (docs/live-review.md). It keeps the
# day's live.* log lines, the orders and the account at the auction and at the close in g, and at LIVE_REPORT_AT mails
# them; at LIVE_REPORT_CHECK_AT it mails only when a trading day has sent no orders. The mail body is one block
# between RQREPORT-BEGIN and RQREPORT-END: base64 of zlib-compressed JSON, read by src/rquant/live_review.py.
#
# The mail settings are not in this file. They are read from MAIL_FILE in PTrade's research folder, a JSON file the
# user writes once: {"from": a QQ mailbox, "code": its SMTP code, "to": the reader's mailbox, "positions": false}.
# Positions leave PTrade only with "positions": true. Without the file, or when the mail fails, the block goes to the
# log as live.report lines, always without positions. Nothing here sends or changes orders.
import base64
import json
import zlib

MAIL_FILE = "rq_mail.json"
LIVE_REPORT_CHECK_AT = "10:02"  # after the last after-open orders
LIVE_REPORT_CLOSE_AT = "15:02"  # the account before the broker's evening settlement
LIVE_REPORT_AT = "18:00"  # after a plan begun at the last closing-snapshot time, also a slow one
LIVE_REPORT_LINES = 400
LIVE_REPORT_WIDTH = 400  # characters of the block per log line

_unrecorded_log = rq_log  # noqa: F821
_unrecorded_send = send  # noqa: F821
_unrecorded_account = read_account  # noqa: F821
_unreported_initialize = initialize  # noqa: F821


def day_record():
    """Today's record in g (a new one each Beijing day)."""
    today = beijing_clock()[:8]  # noqa: F821
    kept = getattr(g, "rq_day", None)  # noqa: F821
    if not kept or kept["day"] != today:
        kept = {"day": today, "lines": [], "orders": [], "start": None, "close": None, "fills": [], "statuses": []}
        g.rq_day = kept  # noqa: F821
    return kept


def rq_log(key, value=""):
    _unrecorded_log(key, value)
    if key.startswith("live") and not key.startswith("live.report"):
        lines = day_record()["lines"]
        if len(lines) < LIVE_REPORT_LINES:
            text = str(value).split(" ", 1)[-1] if key == "live.account" else value  # without the account label
            lines.append("%s %s=%s" % (beijing_clock()[8:12], key, text))  # noqa: F821


def account_state():
    """Cash, total assets and the strategy's positions {code: shares}."""
    cash, positions = _unrecorded_account(None)
    return {"cash": round(cash, 2), "total": round(float(_pt["context"].portfolio.portfolio_value), 2),  # noqa: F821
            "positions": dict((code, shares) for code, (shares, _) in positions.items())}


def read_account(account):
    record = day_record()
    if record["start"] is None:
        try:
            record["start"] = account_state()
        except Exception as exc:
            rq_log("live.report_error", _where(exc))  # noqa: F821
    return _unrecorded_account(account)


def send(C, account, side, code, shares, price, tag):
    day_record()["orders"].append([side, code, int(shares), round(float(price), 2)])
    _unrecorded_send(C, account, side, code, shares, price, tag)


def _ptrade_code(code):
    return str(code).replace(".XSHG", ".SS").replace(".XSHE", ".SZ")


def rq_report_close(context):
    """The day's fills [code, shares, yuan], order states [code, shares, filled, state] and the account at the close."""
    _pt["context"] = context  # noqa: F821
    record = day_record()
    try:
        fills = {}
        for rows in (get_trades() or {}).values():  # noqa: F821
            for row in rows:
                filled = fills.setdefault(_ptrade_code(row[2]), [0, 0.0])
                filled[0] += abs(int(row[4]))
                filled[1] += abs(float(row[6]))
        record["fills"] = [[code, shares, round(value, 2)] for code, (shares, value) in sorted(fills.items())]
        record["statuses"] = [[_ptrade_code(row.get("symbol")), abs(int(row.get("amount") or 0)),
                               abs(int(row.get("filled_amount") or 0)), str(row.get("status"))] for row in sent_today()]  # noqa: F821
        record["close"] = account_state()
    except Exception as exc:
        rq_log("live.report_error", _where(exc))  # noqa: F821


def mail_settings():
    try:
        with open(get_research_path() + MAIL_FILE) as handle:  # noqa: F821
            return json.load(handle)
    except Exception:
        return None


def without_positions(state):
    if state is None:
        return None
    return {"cash": state["cash"], "total": state["total"], "held": len(state["positions"])}


def live_report(kind, positions=False):
    clock = beijing_clock()  # noqa: F821
    record, plan = day_record(), current_plan()  # noqa: F821
    latest = latest_session(clock)  # noqa: F821
    report = {
        "version": 1, "kind": kind, "day": record["day"], "time": clock[8:12], "dry_run": LIVE_DRY_RUN,  # noqa: F821
        "trading": previous_session(clock[:8])[1],  # noqa: F821
        "done": (_pt["done"] or getattr(g, "rq_done", None)) == record["day"],  # noqa: F821
        "self_check": self_check_passed(), "file": SELF_CHECK["id"],  # noqa: F821
        "topk": LIVE_TOPK, "n_drop": LIVE_N_DROP, "pool": MICROCAP_POOL,  # noqa: F821
        "latest": latest.strftime("%Y%m%d") if latest is not None else None,
        "plan": None if plan is None else {
            "date": plan["date"].strftime("%Y%m%d"), "stocks": len(plan["scores"]),
            "top": list(ranked(plan["scores"])[:LIVE_TOPK])},  # noqa: F821
        "start": record["start"], "close": record["close"],
    }
    for name in ("orders", "fills", "statuses", "lines"):
        report[name] = record[name]
    if not positions:
        report["start"], report["close"] = without_positions(record["start"]), without_positions(record["close"])
    return report


def report_block(report):
    packed = zlib.compress(json.dumps(report, separators=(",", ":")).encode("utf-8"), 9)
    return base64.b64encode(packed).decode("ascii")


def deliver_report(kind):
    settings = mail_settings()
    if settings:
        try:
            block = report_block(live_report(kind, settings.get("positions") is True))
            body = "\n".join(["RQREPORT-BEGIN"] + [block[at:at + 76] for at in range(0, len(block), 76)]
                             + ["RQREPORT-END"])
            send_email(settings["from"], [settings["to"]], settings["code"], info=body,  # noqa: F821
                       subject="[RQ] live %s %s" % (kind, beijing_clock()[:12]))  # noqa: F821
            rq_log("live.report", "%s mailed" % kind)
            return
        except Exception as exc:
            rq_log("live.report_error", "mail: %s" % type(exc).__name__)  # the message could quote the mail settings
    block = report_block(live_report(kind))
    parts = [block[at:at + LIVE_REPORT_WIDTH] for at in range(0, len(block), LIVE_REPORT_WIDTH)]
    for number, part in enumerate(parts):
        rq_log("live.report.%s.%d/%d" % (kind, number + 1, len(parts)), part)


def rq_report(context):
    _pt["context"] = context  # noqa: F821
    try:
        if previous_session(beijing_clock()[:8])[1]:  # noqa: F821
            deliver_report("daily")
    except Exception as exc:
        rq_log("live.report_error", _where(exc))  # noqa: F821


def rq_report_check(context):
    _pt["context"] = context  # noqa: F821
    try:
        today = beijing_clock()[:8]  # noqa: F821
        done = (_pt["done"] or getattr(g, "rq_done", None)) == today  # noqa: F821
        if previous_session(today)[1] and not done and not LIVE_DRY_RUN:  # noqa: F821
            deliver_report("no_orders")
    except Exception as exc:
        rq_log("live.report_error", _where(exc))  # noqa: F821


def initialize(context):
    _unreported_initialize(context)
    for moment, job in ((LIVE_REPORT_CHECK_AT, rq_report_check), (LIVE_REPORT_CLOSE_AT, rq_report_close),
                        (LIVE_REPORT_AT, rq_report)):
        run_daily(context, job, time=moment)  # noqa: F821
