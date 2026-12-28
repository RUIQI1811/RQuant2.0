"""The start-up self-check and the daily report of the micro-cap live bundle (trading/ptrade/runtime/self_check.py,
live_report.py) on the fake PTrade market of the blend tests, and the reports as rquant.live_review reads them."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import test_ptrade_main_blend as blend

from rquant.live_review import daily_issues, parse_reports

CHECK_DAY = "20110629"


class ReportingLive(blend.MicrocapLive):
    """MicrocapLive whose self-check is still due, with fills, an account value and a research folder."""

    def __init__(self, positions: dict, folder: Path) -> None:
        super().__init__(positions, pool=3)
        del self.g.rq_self_check
        self.context.portfolio.portfolio_value = 51_000.0
        self.mails: list[tuple] = []
        self.names.update(
            get_research_path=lambda: f"{folder}/", get_trades=self.get_trades,
            send_email=lambda *args, **kwargs: self.mails.append((args, kwargs)),
            order=self.record_order,
        )
        self.names["SELF_CHECK"] = {"id": "test", "day": CHECK_DAY, "scores": {}}

    def record_order(self, code, amount, limit_price=None):
        result = self.order(code, amount, limit_price)
        self.account_orders[-1].update(amount=amount, filled_amount=abs(amount), status="8")
        return result

    def get_trades(self):
        market = {"SS": "XSHG", "SZ": "XSHE"}
        return {str(number): [[1, 2, f"{code[:6]}.{market[code[-2:]]}", "", abs(amount), price, abs(amount) * price,
                               None]] for number, (code, amount, price) in enumerate(self.sent)}

    def expect(self, change=lambda scores: scores) -> None:
        """Make SELF_CHECK's reference the strategy's own scores of CHECK_DAY, after ``change``."""
        names = self.names
        inputs = names["build_inputs"]("20110630", names["LIVE_DAYS"], lambda *args: None,
                                       codes=names["main_codes"]("20110630"))
        scores = names["_checked_plan_scores"](inputs, pd.Timestamp(CHECK_DAY), "20110701080000")
        scores.index = [names["to_rquant"](code) for code in scores.index]
        names["SELF_CHECK"]["scores"] = change(scores).to_dict()
        self.logger.lines.clear()


@pytest.fixture
def live(tmp_path: Path) -> ReportingLive:
    return ReportingLive({"600002.SS": (300, 300)}, tmp_path)


def _day(live: ReportingLive) -> None:
    live.run("initialize", "20110701080000")
    live.run("rq_prepare", "20110701080000")
    live.run("rq_auction", "20110701092100")


# Break caught: a strategy whose PTrade scores do not reproduce RQuant's trading real money anyway.
def test_a_mismatch_holds_back_every_order(live: ReportingLive) -> None:
    live.expect(lambda scores: scores.set_axis([f"30000{at}.SZ" for at in range(len(scores))]))
    _day(live)
    live.run("rq_after_open_sell", "20110701093100")
    live.run("rq_after_open_buy", "20110701093200")
    assert live.sent == []
    assert any(line.startswith("[RQ] live.self_check=FAILED") for line in live.lines())
    assert any("the self-check has not passed" in line for line in live.lines())
    # It is tried again at later planning times, but only a few times a day.
    for moment in ("083000", "090000", "090300", "090600"):
        live.run("rq_prepare", f"20110701{moment}")
    assert sum("live.self_check=" in line for line in live.lines()) == live.names["SELF_CHECK_TRIES"]


# Break caught: the check changing the plan it runs beside, or running again on every plan and every restart.
def test_a_pass_trades_the_same_plan_and_is_kept(live: ReportingLive) -> None:
    live.expect()
    cache = live.names["_pt"]["cache"]
    _day(live)
    lines = live.lines()
    assert any(line.startswith("[RQ] live.self_check=passed") for line in lines), lines[-8:]
    assert not any("error" in line for line in lines)
    assert live.sent and live.g.rq_plan["date"] == "20110630" and live.names["_pt"]["cache"] is cache
    # The past day's pool is not logged as today's.
    assert sum(line.startswith("[RQ] live.microcap_pool=") for line in lines) == 1
    assert sum(line.startswith("[RQ] check.live.microcap_pool=") for line in lines) == 1
    live.names["_check"].update(day=None, tries=0)  # a restart: module memory is gone, g is restored
    live.names["_pt"].update(plan=None)
    live.g.rq_plan = None
    live.run("rq_prepare", "20110701100000")
    assert sum("live.self_check=" in line for line in live.lines()) == 1
    live.names["SELF_CHECK"]["id"] = "a new file"
    assert live.names["self_check_due"]()


# Break caught: a slow check holding back the plan, or a retry making the plan all over again.
def test_the_plan_is_kept_before_the_check_and_not_made_again(live: ReportingLive) -> None:
    live.expect(lambda scores: scores.set_axis([f"30000{at}.SZ" for at in range(len(scores))]))
    seen, compare = [], live.names["self_check_compare"]
    live.names["self_check_compare"] = lambda scores: seen.append(dict(live.g.rq_plan)) or compare(scores)
    live.run("initialize", "20110701080000")
    live.run("rq_prepare", "20110701080000")
    assert [plan["date"] for plan in seen] == ["20110630"]
    live.run("rq_prepare", "20110701083000")
    assert len(seen) == 2 and sum(line.startswith("[RQ] live.plan_seconds=") for line in live.lines()) == 1
    assert live.names["_pt"]["planning"] is False


# Break caught: an error inside the check (here a day without bars) losing the plan or letting orders through.
def test_an_error_in_the_check_keeps_the_plan_but_sends_nothing(live: ReportingLive) -> None:
    live.names["SELF_CHECK"].update(day="20110702", scores={"600001.SH": 1.0})
    _day(live)
    assert live.sent == [] and live.g.rq_plan["date"] == "20110630"
    assert any("live.self_check=FAILED error" in line for line in live.lines())


def _report(live: ReportingLive) -> dict:
    live.run("rq_report_close", "20110701150200")
    live.run("rq_session_close", "20110701151000")
    live.run("rq_report", "20110701180000")
    (sent,) = [mail for mail in live.mails if "daily" in mail[1]["subject"]]
    (report,) = parse_reports(sent[1]["info"])
    return report


# Break caught: a report the checker cannot read, or one that calls a normal day a problem.
def test_the_mailed_report_of_a_normal_day_has_no_alert(live: ReportingLive, tmp_path: Path) -> None:
    settings = {"from": "a@qq.com", "to": "b@example.com", "code": "secret-code", "positions": True}
    (tmp_path / "rq_mail.json").write_text(json.dumps(settings), encoding="utf-8")
    live.expect()
    _day(live)
    live.run("rq_report_check", "20110701100200")
    assert live.mails == []  # orders went out: no early mail
    report = _report(live)
    assert live.mails[0][0] == ("a@qq.com", ["b@example.com"], "secret-code")
    assert [level for level, _ in daily_issues(report)] == [], daily_issues(report)
    assert report["done"] and report["self_check"] and report["plan"]["date"] == "20110701"
    assert report["start"]["positions"] == {"600002.SS": 300} and report["close"]["cash"] == 50_000.0
    assert {code for code, _, _ in report["fills"]} == {code for code, _, _ in live.sent}
    assert len(report["orders"]) == len(live.sent) and report["orders"][0][:3] == ["sell", "600002.SS", 300]
    assert not any("secret-code" in line or "567890" in line for line in [*live.lines(), *report["lines"]])


# Break caught: positions leaving PTrade without the user's say, and a broken mail losing the report.
def test_without_mail_the_report_is_logged_without_positions(live: ReportingLive, tmp_path: Path) -> None:
    settings = {"from": "a@qq.com", "to": "b@example.com", "code": "secret-code", "positions": True}
    (tmp_path / "rq_mail.json").write_text(json.dumps(settings), encoding="utf-8")

    def refuse(*args, **kwargs):
        raise OSError("cannot log in with secret-code")

    live.names["send_email"] = refuse
    live.expect()
    _day(live)
    live.run("rq_report_close", "20110701150200")
    live.run("rq_report", "20110701180000")
    (report,) = parse_reports("\n".join(live.lines()))
    assert report["start"] == {"cash": 50_000.0, "total": 51_000.0, "held": 1}
    assert "live.report_error=mail: OSError" in "\n".join(live.lines())
    assert not any("secret-code" in line for line in live.lines())
    # No plan for the next day yet (15:10 did not run): that needs a person.
    assert ("alert", "收盘后没有做出下一个交易日的计划") in daily_issues(report)


def test_a_day_without_orders_is_reported_in_the_morning(live: ReportingLive, tmp_path: Path) -> None:
    (tmp_path / "rq_mail.json").write_text('{"from": "a", "to": "b", "code": "c"}', encoding="utf-8")
    live.names["SELF_CHECK"].update(day="20110702", scores={"600001.SH": 1.0})
    _day(live)
    live.run("rq_report_check", "20110701100200")
    (report,) = parse_reports(live.mails[0][1]["info"])
    alerts = [text for level, text in daily_issues(report) if level == "alert"]
    assert report["kind"] == "no_orders" and "当天没有完成下单" in alerts
    assert any("启动自检没有通过" in text for text in alerts)
    live.run("rq_report_check", "20110702100200")  # a Saturday
    assert len(live.mails) == 1


def test_the_committed_reference_is_rquants_pool_of_the_parity_day() -> None:
    names: dict = {}
    parts = blend.build_main_blend.self_check_parts(
        blend.build_main_blend.blend_reference(), blend.build_main_blend.PARITY_POOL,
        blend.build_main_blend.PARITY_DAY, "models")
    exec(parts[0], names)  # noqa: S102 - our own source
    check = names["SELF_CHECK"]
    assert check["day"] == "20261021" and len(check["scores"]) == 300 and "600051.SH" in check["scores"]
    assert np.isfinite(list(check["scores"].values())).all()
