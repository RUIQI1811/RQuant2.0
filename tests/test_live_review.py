"""The gap between the live account and the backtest's rules (src/rquant/live_review.py and its script)
on a small synthetic market where the right answer is known."""

from __future__ import annotations

import base64
import copy
import importlib.util
import json
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rquant.errors import DataContractError
from rquant.live_review import daily_issues, parse_reports, unfilled_orders

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "analysis" / "live_review.py"
DAYS = pd.bdate_range("2026-12-01", periods=12)
CODES = [f"SH6000{number:02d}" for number in range(12)]
TOPK, N_DROP = 4, 1


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location("live_review_script", SCRIPT)
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


@pytest.fixture(scope="module")
def market() -> tuple[pd.DataFrame, pd.DataFrame]:
    """(quotes, scores): adjusted prices are half the raw ones, and the scores change every day."""
    rng = np.random.default_rng(1)
    close = 10.0 * np.exp(np.cumsum(rng.normal(0, 0.02, (len(DAYS), len(CODES))), axis=0))
    opened = close * np.exp(rng.normal(0, 0.01, close.shape))
    index = pd.MultiIndex.from_product([DAYS, CODES], names=["datetime", "instrument"])
    quotes = pd.DataFrame({"raw_open": opened.ravel(), "raw_close": close.ravel()}, index=index)
    quotes["raw_pre_close"] = quotes.groupby(level="instrument")["raw_close"].shift(1)
    quotes["factor"] = 0.5
    quotes["open"], quotes["close"] = quotes["raw_open"] * 0.5, quotes["raw_close"] * 0.5
    quotes["limit_buy"] = quotes["limit_sell"] = False
    return quotes, pd.DataFrame(rng.normal(size=close.shape), index=DAYS, columns=CODES)


def _ptrade(code: str) -> str:
    return f"{code[2:]}.SS"


def _reports(script, quotes: pd.DataFrame, scores: pd.DataFrame) -> list[dict]:
    """The reports of an account that trades exactly by the backtest's rules at the open."""
    paper = script.paper_module()
    held = {code: 1000 for code in CODES[:TOPK]}
    book = paper.Book(5_000.0, {code: count / 0.5 for code, count in held.items()},
                      {code: quotes.at[(DAYS[0], code), "close"] for code in held}, dict.fromkeys(held, 1))

    def state() -> dict:
        return {"cash": book.cash, "total": book.value(),
                "positions": {_ptrade(code): round(amount * 0.5) for code, amount in book.amount.items()}}

    reports = []
    for before, day in zip(DAYS[:-1], DAYS[1:], strict=True):
        start, bars = state(), quotes.loc[day]
        table = paper.Day(day, *(bars[name].to_dict() for name in
                                 ("open", "close", "factor", "limit_buy", "limit_sell")))
        fills = paper.trade_day(scores.loc[before], book, table, TOPK, N_DROP)
        reports.append({
            "kind": "daily", "day": day.strftime("%Y%m%d"), "trading": True, "dry_run": False, "self_check": True,
            "done": True, "topk": TOPK, "n_drop": N_DROP, "pool": len(CODES), "latest": day.strftime("%Y%m%d"),
            "plan": {"date": day.strftime("%Y%m%d"), "stocks": len(CODES),
                     "top": [_ptrade(code) for code in paper.ranked(scores.loc[day])[:TOPK]]},
            "start": start, "close": state(), "lines": [],
            "orders": [[fill["side"], _ptrade(fill["code"]), round(fill["shares"]), 0.0] for fill in fills],
            "fills": [[_ptrade(fill["code"]), round(fill["shares"]), fill["value"]] for fill in fills],
            "statuses": [[_ptrade(fill["code"]), round(fill["shares"]), round(fill["shares"]), "8"] for fill in fills],
        })
    return reports


# Break caught: a unit, day or sign mistake anywhere in the comparison shows as a gap where there is none.
def test_an_account_that_follows_the_backtest_has_no_gap(script, market) -> None:
    quotes, scores = market
    reports = _reports(script, quotes, scores)
    assert all(report["orders"] for report in reports)
    days = script.compare_days(reports, scores, quotes)
    assert len(days) == len(DAYS) - 1 and days["live"].abs().max() > 0.005
    for name in ("gap", "price", "unfilled", "fees", "holdings", "flow"):
        np.testing.assert_allclose(days[name], 0.0, atol=1e-9, err_msg=name)
    assert days["held_in_common"].eq(1.0).all()
    assert script.plan_overlap(reports, scores, script.paper_module()).eq(1.0).all()
    assert daily_issues(reports[0]) == []


# Break caught: a worse dealt price booked to the model, or with the wrong sign.
def test_paying_more_than_the_open_is_the_dealt_price(script, market) -> None:
    quotes, scores = market
    report = copy.deepcopy(_reports(script, quotes, scores)[0])
    bought = next(code for side, code, _, _ in report["orders"] if side == "buy")
    row = next(fill for fill in report["fills"] if fill[0] == bought)
    extra = 0.01 * row[2]
    row[2] += extra
    report["close"]["cash"] -= extra
    report["close"]["total"] -= extra
    day = script.compare_days([report], scores, quotes).iloc[0]
    assert day["gap"] == pytest.approx(-extra / report["start"]["total"])
    assert day["price"] == pytest.approx(day["gap"]) and day["holdings"] == pytest.approx(0.0, abs=1e-9)


# Break caught: a buy that never filled looking like a weak model.
def test_a_buy_that_did_not_fill_is_its_own_part(script, market) -> None:
    quotes, scores = market
    report = copy.deepcopy(_reports(script, quotes, scores)[0])
    side, code, shares, _ = next(order for order in report["orders"] if order[0] == "buy")
    name, day = f"SH{code[:6]}", pd.Timestamp(report["day"])
    bars = quotes.loc[(day, name)]
    report["fills"] = [fill for fill in report["fills"] if fill[0] != code]
    report["statuses"] = [[row[0], row[1], 0, "6"] if row[0] == code else row for row in report["statuses"]]
    paid = shares * bars["raw_open"]
    cost = script._module("live", SCRIPT.parents[2] / "src/rquant/live_review.py").fee(paid, False)
    report["close"]["cash"] += paid + cost
    report["close"]["total"] += paid + cost - shares * bars["raw_close"]
    del report["close"]["positions"][code]
    assert unfilled_orders(report) == [(side, code, shares)]
    row = script.compare_days([report], scores, quotes).iloc[0]
    move = shares * (bars["raw_close"] - bars["raw_open"]) / report["start"]["total"]
    assert row["unfilled"] == pytest.approx(-move) and row["holdings"] == pytest.approx(0.0, abs=1e-9)
    assert any(level == "note" and code in text for level, text in daily_issues(report))


# Break caught: a deposit counted as a gain.
def test_a_deposit_is_not_a_return(script, market) -> None:
    quotes, scores = market
    reports = copy.deepcopy(_reports(script, quotes, scores)[:4])
    for report in reports[2:]:
        for state in ("start", "close"):
            report[state]["cash"] += 50_000.0
            report[state]["total"] += 50_000.0
    days = script.compare_days(reports, scores, quotes)
    clean = script.compare_days(_reports(script, quotes, scores)[:4], scores, quotes)
    assert days["flow"].tolist() == pytest.approx([0.0, 0.0, 50_000.0, 0.0])
    np.testing.assert_allclose(days["live"][:3], clean["live"][:3], atol=1e-9)
    assert "存取过现金" in script.write_summary(days, pd.Series(dtype=float), None)


def test_rank_ic_uses_the_next_open_to_open_return(script) -> None:
    days = pd.bdate_range("2026-01-01", periods=6)
    codes = [f"S{number:02d}" for number in range(40)]
    returns = np.random.default_rng(2).normal(0, 0.02, (6, 40))
    opened = pd.DataFrame(np.exp(np.cumsum(returns, axis=0)), index=days, columns=codes)
    known = pd.DataFrame(returns, index=days, columns=codes).shift(-2)  # the return from open t+1 to open t+2
    ic = script.rank_ic(known.dropna(), opened)
    assert len(ic) == 4 and ic.min() == pytest.approx(1.0)
    history = pd.Series(np.linspace(-0.1, 0.1, 100))
    low = script.ic_position(pd.Series(-0.2, index=range(20)), history)
    assert low["quantile"] == 0.0 and "模型最近明显偏弱" in script.write_summary(
        pd.DataFrame([dict.fromkeys(("live", "shadow", "gap", "price", "unfilled", "fees", "holdings", "flow",
                                     "held_in_common", "live_cash", "shadow_cash"), 0.0)]), pd.Series(dtype=float), low)


# Break caught: a day's GRU scores put next to another day's or another stock's LightGBM scores.
def test_the_live_blend_pairs_each_stock_with_its_own_minutes(script) -> None:
    days, codes = DAYS[:2], CODES[:6]
    rng = np.random.default_rng(3)
    index = pd.MultiIndex.from_arrays([np.repeat(days, 6), pd.Categorical(codes * 2)], names=["datetime", "instrument"])
    panel = pd.DataFrame({"f": rng.normal(size=12)}, index=index)
    rows = panel.index.to_frame(index=False).astype({"instrument": str})
    rows = rows.drop(index=4).iloc[::-1].reset_index(drop=True)  # one stock has no minute bars; another row order
    features = rng.normal(size=len(rows))
    core = script._module("build", SCRIPT.parents[2] / "trading/ptrade/build_microcap_paper.py").runtime()
    core["paper_seed_mean"] = lambda model, matrix: matrix[:, 0]
    core["gru_scores"] = lambda model, block, log: block
    scores = script.live_scores(core, {}, {}, panel, rows, features).set_index(["datetime", "instrument"])["score"]
    minute = pd.Series(features, index=pd.MultiIndex.from_frame(rows))
    assert len(scores) == len(rows)
    for day in days:
        both = pd.DataFrame({"paper": panel["f"].loc[day].rename(index=str), "gru": minute.loc[day]}).dropna()
        expected = both.rank(pct=True).mean(axis=1)
        pd.testing.assert_series_equal(scores.loc[day].sort_index(), expected.sort_index(), check_names=False)


def test_a_damaged_or_cut_report_is_an_error() -> None:
    with pytest.raises(DataContractError):
        parse_reports("RQREPORT-BEGIN\nabcd\nRQREPORT-END")
    with pytest.raises(DataContractError):
        parse_reports("[RQ] live.report.daily.1/3=abcd\n[RQ] live.report.daily.2/3=abcd")
    assert parse_reports("nothing here") == []


# Break caught: one suspended holding stopping the whole weekly comparison.
def test_a_suspended_holding_keeps_its_last_price(script, market) -> None:
    quotes, scores = market
    held = CODES[0]
    report = copy.deepcopy(_reports(script, quotes, scores)[3])
    day = pd.Timestamp(report["day"])
    before = DAYS[DAYS.get_loc(day) - 1]
    price = quotes.at[(DAYS[DAYS.get_loc(day) - 2], held), "raw_close"]
    report.update(orders=[], fills=[], statuses=[], start={"cash": 0.0, "total": 1000 * price,
                                                          "positions": {_ptrade(held): 1000}})
    report["close"] = report["start"]
    without = quotes.drop([(before, held), (day, held)])
    ours = scores.copy()
    ours[held] = 9.0  # the best score: nothing to sell, no cash to buy
    row = script.compare_days([report], ours, without).iloc[0]
    assert row["live"] == 0.0 and row["shadow"] == pytest.approx(0.0)


def test_the_daily_command_answers_2_when_the_user_is_needed(script, market, tmp_path, monkeypatch, capsys) -> None:
    good = {**_reports(script, *market)[0], "version": 1}
    for name, report, code in (("good", good, 0), ("bad", {**good, "self_check": False, "done": False}, 2)):
        block = base64.b64encode(zlib.compress(json.dumps(report).encode())).decode()
        mail = tmp_path / f"{name}.txt"
        mail.write_text(f"Subject\nRQREPORT-BEGIN\n{block}\nRQREPORT-END\n", encoding="utf-8")
        monkeypatch.setattr("sys.argv", ["live_review.py", "daily", str(mail), "--out", str(tmp_path / name)])
        assert script.main() == code
        assert json.loads((tmp_path / name / f"{report['day']}-daily.json").read_text(encoding="utf-8")) == report
    assert "启动自检没有通过" in capsys.readouterr().out


# Break caught: the probe placing an order, or printing the mail code, an address, a stock or an amount.
def test_the_mail_probe_prints_no_private_value(tmp_path) -> None:
    source = (SCRIPT.parents[2] / "trading" / "ptrade" / "probe_mail.py").read_text(encoding="utf-8")
    logged, jobs, sent = [], [], []

    def refuse(sender, readers, code, **_):
        sent.append(sender)
        raise RuntimeError(f"login of {sender} with {code} refused")

    scope = {
        "log": type("Log", (), {"info": staticmethod(logged.append)}), "get_research_path": lambda: f"{tmp_path}/",
        "set_universe": lambda code: None, "run_daily": lambda context, job, time: jobs.append(job),
        "send_email": refuse, "get_all_orders": lambda: [{"symbol": "600570.SS", "amount": 1234, "status": "8"}],
    }
    exec(compile(source, "probe_mail", "exec"), scope)
    scope["initialize"](None)
    scope["before_trading_start"](None, None)
    assert sent == ["0@qq.com"] and any("login of 0@qq.com" in line for line in logged)
    settings = {"from": "me@qq.com", "code": "secret", "to": "you@example.com"}
    (tmp_path / "rq_mail.json").write_text(json.dumps(settings), encoding="utf-8")
    for job in jobs:
        job(None)
    text = "\n".join(logged)
    assert sent.count("me@qq.com") == 2 and "'status', 'symbol'" in text and "{'8': 1}" in text
    assert not any(value in text for value in ("secret", "me@qq.com", "you@", "600570", "1234"))
    assert " order(" not in source and "order_" not in source.replace("order_id", "")
