from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rquant.errors import DataContractError
from rquant.qlib_ext.loader import size_neutral

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts" / "analysis"


def _load(name: str):  # type: ignore[no-untyped-def]
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def labels():
    return _load("label_ideas")


@pytest.fixture(scope="module")
def delisting():
    return _load("delisting_risk")


def _scores(day: str, **values: float) -> pd.DataFrame:
    return pd.DataFrame({"datetime": pd.Timestamp(day), "instrument": list(values), "score": list(values.values())})


def test_size_neutral_label_drops_stocks_without_a_market_value_and_refuses_an_empty_day() -> None:
    index = pd.MultiIndex.from_product([[pd.Timestamp("2024-01-02")], list("ABCDE")], names=["datetime", "instrument"])
    label = pd.Series([1.0, 3.0, 10.0, np.nan, 7.0], index=index)
    value = pd.Series([1.0, 2.0, 3.0, 4.0, np.nan], index=index)
    neutral = size_neutral(label, value, groups=2)
    # A and B are the small half; C's only neighbour has no return, so it is compared with itself.
    assert neutral.iloc[:3].tolist() == [-1.0, 1.0, 0.0]
    assert neutral.iloc[3:].isna().all()
    with pytest.raises(DataContractError, match="2024-01-02"):
        size_neutral(label, value * np.nan)


def test_percentile_mix_weighs_ranks_not_scores(labels) -> None:
    first = _scores("2024-01-02", A=1.0, B=2.0, C=300.0, D=0.0)
    second = _scores("2024-01-02", A=9.0, B=5.0, C=1.0)
    inner = labels.percentile_mix(first, second).set_index("instrument")["score"]
    assert inner.to_dict() == pytest.approx({"A": 4 / 6, "B": 4 / 6, "C": 4 / 6})
    left = labels.percentile_mix(first, second, how="left").set_index("instrument")["score"]
    # D is ranked by the first score alone.
    assert left.to_dict() == pytest.approx({"A": 0.75, "B": (0.75 + 2 / 3) / 2, "C": (1 + 1 / 3) / 2, "D": 0.25})


def test_an_idea_passes_the_main_board_only_with_both_rules(labels) -> None:
    days = pd.bdate_range("2015-01-05", "2026-12-08")
    noise = pd.Series(np.random.default_rng(0).normal(0.0, 0.001, len(days)), index=days)
    base = pd.Series(0.0, index=days)
    after = days >= "2022-01-01"
    assert labels.judge_main(base, noise + 0.001)["passed"]
    assert not labels.judge_main(base, noise + np.where(after, 0.001, -0.001))["passed"]
    assert not labels.judge_main(base, noise + np.where(after, 0.0, 0.001))["passed"]


def test_the_live_rule_averages_the_seed_pairs_first(labels) -> None:
    days = pd.bdate_range("2020-01-02", "2026-12-08")
    rng = np.random.default_rng(1)
    shared = pd.Series(rng.normal(0.0, 0.01, len(days)), index=days)
    # Two seeds whose noise cancels: neither is significant alone, the average is.
    pairs = [(0.0 * shared, shared + 0.0005), (0.0 * shared, -shared + 0.0005 + rng.normal(0.0, 1e-3, len(days)))]
    assert not labels.judge_live(pairs[:1])["passed"]
    both = labels.judge_live(pairs)
    assert both["passed"] and both["diff_2022"] == pytest.approx(0.126, abs=0.02)


def test_a_run_of_the_wrong_kind_is_refused(labels) -> None:
    old = {"universe": "main", "factor_set": "jq240_paper_alpha", "model": "lgb", "seed": 42, "horizon": "1d"}
    labels.check_member("a", old, "base", 42)
    for kind, seed in (("base", 43), ("five", 42), ("neutral", 42)):
        with pytest.raises(SystemExit):
            labels.check_member("a", old, kind, seed)
    with pytest.raises(SystemExit, match="predict_every_day"):
        labels.check_member("a", {**old, "horizon": "5d"}, "five", 42)


def _statements(*rows: tuple) -> pd.DataFrame:
    columns = ["instrument", "end_date", "ann_date", "n_income_attr_p", "revenue", "total_hldr_eqy_exc_min_int"]
    frame = pd.DataFrame(rows, columns=columns)
    return frame.assign(end_date=pd.to_datetime(frame["end_date"]), ann_date=pd.to_datetime(frame["ann_date"]))


def test_delisting_risk_follows_the_written_rule(delisting) -> None:
    fundamentals = _statements(
        ("LOSS", "2023-12-31", "2024-04-10", -1e7, 2e8, 1e9),
        ("BIG", "2023-12-31", "2024-04-10", -1e7, 4e8, 1e9),
        ("ONEOFF", "2023-12-31", "2024-04-10", 1e7, 2e8, 1e9),
        ("NEGATIVE", "2023-12-31", "2024-04-10", 1e7, 9e9, -1.0),
        ("UNKNOWN", "2023-12-31", "2024-04-10", 1e7, 2e8, 1e9),
        ("QUARTER", "2024-03-31", "2024-04-20", -1e7, 1e8, -1.0),
    )
    deducted = pd.DataFrame(
        {
            "instrument": ["ONEOFF", "BIG"],
            "end_date": pd.Timestamp("2023-12-31"),
            "available": pd.to_datetime(["2024-04-12", "2024-04-10"]),
            "profit_dedt": [-1.0, -1.0],
        }
    )
    risk = delisting.annual_risk(fundamentals, deducted).set_index("instrument")
    assert risk["risky"].to_dict() == {
        "LOSS": True, "BIG": False, "ONEOFF": True, "NEGATIVE": True, "UNKNOWN": False
    }  # fmt: skip
    # Judged only once both numbers are out.
    assert risk.loc["ONEOFF", "known"] == pd.Timestamp("2024-04-12")


def test_the_latest_annual_report_decides_from_its_announcement(delisting) -> None:
    risk = pd.DataFrame(
        {
            "instrument": ["A", "A", "B", "B"],
            "end_date": pd.to_datetime(["2022-12-31", "2023-12-31", "2022-12-31", "2023-12-31"]),
            # B publishes its 2022 report after the 2023 one.
            "known": pd.to_datetime(["2024-01-02", "2024-01-06", "2024-01-08", "2024-01-03"]),
            "risky": [True, False, True, False],
        }
    )
    days = pd.bdate_range("2024-01-01", "2024-01-10")
    rows = delisting.no_buy_rows(risk, days)
    # A's clean report comes out on a Saturday and counts from Monday the 8th.
    assert set(rows["instrument"]) == {"A"}
    assert rows["datetime"].dt.day.tolist() == [2, 3, 4, 5]
    assert delisting.no_buy_rows(risk.assign(risky=False), days).empty


def test_only_trouble_within_120_trading_days_after_the_buy_counts(delisting) -> None:
    days = pd.bdate_range("2024-01-01", periods=400)
    bars = pd.DataFrame(
        [(code, day, code == "ST" and position >= 200 or code == "ALWAYS")
         for code in ("ST", "ALWAYS", "GONE") for position, day in enumerate(days)],
        columns=["instrument", "datetime", "is_st"],
    )
    trouble = delisting.trouble_dates(bars, pd.Series({"GONE": days[300], "ST": pd.NaT}))
    buys = [("ST", 79), ("ST", 80), ("ST", 200), ("ST", 201), ("ALWAYS", 5), ("GONE", 180), ("GONE", 179)]
    trades = pd.DataFrame(
        [("buy", days[position], code) for code, position in buys] + [("sell", days[150], "ST")],
        columns=["direction", "datetime", "instrument"],
    )
    hits = delisting.troubled_buys(trades, trouble, days)
    assert [(code, days.get_loc(day)) for day, code in hits.itertuples(index=False)] == [
        ("ST", 80), ("ST", 200), ("GONE", 180)
    ]  # fmt: skip


@pytest.mark.parametrize(
    ("base", "rule", "cost", "expected"),
    [(9, 0, 0.0, "样本太少"), (10, 5, 0.009, "两条都满足"), (10, 6, 0.0, "没通过"), (10, 0, 0.011, "没通过")],
)
def test_the_verdict_needs_half_the_events_at_no_more_than_a_point(delisting, base, rule, cost, expected) -> None:
    result = delisting.verdict({"base": base, "rule": rule}, {"base": 0.5, "rule": 0.5 - cost})
    assert result.startswith(expected)
