import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "analysis"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "factor_selection"))
import group_test  # noqa: E402
import monthly_model as mm  # noqa: E402
import rolling_screen  # noqa: E402


def _returns(seed, start="2015-01-01", periods=2000):
    index = pd.bdate_range(start, periods=periods)
    return pd.Series(np.random.default_rng(seed).normal(0.0005, 0.01, periods), index=index)


def test_later_starts_drop_whole_days():
    dates = pd.bdate_range("2020-01-01", periods=6)
    scores = pd.DataFrame({"datetime": np.repeat(dates, 2), "instrument": ["a", "b"] * 6, "score": range(12)})
    later = mm.drop_first_days(scores, 4)
    assert list(later["datetime"].unique()) == list(dates[4:])
    assert len(later) == 4
    assert len(mm.drop_first_days(scores, 0)) == 12


def test_tranche_mean_starts_when_every_book_runs():
    a, b = _returns(0, periods=10), _returns(1, periods=10).iloc[4:]
    mean = mm.tranche_mean([a, b])
    assert mean.index[0] == b.index[0]
    np.testing.assert_allclose(mean, (a.iloc[4:] + b) / 2)


def test_sharpe_gain_sees_a_steadier_mix():
    base = _returns(0)
    row = mm.sharpe_gain(base, (base + _returns(1)) / 2)
    assert row["low"] < row["gain"] < row["high"]
    assert mm.sharpe_gain(base, base) == {"gain": 0.0, "low": 0.0, "high": 0.0}


def test_refuses_runs_of_another_label_or_factor_set():
    manifest = {"universe": "main", "model": "lgb", "horizon": "20d", "factor_set": "jq240_paper_alpha", "seed": 42}
    mm.check_member("run", manifest, "jq240_paper_alpha", 42)
    for change in ({"horizon": "1d"}, {"seed": 43}, {"excluded_factors": ["jq_001"]}):
        with pytest.raises(SystemExit):
            mm.check_member("run", {**manifest, **change}, "jq240_paper_alpha", 42)


def test_targets_label_spans_the_asked_days(tmp_path, monkeypatch):
    dates = pd.bdate_range("2020-12-01", periods=40)
    opens = np.exp(np.random.default_rng(0).normal(0, 0.02, 40).cumsum())
    bars = pd.DataFrame({"instrument": "SH600000", "datetime": dates, "open": opens, "cap": 1e9, "sector": "x",
                         "is_st": False, "listed_days": 500})
    for year, frame in bars.groupby(bars["datetime"].dt.year):
        folder = tmp_path / "bars" / f"year={year}"
        folder.mkdir(parents=True)
        frame.to_parquet(folder / "bars.parquet")
    for days in (1, 20):
        label = rolling_screen.load_targets(tmp_path, 2020, days).set_index("datetime")["label"]
        assert label.iloc[2] == pytest.approx(opens[3 + days] / opens[3] - 1)


def test_longer_labels_are_annualised_and_get_more_lags():
    index = pd.bdate_range("2015-01-01", "2023-12-29")
    noise = pd.Series(np.random.default_rng(0).normal(size=len(index)), index=index).rolling(20, min_periods=1).mean()
    daily = pd.DataFrame({"rank_ic_base": 0.0, "rank_ic_new": noise, "top_base": 0.0, "top_new": 0.02 + noise / 100})
    one, twenty = group_test.differences(daily), group_test.differences(daily, 20)
    row = ("top", "2022+")
    assert twenty.loc[row, "difference"] == pytest.approx(one.loc[row, "difference"] / 20)
    assert abs(twenty.loc[row, "t"]) < abs(one.loc[row, "t"])
