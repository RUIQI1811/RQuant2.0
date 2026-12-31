import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "analysis"))
import group_test as gt  # noqa: E402


def _panel(days, stocks=200, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.DatetimeIndex(days)
    index = pd.MultiIndex.from_product([dates, [f"SH{600000 + i}" for i in range(stocks)]], names=gt.KEYS)
    label = pd.Series(rng.normal(0, 0.02, len(index)), index=index, name="label")
    return label, rng


def test_newey_west_matches_the_plain_error_without_lags_and_widens_with_autocorrelation():
    rng = np.random.default_rng(1)
    noise = pd.Series(rng.normal(0.1, 1.0, 2000))
    mean, error, t = gt.newey_west(noise, lag=0)
    assert np.isclose(mean, noise.mean()) and np.isclose(error, noise.std(ddof=0) / np.sqrt(2000))
    assert np.isclose(t, mean / error)
    smooth = noise.rolling(5).mean().dropna()
    assert gt.newey_west(smooth, lag=5)[1] > 1.5 * gt.newey_west(smooth, lag=0)[1]


# Break caught: a swapped sign, or a rule that passes a group that adds nothing.
def test_better_scores_pass_the_new_rule_and_equal_scores_fail():
    days = pd.bdate_range("2021-06-01", "2022-06-30")
    label, rng = _panel(days)
    noise = rng.normal(0, 0.02, (2, len(label)))
    base = (label * 0.1 + noise[0]).rename("score").reset_index()
    better = (label * 0.5 + noise[0]).rename("score").reset_index()
    labels = label.reset_index()
    table = gt.differences(gt.daily_metrics(base, better, labels))
    assert gt.new_rule(table, 13)
    assert not gt.new_rule(gt.differences(gt.daily_metrics(better, base, labels)), 13)
    same = gt.daily_metrics(base, base, labels)
    assert np.allclose(same["rank_ic_new"], same["rank_ic_base"])
    assert not gt.new_rule(gt.differences(same), 13)


# Break caught: a group that only worked before 2022 passes (hf_min: t 11.4 and 8.1 in 2015-2021, 0.6 and 0.5 since).
def test_a_group_that_faded_after_2021_fails():
    index = pd.MultiIndex.from_product([["rank_ic", "top"], list(gt.WINDOWS)], names=["metric", "window"])
    table = pd.DataFrame({"difference": 0.001, "t": 10.0}, index=index)
    assert gt.new_rule(table, 1)
    table.loc[("top", "2022+"), "t"] = 1.9
    assert not gt.new_rule(table, 1)
    table["t"] = 2.0
    assert gt.new_rule(table, 1)
    # The same evidence is not enough once many groups were tried.
    assert not gt.new_rule(table, 13)
    table.loc[("rank_ic", "2022+"), "t"] = 2.9
    assert gt.new_rule(table, 13)
    table.loc[("rank_ic", "2015-2021"), "difference"] = -0.001
    assert not gt.new_rule(table, 13)


def test_daily_metrics_drop_unlabelled_stocks_and_use_the_top_tenth():
    label, _ = _panel(pd.DatetimeIndex(["2021-06-01"]))
    labels = label.reset_index()
    labels["label"] = np.arange(200) / 1000.0
    scores = labels[gt.KEYS].assign(score=np.arange(200.0))
    labels.loc[199, "label"] = np.nan
    daily = gt.daily_metrics(scores, scores.assign(score=-scores["score"]), labels)
    assert np.isclose(daily["rank_ic_base"].iloc[0], 1.0) and np.isclose(daily["rank_ic_new"].iloc[0], -1.0)
    assert np.isclose(daily["top_base"].iloc[0], np.arange(179, 199).mean() / 1000.0)
    assert np.isclose(daily["top_new"].iloc[0], np.arange(20).mean() / 1000.0)


def test_old_rule_needs_every_seed_and_a_significant_blend(tmp_path):
    days = pd.bdate_range("2022-01-03", periods=300)
    rng = np.random.default_rng(2)

    def write(name, extra):
        path = tmp_path / name
        path.mkdir()
        returns = rng.normal(0.0005, 0.001, len(days)) + extra
        pd.DataFrame({"datetime": days, "return": returns + 0.0001, "cost": 0.0001}).to_parquet(
            path / "portfolio.parquet")
        return path

    base, new = [write(f"b{i}", 0.0) for i in range(2)], [write(f"n{i}", 0.001) for i in range(2)]
    table, passed = gt.net_comparison(base, new, write("bb", 0.0), write("nb", 0.001))
    assert passed and table.loc["mean of pairs", "t"] > 2
    assert not gt.net_comparison(base, [new[0], write("worse", -0.002)], base[0], new[0])[1]


def _manifest(seed: int, **changes) -> dict:
    window = {"segments": {"test": ["2015-01-01", "2026-12-08"]}}
    return {"seed": seed, "factor_set": "jq240", "universe": "main", "horizon": "1d", "train_years": 3,
            "model_config": {"kwargs": {"num_threads": 16, "seed": 42}}, "windows": [window], **changes}


# Break caught: a group judged on runs that differ in more than the group.
def test_runs_must_be_paired_by_seed_and_share_every_other_setting():
    base = [_manifest(seed) for seed in range(42, 47)]
    new = [_manifest(seed, factor_set="jq240_x") for seed in range(42, 47)]
    assert gt.unpaired(base, new) == []
    assert "seeds" in gt.unpaired(base, new[::-1])[0]
    assert "not 5" in gt.unpaired(base[:1], new[:1])[0]
    for change, word in (({"model_config": {"kwargs": {"num_threads": 8}}}, "model"), ({"horizon": "5d"}, "horizon"),
                         ({"windows": [{"segments": {"test": ["2015-01-01", "2026-10-21"]}}]}, "last day"),
                         ({"universe": "sh_main"}, "universe")):
        assert any(word in problem for problem in gt.unpaired(base, [*new[:4], {**new[4], **change}]))
    csi300 = [[_manifest(s, universe="csi300") for s in range(42, 47)]] * 2
    assert "not main" in gt.unpaired(*csi300)[0]
