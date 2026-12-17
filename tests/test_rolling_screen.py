import numpy as np
import pandas as pd

from rquant.factors import rolling_screen as rs


def test_rank_pct_ties_and_nan():
    values = np.array([[1.0, 3.0], [2.0, np.nan], [2.0, 1.0], [5.0, 2.0]])
    ranks = rs.rank_pct(values)
    assert np.isnan(ranks[1, 1])
    assert ranks[1, 0] == ranks[2, 0]
    assert np.isclose(np.nansum(ranks[:, 0]), 0.0)
    assert ranks[0, 1] > ranks[3, 1] > ranks[2, 1]


def test_neutralise_removes_industry_mean():
    rng = np.random.default_rng(0)
    sector = np.array(["a"] * 50 + ["b"] * 50)
    z = rng.standard_normal((100, 3)) + (sector == "a")[:, None] * 5.0
    z[3, 1] = np.nan
    residual = rs.neutralise(z, rs.design_matrix(sector))
    assert np.isnan(residual[3, 1])
    for code in ("a", "b"):
        assert np.allclose(np.nanmean(np.where(np.isnan(z), np.nan, residual)[sector == code], axis=0), 0.0, atol=0.2)


def test_masked_pearson_and_quantiles():
    rng = np.random.default_rng(1)
    label = rng.standard_normal(500)
    factor = np.column_stack([label + 0.1 * rng.standard_normal(500), -label, rng.standard_normal(500)])
    factor[:10, 0] = np.nan
    ic = rs.masked_pearson(factor, label)
    assert ic[0] > 0.9 and ic[1] < -0.99 and abs(ic[2]) < 0.2
    groups = rs.quantile_means(factor, label)
    assert groups.shape == (5, 3)
    assert np.all(np.diff(groups[:, 0]) > 0) and np.all(np.diff(groups[:, 1]) < 0)
    mono = rs.monotonicity(groups)
    assert np.isclose(mono[0], 1.0) and np.isclose(mono[1], -1.0)


def test_day_statistics_shapes():
    rng = np.random.default_rng(2)
    n = 300
    label = rng.standard_normal(n) * 0.02
    values = np.column_stack([label + rng.standard_normal(n) * 0.02, rng.standard_normal(n)])
    stats = rs.day_statistics(values, label, ["x", "y", "z"] * 100, rng.standard_normal(n))
    assert set(stats.ic) == set(rs.NEUTRALISATIONS)
    assert stats.ic["ind"][0] > 0.4
    matrix, present = rs.correlation_sum(stats.residual_ind)
    assert np.isclose(matrix[0, 0], 1.0) and present.shape == (2, 2)


def test_screen_dedup_and_probe():
    columns = ["a", "b", "c", "d"]
    rng = np.random.default_rng(3)
    ic = np.column_stack([0.03 + 0.1 * rng.standard_normal(600), 0.02 + 0.1 * rng.standard_normal(600),
                          0.1 * rng.standard_normal(600), -0.03 + 0.1 * rng.standard_normal(600)])
    groups = np.tile(np.array([[-1.0, 1.0, 0.0, 1.0], [-0.5, 0.5, 0.0, 0.5], [0.0, 0.0, 0.0, 0.0],
                               [0.5, -0.5, 0.0, -0.5], [1.0, -1.0, 0.0, -1.0]])[None], (600, 1, 1))
    groups[:, :, 1] *= -1
    summary = rs.window_summary(ic, groups, np.full((600, 4), 0.9), np.repeat([2019, 2020, 2021], 200), columns)
    result = rs.screen(summary, rs.ScreenRules())
    assert result.loc["a", "reason"] == ""
    assert result.loc["c", "reason"] in {"ic", "icir"}
    corr = pd.DataFrame(np.eye(4), index=columns, columns=columns)
    corr.loc["a", "d"] = corr.loc["d", "a"] = 0.9
    kept, dropped = rs.greedy_dedup(["a", "d"], summary["icir"].abs(), corr, 0.7)
    assert len(kept) == 1 and len(dropped) == 1
    kept, threshold = rs.noise_probe_keep({"a": 5.0, "b": 1.0, "noise_0": 2.0}, ["noise_0"])
    assert kept == ["a"] and threshold == 2.0


def test_domains_and_weights():
    assert rs.factor_domain("hf_min:hfm_001") == "minute"
    assert rs.factor_domain("oap:x") == "fundamental"
    assert rs.factor_domain("jq240:jq_001", {"jq_001": "quality"}) == "fundamental"
    assert rs.factor_domain("jq240:jq_150", {"jq_150": "momentum"}) == "price_volume"
    weights = rs.icir_weights(np.array([[0.1, np.nan], [0.2, np.nan], [0.3, 0.1]]), 120, 3)
    assert weights[0] > 0 and weights[1] == 0.0
