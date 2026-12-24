import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rquant.factors.libraries.paper_alpha import PAPER_ALPHA_NAMES

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "analysis"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "factor_selection"))
import class_test as ct  # noqa: E402
import compare_pairs as cp  # noqa: E402


def test_classes_split_paper_alpha_without_overlap():
    members = [name for names in ct.PAPER_ALPHA_CLASSES.values() for name in names]
    assert sorted(members) == sorted(PAPER_ALPHA_NAMES)
    assert ct.class_columns(["limits"]) == [f"ppr_{i:03d}" for i in range(7, 12)]
    assert len(ct.commands([42, 43], [["limits"], ["peers", "salience"]])) == 4


def _table(**values):
    index = pd.MultiIndex.from_product([["rank_ic", "top"], list(ct.WINDOWS)], names=["metric", "window"])
    table = pd.DataFrame({"difference": 0.002, "t": 4.0}, index=index)
    for key, (difference, t) in values.items():
        metric, window = key.split("__")
        table.loc[(metric, {"all": "all", "early": "2017-2021", "late": "2022+"}[window])] = (difference, t)
    return table


def test_verdicts():
    assert ct.verdict(_table()) == "works"
    assert ct.verdict(_table(rank_ic__all=(0.001, 2.9))) == "cannot tell"
    assert ct.verdict(_table(top__late=(-0.01, -0.2))) == "cannot tell"
    assert ct.verdict(_table(rank_ic__late=(0.001, 1.9))) == "faded"
    assert ct.verdict(_table(rank_ic__late=(0.001, 1.9), rank_ic__early=(0.001, 2.9))) == "cannot tell"
    assert not ct.can_go(_table())
    assert ct.can_go(_table(rank_ic__late=(0.0005, 1.0), top__late=(0.01, 0.8)))
    assert not ct.can_go(_table(rank_ic__late=(0.0015, 1.0), top__late=(0.01, 0.8)))


# Break caught: runs compared under the wrong class, or a run that leaves out part of a class.
def test_runs_are_grouped_by_what_they_leave_out(tmp_path):
    def write(name, excluded, seed):
        path = tmp_path / name
        path.mkdir()
        manifest = {"factor_set": ct.FACTOR_SET, "seed": seed}
        if excluded is not None:
            manifest["excluded_factors"] = excluded
        (path / "walk_forward.json").write_text(json.dumps(manifest), encoding="utf-8")
        pd.DataFrame({"datetime": pd.to_datetime(["2016-12-30", "2017-01-03"]), "instrument": "SH600000",
                      "score": [1.0, 2.0]}).to_parquet(path / "predictions.parquet")
        return path

    result = ct.grouped([write("full", None, 42), write("limits", ct.class_columns(["limits"]), 42),
                         write("both", ct.class_columns(["limits", "peers"]), 43)])
    assert set(result) == {(), ("limits",), ("peers", "limits")}
    assert len(result[()][42]) == 1
    with pytest.raises(SystemExit, match="not whole classes"):
        ct.grouped([write("part", ["ppr_007"], 42)])


# Break caught: a pair decided by the raw IC sign, or a new column that beats only one of the old ones it repeats.
def test_a_new_column_must_beat_every_old_one_it_repeats():
    days = pd.bdate_range("2015-01-01", "2021-12-31")
    rng = np.random.default_rng(0)
    base = rng.normal(0, 0.05, len(days))

    def column(mean):
        return mean + base + rng.normal(0, 0.01, len(days))

    ic = pd.DataFrame({"n1": -column(0.03), "n2": column(0.03), "o1": column(0.01), "o2": column(0.04)}, index=days)
    new, old = ["n1", "n2"], ["o1", "o2"]
    correlation = np.array([[-0.9, 0.1], [0.8, 0.75]])
    table = cp.judge_pairs(ic, correlation, np.ones((2, 2)), new, old).set_index(["new", "old"])
    assert len(table) == 3
    assert table.loc[("n2", "o1"), "better"] and not table.loc[("n2", "o2"), "better"]
    assert not table.loc[("n2", "o1"), "replace"]
    sparse = cp.judge_pairs(ic[["n2", "o1"]], np.array([[0.9]]), np.array([[0.9]]), ["n2"], ["o1"])
    assert not sparse["better"].any()
    assert cp.judge_pairs(ic[["n2", "o1"]], np.array([[0.9]]), np.array([[1.0]]), ["n2"], ["o1"])["replace"].all()


def test_year_table_correlates_new_with_old_and_scores_the_label():
    days = pd.bdate_range("2021-01-04", periods=6)
    rng = np.random.default_rng(3)
    label = rng.normal(0, 0.02, (6, 200))
    targets = pd.DataFrame({"datetime": np.repeat(days, 200), "label": label.ravel()})
    old = label.ravel() * 2 + 1
    new = -old
    block = np.column_stack([new, old, rng.normal(size=1200)]).astype(np.float32)
    block[:100, 0] = np.nan
    ic, total, count, coverage = cp.year_table(targets, block, 1)
    # The label is ranked over every stock, so a column with gaps is a little below a perfect -1.
    np.testing.assert_allclose(ic[0], -1.0, atol=1e-2)
    np.testing.assert_allclose(ic[1], 1.0, atol=1e-6)
    assert count[0, 0] == 2 and total[0, 0] / count[0, 0] < -0.8
    assert coverage[0, 0].tolist() == [1100.0, 1200.0]
