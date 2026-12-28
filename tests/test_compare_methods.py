import json
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("lightgbm")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "factor_selection"))
import compare_methods as cm  # noqa: E402

rs = cm.rs
STOCKS = 150
KEYS = [f"{store}:{name}" for store in cm.STORES for name in ("x", "y")]


def test_clusters_join_similar_columns():
    corr = np.array([[1.0, 0.9, 0.1], [0.9, 1.0, np.nan], [0.1, np.nan, 1.0]])
    number = cm.clusters(corr)
    assert number[0] == number[1] != number[2]
    assert len(set(cm.clusters(np.array([[1.0, -0.8], [-0.8, 1.0]])))) == 1


def test_daily_rank_ic_matches_pandas():
    rng = np.random.default_rng(0)
    day = np.repeat([0, 1], 50)
    score, label = rng.integers(0, 9, 100).astype(float), rng.standard_normal(100)
    expected = [pd.Series(score[day == d]).corr(pd.Series(label[day == d]), method="spearman") for d in (0, 1)]
    assert np.allclose(cm.daily_rank_ic(score, label, day), expected)


def test_shuffle_drops_find_the_used_column():
    rng = np.random.default_rng(1)
    day = np.repeat(np.arange(40), 60)
    x = rng.standard_normal((len(day), 3)).astype(np.float32)
    label = x[:, 0] + rng.standard_normal(len(day))
    before = x.copy()
    order = cm.shuffle_within_days(day, rng)
    assert (day[order] == day).all() and sorted(order) == list(range(len(day)))
    table = cm.shuffle_drops(lambda v: v[:, 0] + 0.01 * v[:, 1], x, label, day,
                             {1: np.array([0]), 2: np.array([1, 2])}, rng)
    assert table.loc[1, "t"] > 10 and table.loc[1, "drop"] > 0.3 and abs(table.loc[2, "drop"]) < 0.02
    assert (x == before).all()


@pytest.fixture
def market(monkeypatch, tmp_path):
    """Four years of made-up stocks: the label follows the column ``jq240:x`` and nothing else."""
    data = {}
    for year in range(2018, 2023):
        (tmp_path / "data" / "canonical" / "bars" / f"year={year}").mkdir(parents=True)
        (tmp_path / "data" / "canonical" / "bars" / f"year={year}" / "bars.parquet").touch()
        days = pd.bdate_range(f"{year}-01-01", f"{year}-12-31")[::4]
        rng = np.random.default_rng(year)
        block = rng.standard_normal((len(days) * STOCKS, len(KEYS))).astype(np.float32)
        frame = pd.DataFrame({"datetime": np.repeat(days, STOCKS),
                              "instrument": np.tile([f"S{i:03d}" for i in range(STOCKS)], len(days)),
                              "label": 0.02 * (block[:, 0] + rng.standard_normal(len(block)))})
        block[::7, 1] = np.nan
        data[year] = frame, block
    monkeypatch.setattr(rs, "load_targets", lambda _, year: data[year][0].copy())
    monkeypatch.setattr(rs, "load_block",
                        lambda _, year, __, keys: data[year][1][:, [KEYS.index(k) for k in keys]].copy())
    monkeypatch.setattr(rs, "BASE_PARAMS", {**rs.BASE_PARAMS, "lambda_l1": 1.0, "lambda_l2": 1.0, "num_threads": 2,
                                            "num_leaves": 8})
    monkeypatch.setattr(rs, "MAX_ROUNDS", 30)
    return tmp_path, data


def test_chunked_dataset_trains_the_same_model_as_one_in_memory(monkeypatch):
    import lightgbm as lgb

    monkeypatch.setattr(cm, "CHUNK_ROWS", 700)
    rng = np.random.default_rng(3)
    x = rng.standard_normal((6000, 12)).astype(np.float32)
    x[rng.random(x.shape) < 0.1] = np.nan
    x[:, 5] = 1e11 * (1 + 1e-3 * x[:, 5])
    train = np.arange(6000) < 4000
    known = np.where(np.isfinite(x[train]), x[train], np.nan).astype(np.float64)
    expected = np.nan_to_num((x - np.nanmean(known, axis=0)) / np.nanstd(known, axis=0))
    cm.standardise(x, train)
    assert np.allclose(x, expected, atol=1e-5)
    label = x[:, 0] + x[:, 5] * x[:, 3] + rng.standard_normal(6000)
    label[::11] = np.nan
    columns = np.array([0, 3, 5, 7])
    rows = np.flatnonzero(train & np.isfinite(label))
    settings = {**cm.params(42), "lambda_l1": 1.0, "lambda_l2": 1.0, "num_threads": 1}
    whole = lgb.train(settings, lgb.Dataset(x[np.ix_(rows, columns)], label=label[rows]), num_boost_round=20)
    chunked = lgb.train(settings, cm.dataset(x, label, train, columns), num_boost_round=20)
    every = np.arange(6000)
    assert (cm.predict(chunked, x, every, columns) == whole.predict(x[:, columns])).all()


def test_contribution_keeps_what_the_model_needs_and_never_reads_the_test_year(market):
    root, data = market
    kept, table = cm.contribution(root, root, 2022, KEYS, np.eye(len(KEYS)))
    assert "jq240:x" in kept and table["t"].max() == table.loc[table["columns"] == "jq240:x", "t"].item()
    del data[2022]
    assert cm.contribution(root, root, 2022, KEYS, np.eye(len(KEYS)))[0] == kept


def test_train_writes_every_method_and_seed(market, monkeypatch):
    root, data = market
    monkeypatch.setattr(cm, "SEEDS", (42, 43))
    out = root / "runs" / "factor_screen" / "t"
    (out / "stats").mkdir(parents=True)
    (out / "methods").mkdir()
    (out / "stats" / "columns.json").write_text(json.dumps(KEYS))
    chosen = {method: KEYS[: 3 + i] for i, method in enumerate(cm.METHODS)} | {"all": KEYS}
    (out / "methods" / "2022.json").write_text(json.dumps(chosen))
    cm._train(Namespace(root=str(root), tag="t", first_year=2022, last_year=2022))
    runs = root / "runs" / "walk-forward"
    assert len(list(runs.iterdir())) == 10
    scores = pd.read_parquet(runs / "screen-t-all-s42" / "predictions.parquet")
    assert len(scores) == len(data[2022][0]) and set(scores["datetime"].dt.year) == {2022}
    merged = scores.merge(data[2022][0], on=["datetime", "instrument"])
    assert merged["score"].corr(merged["label"]) > 0.4
    other = pd.read_parquet(runs / "screen-t-all-s43" / "predictions.parquet")
    assert not np.allclose(scores["score"], other["score"])
    assert json.loads((runs / "screen-t-gate-s43" / "walk_forward.json").read_text())["seed"] == 43
    assert not list(out.glob("scratch-*"))
    assert len(json.loads((runs / "screen-t-gate-s42" / "windows" / "2022.json").read_text())["features"]) == 5


# Break caught: a statistics year that failed is skipped, and the methods choose from fewer years without saying so.
def test_select_stops_when_a_statistics_year_is_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(cm, "STORES", tuple(sorted({key.split(":")[0] for key in KEYS})))
    stats = tmp_path / "runs" / "factor_screen" / "t" / "stats"
    for year in (2019, 2021):
        (stats / f"year={year}").mkdir(parents=True)
        (stats / f"year={year}" / "done.json").write_text("{}")
    (stats / "columns.json").write_text(json.dumps(KEYS))
    with pytest.raises(SystemExit, match="2020"):
        cm._select(Namespace(root=str(tmp_path), tag="t", first_year=2022, last_year=2022))
