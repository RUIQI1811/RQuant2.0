from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "analysis" / "microcap_pool_size.py"


@pytest.fixture(scope="module")
def module():
    spec = importlib.util.spec_from_file_location("microcap_pool_size", SCRIPT)
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


def test_pool_scores_keep_the_model_inside_the_smallest_stocks(module) -> None:
    day = [pd.Timestamp("2026-12-08")]
    stocks = ["A", "B", "C", "D"]
    model = pd.DataFrame([[0.1, 0.2, 0.3, 0.4]], index=day, columns=stocks)
    base = pd.DataFrame([[True, True, True, False]], index=day, columns=stocks)
    total_mv = pd.DataFrame([[3.0, 2.0, 1.0, 0.5]], index=day, columns=stocks)
    two = module.pool_scores(model, base, total_mv, 2).iloc[0].dropna()
    assert two.to_dict() == {"B": 0.2, "C": 0.3}
    assert list(module.pool_scores(model, base, total_mv, 0).iloc[0].dropna().index) == ["A", "B", "C"]


def test_newey_west_t_matches_the_plain_t_without_lags(module) -> None:
    values = pd.Series(np.random.default_rng(0).normal(0.1, 1.0, 500))
    plain = values.mean() / (values.std(ddof=0) / np.sqrt(len(values)))
    assert module.newey_west_t(values, lags=0) == pytest.approx(plain)
    # Positively autocorrelated differences carry less information, so the t is smaller.
    smooth = values.rolling(5).mean().dropna()
    assert abs(module.newey_west_t(smooth)) < abs(module.newey_west_t(smooth, lags=0))
