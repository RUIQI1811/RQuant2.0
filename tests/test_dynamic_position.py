"""The moving cases of scripts/analysis/dynamic_position.py."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "analysis"))

from dynamic_position import best_mix, cases, crowd_share  # noqa: E402
from market_timing import leaders_share  # noqa: E402
from position_mix import ASSETS  # noqa: E402


def _returns(days: int) -> pd.DataFrame:
    rng = np.random.default_rng(5)
    index = pd.bdate_range("2020-01-01", periods=days)
    return pd.DataFrame(rng.normal(0.0005, 0.01, (days, 5)), index, [*ASSETS, "cash"])


def test_cases_use_only_the_past_and_never_borrow():
    r = _returns(700)
    share = pd.DataFrame({"a": np.linspace(0, 1, 700), "b": 0.5}, r.index)
    changed = r.copy()
    changed.iloc[600:] = -0.03
    before, after = cases(share, r), cases(share, changed)
    for case, w in before.items():
        pd.testing.assert_frame_equal(w.iloc[:600], after[case].iloc[:600])
        decided = w.dropna()
        assert len(decided) > 20 and (decided >= 0).all().all() and (decided.sum(axis=1) <= 1 + 1e-9).all()


def test_best_mix_matches_the_closed_form_inside_the_bounds():
    r, wanted = _returns(500), np.array([0.1, 0.2, 0.3, 0.2])
    excess = r[ASSETS].sub(r["cash"], axis=0)
    r[ASSETS] += excess.cov().to_numpy() @ wanted * 10 - excess.mean().to_numpy()
    np.testing.assert_allclose(best_mix(r, 10), wanted, atol=2e-3)


def test_leaders_share_and_its_percentile():
    amount = pd.DataFrame([np.r_[np.ones(99), 101.0], np.ones(100)])
    assert leaders_share(amount)["crowd1"].iloc[0] == 101 / 200
    rising = crowd_share(pd.Series(np.arange(400.0)))
    assert (rising == 1.0).all()
    falling = crowd_share(-pd.Series(np.arange(400.0)))
    assert falling.iloc[100] == 1.0 and falling.iloc[-1] == 0.0
