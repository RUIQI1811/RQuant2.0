"""Inputs, jump model and networks of scripts/analysis/learned_position.py."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "analysis"))

from learned_position import (  # noqa: E402
    LAG,
    LENGTH,
    NETS,
    WARMUP,
    fit_jump,
    jump_paths,
    network,
    own_features,
    windows,
)


def test_inputs_use_only_the_past():
    index = pd.bdate_range("2015-01-01", periods=900)
    r = pd.Series(np.random.default_rng(1).normal(0, 0.01, 900), index)
    changed = r.copy()
    changed.iloc[700:] = -0.05
    before, after = own_features(r), own_features(changed)
    pd.testing.assert_frame_equal(before.iloc[:700], after.iloc[:700])
    assert before.iloc[600:].notna().all().all()


def test_each_window_day_is_paid_after_the_lag_and_inside_its_span():
    days = 500
    x = np.arange(days, dtype=float)[:, None]
    y = np.c_[x[:, 0] * 10, np.zeros(days)]
    first, last = 200, 400
    seen = set()
    for a, b, counted in windows(x, y, first, last):
        assert a.shape == (LENGTH, 1)
        assert ((a[counted, 0] >= first) & (a[counted, 0] < last)).all()
        np.testing.assert_array_equal(b[counted, 0], (a[counted, 0] + LAG) * 10)
        seen |= set(a[counted, 0])
    assert seen == set(range(first, last))
    assert windows(x, y, 0, days)[0][2][WARMUP:].all()


def test_jump_model_finds_the_states_and_never_looks_ahead():
    rng = np.random.default_rng(3)
    truth = np.repeat([0, 1, 0, 1], 200)
    x = rng.normal(truth[:, None] * 2.0, 1.0, (800, 2))
    centre = fit_jump(x, 20)
    loss = 0.5 * ((x[:, None] - centre) ** 2).sum(axis=2)
    path, online = jump_paths(loss, 20)
    high = int(centre.mean(axis=1).argmax())
    assert ((path == high) == truth).mean() > 0.97
    assert (np.diff(path) != 0).sum() == 3
    np.testing.assert_array_equal(jump_paths(loss[:500], 20)[1], online[:500])


@pytest.mark.parametrize("kind", NETS.values())
def test_networks_do_not_see_later_days(kind):
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)
    net = network(kind, 5).eval()
    x = torch.randn(3, LENGTH, 5)
    changed = x.clone()
    changed[:, 80:] = 9.0
    with torch.no_grad():
        a, b = net(x), net(changed)
    assert a.shape == (3, LENGTH) and ((a > 0) & (a < 1)).all()
    torch.testing.assert_close(a[:, :80], b[:, :80])
    assert not torch.allclose(a[:, 80:], b[:, 80:])
