from __future__ import annotations

import importlib.util
import unittest

import numpy as np
import pandas as pd

HAS_TORCH = importlib.util.find_spec("torch") is not None
LAG = 2  # a 1d label is open(d+2) / open(d+1) - 1


def panel(days: int = 40, stocks: int = 60, features: int = 4, seed: int = 0):
    """Date-sorted rows whose label is feature 0 plus noise."""
    rng = np.random.default_rng(seed)
    calendar = pd.bdate_range("2020-01-01", periods=days).to_numpy()
    dates = np.repeat(calendar, stocks)
    x = rng.standard_normal((days * stocks, features)).astype(np.float32)
    y = (x[:, 0] + 0.5 * rng.standard_normal(len(x))).astype(np.float32)
    return calendar, dates, x, y


class Recorder:
    """Scores every row 0 and remembers the order of calls, by day (feature 0 holds the day's position)."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, int]] = []

    def update(self, x, y) -> None:
        self.calls.append(("update", int(x[0, 0])))

    def predict(self, x):
        self.calls.append(("predict", int(x[0, 0])))
        return np.zeros(len(x))


def booster(x, y, **params):
    import lightgbm as lgb

    params = {"objective": "mse", "num_leaves": 15, "lambda_l1": 1.0, "lambda_l2": 1.0, "verbosity": -1, **params}
    return lgb.train(params, lgb.Dataset(x, label=y), num_boost_round=20)


class OnlineScoresTest(unittest.TestCase):
    def score(self, model, x, y, dates, calendar, train_days: int = 20):
        from rquant.workflow.online import online_scores

        # Like a walk-forward window: training ends `LAG` trading days before the first test day.
        return online_scores(
            model, x, y, dates, train_end=calendar[train_days - 1], test_start=calendar[train_days + 1], lag=LAG
        )

    def test_each_day_is_scored_after_an_update_on_the_day_two_trading_days_before(self) -> None:
        calendar, dates, x, y = panel(days=26)
        x[:, 0] = np.searchsorted(calendar, dates)
        model = Recorder()
        self.score(model, x, y, dates, calendar)
        # Day 19 ended training, so day 21 has nothing new to learn from and day 22 learns from day 20.
        self.assertEqual(
            model.calls,
            [
                ("predict", 21),
                ("update", 20), ("predict", 22),
                ("update", 21), ("predict", 23),
                ("update", 22), ("predict", 24),
                ("update", 23), ("predict", 25),
            ],
        )  # fmt: skip

    def test_a_score_depends_on_no_label_that_is_still_unknown(self) -> None:
        from rquant.workflow.online import LeafRefit

        calendar, dates, x, y = panel()
        train = dates <= calendar[19]
        fitted = booster(x[train], y[train])

        def scores(labels):
            model = LeafRefit(fitted, decay_rate=0.5, train_rows=int(train.sum()))
            return self.score(model, x, labels, dates, calendar)

        day = 30
        test_dates = dates[dates >= calendar[21]]
        unknown = y.copy()
        unknown[dates > calendar[day - LAG]] *= -5
        known = y.copy()
        known[dates == calendar[day - LAG]] *= -5
        on_day = test_dates == calendar[day]
        base = scores(y)
        np.testing.assert_array_equal(scores(unknown)[test_dates <= calendar[day]], base[test_dates <= calendar[day]])
        self.assertGreater(np.abs(scores(known)[on_day] - base[on_day]).max(), 1e-6)

    def test_rows_without_a_label_are_left_out_of_the_update(self) -> None:
        calendar, dates, x, y = panel(days=24)
        y[np.flatnonzero(dates == calendar[20])[:5]] = np.nan
        y[dates == calendar[21]] = np.nan
        seen = []

        class Model(Recorder):
            def update(self, x, y) -> None:
                seen.append((len(x), bool(np.isfinite(y).all())))

        self.score(Model(), x, y, dates, calendar)
        self.assertEqual(seen, [(55, True)])  # day 20 without its five rows; day 21 has no label at all

    def test_rejects_rows_that_are_not_sorted_by_date(self) -> None:
        calendar, dates, x, y = panel(days=24)
        with self.assertRaisesRegex(ValueError, "sorted"):
            self.score(Recorder(), x, y, dates[::-1], calendar)


class LeafRefitTest(unittest.TestCase):
    def test_regularisation_keeps_its_weight_per_row(self) -> None:
        """With the training penalties a one-day refit only shrinks every leaf alike and no rank ever moves."""
        from scipy.stats import spearmanr

        from rquant.workflow.online import LeafRefit

        _, _, x, y = panel(days=100)
        fitted = booster(x, y, lambda_l1=100.0, lambda_l2=300.0)
        model = LeafRefit(fitted, decay_rate=0.5, train_rows=len(x))
        before = model.predict(x[:500])
        rng = np.random.default_rng(1)
        model.update(x[:60], rng.standard_normal(60).astype(np.float32))
        self.assertLess(spearmanr(before, model.predict(x[:500]))[0], 0.999)
        plain = fitted.refit(x[:60], rng.standard_normal(60), decay_rate=0.5).predict(x[:500])
        self.assertGreater(spearmanr(before, plain)[0], 0.9999)

    def test_the_fitted_booster_is_not_changed(self) -> None:
        from rquant.workflow.online import LeafRefit

        _, _, x, y = panel()
        fitted = booster(x, y)
        before, penalty = fitted.predict(x), fitted.params["lambda_l1"]
        LeafRefit(fitted, decay_rate=0.5, train_rows=len(x)).update(x[:60], -y[:60])
        np.testing.assert_array_equal(fitted.predict(x), before)
        self.assertEqual(fitted.params["lambda_l1"], penalty)


@unittest.skipUnless(HAS_TORCH, "PyTorch is not installed")
class DailyMLPTest(unittest.TestCase):
    def fit(self, seed: int = 0, **kwargs):
        from rquant.workflow.online import DailyMLP

        calendar, dates, x, y = panel(days=60)
        model = DailyMLP(x.shape[1], seed=seed, device="cpu", hidden=(16, 8), **kwargs)
        train = dates <= calendar[49]
        return model, (x[train], y[train], dates[train]), (x[~train], y[~train], dates[~train])

    def test_learns_a_linear_signal_and_reports_the_best_epoch(self) -> None:
        model, train, valid = self.fit(lr=1e-2)
        best = model.fit(*train, epochs=15, valid=valid, patience=3)
        self.assertTrue(1 <= best <= 15)
        self.assertGreater(np.corrcoef(model.predict(valid[0]), valid[0][:, 0])[0, 1], 0.9)

    def test_same_seed_gives_the_same_model(self) -> None:
        scores = []
        for _ in range(2):
            model, train, valid = self.fit(seed=3)
            model.fit(*train, epochs=2)
            scores.append(model.predict(valid[0]))
        np.testing.assert_allclose(scores[0], scores[1], rtol=1e-6)

    def test_updates_move_a_copy_towards_the_new_labels(self) -> None:
        model, train, valid = self.fit(lr=1e-2)
        model.fit(*train, epochs=3)
        before = model.predict(valid[0])
        online = model.online_copy(lr=1e-3)
        for _ in range(60):
            online.update(valid[0], -valid[1])
        self.assertLess(np.corrcoef(online.predict(valid[0]), valid[1])[0, 1], np.corrcoef(before, valid[1])[0, 1])
        np.testing.assert_array_equal(model.predict(valid[0]), before)


if __name__ == "__main__":
    unittest.main()
