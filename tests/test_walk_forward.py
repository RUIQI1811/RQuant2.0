from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from datetime import date
from pathlib import Path

HAS_STACK = all(importlib.util.find_spec(name) is not None for name in ("qlib", "lightgbm", "pyarrow"))


def write_store(
    root: Path, *, stocks: int = 30, seed: int = 0, factor_set: str = "wq_alpha101", start: str = "2018-10-01"
) -> tuple[Path, Path, list]:  # type: ignore[type-arg]
    """A Qlib day provider and a ``factor_set`` store whose first factor predicts the next-open return."""
    import numpy as np
    import pandas as pd

    from rquant.factors.catalog import get_catalog

    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, "2021-12-31")
    qlib_root = root / "qlib"
    (qlib_root / "calendars").mkdir(parents=True)
    (qlib_root / "calendars" / "day.txt").write_text("".join(f"{day:%Y-%m-%d}\n" for day in dates), encoding="utf-8")
    instruments = [f"SH6{value:05d}" for value in range(stocks)]
    (qlib_root / "instruments").mkdir()
    (qlib_root / "instruments" / "all.txt").write_text(
        "".join(f"{code}\t{dates[0]:%Y-%m-%d}\t{dates[-1]:%Y-%m-%d}\n" for code in instruments), encoding="utf-8"
    )
    signal = rng.normal(size=(len(dates), stocks))
    for position, code in enumerate(instruments):
        returns = rng.normal(0.0, 0.02, len(dates))
        returns[2:] += 0.01 * signal[:-2, position]
        price = 10.0 * np.cumprod(1.0 + returns)
        directory = qlib_root / "features" / code.lower()
        directory.mkdir(parents=True)
        for field, values in (("open", price), ("close", price), ("factor", np.ones(len(dates)))):
            np.concatenate(([0.0], values)).astype(np.float32).tofile(directory / f"{field}.day.bin")
    names = list(get_catalog().canonical_names(factor_set))
    store = root / "factors" / factor_set
    for year in sorted(set(dates.year)):
        days = dates[dates.year == year]
        index = pd.MultiIndex.from_product([days, instruments], names=["datetime", "instrument"])
        values = rng.normal(size=(len(index), len(names)))
        values[:, 0] = signal[np.searchsorted(dates, days)].reshape(-1) + rng.normal(size=len(index))
        frame = pd.DataFrame(values, columns=names)
        frame.insert(0, "instrument", index.get_level_values("instrument"))
        frame.insert(0, "datetime", index.get_level_values("datetime"))
        (store / f"year={year}").mkdir(parents=True)
        frame.to_parquet(store / f"year={year}" / "factors.parquet", index=False)
    return qlib_root, root / "factors", [day.date() for day in dates]


@unittest.skipUnless(HAS_STACK, "pyqlib, LightGBM and pyarrow are required")
class WalkForwardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.temporary = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls.root = Path(cls.temporary.name)
        cls.qlib_root, cls.factor_root, cls.calendar = write_store(cls.root)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.temporary.cleanup()

    # Break caught: rolled segments that leave the calendar-year windows and trading-day purges of every earlier run
    # (a training label reading into the test year, or a validation segment cut short).
    def test_calendar_year_rolling_keeps_the_yearly_windows_and_purges(self) -> None:
        import qlib
        from qlib.constant import REG_CN
        from qlib.workflow.task.gen import task_generator

        from rquant.workflow.rolling import generate_rolling_windows, previous_trading_day
        from rquant.workflow.tasks import (
            BUILT_IN_WORKFLOWS,
            CalendarYearRollingGen,
            load_workflow,
            rolling_template,
        )
        from rquant.workflow.trainer import inner_split_task, lean_window

        qlib.init(provider_uri=str(self.qlib_root), region=REG_CN)
        for horizon in ("1d", "5d", "20d"):
            with self.subTest(horizon=horizon):
                template = rolling_template(
                    load_workflow(BUILT_IN_WORKFLOWS["lgb"])["task"], factor_root=self.factor_root,
                    factor_set="wq_alpha101", horizon=horizon, universe="all",
                )
                options = {"first_year": 2020, "last_year": 2021, "through": date(2021, 12, 20),
                           "train_years": 1, "validation_months": 6, "formal_start_year": 2019}
                tasks = task_generator(template, CalendarYearRollingGen(horizon=horizon, **options))
                windows = generate_rolling_windows(
                    first_prediction_year=2020, last_prediction_year=2021, horizon=horizon, through=date(2021, 12, 20),
                    train_years=1, validation_months=6, formal_start_year=2019,
                )
                self.assertEqual(2, len(tasks))
                for task, window in zip(tasks, windows, strict=True):
                    segments = task["dataset"]["kwargs"]["segments"]
                    refit_end = previous_trading_day(self.calendar, window.test_start, window.purge_trading_days)
                    inner_end = previous_trading_day(self.calendar, window.validation_start, window.purge_trading_days)
                    day = {name: (start.date(), end.date()) for name, (start, end) in segments.items()}
                    self.assertEqual(refit_end, day["train"][1])
                    self.assertEqual(refit_end, day["valid"][1])
                    self.assertEqual(window.validation_start, _next_trading_day(self.calendar, day["valid"][0]))
                    self.assertEqual(min(window.test_end, date(2021, 12, 20)), day["test"][1])
                    lean = lean_window(task)
                    self.assertEqual((day["train"][0], day["test"][1]),
                                     (lean["start_time"].date(), lean["end_time"].date()))
                    self.assertEqual(day["train"], (lean["fit_start_time"].date(), lean["fit_end_time"].date()))
                    inner = inner_split_task(task)
                    inner_segments = inner["dataset"]["kwargs"]["segments"]
                    self.assertNotIn("test", inner_segments)
                    self.assertEqual(inner_end, inner_segments["train"][1].date())
                    # Early stopping must not read the test year's prices; 1d keeps the end every earlier run had.
                    valid_end = (
                        previous_trading_day(self.calendar, window.test_start, 0) if horizon == "1d" else refit_end
                    )
                    self.assertEqual(valid_end, inner_segments["valid"][1].date())
                    self.assertEqual(inner_end, lean_window(inner)["fit_end_time"].date())
                    self.assertEqual(valid_end, lean_window(inner)["end_time"].date())

    # Break caught: TrainerR recorders, the RollingEnsemble merge or the per-year outputs going missing or overlapping.
    def test_walk_forward_trains_each_year_in_its_own_recorder_and_merges_them(self) -> None:
        import pandas as pd
        from qlib.workflow import R

        from rquant.workflow.runner import ENSEMBLE_RECORDER, RollingWorkflowRunner

        run_directory = self.root / "run-5d"
        run_directory.mkdir()
        runner = RollingWorkflowRunner(
            qlib_root=self.qlib_root, factor_root=self.factor_root, run_directory=run_directory, workflow="lgb",
            horizon="5d", factor_set="wq_alpha101", seed=7, train_years=1, validation_months=6,
            formal_start_year=2019, universe="all",
        )
        runner.template["model"]["kwargs"].update(num_boost_round=30, num_threads=1)
        manifest = runner.run(first_year=2020, last_year=2021, through=date(2021, 12, 20))

        predictions = pd.read_parquet(run_directory / "predictions.parquet")
        yearly = pd.concat(
            [pd.read_parquet(run_directory / f"year={year}" / "predictions.parquet") for year in (2020, 2021)]
        ).sort_values(["datetime", "instrument"], kind="mergesort")
        pd.testing.assert_frame_equal(yearly.reset_index(drop=True), predictions)
        self.assertEqual(["datetime", "instrument", "score"], list(predictions.columns))
        positions = {day: position for position, day in enumerate(day for day in self.calendar if day.year >= 2009)}
        self.assertTrue(all(positions[day.date()] % 5 == 0 for day in predictions["datetime"].unique()))
        self.assertEqual([2020, 2021], [window["prediction_year"] for window in manifest["windows"]])
        self.assertTrue(all(1 <= window["chosen_iterations"] <= 30 for window in manifest["windows"]))
        with (run_directory / "year=2021" / "window.json").open("r", encoding="utf-8") as handle:
            self.assertEqual("2021-12-20", json.load(handle)["segments"]["test"][1])
        importance = pd.read_parquet(run_directory / "feature_importance.parquet")
        self.assertEqual({2020, 2021}, set(importance["prediction_year"]))

        recorders = R.list_recorders(experiment_name=runner.experiment_name)
        names = sorted(recorder.info["name"] for recorder in recorders.values())
        self.assertEqual([ENSEMBLE_RECORDER, "year=2020", "year=2021"], names)
        ensemble = next(rec for rec in recorders.values() if rec.info["name"] == ENSEMBLE_RECORDER)
        pd.testing.assert_frame_equal(
            predictions.set_index(["datetime", "instrument"]), ensemble.load_object("pred.pkl")
        )
        self.assertTrue((run_directory / "mlruns").is_dir())

    # Break caught: a size-neutral label that never reaches the training data, or a 5d run that still drops the days
    # between its anchors.
    def test_size_neutral_label_and_every_day_predictions_reach_the_run(self) -> None:
        import numpy as np
        import pandas as pd

        from rquant.qlib_ext.loader import KunQuantDataLoader
        from rquant.workflow.runner import RollingWorkflowRunner

        reference = self.root / "canonical" / "reference"
        codes = [f"SH6{value:05d}" for value in range(30)]
        for year in range(2018, 2022):
            days = [pd.Timestamp(day) for day in self.calendar if day.year == year]
            frame = pd.DataFrame(
                [(day, code, 1.0 + rank) for day in days for rank, code in enumerate(codes)],
                columns=["datetime", "instrument", "total_mv"],
            )
            (reference / "daily_basic" / f"year={year}").mkdir(parents=True)
            frame.to_parquet(reference / "daily_basic" / f"year={year}" / "data.parquet", index=False)

        run_directory = self.root / "run-neutral"
        run_directory.mkdir()
        runner = RollingWorkflowRunner(
            qlib_root=self.qlib_root, factor_root=self.factor_root, run_directory=run_directory, workflow="lgb",
            horizon="5d", factor_set="wq_alpha101", seed=7, train_years=1, validation_months=6,
            formal_start_year=2019, universe="all", canonical_root=self.root / "canonical",
            size_neutral_label=True, predict_every_day=True,
        )
        runner.template["model"]["kwargs"].update(num_boost_round=5, num_threads=1)
        manifest = runner.run(first_year=2021, last_year=2021, through=date(2021, 12, 20))
        self.assertTrue(manifest["size_neutral_label"] and manifest["predict_every_day"])
        predictions = pd.read_parquet(run_directory / "predictions.parquet")
        traded = [day for day in self.calendar if date(2021, 1, 1) <= day <= date(2021, 12, 20)]
        self.assertEqual(traded, sorted(day.date() for day in predictions["datetime"].unique()))

        options = {"factor_root": str(self.factor_root), "factor_set": "wq_alpha101"}
        loader = runner.template["dataset"]["kwargs"]["handler"]["kwargs"]["data_loader"]["kwargs"]
        self.assertEqual(str(reference), loader["size_neutral_root"])
        window = (codes, "2021-03-01", "2021-03-05")
        plain, neutral = (
            KunQuantDataLoader(**options, **extra).load(*window)[("label", "LABEL0")].unstack("instrument")
            for extra in ({}, {"size_neutral_root": str(reference)})
        )
        # Thirty stocks in market-value order: every three in a row are one decile.
        for first in range(0, 30, 3):
            group = plain[codes[first : first + 3]]
            expected = group.sub(group.mean(axis=1), axis=0)
            np.testing.assert_allclose(expected, neutral[codes[first : first + 3]], atol=1e-6)

    # Break caught: a resumed run that trains finished years again, keeps a half-written year, or predicts differently.
    def test_an_interrupted_run_continues_from_its_last_finished_year(self) -> None:
        from unittest.mock import patch

        import pandas as pd

        from rquant.workflow import trainer
        from rquant.workflow.runner import RollingWorkflowRunner

        def run(name: str) -> dict:  # type: ignore[type-arg]
            (self.root / name).mkdir(exist_ok=True)
            runner = RollingWorkflowRunner(
                qlib_root=self.qlib_root, factor_root=self.factor_root, run_directory=self.root / name, workflow="lgb",
                horizon="1d", factor_set="wq_alpha101", seed=7, train_years=1, validation_months=6,
                formal_start_year=2019, universe="all",
            )
            runner.template["model"]["kwargs"].update(num_boost_round=20, num_threads=1)
            return runner.run(first_year=2020, last_year=2021, through=date(2021, 12, 20))

        whole = run("run-whole")
        write_window = trainer._write_window

        def die_while_writing_2021(directory: Path, *args: object, **kwargs: object) -> None:
            if directory.name == "year=2021":
                directory.mkdir()
                raise OSError("the machine went away")
            write_window(directory, *args, **kwargs)

        with patch.object(trainer, "_write_window", die_while_writing_2021), self.assertRaises(OSError):
            run("run-cut")
        finished = (self.root / "run-cut" / "year=2020" / "window.json").read_bytes()
        with patch.object(trainer, "fit_task", wraps=trainer.fit_task) as fit:
            resumed = run("run-cut")
        self.assertEqual(2, fit.call_count)  # the inner split and the refit of 2021 only
        self.assertEqual(finished, (self.root / "run-cut" / "year=2020" / "window.json").read_bytes())
        self.assertEqual([2020, 2021], [window["prediction_year"] for window in resumed["windows"]])
        self.assertEqual(whole["prediction_rows"], resumed["prediction_rows"])
        pd.testing.assert_frame_equal(
            *(pd.read_parquet(self.root / name / "predictions.parquet") for name in ("run-whole", "run-cut"))
        )

    # Break caught: quarterly windows whose tasks lose their label, share a recorder or run directory, or whose merged
    # predictions skip or repeat a quarter.
    def test_quarterly_walk_forward_trains_each_quarter_and_merges_them(self) -> None:
        import pandas as pd
        from qlib.workflow import R

        from rquant.workflow.runner import ENSEMBLE_RECORDER, RollingWorkflowRunner

        run_directory = self.root / "run-quarterly"
        run_directory.mkdir()
        runner = RollingWorkflowRunner(
            qlib_root=self.qlib_root, factor_root=self.factor_root, run_directory=run_directory, workflow="lgb",
            horizon="1d", factor_set="wq_alpha101", seed=7, train_years=1, validation_months=6,
            formal_start_year=2019, universe="all",
        )
        runner.template["model"]["kwargs"].update(num_boost_round=20, num_threads=1)
        runner.workflow["rolling"].update(
            retrain_months=6, sample_half_life_years=0.5, older_train_years=1, sample_full_weight_years=0.25
        )
        manifest = runner.run(first_year=2021, last_year=2021, through=date(2021, 12, 20))
        # One older year moves each train start a year back: the January window starts in 2019, not 2020.
        self.assertEqual("2019-01", manifest["windows"][0]["segments"]["train"][0][:7])
        self.assertEqual("2019-07", manifest["windows"][1]["segments"]["train"][0][:7])

        labels = ["2021-01", "2021-07"]
        self.assertEqual(labels, [window["window"] for window in manifest["windows"]])
        self.assertEqual([2021, 2021], [window["prediction_year"] for window in manifest["windows"]])
        self.assertEqual(
            [["2021-01-01", "2021-06-30"], ["2021-07-01", "2021-12-20"]],
            [window["segments"]["test"] for window in manifest["windows"]],
        )
        self.assertEqual("2021-06-29", manifest["windows"][1]["segments"]["train"][1])  # purged before July
        predictions = pd.read_parquet(run_directory / "predictions.parquet")
        parts = pd.concat([pd.read_parquet(run_directory / f"year={name}" / "predictions.parquet") for name in labels])
        pd.testing.assert_frame_equal(
            parts.sort_values(["datetime", "instrument"], kind="mergesort").reset_index(drop=True), predictions
        )
        self.assertFalse(predictions.duplicated(["datetime", "instrument"]).any())
        traded = [day for day in self.calendar if date(2021, 1, 1) <= day <= date(2021, 12, 20)]
        self.assertEqual(traded, sorted(day.date() for day in predictions["datetime"].unique()))
        importance = pd.read_parquet(run_directory / "feature_importance.parquet")
        self.assertEqual(set(labels), set(importance["window"]))
        recorders = R.list_recorders(experiment_name=runner.experiment_name)
        names = sorted(recorder.info["name"] for recorder in recorders.values())
        self.assertEqual([ENSEMBLE_RECORDER, "year=2021-01", "year=2021-07"], names)


def _next_trading_day(calendar: list, value: date) -> date:  # type: ignore[type-arg]
    return min(day for day in calendar if day >= value)


if __name__ == "__main__":
    unittest.main()
