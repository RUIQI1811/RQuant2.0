from __future__ import annotations

import importlib.util
import os
import tempfile
import unittest
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd

from rquant.integrations import rdagent_t0_eval as t0

HAS_LIGHTGBM = importlib.util.find_spec("lightgbm") is not None
HAS_TABLES = importlib.util.find_spec("tables") is not None
HAS_YAML = importlib.util.find_spec("yaml") is not None


class SlotTests(unittest.TestCase):
    def test_slots_map_to_bar_end_times_and_back(self) -> None:
        slots = np.array([0, 15, 120, 121, 125, 210, 240])
        stamps = pd.Timestamp("2020-01-02") + t0.slot_offset(slots)
        self.assertEqual(
            ["09:30", "09:45", "11:30", "13:01", "13:05", "14:30", "15:00"], [f"{s:%H:%M}" for s in stamps]
        )
        self.assertEqual(slots.tolist(), t0.offset_slot(stamps).tolist())
        self.assertEqual([-1], t0.offset_slot([pd.Timestamp("2020-01-02 12:00")]).tolist())

    def test_round_trip_costs_follow_the_five_yuan_minimum(self) -> None:
        # 4,000 yuan: 5 yuan is 12.5 bp per order, plus 5 bp stamp tax; 20,000 yuan: 2.5 bp per order.
        self.assertAlmostEqual(0.0030, t0.trip_cost(4_000))
        self.assertAlmostEqual(0.0010, t0.trip_cost(20_000))
        # Large positions pay the 0.01% rate.
        self.assertAlmostEqual(0.0007, t0.trip_cost(1_000_000))


class AlignTests(unittest.TestCase):
    def test_latest_value_of_the_same_day_and_midnight_values_before_the_open(self) -> None:
        day1, day2 = pd.Timestamp("2020-01-02"), pd.Timestamp("2020-01-03")
        index = pd.MultiIndex.from_tuples(
            [
                (day1 + pd.Timedelta("09:45:00"), "A"),
                (day1 + pd.Timedelta("10:15:00"), "A"),
                (day2, "A"),  # known before day 2's open
                (day1 + pd.Timedelta("09:45:00"), "B"),
            ],
            names=["datetime", "instrument"],
        )
        factors = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0], "y": [10.0, np.nan, np.nan, 40.0]}, index=index)
        stamps = [
            day1 + pd.Timedelta("09:40:00"),  # before any value of the day
            day1 + pd.Timedelta("10:00:00"),
            day1 + pd.Timedelta("10:15:00"),
            day1 + pd.Timedelta("14:30:00"),
            day2 + pd.Timedelta("09:45:00"),
            day2 + pd.Timedelta("09:45:00"),  # B has nothing on day 2: yesterday's value is not carried over
        ]
        aligned = t0.align_to_grid(factors, stamps, ["A", "A", "A", "A", "A", "B"])
        np.testing.assert_array_equal([np.nan, 1.0, 2.0, 2.0, 3.0, np.nan], aligned["x"].to_numpy())
        # y skips its missing rows: 10:15 falls back to the 09:45 value.
        np.testing.assert_array_equal([np.nan, 10.0, 10.0, 10.0, np.nan, np.nan], aligned["y"].to_numpy())

    def test_rejects_a_frame_without_the_index(self) -> None:
        with self.assertRaises(ValueError):
            t0.align_to_grid(pd.DataFrame({"x": [1.0]}), [pd.Timestamp("2020-01-02")], ["A"])


def _rows(days: pd.DatetimeIndex, instruments: int, rng: np.random.Generator) -> pd.DataFrame:
    keys = pd.MultiIndex.from_product(
        [days, [f"SH600{i:03d}" for i in range(instruments)], t0.DECISION_SLOTS],
        names=["datetime", "instrument", "slot"],
    ).to_frame(index=False)
    keys["slot"] = keys["slot"].astype(np.int16)
    keys["noise"] = rng.normal(size=len(keys)).astype(np.float32)
    return keys


class MetricTests(unittest.TestCase):
    def test_perfect_forecast_trades_the_first_large_signal_of_each_stock_day(self) -> None:
        rng = np.random.default_rng(0)
        frame = _rows(pd.bdate_range("2020-01-02", periods=5), 20, rng)
        frame["label"] = rng.normal(scale=0.004, size=len(frame))
        frame["forecast"] = frame["label"]
        metrics = t0.trade_metrics(frame)
        self.assertAlmostEqual(1.0, metrics["IC"], places=6)
        self.assertAlmostEqual(1.0, metrics["pooled_IC"], places=6)
        # The first |label| > 25 bp of each stock-day: almost every stock-day trades, each trip earns |label|.
        self.assertGreater(metrics["trips_pct_c25"], 99.0)
        self.assertGreater(metrics["edge_bp_c25"], 25.0)
        self.assertGreater(metrics["edge_bp_c60"], metrics["edge_bp_c25"])
        first = (
            frame[frame["forecast"].abs() > 0.0025]
            .sort_values(["datetime", "instrument", "slot"])
            .drop_duplicates(["datetime", "instrument"])
        )
        expected = 100 * 242 * (first["label"].abs() - t0.trip_cost(20_000)).sum() / 100
        self.assertAlmostEqual(expected, metrics["annual_net_pct_20k_c25"], places=4)

    def test_annual_net_is_never_below_not_trading(self) -> None:
        rng = np.random.default_rng(1)
        frame = _rows(pd.bdate_range("2020-01-02", periods=3), 20, rng)
        frame["label"] = rng.normal(scale=0.004, size=len(frame))
        frame["forecast"] = -frame["label"]
        metrics = t0.trade_metrics(frame)
        self.assertLess(metrics["IC"], -0.99)
        self.assertLess(metrics["annual_net_pct_4k_c25"], 0.0)
        self.assertEqual(0.0, metrics["annual_net_pct_4k"])


@unittest.skipUnless(HAS_LIGHTGBM, "lightgbm is required")
class EvaluateTests(unittest.TestCase):
    def test_a_factor_that_carries_the_label_raises_ic_and_net_return(self) -> None:
        rng = np.random.default_rng(2)
        days = pd.DatetimeIndex(
            [day for year in range(2017, 2022) for day in pd.bdate_range(f"{year}-03-01", periods=12)]
        )
        base = _rows(days, 30, rng)
        signal = rng.normal(scale=0.006, size=len(base))
        base["label"] = (signal + rng.normal(scale=0.003, size=len(base))).astype(np.float32)
        stamps = t0.decision_stamps(base)
        factors = pd.DataFrame(
            {"signal": signal},
            index=pd.MultiIndex.from_arrays([stamps, base["instrument"]], names=["datetime", "instrument"]),
        )
        plain, _ = t0.evaluate(base, None, threads=2)
        rich, log = t0.evaluate(base, factors, threads=2)
        self.assertEqual("0", rich.name)
        for name in t0.PROMPT_METRICS:
            self.assertIn(name, rich.index)
        self.assertLess(abs(plain["IC"]), 0.1)
        self.assertGreater(rich["IC"], 0.8)
        self.assertGreater(rich["annual_net_pct_20k"], plain["annual_net_pct_20k"])
        self.assertIn("New factor signal: coverage 100.0%", log)


LEAK_FREE = """\
import pandas as pd
bars = pd.read_hdf("minute_bars.h5", key="data")
day = bars.index.get_level_values("datetime").normalize()
instrument = bars.index.get_level_values("instrument")
close = bars["$close"]
r = close / close.groupby([day, instrument]).shift(1) - 1
r.to_frame("r1").to_hdf("result.h5", key="data")
"""
# The next bar of the same day: fine for a daily factor, a leak for an intraday one.
NEXT_BAR = LEAK_FREE.replace("shift(1)", "shift(-1)")
# Today's daily close, which is only known after the close.
SAME_DAY_CLOSE = """\
import pandas as pd
bars = pd.read_hdf("minute_bars.h5", key="data")
daily = pd.read_hdf("daily_pv.h5", key="data")["$close"]
day = bars.index.get_level_values("datetime").normalize()
instrument = bars.index.get_level_values("instrument")
today = daily.reindex(pd.MultiIndex.from_arrays([day, instrument])).to_numpy()
(bars["$close"] / today).to_frame("vs_close").to_hdf("result.h5", key="data")
"""
PREVIOUS_CLOSE = SAME_DAY_CLOSE.replace(
    'daily = pd.read_hdf("daily_pv.h5", key="data")["$close"]',
    'daily = pd.read_hdf("daily_pv.h5", key="data")["$close"].groupby(level="instrument").shift(1)',
)


@unittest.skipUnless(HAS_TABLES, "PyTables is required")
class IntradayLeakTests(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(3)
        self.temporary = tempfile.TemporaryDirectory()
        self.data = Path(self.temporary.name)
        days = pd.bdate_range("2021-01-04", periods=48)
        instruments = [f"SH6000{i:02d}" for i in range(10)]
        index = pd.MultiIndex.from_product([days, instruments], names=["datetime", "instrument"])
        pd.DataFrame({"$close": rng.lognormal(size=len(index))}, index=index).to_hdf(
            self.data / "daily_pv.h5", key="data"
        )
        ends = pd.to_timedelta([f"{m // 60:02d}:{m % 60:02d}:00" for m in range(9 * 60 + 35, 11 * 60 + 31, 5)])
        stamps = [day + end for day in days for end in ends]
        bar_index = pd.MultiIndex.from_product([stamps, instruments], names=["datetime", "instrument"])
        pd.DataFrame({"$close": rng.lognormal(size=len(bar_index))}, index=bar_index).to_hdf(
            self.data / "minute_bars.h5", key="data"
        )

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_cut_inside_a_day_finds_later_bars_and_the_days_own_close(self) -> None:
        from rquant.integrations.rdagent_novelty import future_leak_check

        self.assertEqual((True, None), future_leak_check(LEAK_FREE, self.data, intraday_cut="11:00"))
        self.assertEqual((True, None), future_leak_check(PREVIOUS_CLOSE, self.data, intraday_cut="11:00"))
        for code in (NEXT_BAR, SAME_DAY_CLOSE):
            checked, reason = future_leak_check(code, self.data, intraday_cut="11:00")
            self.assertTrue(checked)
            self.assertIn("up to 11:00", reason)
        # The daily rule alone cannot see a read of the next bar inside a day.
        self.assertEqual((True, None), future_leak_check(NEXT_BAR, self.data))

    def test_screen_uses_the_intraday_cut_and_can_keep_pool_wide_values(self) -> None:
        from rquant.integrations.rdagent_novelty import screen_new_factors

        days = pd.bdate_range("2021-01-04", periods=20)
        index = pd.MultiIndex.from_product(
            [days, [f"SH6000{i:02d}" for i in range(40)]], names=["datetime", "instrument"]
        )
        rng = np.random.default_rng(5)
        new = pd.DataFrame({"a": rng.normal(size=len(index)), "b": rng.normal(size=len(index))}, index=index)
        new["flat"] = np.repeat(rng.normal(size=len(days)), 40)
        codes = {"a": LEAK_FREE, "b": NEXT_BAR, "flat": LEAK_FREE}
        settings = {
            "RQUANT_LEAK_DATA": str(self.data),
            "RQUANT_LEAK_INTRADAY_CUT": "11:00",
            "RQUANT_ALLOW_FLAT": "1",
        }
        previous = {key: os.environ.get(key) for key in settings}
        os.environ.update(settings)
        try:
            kept, rejected = screen_new_factors(new, None, None, codes=codes)
        finally:
            for key, value in previous.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
        self.assertEqual(["a", "flat"], list(kept.columns))
        self.assertEqual(1, len(rejected))
        self.assertTrue(rejected[0].startswith("b: it reads future data"))


class ExportHelperTests(unittest.TestCase):
    def test_needed_days_cover_the_warmup_before_pool_days(self) -> None:
        from rquant.integrations.rdagent_t0 import needed_days

        calendar = pd.bdate_range("2020-01-01", periods=10)
        pool = pd.DataFrame({"datetime": [calendar[5], calendar[6]], "instrument": ["A", "A"]})
        needed = needed_days(pool, calendar, warmup=2)
        self.assertEqual([False, False, False, True, True, True, True, False, False, False], needed["A"].tolist())

    def test_reference_rows_are_stamped_at_decision_minutes(self) -> None:
        from rquant.integrations.rdagent_t0 import reference_rows
        from rquant.workflow.t0_model import FEATURES

        rng = np.random.default_rng(4)
        base = _rows(pd.bdate_range("2020-01-02", periods=10), 3, rng)
        for name in FEATURES:
            base[name] = rng.normal(size=len(base)).astype(np.float32)
        reference = reference_rows(base, days=5)
        stamps = reference.index.get_level_values("datetime")
        self.assertEqual(5, stamps.normalize().nunique())
        self.assertEqual({"09:45", "14:30"}, {f"{stamps.min():%H:%M}", f"{stamps.max():%H:%M}"})
        self.assertEqual([f"t0.{name}" for name in FEATURES], list(reference.columns))


ORIGINAL_PROMPTS = """\
hypothesis_and_feedback: |-
  Backtest Result: {{ experiment.result.loc[["IC", "1day.excess_return_without_cost.annualized_return", \
"1day.excess_return_without_cost.max_drawdown"]] }}
last_hypothesis_and_feedback: |-
  Backtest Result: {{ experiment.result.loc[["IC", "1day.excess_return_without_cost.annualized_return", \
"1day.excess_return_without_cost.max_drawdown"]] }}
sota_hypothesis_and_feedback: |-
  Backtest Result: {{ experiment.result.loc[["IC", "1day.excess_return_without_cost.annualized_return", \
"1day.excess_return_without_cost.max_drawdown"]] }}
factor_feedback_generation:
  system: |-
    When judging the results:
      1. Any small improvement should be considered for inclusion as SOTA (set `Replace Best Result` as yes).
      2. If the new factor(s) shows an improvement in the annualized return, recommend it to replace the current best \
result.
      3. Minor variations in other metrics are acceptable as long as the annualized return improves.
  user: |-
    Target hypothesis: {{ hypothesis_text }}
"""


@unittest.skipUnless(HAS_YAML, "PyYAML is required")
class SetupTests(unittest.TestCase):
    def test_prompt_overrides_show_and_judge_the_t0_metrics(self) -> None:
        import yaml

        from rquant.integrations.rdagent_t0_setup import write_templates

        with tempfile.TemporaryDirectory() as temporary:
            package = Path(temporary) / "rdagent"
            (package / "scenarios" / "qlib").mkdir(parents=True)
            (package / "scenarios" / "qlib" / "prompts.yaml").write_text(ORIGINAL_PROMPTS, encoding="utf-8")
            written = write_templates(package, Path(temporary) / "tpl", "- r5: return", t0.PROMPT_METRICS)
            prompts = yaml.safe_load(written[0].read_text(encoding="utf-8"))
            experiment = yaml.safe_load(written[1].read_text(encoding="utf-8"))
        expected = '"annual_net_pct_20k", "annual_net_pct_4k", "IC", "edge_bp_c40"'
        self.assertIn(expected, prompts["hypothesis_and_feedback"])
        self.assertIn("annual_net_pct_20k", prompts["factor_feedback_generation"]["system"])
        self.assertNotIn("annualized return improves", prompts["factor_feedback_generation"]["system"])
        self.assertEqual("Target hypothesis: {{ hypothesis_text }}", prompts["factor_feedback_generation"]["user"])
        self.assertIn("- r5: return", experiment["qlib_factor_simulator"])
        self.assertIn("{{ train_start }}", experiment["qlib_factor_experiment_setting"])
        self.assertIn("{% if runtime_environment is not none %}", experiment["qlib_factor_background"])

    def test_prompt_overrides_fail_on_an_unknown_release(self) -> None:
        from rquant.integrations.rdagent_t0_setup import write_templates

        with tempfile.TemporaryDirectory() as temporary:
            package = Path(temporary) / "rdagent"
            (package / "scenarios" / "qlib").mkdir(parents=True)
            text = ORIGINAL_PROMPTS.replace("1day.excess_return_without_cost.max_drawdown", "MDD")
            (package / "scenarios" / "qlib" / "prompts.yaml").write_text(text, encoding="utf-8")
            with self.assertRaises(ValueError):
                write_templates(package, Path(temporary) / "tpl", "", t0.PROMPT_METRICS)

    def test_env_keeps_keys_and_points_rdagent_at_the_t0_runner(self) -> None:
        from rquant.integrations.rdagent_t0_setup import env_text, key_lines

        with tempfile.TemporaryDirectory() as temporary:
            daily = Path(temporary) / "daily.env"
            daily.write_text("CHAT_MODEL=deepseek/deepseek-v4-pro\r\nDEEPSEEK_API_KEY=sk-1\r\nOTHER=1\r\n")
            keys = key_lines(Path(temporary) / "missing.env", daily)
            self.assertEqual(["CHAT_MODEL=deepseek/deepseek-v4-pro", "DEEPSEEK_API_KEY=sk-1"], keys)
            text = env_text("CHAT_MODEL=x\nDEEPSEEK_API_KEY=\nQLIB_FACTOR_TEST_END=2021-12-31\n", keys,
                            PurePosixPath("/w"), 8, "11:00")
        lines = text.splitlines()
        self.assertEqual(1, sum(line.startswith("DEEPSEEK_API_KEY=") for line in lines))
        self.assertIn("DEEPSEEK_API_KEY=sk-1", lines)
        self.assertIn("QLIB_FACTOR_RUNNER=rquant_t0_rdagent.T0FactorRunner", lines)
        self.assertIn("APP_TPL=/w/tpl", lines)
        self.assertIn("RQUANT_LEAK_INTRADAY_CUT=11:00", lines)
        self.assertIn("QLIB_FACTOR_TEST_END=2021-12-31", lines)


if __name__ == "__main__":
    unittest.main()
