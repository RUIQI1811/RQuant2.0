from __future__ import annotations

import importlib.util
import json
import os
import tempfile
import unittest
from datetime import date
from pathlib import Path

from rquant.integrations.rdagent import (
    PV_FIELDS,
    MiningWindow,
    RDAgentExporter,
    default_mining_window,
    env_template,
    minute_mining_window,
)
from rquant.integrations.rdagent_setup import (
    COMBINED_LOADER_END,
    DEDUPLICATION_ORIGINAL,
    EMBEDDING_ORIGINAL,
    FEEDBACK_DECISION_ORIGINAL,
    FEEDBACK_METRICS_ORIGINAL,
    ORIGINAL_LGB,
    PROMPT_JUDGING_ORIGINAL,
    PROMPT_RESULT_ORIGINAL,
    SOTA_FACTORS_ORIGINAL,
    SOTA_FACTORS_SCREENED,
    YEARLY_IC_ORIGINAL,
    check_decision,
    check_qlib,
    convert_data,
    label_expression,
    patch_embedding_batches,
    patch_factor_runner,
    patch_ic_decision,
    patch_template_text,
    patch_templates,
    static_baseline,
    write_env,
)

HAS_QLIB = all(importlib.util.find_spec(name) is not None for name in ("pandas", "pyarrow", "qlib"))
HAS_TABLES = HAS_QLIB and importlib.util.find_spec("tables") is not None

# The lines of RD-Agent 1.0.0's factor templates that the setup script rewrites.
TEMPLATE_EXCERPT = """\
market: &market csi300
                        label:
                            - ["Ref($close, -2)/Ref($close, -1) - 1"]
                            - ["LABEL0"]
        exchange_kwargs:
            limit_threshold: 0.095
            deal_price: close
            open_cost: 0.0005
            close_cost: 0.0015
            min_cost: 5
            num_threads: 20
"""

# RD-Agent 1.0.0's data loader block of conf_combined_factors.yaml (note the space after "label:").
LOADER_EXCERPT = """\
        class: NestedDataLoader
        kwargs:
            dataloader_l:
                - class: qlib.contrib.data.loader.Alpha158DL
                  kwargs:
                    config:
                        label: \n\
                            - ["Ref($open, -11)/Ref($open, -1) - 1"]
                            - ["LABEL0"]
                        feature:
                            - {{ feature_expressions }}
                            - {{ feature_names }}
                - class: qlib.data.dataset.loader.StaticDataLoader
                  kwargs:
                    config: "combined_factors_df.parquet"
"""


class MiningWindowTests(unittest.TestCase):
    def test_default_window_tests_last_three_years_and_validates_two(self) -> None:
        window = default_mining_window(date(2010, 1, 1), date(2021, 12, 31))
        self.assertEqual(
            MiningWindow(
                train_start=date(2010, 1, 1),
                train_end=date(2016, 12, 31),
                valid_start=date(2017, 1, 1),
                valid_end=date(2018, 12, 31),
                test_start=date(2019, 1, 1),
                test_end=date(2021, 12, 31),
            ),
            window,
        )
        self.assertEqual("2021-12-31", window.env()["QLIB_FACTOR_TEST_END"])

    def test_default_window_needs_three_training_years(self) -> None:
        with self.assertRaises(ValueError):
            default_mining_window(date(2010, 1, 1), date(2016, 12, 31))

    def test_segments_must_increase(self) -> None:
        with self.assertRaises(ValueError):
            MiningWindow(*(date(2020, 1, day) for day in (1, 2, 3, 3, 4, 5)))

    def test_minute_window_trains_from_2016_and_tests_two_years(self) -> None:
        self.assertEqual(
            MiningWindow(
                train_start=date(2016, 10, 1),
                train_end=date(2018, 12, 31),
                valid_start=date(2019, 1, 1),
                valid_end=date(2019, 12, 31),
                test_start=date(2020, 1, 1),
                test_end=date(2021, 12, 31),
            ),
            minute_mining_window(date(2021, 12, 31)),
        )

    def test_env_template_has_split_and_blank_keys(self) -> None:
        text = env_template(default_mining_window(date(2010, 1, 1), date(2021, 12, 31)))
        lines = text.splitlines()
        self.assertIn("QLIB_FACTOR_TEST_START=2019-01-01", lines)
        self.assertIn("MODEL_CoSTEER_ENV_TYPE=conda", lines)
        self.assertIn("MLFLOW_ALLOW_FILE_STORE=true", lines)
        self.assertIn("CHAT_MODEL=deepseek/deepseek-v4-pro", lines)
        self.assertIn("DEEPSEEK_API_KEY=", lines)
        self.assertIn("EMBEDDING_MODEL=dashscope/text-embedding-v4", lines)
        self.assertIn("DASHSCOPE_API_KEY=", lines)
        self.assertIn("# EMBEDDING_MODEL=litellm_proxy/BAAI/bge-m3", lines)
        self.assertIn("EMBEDDING_MAX_STR_NUM=10", lines)
        self.assertIn("RQUANT_STANDALONE_IC=1", lines)
        self.assertNotIn("RQUANT_RANKIC_RULE=1", lines)


class TemplatePatchTests(unittest.TestCase):
    def test_patch_switches_to_next_open_conventions(self) -> None:
        patched = patch_template_text(TEMPLATE_EXCERPT, threads=4)
        self.assertIn('["Ref($open, -2)/Ref($open, -1) - 1"]', patched)
        ten_day = patch_template_text(TEMPLATE_EXCERPT, threads=4, label_days=10)
        self.assertIn('["Ref($open, -11)/Ref($open, -1) - 1"]', ten_day)
        self.assertIn("deal_price: open", patched)
        self.assertIn("open_cost: 0.0003", patched)
        self.assertIn("close_cost: 0.0013", patched)
        self.assertIn("            num_threads: 4\n", patched)
        self.assertNotIn("$close", patched)
        self.assertIn("market: &market csi300\n", patched)
        self.assertEqual(patched, patch_template_text(patched, threads=4))

    def test_patch_matches_walk_forward_lightgbm_and_normalizes_both_backtests(self) -> None:
        combined = TEMPLATE_EXCERPT + '                    config: "' + COMBINED_LOADER_END + ORIGINAL_LGB
        patched = patch_template_text(combined, threads=4)
        self.assertIn("learning_rate: 0.0421\n", patched)
        self.assertIn("early_stopping_rounds: 50\n", patched)
        self.assertIn("seed: 42\n", patched)
        self.assertNotIn("learning_rate: 0.2\n", patched)
        self.assertEqual(1, patched.count("    infer_processors:\n        - class: RobustZScoreNorm"))
        self.assertEqual(patched, patch_template_text(patched, threads=4))
        # A template that already normalizes (the baseline) gets no second block.
        baseline = TEMPLATE_EXCERPT + "    infer_processors:\n" + '    config: "' + COMBINED_LOADER_END
        self.assertEqual(1, patch_template_text(baseline, threads=4).count("infer_processors:"))

    def test_patch_points_the_backtest_at_the_bundle_universe(self) -> None:
        patched = patch_template_text(TEMPLATE_EXCERPT, threads=16, market="main")
        self.assertIn("market: &market main\n", patched)
        self.assertNotIn("csi300", patched)

    # Break caught: dropping only the feature lines, which makes Alpha158DL fall back to its own default features.
    def test_static_baseline_replaces_alpha158_with_a_label_loader_and_the_stored_set(self) -> None:
        path = "/home/u/work/git_ignore_folder/rquant_baseline_factors.parquet"
        patched = static_baseline(LOADER_EXCERPT, path)
        self.assertNotIn("Alpha158DL", patched)
        self.assertNotIn("feature_expressions", patched)
        expected = (
            "                - class: qlib.data.dataset.loader.QlibDataLoader\n"
            "                  kwargs:\n"
            "                    config:\n"
            "                        label: \n"
            '                            - ["Ref($open, -11)/Ref($open, -1) - 1"]\n'
            '                            - ["LABEL0"]\n'
            "                - class: qlib.data.dataset.loader.StaticDataLoader\n"
            "                  kwargs:\n"
            f'                    config: "{path}"\n'
            "                - class: qlib.data.dataset.loader.StaticDataLoader\n"
        )
        self.assertIn(expected, patched)
        self.assertIn('config: "combined_factors_df.parquet"', patched)
        self.assertEqual(patched, static_baseline(patched, path))
        with self.assertRaises(ValueError):
            static_baseline(LOADER_EXCERPT.replace("feature:", "features:"), path)

    def test_patch_rejects_unrecognized_template(self) -> None:
        with self.assertRaises(ValueError):
            patch_template_text(TEMPLATE_EXCERPT.replace("deal_price: close", "deal_price: vwap"), threads=4)

    def test_rerun_patches_from_pristine_backup(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name in ("conf_baseline.yaml", "conf_combined_factors.yaml", "conf_combined_factors_sota_model.yaml"):
                (root / name).write_text(TEMPLATE_EXCERPT, encoding="utf-8")
            patch_templates(root, threads=4)
            patch_templates(root, threads=8)
            text = (root / "conf_baseline.yaml").read_text(encoding="utf-8")
            self.assertIn("num_threads: 8", text)
            self.assertEqual(TEMPLATE_EXCERPT, (root / "conf_baseline.yaml.orig").read_text(encoding="utf-8"))


class EmbeddingPatchTests(unittest.TestCase):
    def test_embedding_requests_are_batched_and_patch_is_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            backend = Path(temporary) / "litellm.py"
            original = "def _create_embedding_inner_function(self, input_content_list):\n" + EMBEDDING_ORIGINAL
            backend.write_text(original, encoding="utf-8")
            patch_embedding_batches(backend)
            patch_embedding_batches(backend)
            text = backend.read_text(encoding="utf-8")
            self.assertEqual(1, text.count("for start in range(0, len(input_content_list), step):"))
            self.assertIn("input=input_content_list[start : start + step],", text)
            self.assertEqual(original, (Path(temporary) / "litellm.py.orig").read_text(encoding="utf-8"))

    def test_unrecognized_backend_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            backend = Path(temporary) / "litellm.py"
            backend.write_text("def something_else():\n    pass\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                patch_embedding_batches(backend)


class FactorRunnerPatchTests(unittest.TestCase):
    def test_runner_calls_the_novelty_screen_and_keeps_missing_values(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            runner = Path(temporary) / "factor_runner.py"
            head = "def develop(self, exp):\n            if True:\n"
            original = head + SOTA_FACTORS_ORIGINAL + DEDUPLICATION_ORIGINAL
            runner.write_text(original, encoding="utf-8")
            source = Path(temporary) / "rdagent_novelty.py"
            source.write_text("def screen_new_factors(new, accepted=None):\n    return new, []\n", encoding="utf-8")
            patch_factor_runner(runner, source)
            patch_factor_runner(runner, source)
            text = runner.read_text(encoding="utf-8")
            self.assertEqual(1, text.count("screen_new_factors(new_factors, SOTA_factor, codes=codes)"))
            self.assertNotIn(".dropna()", text)
            compile(text, "factor_runner.py", "exec")
            self.assertEqual(source.read_text(encoding="utf-8"), (Path(temporary) / "rquant_novelty.py").read_text())

    @unittest.skipUnless(HAS_QLIB, "pandas is not installed")
    def test_factors_rejected_in_an_accepted_round_do_not_count_as_accepted(self) -> None:
        import textwrap
        from types import SimpleNamespace

        import pandas as pd

        first = SimpleNamespace(sub_tasks=["a", "b"], columns=["a", "b"], rquant_rejected_columns=["b"])
        second = SimpleNamespace(sub_tasks=["c"], columns=["c"])  # From the cache: nothing recorded.
        scope = {
            "pd": pd,
            "process_factor_data": lambda exp: pd.DataFrame(1.0, index=[0, 1], columns=exp.columns),
            "sota_factor_experiments_list": [SimpleNamespace(sub_tasks=[]), first, second],
        }
        exec(textwrap.dedent(SOTA_FACTORS_SCREENED), scope)
        self.assertEqual(["a", "c"], list(scope["SOTA_factor"].columns))

    def test_label_runs_open_to_open_over_the_horizon(self) -> None:
        self.assertEqual('["Ref($open, -11)/Ref($open, -1) - 1"]', label_expression(10))
        self.assertEqual('["Ref($open, -2)/Ref($open, -1) - 1"]', label_expression(1))
        self.assertIn(label_expression(5), patch_template_text(TEMPLATE_EXCERPT, threads=4, label_days=5))


class DecisionRuleTests(unittest.TestCase):
    def test_patch_records_yearly_ic_and_hands_the_decision_to_the_rule(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            qlib_root = Path(temporary) / "qlib"
            experiment = qlib_root / "experiment"
            (experiment / "factor_template").mkdir(parents=True)
            (qlib_root / "developer").mkdir()
            reader = experiment / "factor_template" / "read_exp_res.py"
            feedback = qlib_root / "developer" / "feedback.py"
            prompts = qlib_root / "prompts.yaml"
            reader.write_text("if True:\n" + YEARLY_IC_ORIGINAL + "    metrics.to_csv(path)\n", encoding="utf-8")
            feedback.write_text(
                "def f():\n" + FEEDBACK_METRICS_ORIGINAL + "    if True:\n" + FEEDBACK_DECISION_ORIGINAL
                + "        return decision\n",
                encoding="utf-8",
            )
            prompts.write_text(
                "a: |\n" + PROMPT_RESULT_ORIGINAL + "b: |\n" + PROMPT_RESULT_ORIGINAL + "judging: |\n"
                + PROMPT_JUDGING_ORIGINAL,
                encoding="utf-8",
            )
            patch_ic_decision(experiment)
            patch_ic_decision(experiment)
            reader_text = reader.read_text(encoding="utf-8")
            self.assertEqual(1, reader_text.count('metrics[f"Rank IC {year}"] = float(value)'))
            feedback_text = feedback.read_text(encoding="utf-8")
            self.assertEqual(1, feedback_text.count("decision, rule = sota_decision(current_result, sota_result)"))
            # Only runs that set RQUANT_RANKIC_RULE=1 use the rule; other runs in the environment keep the LLM's call.
            self.assertIn('if os.environ.get("RQUANT_RANKIC_RULE") == "1":', feedback_text)
            self.assertIn('startswith("Rank IC 20")', feedback_text)
            prompt_text = prompts.read_text(encoding="utf-8")
            self.assertNotIn("annualized return improves", prompt_text)
            self.assertEqual(2, prompt_text.count('"Rank IC", "1day.excess_return_with_cost.annualized_return"'))
            compile(reader_text, str(reader), "exec")
            compile(feedback_text, str(feedback), "exec")

    def test_rule_keeps_factors_only_when_every_year_improves_clearly(self) -> None:
        from rquant.integrations.rdagent_novelty import sota_decision

        sota = {"IC": 0.06, "Rank IC 2020": 0.060, "Rank IC 2021": 0.050}
        keep, rule = sota_decision({"Rank IC 2020": 0.063, "Rank IC 2021": 0.052}, sota)
        self.assertTrue(keep)
        self.assertIn("2020 0.0630 vs 0.0600 (+0.0030)", rule)
        self.assertIn("kept as the new SOTA", rule)
        # One year down, however large the other gain.
        self.assertFalse(sota_decision({"Rank IC 2020": 0.080, "Rank IC 2021": 0.049}, sota)[0])
        # Every year up, but by less than the margin (the calibration's noise moved the Rank IC by 0.0008).
        self.assertFalse(sota_decision({"Rank IC 2020": 0.0615, "Rank IC 2021": 0.0515}, sota)[0])
        self.assertFalse(sota_decision({"Rank IC 2020": 0.07, "Rank IC 2021": float("nan")}, sota)[0])
        self.assertFalse(sota_decision({"IC": 0.07}, sota)[0])
        self.assertFalse(sota_decision({"Rank IC 2020": 0.07}, None)[0])


@unittest.skipUnless(HAS_QLIB, "pandas is required")
class StandaloneICTests(unittest.TestCase):
    """The standalone gate: a factor's own IC and Rank IC against the next open-to-open return."""

    def setUp(self) -> None:
        import numpy as np
        import pandas as pd

        rng = np.random.default_rng(3)
        days = pd.bdate_range("2019-01-02", "2021-12-31")
        stocks = [f"SH{600000 + index}" for index in range(80)]
        index = pd.MultiIndex.from_product([days, stocks], names=["datetime", "instrument"])
        returns = rng.normal(0, 0.02, len(index))
        opens = pd.Series(np.exp(np.cumsum(returns.reshape(len(days), -1), axis=0)).ravel(), index=index)
        self.frame = pd.DataFrame({"$open": opens})
        from rquant.integrations.rdagent_novelty import label_from_opens

        self.label = label_from_opens(self.frame["$open"])
        future = self.label.reindex(index).to_numpy()
        self.good = pd.Series(np.where(np.isnan(future), 0.0, future) + rng.normal(0, 0.06, len(index)), index=index)
        self.noise = pd.Series(rng.normal(size=len(index)), index=index)

    def test_label_is_next_open_to_the_open_after(self) -> None:
        opens = self.frame["$open"].xs("SH600000", level="instrument")
        expected = opens.iloc[2] / opens.iloc[1] - 1.0
        self.assertAlmostEqual(expected, self.label.loc[(opens.index[0], "SH600000")])

    def test_only_rows_of_members_count(self) -> None:
        from rquant.integrations.rdagent_novelty import on_members

        with tempfile.TemporaryDirectory() as temporary:
            members = Path(temporary) / "main.txt"
            members.write_text(
                "SH600000\t2019-02-01\t2019-02-28\nSH600000\t2020-01-02\t2020-01-03\nSH600999\t2019-01-02\t2021-12-31\n",
                encoding="utf-8",
            )
            kept = on_members(self.label, members)
        self.assertEqual({"SH600000"}, set(kept.index.get_level_values("instrument")))
        days = kept.index.get_level_values("datetime")
        expected = len(self.pd_range("2019-02-01", "2019-02-28")) + 2
        self.assertEqual(expected, len(days))
        self.assertEqual("2019-02-01", f"{days.min():%Y-%m-%d}")
        self.assertEqual("2020-01-03", f"{days.max():%Y-%m-%d}")

    @staticmethod
    def pd_range(start: str, end: str):
        import pandas as pd

        return pd.bdate_range(start, end)

    def test_gate_keeps_a_predictive_factor_and_rejects_noise(self) -> None:
        from rquant.integrations.rdagent_novelty import standalone_failure, standalone_ic

        good = standalone_ic(self.good, self.label)
        self.assertGreater(good["rank_ic"], 0.1)
        self.assertEqual({2019, 2020, 2021}, set(good["rank_ic_by_year"]))
        self.assertIsNone(standalone_failure(good))
        noise = standalone_ic(self.noise, self.label)
        self.assertIn("too weak", standalone_failure(noise))
        # A negative factor is as good as a positive one; the model can use either sign.
        self.assertIsNone(standalone_failure(standalone_ic(-self.good, self.label)))
        flipped = dict(good, rank_ic_by_year={2019: -0.05, 2020: 0.2, 2021: 0.2})
        self.assertIn("other sign in 2019", standalone_failure(flipped))

    def test_rejected_factors_are_logged_with_their_t(self) -> None:
        import json
        from unittest import mock

        import pandas as pd

        from rquant.integrations import rdagent_novelty as novelty

        with tempfile.TemporaryDirectory() as temporary:
            log = Path(temporary) / "log.jsonl"
            settings = {"RQUANT_STANDALONE_IC": "1", "RQUANT_IC_LOG": str(log), "RQUANT_LEAK_CHECK": "0"}
            with mock.patch.dict("os.environ", settings), \
                    mock.patch.object(novelty, "load_label", lambda: self.label), \
                    mock.patch.object(novelty, "load_reference", lambda: None):
                kept, _ = novelty.screen_new_factors(pd.DataFrame({"good": self.good, "noise": self.noise}))
            rows = {row["factor"]: row for row in map(json.loads, log.read_text(encoding="utf-8").splitlines())}
        self.assertEqual(["good"], list(kept.columns))
        self.assertTrue(rows["good"]["passes_screen"])
        self.assertGreater(rows["good"]["t"], 10)
        self.assertFalse(rows["noise"]["passes_screen"])
        self.assertLess(abs(rows["noise"]["t"]), 4)

    # Break caught: an .env kept from an older run applying another rule than the one the prompt describes.
    def test_env_must_turn_on_the_rule_of_the_decision(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            env = Path(temporary) / ".env"
            for text, active in (
                ("RQUANT_STANDALONE_IC=1\n", "standalone"),
                ("RQUANT_RANKIC_RULE=1\n", "rankic-gain"),
                ("RQUANT_RANKIC_RULE=1\nRQUANT_STANDALONE_IC=1\n", "standalone"),
                ("# RQUANT_STANDALONE_IC=1\n", None),
            ):
                env.write_text(text, encoding="utf-8")
                for decision in ("standalone", "rankic-gain"):
                    with self.subTest(text=text, decision=decision):
                        self.assertEqual(active == decision, check_decision(env, decision) is None)

    def test_one_year_of_seven_may_have_the_other_sign(self) -> None:
        from rquant.integrations.rdagent_novelty import standalone_failure

        years = dict.fromkeys(range(2015, 2022), 0.012)
        stats = {"days": 1700, "ic": -0.001, "rank_ic": 0.0101, "rank_ic_ir": 0.05, "rank_ic_by_year": years}
        # A weak IR or an IC of the other sign no longer rejects a factor.
        self.assertIsNone(standalone_failure(stats))
        self.assertIsNone(standalone_failure(dict(stats, rank_ic_by_year=years | {2016: -0.01})))
        self.assertIn("2016, 2018", standalone_failure(dict(stats, rank_ic_by_year=years | {2016: -0.01, 2018: -0.01})))
        self.assertIn("too weak", standalone_failure(dict(stats, rank_ic=0.0099)))

    def test_a_year_with_few_days_has_no_say_in_the_sign_rule(self) -> None:
        from rquant.integrations.rdagent_novelty import standalone_ic

        late = self.good[self.good.index.get_level_values("datetime") >= "2019-11-15"]
        self.assertEqual({2020, 2021}, set(standalone_ic(late, self.label)["rank_ic_by_year"]))

    def test_decision_keeps_what_the_screen_passed(self) -> None:
        from rquant.integrations import rdagent_novelty

        rdagent_novelty.LAST_KEPT.clear()
        self.assertFalse(rdagent_novelty.standalone_decision({"IC": 0.05})[0])
        rdagent_novelty.LAST_KEPT["f"] = rdagent_novelty.standalone_ic(self.good, self.label)
        keep, rule = rdagent_novelty.standalone_decision({"IC": 0.05})
        self.assertTrue(keep)
        self.assertIn("f: IC", rule)
        rdagent_novelty.LAST_KEPT.clear()


@unittest.skipUnless(HAS_QLIB, "pandas is required")
class NoveltyScreenTests(unittest.TestCase):
    def setUp(self) -> None:
        import numpy as np
        import pandas as pd

        self.pd = pd
        rng = np.random.default_rng(0)
        dates = pd.bdate_range("2020-01-01", periods=30)
        instruments = [f"SH6000{number:02d}" for number in range(40)]
        self.index = pd.MultiIndex.from_product([dates, instruments], names=["datetime", "instrument"])
        size = len(self.index)
        self.base = rng.normal(size=size)
        self.reference = pd.DataFrame({"qlib_alpha158.STD5": self.base}, index=self.index)
        sparse = rng.normal(size=size)
        sparse[: size // 2] = np.nan
        self.new = pd.DataFrame(
            {
                "near_copy": -self.base + rng.normal(scale=0.1, size=size),
                "fresh": rng.normal(size=size),
                "sparse": sparse,
            },
            index=self.index,
        )

    def test_rejects_copies_of_reference_factors_and_sparse_factors(self) -> None:
        from rquant.integrations.rdagent_novelty import screen_new_factors

        kept, rejected = screen_new_factors(self.new, None, self.reference)
        self.assertEqual(["fresh"], list(kept.columns))
        self.assertEqual(2, len(rejected))
        self.assertIn("qlib_alpha158.STD5", rejected[0])
        self.assertTrue(rejected[0].startswith("near_copy: rank correlation -0.9"))
        self.assertIn("50%", rejected[1])

    def test_rejects_market_wide_values_identities_and_look_ahead(self) -> None:
        import numpy as np

        from rquant.integrations.rdagent_novelty import screen_new_factors

        days = self.index.get_level_values("datetime")
        rng = np.random.default_rng(1)
        market = self.pd.Series(rng.normal(size=days.nunique()), index=days.unique())
        new = self.pd.DataFrame(
            {
                "market_skew": market.reindex(days).to_numpy(),
                "amount_ratio": 1.0 + rng.normal(scale=1e-7, size=len(self.index)),
                "future_ic": rng.normal(size=len(self.index)),
                "fresh": rng.normal(size=len(self.index)),
            },
            index=self.index,
        )
        codes = {"future_ic": "ret = df['$close'].shift(-5) / df['$close'] - 1\n", "fresh": "x.shift(1)\n"}
        kept, rejected = screen_new_factors(new, None, self.reference, codes=codes)
        self.assertEqual(["fresh"], list(kept.columns))
        self.assertTrue(rejected[0].startswith("market_skew: on a typical day only 2% of stocks"))
        self.assertTrue(rejected[1].startswith("amount_ratio: its values are practically identical"))
        self.assertIn("reads future rows ('shift(-')", rejected[2])

    def test_rejects_factors_that_fit_a_model(self) -> None:
        import numpy as np

        from rquant.integrations.rdagent_novelty import screen_new_factors

        rng = np.random.default_rng(2)
        new = self.pd.DataFrame(
            {name: rng.normal(size=len(self.index)) for name in ("ridge", "lstsq", "fresh")}, index=self.index
        )
        codes = {
            "ridge": "from sklearn.linear_model import Ridge\nmodel = Ridge().fit(x, y)\n",
            "lstsq": "beta = np.linalg.lstsq(x, y, rcond=None)[0]\n",
            "fresh": "x.rolling(20).cov(y) / y.rolling(20).var()\n",
        }
        kept, rejected = screen_new_factors(new, None, self.reference, codes=codes)
        self.assertEqual(["fresh"], list(kept.columns))
        self.assertEqual(2, len(rejected))
        self.assertTrue(all("fits a model" in reason for reason in rejected))

    def test_compares_with_accepted_factors_without_reference(self) -> None:
        from rquant.integrations.rdagent_novelty import screen_new_factors

        accepted = self.pd.DataFrame({"momentum_10d": self.base}, index=self.index)
        kept, rejected = screen_new_factors(self.new[["near_copy", "fresh"]], accepted, None)
        self.assertEqual(["fresh"], list(kept.columns))
        self.assertIn("accepted.momentum_10d", rejected[0])

    def test_rank_correlation_ignores_level_and_scale(self) -> None:
        from rquant.integrations.rdagent_novelty import rank_correlation

        left = self.pd.DataFrame({"a": self.base}, index=self.index)
        right = self.pd.DataFrame({"b": self.base**3 * 10 + 5}, index=self.index)
        self.assertAlmostEqual(1.0, float(rank_correlation(left, right).loc["a", "b"]), places=6)


LEAK_FREE_CODE = """\
import pandas as pd
df = pd.read_hdf("daily_pv.h5", key="data")
ret = df.groupby(level="instrument")["$close"].pct_change()
factor = ret.groupby(level="instrument").rolling(5).mean().droplevel(0).sort_index()
factor.to_frame("past_mean").to_hdf("result.h5", key="data")
"""
# A day's next-day return: reads one row ahead.
SHIFT_LEAK_CODE = LEAK_FREE_CODE.replace(
    'pct_change()', 'pct_change().groupby(level="instrument").shift(-1)'
)
# Standardised with the whole sample's mean and spread: every value depends on the last days.
SAMPLE_LEAK_CODE = """\
import pandas as pd
df = pd.read_hdf("daily_pv.h5", key="data")
x = df["$close"] / df.groupby(level="instrument")["$close"].transform("mean")
x.to_frame("whole_sample").to_hdf("result.h5", key="data")
"""
# Intraday bars: the next bar's return inside the same day is known at the close, so it is not a leak.
INTRADAY_CODE = """\
import pandas as pd
bars = pd.read_hdf("intraday_bars.h5", key="data")
day = bars.index.get_level_values("datetime").normalize()
instrument = bars.index.get_level_values("instrument")
nxt = bars["$close"].groupby([day, instrument]).shift(-1) / bars["$close"] - 1
daily = nxt.groupby([day, instrument]).mean()
daily.index = daily.index.set_names(["datetime", "instrument"])
daily.to_frame("intraday").to_hdf("result.h5", key="data")
"""


@unittest.skipUnless(HAS_TABLES, "pandas and PyTables are required")
class FutureLeakTests(unittest.TestCase):
    def setUp(self) -> None:
        import numpy as np
        import pandas as pd

        self.temporary = tempfile.TemporaryDirectory()
        self.data = Path(self.temporary.name) / "debug"
        self.data.mkdir()
        rng = np.random.default_rng(3)
        dates = pd.bdate_range("2021-01-04", periods=80)
        instruments = [f"SH6000{number:02d}" for number in range(30)]
        index = pd.MultiIndex.from_product([dates, instruments], names=["datetime", "instrument"])
        close = np.exp(rng.normal(scale=0.02, size=(len(dates), len(instruments))).cumsum(axis=0)).reshape(-1)
        pd.DataFrame({"$close": close}, index=index).to_hdf(self.data / "daily_pv.h5", key="data")
        stamps = [day + pd.Timedelta(hours=hour) for day in dates for hour in (10, 11, 14, 15)]
        bar_index = pd.MultiIndex.from_product([stamps, instruments], names=["datetime", "instrument"])
        bars = pd.DataFrame({"$close": rng.lognormal(size=len(bar_index))}, index=bar_index)
        bars.to_hdf(self.data / "intraday_bars.h5", key="data")

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_rerun_without_the_last_days_finds_reads_of_future_rows(self) -> None:
        from rquant.integrations.rdagent_novelty import future_leak_check

        self.assertEqual((True, None), future_leak_check(LEAK_FREE_CODE, self.data))
        self.assertEqual((True, None), future_leak_check(INTRADAY_CODE, self.data))
        checked, reason = future_leak_check(SHIFT_LEAK_CODE, self.data)
        self.assertTrue(checked)
        self.assertIn("reads future rows: removing the data after", reason)
        checked, reason = future_leak_check(SAMPLE_LEAK_CODE, self.data)
        self.assertTrue(checked)
        self.assertIn("changed 100.00% of its earlier values", reason)
        self.assertEqual((False, None), future_leak_check("raise SystemExit(1)\n", self.data))

    def test_screen_runs_the_check_and_falls_back_to_the_code(self) -> None:
        import numpy as np
        import pandas as pd

        from rquant.integrations.rdagent_novelty import screen_new_factors

        rng = np.random.default_rng(4)
        index = pd.MultiIndex.from_product(
            [pd.bdate_range("2021-01-04", periods=30), [f"SH6000{number:02d}" for number in range(40)]],
            names=["datetime", "instrument"],
        )
        new = pd.DataFrame(rng.normal(size=(len(index), 4)), index=index, columns=["a", "b", "c", "d"])
        codes = {
            "a": LEAK_FREE_CODE,
            "b": SHIFT_LEAK_CODE,
            "c": INTRADAY_CODE,
            # Fails to run, so the check falls back to reading the code.
            "d": "import nothing_here\nx.shift(-2)\n",
        }
        previous = os.environ.get("RQUANT_LEAK_DATA")
        os.environ["RQUANT_LEAK_DATA"] = str(self.data)
        try:
            kept, rejected = screen_new_factors(new, None, None, codes=codes)
        finally:
            if previous is None:
                os.environ.pop("RQUANT_LEAK_DATA")
            else:
                os.environ["RQUANT_LEAK_DATA"] = previous
        self.assertEqual(["a", "c"], list(kept.columns))
        self.assertTrue(rejected[0].startswith("b: it reads future rows: removing the data after"))
        self.assertTrue(rejected[1].startswith("d: its code reads future rows ('shift(-')"))


class CacheRetirementTests(unittest.TestCase):
    def test_cache_moves_aside_only_when_settings_change(self) -> None:
        from rquant.integrations.rdagent_setup import retire_stale_cache

        with tempfile.TemporaryDirectory() as temporary:
            workdir = Path(temporary)
            (workdir / "pickle_cache").mkdir()
            self.assertIsNotNone(retire_stale_cache(workdir, {"label": "10d"}))
            (workdir / "pickle_cache").mkdir()
            self.assertIsNone(retire_stale_cache(workdir, {"label": "10d"}))
            self.assertTrue((workdir / "pickle_cache").exists())
            moved = retire_stale_cache(workdir, {"label": "5d"})
            self.assertTrue(moved.name.startswith("pickle_cache.stale-"))
            self.assertFalse((workdir / "pickle_cache").exists())

    def test_first_setup_creates_the_working_directory(self) -> None:
        from rquant.integrations.rdagent_setup import SETUP_RECORD, retire_stale_cache

        with tempfile.TemporaryDirectory() as temporary:
            workdir = Path(temporary) / "rdagent-work"
            self.assertIsNone(retire_stale_cache(workdir, {"label": "10d"}))
            self.assertTrue((workdir / SETUP_RECORD).exists())


class WriteEnvTests(unittest.TestCase):
    def test_windows_line_endings_do_not_reach_the_key(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "rdagent.env"
            source.write_bytes(b"CHAT_MODEL=dashscope/qwen-plus\r\nDASHSCOPE_API_KEY=\r\n")
            target = Path(temporary) / ".env"
            write_env(source, target)
            self.assertEqual(b"CHAT_MODEL=dashscope/qwen-plus\nDASHSCOPE_API_KEY=\n", target.read_bytes())
            if os.name != "nt":  # Windows has no owner-only mode bits
                self.assertEqual(0o600, target.stat().st_mode & 0o777)


@unittest.skipUnless(HAS_QLIB, "pandas, pyarrow and pyqlib are required")
class ExportTests(unittest.TestCase):
    def setUp(self) -> None:
        import numpy as np
        import pandas as pd

        self.pd = pd
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.qlib = self.root / "qlib"
        calendar = pd.bdate_range("2020-01-01", "2020-03-31")
        (self.qlib / "calendars").mkdir(parents=True)
        (self.qlib / "calendars" / "day.txt").write_text(
            "".join(f"{day:%Y-%m-%d}\n" for day in calendar), encoding="utf-8"
        )
        # SH600000 is a member throughout, SZ000001 leaves in February, SZ000002 joins after the mining end.
        members = {
            "SH600000": ("2020-01-01", "2020-03-31"),
            "SZ000001": ("2020-01-01", "2020-02-14"),
            "SZ000002": ("2020-03-16", "2020-03-31"),
        }
        (self.qlib / "instruments").mkdir()
        (self.qlib / "instruments" / "csi300.txt").write_text(
            "".join(f"{name}\t{start}\t{end}\n" for name, (start, end) in members.items()), encoding="utf-8"
        )
        for offset, name in enumerate(members):
            directory = self.qlib / "features" / name.lower()
            directory.mkdir(parents=True)
            for field in ("open", "close", "high", "low", "volume", "amount", "vwap", "factor"):
                values = np.arange(len(calendar), dtype=np.float32) + offset * 100
                np.concatenate((np.asarray([0], dtype=np.float32), values)).tofile(directory / f"{field}.day.bin")
        (self.qlib / "manifest.json").write_text(json.dumps({"fingerprint": "qlib-v1"}), encoding="utf-8")
        self.factors = self.root / "factors"
        store = self.factors / "qlib_alpha158"
        (store / "year=2020").mkdir(parents=True)
        rows = pd.DataFrame(
            [(day, name) for day in calendar for name in ("SH600000", "SZ000001")], columns=["datetime", "instrument"]
        )
        rows["KMID"] = np.arange(len(rows), dtype=np.float32)
        rows.to_parquet(store / "year=2020" / "factors.parquet", index=False)
        (store / "manifest.json").write_text(
            json.dumps({"status": "complete", "fingerprint": "alpha158-v1"}), encoding="utf-8"
        )
        self.window = MiningWindow(
            train_start=date(2020, 1, 1),
            train_end=date(2020, 1, 31),
            valid_start=date(2020, 2, 3),
            valid_end=date(2020, 2, 14),
            test_start=date(2020, 2, 17),
            test_end=date(2020, 3, 13),
        )

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_export_cuts_at_mining_end_and_keeps_point_in_time_members(self) -> None:
        output = self.root / "bundle"
        exporter = RDAgentExporter(self.qlib, output, factor_root=self.factors, reference_sets=("qlib_alpha158",))
        manifest = exporter.export(self.window, debug_instruments=1, reference_dates=10)

        frame = self.pd.read_parquet(output / "factor_source_data" / "daily_pv.parquet")
        self.assertEqual(["datetime", "instrument"], list(frame.index.names))
        self.assertEqual(list(PV_FIELDS), list(frame.columns))
        self.assertEqual(["SH600000", "SZ000001"], sorted(frame.index.get_level_values("instrument").unique()))
        self.assertEqual(self.pd.Timestamp("2020-03-13"), frame.index.get_level_values("datetime").max())
        # A member's history continues after it leaves the index so its factors stay computable.
        self.assertIn((self.pd.Timestamp("2020-03-02"), "SZ000001"), frame.index)
        self.assertEqual("float32", str(frame.dtypes.iloc[0]))

        debug = self.pd.read_parquet(output / "factor_source_data_debug" / "daily_pv.parquet")
        self.assertEqual(["SH600000"], list(debug.index.get_level_values("instrument").unique()))

        self.assertEqual("complete", manifest["status"])
        self.assertEqual("qlib-v1", manifest["qlib_fingerprint"])
        self.assertEqual(2, manifest["full"]["instruments"])
        self.assertEqual("2020-03-13", manifest["full"]["end"])
        self.assertTrue((output / "rdagent_setup.py").exists())
        self.assertNotIn("$factor", list(frame.columns))
        readme = (output / "README.md").read_text(encoding="utf-8")
        for field in PV_FIELDS:
            self.assertIn(f"{field}:", readme)
        self.assertNotIn(b"\r", (output / "rdagent.env").read_bytes())
        env_lines = (output / "rdagent.env").read_text(encoding="utf-8").splitlines()
        self.assertIn("QLIB_FACTOR_TEST_END=2020-03-13", env_lines)
        self.assertEqual(manifest, json.loads((output / "manifest.json").read_text(encoding="utf-8")))
        reference = self.pd.read_parquet(output / "reference_factors.parquet")
        self.assertEqual(["qlib_alpha158.KMID"], list(reference.columns))
        reference_days = reference.index.get_level_values("datetime").unique()
        self.assertTrue(10 <= len(reference_days) <= 20)
        self.assertLessEqual(reference_days.max(), self.pd.Timestamp("2020-03-13"))
        self.assertEqual({"fingerprint": "alpha158-v1", "factors": 1}, manifest["reference"]["sets"]["qlib_alpha158"])
        self.assertIn("compared with 1 existing factors (Qlib Alpha158)", readme)
        self.assertIn("the 20 factors of RD-Agent's Alpha158 baseline", readme)
        self.assertTrue((output / "rdagent_novelty.py").exists())

    def test_export_writes_the_baseline_set_as_static_loader_features(self) -> None:
        import numpy as np

        store = self.factors / "jq240"
        (store / "year=2020").mkdir(parents=True)
        calendar = self.pd.bdate_range("2020-01-01", "2020-03-31")
        rows = self.pd.DataFrame(
            [(day, name) for day in calendar for name in ("SH600000", "SZ000001")], columns=["datetime", "instrument"]
        )
        rows["jq_001"] = np.arange(len(rows), dtype=np.float64)
        rows.loc[3, "jq_001"] = np.inf
        rows.loc[4, "jq_001"] = 1e300
        rows.to_parquet(store / "year=2020" / "factors.parquet", index=False)
        manifest_text = json.dumps({"status": "complete", "fingerprint": "jq-v1"})
        (store / "manifest.json").write_text(manifest_text, encoding="utf-8")
        output = self.root / "bundle"
        manifest = RDAgentExporter(self.qlib, output, factor_root=self.factors, baseline_set="jq240").export(
            self.window, debug_instruments=1
        )

        baseline = self.pd.read_parquet(output / manifest["baseline"]["file"])
        self.assertEqual([("feature", "jq240.jq_001")], list(baseline.columns))
        self.assertEqual(["datetime", "instrument"], list(baseline.index.names))
        self.assertEqual("float32", str(baseline.dtypes.iloc[0]))
        dates = baseline.index.get_level_values("datetime")
        self.assertEqual((self.pd.Timestamp("2020-01-01"), self.pd.Timestamp("2020-03-13")), (dates.min(), dates.max()))
        self.assertEqual(2, int(baseline.iloc[:, 0].isna().sum()))
        self.assertEqual({"set": "jq240", "fingerprint": "jq-v1", "factors": 1}, {
            key: manifest["baseline"][key] for key in ("set", "fingerprint", "factors")
        })

    def _minute_sources(self) -> tuple[Path, Path]:
        """minute_daily statistics for January-March 2020 and a raw one-minute index for SH600000 and SZ000001."""
        import numpy as np
        import pandas as pd

        from rquant.data.minutes import MINUTE_DAILY_NAMES, MINUTE_DAILY_VERSION, SYNC_INDEX
        from rquant.io import sha256_file, stable_hash

        canonical = self.root / "canonical"
        months = {}
        for month in ("202001", "202002", "202003"):
            days = pd.bdate_range(f"{month[:4]}-{month[4:]}-01", periods=20)
            days = days[days.strftime("%Y%m") == month]
            frame = pd.DataFrame(
                [(name, day) for day in days for name in ("SH600000", "SZ000001", "SH601999")],
                columns=["instrument", "datetime"],
            )
            for number, name in enumerate(MINUTE_DAILY_NAMES):
                frame[name] = np.arange(len(frame), dtype=float) + number
            path = canonical / "minute_daily" / f"month={month}" / "data.parquet"
            path.parent.mkdir(parents=True)
            frame.to_parquet(path, index=False)
            months[month] = {"sha256": sha256_file(path), "stock_days": len(frame)}
        manifest = {
            "status": "complete",
            "version": MINUTE_DAILY_VERSION,
            "fields": list(MINUTE_DAILY_NAMES),
            "months": months,
        }
        manifest["fingerprint"] = stable_hash(manifest)
        (canonical / "minute_daily" / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

        raw = self.root / "raw"
        rows = []
        for name, code in (("SH600000", "600000.SH"), ("SZ000001", "000001.SZ")):
            for month in ("202002", "202003"):
                days = pd.bdate_range(f"{month[:4]}-{month[4:]}-01", periods=25)
                days = days[days.strftime("%Y%m") == month]
                stamps = [
                    day + pd.Timedelta(minutes=minute)
                    for day in days
                    for minute in [570, *range(571, 691), *range(781, 901)]
                ]
                minute = pd.DataFrame(
                    {
                        "ts_code": code,
                        "trade_time": [f"{stamp:%Y-%m-%d %H:%M:%S}" for stamp in stamps],
                        "open": 10.0,
                        "high": 11.0,
                        "low": 9.0,
                        "close": 10.0,
                        "vol": 100.0,
                        "amount": 1000.0,
                    }
                )
                relative = f"stk_mins/{name}/{month}/data.parquet"
                (raw / relative).parent.mkdir(parents=True)
                minute.to_parquet(raw / relative, index=False)
                rows.append({"instrument": name, "month": month, "path": relative})
        pd.DataFrame(rows).to_parquet(raw / SYNC_INDEX, index=False)
        return canonical, raw

    def test_export_adds_minute_statistics_and_adjusted_intraday_bars(self) -> None:
        canonical, raw = self._minute_sources()
        output = self.root / "bundle"
        exporter = RDAgentExporter(
            self.qlib, output, canonical_root=canonical, raw_root=raw, intraday_minutes=30, workers=1
        )
        manifest = exporter.export(self.window, debug_instruments=1, reference_dates=10)

        self.assertEqual(["daily_pv", "intraday_bars", "minute_daily"], manifest["files"])
        minute_daily = self.pd.read_parquet(output / "factor_source_data" / "minute_daily.parquet")
        self.assertEqual(["datetime", "instrument"], list(minute_daily.index.names))
        self.assertIn("$rv", minute_daily.columns)
        # Only point-in-time members, and nothing after the mining end.
        self.assertEqual(["SH600000", "SZ000001"], sorted(minute_daily.index.get_level_values("instrument").unique()))
        self.assertEqual(self.pd.Timestamp("2020-03-13"), minute_daily.index.get_level_values("datetime").max())

        bars = self.pd.read_parquet(output / "factor_source_data" / "intraday_bars.parquet")
        self.assertEqual(["$open", "$high", "$low", "$close", "$volume", "$amount"], list(bars.columns))
        self.assertEqual(self.pd.Timestamp("2020-03-13 15:00"), bars.index.get_level_values("datetime").max())
        # Adjusted with the day's $factor: SZ000001's factor on 2020-02-03 is 100 + its day number (23).
        day = bars.xs("SZ000001", level="instrument").loc["2020-02-03"]
        self.assertEqual(8, len(day))
        factor = 100.0 + 23
        self.assertAlmostEqual(10.0 * factor, float(day["$close"].iloc[-1]), places=2)
        # The first bar holds the 09:30 auction and 09:31-10:00: 31 minutes of 100 shares.
        self.assertAlmostEqual(3100.0 / factor, float(day["$volume"].iloc[0]), places=3)
        self.assertAlmostEqual(30000.0, float(day["$amount"].iloc[1]), places=2)

        debug = self.pd.read_parquet(output / "factor_source_data_debug" / "intraday_bars.parquet")
        self.assertEqual(1, debug.index.get_level_values("instrument").nunique())
        readme = (output / "README.md").read_text(encoding="utf-8")
        self.assertIn('"minute_daily.h5"', readme)
        self.assertIn("$rv: realised volatility", readme)
        self.assertIn("10:00, 10:30, 11:00, 11:30, 13:30, 14:00, 14:30, 15:00", readme)
        self.assertIn("**The factor must be daily.**", readme)
        self.assertIn("Passing `columns=` or `where=` to `pd.read_hdf`", readme)

    def test_export_adds_synced_alternative_data(self) -> None:
        from test_alt_daily import sync_fake

        days = [day.date() for day in self.pd.bdate_range("2020-01-01", "2020-03-31")]
        raw = self.root / "raw"
        sync_fake(raw, days, ["600000.SH", "000001.SZ", "000002.SZ"])
        output = self.root / "bundle"
        exporter = RDAgentExporter(self.qlib, output, alt_root=raw, alt_data=("moneyflow", "margin", "top_list"))
        manifest = exporter.export(self.window, debug_instruments=1, reference_dates=10)

        self.assertEqual(["daily_pv", "margin", "moneyflow", "top_list"], manifest["files"])
        self.assertEqual(["moneyflow", "margin", "top_list"], manifest["alt_data"])
        flow = self.pd.read_parquet(output / "factor_source_data" / "moneyflow.parquet")
        self.assertEqual(["SH600000", "SZ000001"], sorted(flow.index.get_level_values("instrument").unique()))
        self.assertEqual(self.pd.Timestamp("2020-03-13"), flow.index.get_level_values("datetime").max())
        margin = self.pd.read_parquet(output / "factor_source_data" / "margin.parquet")
        self.assertEqual(self.pd.Timestamp("2020-01-02"), margin.index.get_level_values("datetime").min())
        readme = (output / "README.md").read_text(encoding="utf-8")
        self.assertIn('"moneyflow.h5"', readme)
        self.assertIn("dated the trading day AFTER the one it describes", readme)
        self.assertIn("## Dragon-Tiger list", readme)
        with self.assertRaises(ValueError):
            RDAgentExporter(self.qlib, output, alt_root=raw, alt_data=("northbound",))

    def test_export_rejects_mining_end_beyond_data(self) -> None:
        window = MiningWindow(
            train_start=date(2020, 1, 1),
            train_end=date(2020, 1, 31),
            valid_start=date(2020, 2, 3),
            valid_end=date(2020, 2, 14),
            test_start=date(2020, 2, 17),
            test_end=date(2020, 6, 30),
        )
        from rquant.errors import DataContractError

        with self.assertRaises(DataContractError):
            RDAgentExporter(self.qlib, self.root / "bundle").export(window)

    @unittest.skipUnless(HAS_TABLES, "PyTables is required to write HDF5")
    def test_setup_converts_bundle_to_rdagent_hdf5(self) -> None:
        output = self.root / "bundle"
        RDAgentExporter(self.qlib, output).export(self.window, debug_instruments=1)
        workdir = self.root / "work"

        rows = convert_data(output, workdir, output / "README.md")

        target = workdir / "git_ignore_folder" / "factor_implementation_source_data"
        restored = self.pd.read_hdf(target / "daily_pv.h5", key="data")
        self.assertEqual(rows["git_ignore_folder/factor_implementation_source_data/daily_pv.h5"], len(restored))
        self.assertIn("$amount:", (target / "README.md").read_text(encoding="utf-8"))
        self.assertTrue(
            (workdir / "git_ignore_folder" / "factor_implementation_source_data_debug" / "daily_pv.h5").exists()
        )
        self.assertEqual(["benchmark SH000300 is missing from features/"], check_qlib(self.qlib))


if __name__ == "__main__":
    unittest.main()
