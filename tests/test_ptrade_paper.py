"""The PTrade port of paper_alpha (trading/ptrade/runtime/paper_core.py) against the research definitions.

The minute statistics must equal ``rquant.data.paper_minutes`` and ``rquant.data.minutes`` on the same bars, the 34
columns the pandas reference that also checks the KunQuant library (``tests/test_paper_alpha.py``), the daily panels
``rquant.data.paper_panels``, and the live bundle must plan from them on the fake PTrade market."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from rquant.data.minutes import minute_daily_stats
from rquant.data.paper_minutes import PAPER_MINUTE_NAMES, paper_minute_stats
from rquant.data.paper_panels import limit_panels, peer_panels, rolling_mean_abs_correlation
from rquant.factors.libraries.paper_alpha import PAPER_ALPHA_NAMES

ROOT = Path(__file__).resolve().parents[1]
for folder in ("trading/ptrade", "trading/qmt", "tests"):
    sys.path.insert(0, str(ROOT / folder))

import build_microcap_paper  # noqa: E402
import test_paper_alpha as research  # noqa: E402
import test_ptrade_microcap_gru as gru  # noqa: E402

MINUTE_DAILY = ("ret_pm", "rv", "jump_share")
nan = np.nan


@lru_cache(None)
def core() -> dict:
    return build_microcap_paper.runtime()


class MinuteStatsTest(unittest.TestCase):
    # Break caught: a statistic computed from other slots, other fills or fewer stocks than the backtest's.
    def test_day_statistics_match_the_research_ones(self) -> None:
        frame, _ = gru.market(stocks=30)
        thin = frame["ts_code"].eq("600004.SH") & (frame.groupby("ts_code").cumcount() % 6 != 0)
        frame.loc[thin, ["vol", "amount"]] = 0.0  # 41 traded minutes: too few for paper_minutes, enough for minutes
        frame.loc[frame["ts_code"].eq("600005.SH"), ["vol", "amount"]] = 0.0  # never traded
        frame = frame[~(frame["ts_code"].eq("600006.SH") & (frame.groupby("ts_code").cumcount() < 9))]  # opens late
        expected = paper_minute_stats(frame).set_index("instrument")
        daily = minute_daily_stats(frame).set_index("instrument")
        mine = core()["paper_day_stats"](gru.ptrade_minutes(frame))
        self.assertEqual((*PAPER_MINUTE_NAMES, *MINUTE_DAILY), tuple(mine.columns))
        self.assertEqual(sorted(expected.index), sorted(mine.index))
        for name in PAPER_MINUTE_NAMES:
            np.testing.assert_allclose(mine[name].reindex(expected.index), expected[name].astype(float), rtol=1e-6,
                                       err_msg=name)
        for name in MINUTE_DAILY:
            np.testing.assert_allclose(mine[name].reindex(daily.index), daily[name].astype(float), rtol=1e-9,
                                       err_msg=name)
        self.assertTrue(np.isnan(mine.loc["SH600004", "follow"]) and np.isfinite(mine.loc["SH600004", "jump_share"]))


class ColumnsTest(unittest.TestCase):
    # Break caught: any column whose last-day numpy version differs from the definition the backtest was checked with,
    # including suspended, newly listed, delisted and non-member stocks.
    def test_columns_match_the_reference_of_the_library(self) -> None:
        inputs = research.synthetic_inputs()
        reference = research.expected(inputs)
        for row in (75, 78, 90, 125, 140, 159):
            date = inputs["close"].index[row]
            mine = core()["paper_columns"]({name: panel.iloc[: row + 1] for name, panel in inputs.items()})
            self.assertEqual(PAPER_ALPHA_NAMES, tuple(mine.columns))
            for name in PAPER_ALPHA_NAMES:
                with self.subTest(name=name, row=row):
                    np.testing.assert_allclose(mine[name].to_numpy(), reference[name].loc[date].to_numpy(dtype=float),
                                               rtol=1e-6, atol=1e-9, equal_nan=True)
        self.assertGreater(np.isfinite(mine.to_numpy()).mean(), 0.8)


def market_inputs(rows: int = 420, stocks: int = 60) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """build_inputs' panels of a synthetic market in PTrade codes, and its price limits."""
    rng = np.random.default_rng(5)
    dates = pd.bdate_range("2025-01-01", periods=rows)
    codes = [f"60{4 * k:04d}.SS" for k in range(stocks // 2)] + [f"00{k + 1:04d}.SZ" for k in range(stocks // 2)]
    shape = (rows, len(codes))
    raw = np.round(10 * np.exp(np.cumsum(rng.normal(0, 0.02, shape), axis=0)), 2)
    high, low = np.round(raw * (1 + rng.uniform(0, 0.02, shape)), 2), np.round(raw * 0.985, 2)
    quiet = np.zeros(shape, dtype=bool)
    quiet[rows - 60 : rows - 40, 1] = quiet[: rows - 100, 2] = True
    factor = np.repeat(rng.uniform(0.01, 0.3, (1, len(codes))), rows, axis=0)
    factor[rows // 2 :] *= 1.1

    def frame(values: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame(np.where(quiet, nan, values), index=dates, columns=codes)

    up = pd.DataFrame(np.where(rng.random(shape) < 0.1, high, high + 1.0), index=dates, columns=codes)
    down = pd.DataFrame(np.where(rng.random(shape) < 0.05, raw, low - 1.0), index=dates, columns=codes)
    inputs = {"close": frame(raw * factor), "open": frame(raw * factor * 0.995), "high": frame(high * factor),
              "low": frame(low * factor), "basic_close": frame(raw), "cap": frame(raw * 1e8),
              "universe": ~pd.DataFrame(quiet, index=dates, columns=codes), "quotes": {"factor": frame(factor)}}
    return inputs, up, down


class DailyPanelsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.inputs, self.up, self.down = market_inputs()
        self.last = self.inputs["close"].index[-1]

    # Break caught: canonical prices tested against raw limits, or limits read for the wrong day.
    def test_limit_flags_match_the_research_panels(self) -> None:
        factor = self.inputs["quotes"]["factor"]
        raw = {name: self.inputs[name] / factor for name in ("high", "low")}
        with tempfile.TemporaryDirectory() as folder:
            names = {code: f"{code[:6]}.{'SH' if code.endswith('.SS') else 'SZ'}" for code in self.up.columns}
            for day in self.up.index[-30:]:
                path = Path(folder) / "stk_limit" / f"trade_date={day:%Y%m%d}" / "data.parquet"
                path.parent.mkdir(parents=True)
                pd.DataFrame({"ts_code": list(names.values()), "trade_date": f"{day:%Y%m%d}",
                              "up_limit": self.up.loc[day].to_numpy(),
                              "down_limit": self.down.loc[day].to_numpy()}).to_parquet(path)
            instruments = [name[-2:] + name[:6] for name in names.values()]
            frames = [frame.set_axis(instruments, axis=1) for frame in (raw["high"], raw["low"],
                                                                         self.inputs["basic_close"])]
            expected = limit_panels(folder, *frames)
        mine = core()["paper_limit_flags"](self.inputs, self.up, self.down)
        self.assertEqual(set(expected), set(mine))
        for name, panel in expected.items():
            np.testing.assert_array_equal(mine[name].iloc[-30:].to_numpy(), panel.iloc[-30:].to_numpy(), err_msg=name)
        self.assertGreater(mine["pp_up_hit"].iloc[-30:].sum().sum(), 0)

    # Break caught: the shortened history choosing other peers, or losing the previous month's.
    def test_peers_from_a_short_history_match_the_full_one(self) -> None:
        close = self.inputs["close"]
        returns = close / close.ffill().shift(1) - 1.0
        mean, beta = peer_panels(returns)
        mine_mean, mine_beta = core()["paper_peers"](returns)
        np.testing.assert_allclose(mine_mean.iloc[-21:].to_numpy(), mean.iloc[-21:].to_numpy(), rtol=1e-9)
        np.testing.assert_allclose(mine_beta.iloc[-1].to_numpy(), beta.iloc[-1].to_numpy(), rtol=1e-9)
        self.assertLess(len(mine_mean), len(mean))
        self.assertGreater(np.isfinite(mine_beta.iloc[-1]).sum(), 50)

    def test_frost_is_the_last_row_of_the_research_panel(self) -> None:
        rng = np.random.default_rng(8)
        panel = pd.DataFrame(rng.normal(size=(24, 12)), index=self.inputs["close"].index[-24:])
        panel.iloc[10, 3] = nan
        expected = rolling_mean_abs_correlation(panel, 20).iloc[-1]
        np.testing.assert_allclose(core()["paper_frost"](panel), expected, rtol=1e-9)


class StatsStoreTest(unittest.TestCase):
    """paper_stats: each past day's minute bars are asked for once, today's are passed in."""

    def setUp(self) -> None:
        self.inputs, _, _ = market_inputs(rows=30, stocks=8)
        self.asked: list[str] = []
        self.empty: set[str] = set()
        self.names = build_microcap_paper.runtime()

        def fetch(codes, day, log=None):
            self.asked.append(day)
            if day in self.empty:
                return {}
            return {code: gru_minutes(day, number) for number, code in enumerate(codes)}

        self.names["fetch_session_minutes"] = fetch
        self.quiet = lambda *args: None

    def test_past_days_are_fetched_once(self) -> None:
        days = self.inputs["close"].index
        cache: dict = {}
        today = {code: gru_minutes(days[-2].strftime("%Y%m%d"), 1) for code in self.inputs["close"].columns}
        first = self.names["paper_stats"](self.inputs, days[-2], today, cache, self.quiet)
        self.assertEqual(19, len(self.asked))
        self.assertEqual(list(days[-21:-1]), sorted(first))
        self.names["paper_stats"](self.inputs, days[-1], today, cache, self.quiet)
        self.assertEqual(19, len(self.asked))

    def test_a_day_without_minute_bars_stops_the_plan_and_keeps_the_rest(self) -> None:
        days = self.inputs["close"].index
        bad = days[-10].strftime("%Y%m%d")
        self.empty.add(bad)
        cache: dict = {}
        today = {code: gru_minutes(days[-1].strftime("%Y%m%d"), 1) for code in self.inputs["close"].columns}
        with self.assertRaisesRegex(ValueError, bad):
            self.names["paper_stats"](self.inputs, days[-1], today, cache, self.quiet)
        done = set(self.asked) - {bad}
        self.assertEqual(8, len(done))  # the newer days, kept
        self.empty.clear()
        self.asked.clear()
        self.names["paper_stats"](self.inputs, days[-1], today, cache, self.quiet)
        self.assertEqual(11, len(self.asked))
        self.assertFalse(done & set(self.asked))


def gru_minutes(day: str, seed: int) -> tuple:
    fields = core()["GRU_FIELDS"]
    bars = gru.fake_minutes(10.0, day, fields, seed)
    return core()["gru_minute_frames"]({"x": bars}, day)["x"]


def tree(feature: int, threshold: float, low: float, high: float) -> dict:
    return {"feature": [feature], "threshold": [threshold], "left": [~0], "right": [~1], "leaf": [low, high]}


class ScoresTest(unittest.TestCase):
    # Break caught: a column fed to the wrong feature, or the seeds averaged otherwise than blend_runs does.
    def test_seeds_are_averaged_as_the_backtest_blend(self) -> None:
        import export_gru

        names = build_microcap_paper.runtime()
        date = pd.Timestamp("2026-12-08")
        codes = [f"60{k:04d}.SS" for k in range(12)]
        rng = np.random.default_rng(1)
        jq = pd.DataFrame([rng.normal(size=12)], index=[date], columns=codes)

        class Calculator:
            def __init__(self, inputs) -> None:
                pass

            def calculate(self, name):
                assert name == names["JQ240_NAMES"][4]
                return jq

        names["JQFactors"] = Calculator
        columns = pd.DataFrame(rng.normal(size=(12, 34)), index=codes, columns=list(PAPER_ALPHA_NAMES))
        columns.iloc[3, 1] = nan
        member = pd.DataFrame([[True] * 11 + [False]], index=[date], columns=codes)
        model = {"features": ["jq_005", "ppr_002"], "mean": [0.1, 0.2], "std": [1.5, 0.5],
                 "seeds": [{"trees": [tree(0, 0.0, -1.0, 2.0), tree(1, 0.3, 0.5, -0.4)]},
                           {"trees": [tree(1, -0.2, 3.0, 1.0)]}]}
        mine = names["paper_model_scores"](model, {"universe": member}, date, columns)
        x = np.column_stack([(jq.iloc[0].to_numpy()[:11] - 0.1) / 1.5,
                             np.nan_to_num((columns["code_nb_res_10"].to_numpy()[:11] - 0.2) / 0.5)])
        scores = [np.where(x[:, 0] <= 0, -1.0, 2.0) + np.where(x[:, 1] <= 0.3, 0.5, -0.4),
                  np.where(x[:, 1] <= -0.2, 3.0, 1.0)]
        blend = export_gru._load(ROOT / "scripts/analysis/blend_runs.py", "blend_runs_paper_test").blend
        frames = [pd.DataFrame({"datetime": date, "instrument": codes[:11], "score": score}) for score in scores]
        expected = blend(frames).set_index("instrument")["score"]
        pd.testing.assert_series_equal(expected, mine, check_names=False, rtol=1e-9)


class ExportTest(unittest.TestCase):
    # Break caught: the exported seeds scoring differently from the blend run the backtest used.
    def test_exported_seeds_reproduce_the_blend_run(self) -> None:
        try:
            import test_qmt_export_model as fixture
        except unittest.SkipTest as reason:  # pytest.skip.Exception without LightGBM
            self.skipTest(str(reason))
        import export_gru
        import export_paper

        blend = export_gru._load(ROOT / "scripts/analysis/blend_runs.py", "blend_runs_export_test").blend
        with tempfile.TemporaryDirectory() as folder:
            root, store = Path(folder), Path(folder) / "store"
            fixture.fake_store(store)
            runs = root / "runs" / "walk-forward"
            frames = []
            for name in ("a", "b"):
                fixture.train_window(store, runs / name)
                frames.append(pd.read_parquet(runs / name / "year=2024" / "predictions.parquet"))
            (runs / "blend").mkdir()
            (runs / "blend" / "walk_forward.json").write_text(json.dumps({"blend": {"runs": ["a", "b"],
                                                                                    "seeds": [42, 43]}}))
            model = json.loads(json.dumps(export_paper.export(root, "blend", store, 2024, "2024-02-01")))
            rows = export_paper.export_model.load_panel(store, "2024-02-01", "2024-02-01", fixture.NAMES)
        expected = blend(frames).set_index(["datetime", "instrument"])["score"].loc[pd.Timestamp("2024-02-01")]
        mine = core()["paper_seed_mean"](model, rows.to_numpy())
        np.testing.assert_allclose(mine, expected.sort_index().to_numpy(), atol=1e-9)
        self.assertEqual([42, 43], [seed["seed"] for seed in model["seeds"]])


def paper_model() -> dict:
    features = ["jq_001", "ppr_012", "ppr_033"]
    return {"run": "fake-paper", "prediction_year": 2011, "fit_period": ["2008-01-01", "2010-12-31"],
            "features": features, "mean": [0.0] * 3, "std": [1.0] * 3,
            "seeds": [{"seed": 42, "trees": [tree(1, 0.0, -1.0, 1.0)]},
                      {"seed": 43, "trees": [tree(0, 0.0, 1.0, 0.0)]}]}


def bundle(builder: str, *extra) -> str:
    with tempfile.TemporaryDirectory() as folder:
        paths = [Path(folder) / "paper.json", Path(folder) / "gru.json"]
        for path, model in zip(paths, (paper_model(), gru.tiny_gru()), strict=True):
            path.write_text(json.dumps(model), encoding="ascii")
        return getattr(build_microcap_paper, builder)(*paths, *extra)


class PaperLive(gru.GRULive):
    """The micro-cap GRU/(jq240 + paper_alpha) live bundle on the fake market of the GRU tests, with price limits."""

    def __init__(self, positions: dict, pool: int = 2, source: str = "after_close") -> None:
        original = gru.build_microcap_gru.build_live

        def build(path: Path) -> str:
            model = path.with_name("paper.json")
            model.write_text(json.dumps(paper_model()), encoding="ascii")
            return build_microcap_paper.build_live(model, path)

        gru.build_microcap_gru.build_live = build
        try:
            super().__init__(positions, pool=pool, source=source)
        finally:
            gru.build_microcap_gru.build_live = original
        names, base = self.live.names, self.live.names["get_price"]
        self.live.g.rq_self_check = {"id": names["SELF_CHECK"]["id"]}  # passed; test_ptrade_self_check.py covers it
        self.minute_days: list[str] = []
        self.missing: set[str] = set()

        def get_price(security, start_date=None, frequency="1d", fields=None, **kwargs):
            if frequency == "1m":
                self.minute_days.append(start_date)
                if start_date in self.missing:
                    return {}
            if frequency == "1d" and "high_limit" in fields:
                plain = [name for name in fields if name not in ("high_limit", "low_limit")]
                data = base(security, start_date=start_date, frequency=frequency, fields=[*plain, "close", "preclose"],
                            **kwargs)
                return {code: self.with_limits(bars, fields) for code, bars in data.items()}
            return base(security, start_date=start_date, frequency=frequency, fields=fields, **kwargs)

        names["get_price"] = get_price
        history = names["get_history"]

        def get_history(count, **kwargs):
            self.minute_days.append(names["beijing_clock"]()[:8])
            return history(count, **kwargs)

        names["get_history"] = get_history

    @staticmethod
    def with_limits(bars, fields):
        out = np.zeros(len(bars), dtype=[("datetime", "<i8")] + [(name, "<f8") for name in fields])
        for name in out.dtype.names:
            out[name] = (bars[name] if name in bars.dtype.names else
                         np.round(bars["preclose"] * (1.1 if name == "high_limit" else 0.9), 2))
        return out


class LiveBundleTest(unittest.TestCase):
    def test_bundle_plans_from_twenty_days_of_minutes_and_buys_inside_the_pool(self) -> None:
        runner = PaperLive({"600002.SS": (300, 300)}, pool=2)
        live = runner.live
        live.run("initialize", "20110701080000")
        live.run("rq_session_close", "20110701151000")
        lines = live.lines()
        self.assertFalse(any("error" in line for line in lines), lines[-8:])
        self.assertEqual(20, len(set(runner.minute_days)))
        self.assertTrue(any(line.startswith("[RQ] live.model=jq240+paper_alpha fake-paper") for line in lines), lines)
        self.assertTrue(any(line.startswith("[RQ] live.snapshot_plan=20110701") for line in lines))
        self.assertTrue(any(line.startswith("[RQ] live.microcap_pool=2 stocks, 2 scored") for line in lines))
        live.run("rq_auction", "20110704092100")
        buys = {code for code, amount, _ in live.sent if amount > 0}
        top = next(line for line in live.lines() if line.startswith("[RQ] live.top10_microcap="))
        self.assertTrue(buys and buys <= {code.replace(".SH", ".SS") for code in top.split("=")[1].split(",")})

    def test_bundle_without_an_old_day_of_minutes_goes_on_at_the_next_planning_time(self) -> None:
        runner = PaperLive({}, pool=2)
        live = runner.live
        runner.missing.add("20110620")
        live.run("initialize", "20110701080000")
        live.run("rq_session_close", "20110701151000")
        self.assertTrue(any("live.error" in line and "minute bars of 20110620" in line for line in live.lines()))
        self.assertFalse(getattr(live.g, "rq_plan", None))
        runner.missing.clear()
        runner.minute_days.clear()
        live.run("rq_session_close", "20110701154000")
        self.assertEqual("20110701", live.g.rq_plan["date"])
        self.assertNotIn("20110629", runner.minute_days)

    def test_a_session_cut_short_is_not_planned_until_its_minute_bars_are_complete(self) -> None:
        gru.check_cut_session(self, PaperLive({}, pool=2).live)

    def test_bundle_keeps_the_dry_run_and_the_strategy_settings(self) -> None:
        source = bundle("build_live")
        for line in ("LIVE_DRY_RUN = True", 'LIVE_UNIVERSE = "main"', "LIVE_TOPK = 50", "LIVE_N_DROP = 5",
                     "MICROCAP_POOL = 1000", "SELF_CHECK_TOP = 0.76", "SELF_CHECK_CORR = 0.97"):
            self.assertIn(f"\n{line}", source)
        self.assertNotIn("MICROCAP_POOL = 300", source)
        self.assertNotIn("SELF_CHECK_TOP = 0.90", source)
        self.assertNotIn("SELF_CHECK_CORR = 0.95", source)
        self.assertIn('("high_limit", "up_px")', source)
        self.assertLess(source.index("PAPER_MODEL, inputs, last, columns"), source.index("_blend_plan_scores = plan"))


class ParityBundleTest(unittest.TestCase):
    """The research notebook file on the fake market, compared with its own scores."""

    def test_parity_bundle_compares_every_column(self) -> None:
        import contextlib
        import io

        instruments = ["SH600001", "SH600003", "SH600004", "SZ000001"]
        rng = np.random.default_rng(3)
        data = pd.DataFrame(rng.normal(size=(4, 37)), columns=["union", "gru", "blend", *build_microcap_paper.FACTORS])
        data.insert(0, "instrument", instruments)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "parity.parquet"
            data.to_parquet(path)
            pool = Path(folder) / "pool.txt"
            pool.write_text("SH600001\nSZ000001\n", encoding="ascii")
            source = bundle("build_parity", path, pool)
        import test_qmt_inputs as qmt

        source = source.replace('AS_OF = "20261208"', f'AS_OF = "{qmt.END}"')
        source = source.replace("DAYS = 1100", f"DAYS = {qmt.DAYS}")
        source = source.replace("MARKET_MIN_STOCKS = 100", "MARKET_MIN_STOCKS = 1")
        fake = PaperLive({}).live.names
        names = {name: fake[name] for name in ("get_price", "get_trade_days", "get_Ashares", "get_fundamentals",
                                               "get_stock_info", "get_stock_status")}
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            exec(compile(source, "paper_parity", "exec"), names)  # noqa: S102 - our own generated file
        lines = output.getvalue().splitlines()
        self.assertTrue(lines[-1].startswith("[RQ] parity=end"), lines[-5:])
        self.assertIn("\nMICROCAP_POOL = 1000", source)
        self.assertEqual(["SH600001", "SZ000001"], names["EXPECTED_POOL"])
        self.assertEqual(34, sum(line.startswith("[RQ] factor.") for line in lines))
        for name in ("union", "gru", "blend"):
            self.assertIn(f"[RQ] compare.{name}.stocks=4 ours, 4 RQuant, 4 both", lines)
        self.assertIn("[RQ] gru.minute_labels=0930:4 0931:4 1129:4 1130:4 1300:0 1301:4 1459:4 1500:4",
                      [line.replace(":5", ":4") for line in lines])
        self.assertTrue(any(line.startswith("[RQ] gru.products=") for line in lines), lines)
        self.assertTrue(any(line.startswith("[RQ] probe.latest_minutes=") for line in lines), lines)
        np.testing.assert_allclose(names["expected_factors"]()[1], data[list(build_microcap_paper.FACTORS)], rtol=1e-6)


if __name__ == "__main__":
    unittest.main()
