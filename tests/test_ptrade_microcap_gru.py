"""The PTrade port of the 5-minute GRU (trading/ptrade/runtime/gru_core.py) against rquant.workflow.minute_gru.

The bar builder, features, prior turnover and blend must give what the backtest computed from the same minutes, the
numpy forward pass what PyTorch gives from the same weights, and the live bundle must build."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from rquant.workflow.minute_gru import day_features, five_minute_bars, prior_mean

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "trading" / "ptrade"))
sys.path.insert(0, str(ROOT / "trading" / "qmt"))
sys.path.insert(0, str(ROOT / "tests"))

import build_microcap_gru  # noqa: E402
import export_gru  # noqa: E402


def core() -> dict:
    return export_gru.runtime()


def minutes_of(day: str) -> list[pd.Timestamp]:
    """Tushare's minute bar ends of one session: 09:30 (auction), 09:31-11:30, 13:01-15:00."""
    stamps = [pd.Timestamp(f"{day} 09:30")]
    stamps += list(pd.date_range(f"{day} 09:31", f"{day} 11:30", freq="min"))
    stamps += list(pd.date_range(f"{day} 13:01", f"{day} 15:00", freq="min"))
    return stamps


def market(stocks: int = 6, seed: int = 3) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)
    rows, pre = [], {}
    for number in range(stocks):
        code = f"60{number:04d}.SH"
        stamps = minutes_of("2026-12-08")
        if number == 1:  # missing minutes inside a bar and a whole missing bar
            stamps = [stamp for k, stamp in enumerate(stamps) if k not in (3, 4, 40, 41, 42, 43, 44)]
        close = 10 * np.exp(np.cumsum(rng.normal(0, 0.002, len(stamps))))
        volume = rng.integers(0, 5000, len(stamps)).astype(float) * 100
        volume[::17] = 0.0
        for stamp, price, vol in zip(stamps, close, volume, strict=True):
            spread = abs(rng.normal(0, 0.002))
            rows.append({"ts_code": code, "trade_time": stamp.strftime("%Y-%m-%d %H:%M:%S"),
                         "open": price * (1 - spread), "high": price * (1 + spread),
                         "low": price * (1 - 2 * spread), "close": price,
                         "vol": vol, "amount": vol * price})
        pre[(f"SH60{number:04d}", pd.Timestamp("2026-12-08"))] = 10.0 * (1 + 0.01 * number)
    return pd.DataFrame(rows), pd.Series(pre)


def ptrade_minutes(frame: pd.DataFrame) -> dict:
    """The same minutes as gru_minute_frames returns them, keyed by RQuant code."""
    out = {}
    for code, rows in frame.groupby("ts_code", sort=True):
        stamps = pd.to_datetime(rows["trade_time"])
        out[f"SH{code[:6]}"] = ((stamps.dt.hour * 60 + stamps.dt.minute).to_numpy(),
                                *(rows[name].to_numpy(float) for name in ("open", "high", "low", "close", "vol",
                                                                          "amount")))
    return out


class BarsTest(unittest.TestCase):
    def test_stock_bars_match_the_backtest_bars(self):
        frame, pre = market()
        keys, expected = five_minute_bars(frame, pre)
        functions = core()
        minutes = ptrade_minutes(frame)
        for index, code in enumerate(keys["instrument"]):
            mine = functions["gru_stock_bars"](*minutes[code], pre_close=float(pre[(code, pd.Timestamp("2026-12-08"))]))
            np.testing.assert_allclose(mine, expected[index], rtol=1e-5, atol=1e-6)

    def test_no_previous_close_or_volume_gives_none(self):
        frame, _ = market(stocks=1)
        functions = core()
        minutes = ptrade_minutes(frame)["SH600000"]
        self.assertIsNone(functions["gru_stock_bars"](*minutes, pre_close=float("nan")))
        silent = minutes[:5] + (np.zeros_like(minutes[5]), minutes[6])
        self.assertIsNone(functions["gru_stock_bars"](*silent, pre_close=10.0))

    def test_stamps_in_ptrade_formats(self):
        stamp = core()["gru_stamp"]
        for value in (20261208093100, "2026-12-08 09:31:00", np.datetime64("2026-12-08T09:31:00")):
            self.assertEqual(stamp(value), ("20261208", 9 * 60 + 31))

    def test_minute_frames_keep_the_day_only(self):
        rows = np.zeros(3, dtype=[("datetime", "i8")] + [(name, "f8") for name in core()["GRU_FIELDS"]])
        rows["datetime"] = [20261207150000, 20261208093000, 20261208093100]
        rows["close"] = [1.0, 2.0, 3.0]
        frames = core()["gru_minute_frames"]({"600000.SS": rows}, "20261208")
        np.testing.assert_array_equal(frames["600000.SS"][0], [570, 571])
        np.testing.assert_array_equal(frames["600000.SS"][4], [2.0, 3.0])


def start_labelled(minutes: dict) -> dict:
    """240 bars a day labelled by the minute they start, the opening auction inside the first one."""
    out = {}
    for code, (clock, opens, highs, lows, closes, volumes, amounts) in minutes.items():
        first = [column[1:].copy() for column in (opens, highs, lows, closes, volumes, amounts)]
        first[0][0], first[1][0], first[2][0] = opens[0], max(highs[:2]), min(lows[:2])
        first[4][0], first[5][0] = volumes[:2].sum(), amounts[:2].sum()
        out[code] = (clock[1:] - 1, *first)
    return out


class LabelTest(unittest.TestCase):
    def test_bars_labelled_by_their_start_give_the_same_five_minute_bars(self):
        frame, _ = market()
        functions = core()
        minutes = ptrade_minutes(frame)
        moved = functions["gru_end_labels"](start_labelled(minutes))
        for code in minutes:
            np.testing.assert_allclose(functions["gru_stock_bars"](*moved[code], pre_close=10.0),
                                       functions["gru_stock_bars"](*minutes[code], pre_close=10.0), rtol=1e-6)

    def test_bars_labelled_by_their_end_stay(self):
        functions = core()
        minutes = ptrade_minutes(market()[0])
        self.assertIs(functions["gru_end_labels"](minutes), minutes)

    def test_a_session_without_its_last_bar_is_not_finished(self):
        functions = core()
        minutes = ptrade_minutes(market(stocks=2)[0])
        cut = {code: tuple(column[:-1] for column in bars) for code, bars in minutes.items()}
        self.assertEqual(2, functions["gru_finished"](minutes, list(minutes)))
        self.assertEqual(0, functions["gru_finished"](cut, list(cut)))
        self.assertEqual(2, functions["gru_finished"](functions["gru_end_labels"](start_labelled(minutes)),
                                                      list(minutes)))


class ProductTest(unittest.TestCase):
    def test_every_product_gives_the_same_scores(self):
        functions = core()
        model = tiny_gru()
        x = np.random.default_rng(5).normal(size=(40, 48, 9)).astype(np.float32)
        params = functions["gru_models"](model)["seeds"][0]
        expected = functions["gru_forward"](x, params)
        ways = functions["gru_products"]()
        self.assertLessEqual({"matmul", "einsum"}, set(ways))
        for name, (product, limit) in ways.items():
            with self.subTest(name), limit():
                np.testing.assert_allclose(functions["gru_forward"](x, params, product), expected, atol=1e-5)

    def test_the_fastest_product_is_used_and_a_broken_one_skipped(self):
        import time

        functions = core()
        plain = functions["_no_limit"]

        def slow(a, b):
            time.sleep(0.05)
            return a @ b

        def broken(a, b):
            raise RuntimeError("no")

        functions["gru_products"] = lambda: {"slow": (slow, plain), "broken": (broken, plain),
                                             "quick": (np.matmul, plain)}
        lines = []
        product, _ = functions["gru_fastest"](16, 4, 12, lambda key, value="": lines.append(f"{key}={value}"))
        self.assertIs(product, np.matmul)
        self.assertTrue(lines[-1].endswith("using quick"), lines)


class FeaturesTest(unittest.TestCase):
    def test_features_match_day_features(self):
        frame, pre = market()
        _, bars = five_minute_bars(frame, pre)
        amount = np.linspace(1e7, 6e7, len(bars))
        amount[2] = np.nan
        np.testing.assert_allclose(core()["gru_features"](bars, amount), day_features(bars, amount), rtol=1e-6)

    def test_prior_amount_matches_prior_mean(self):
        rng = np.random.default_rng(1)
        dates = pd.bdate_range("2026-10-01", periods=40)
        panel = pd.DataFrame(rng.uniform(1e6, 1e8, (40, 3)), index=dates, columns=["A", "B", "C"])
        panel.iloc[5:30, 1] = 0.0  # B rarely trades: fewer than 10 traded days before the last date
        panel.iloc[[3, 9, 20], 0] = np.nan
        long = panel.stack().rename("amount").rename_axis(["datetime", "instrument"]).reset_index()
        expected = prior_mean(long[long["amount"] > 0], "amount").set_index(["datetime", "instrument"])["amount"]
        mine = core()["gru_prior_amount"](panel, dates[-1], ["A", "B", "C"])
        for code, value in zip(["A", "B", "C"], mine, strict=True):
            theirs = expected.get((dates[-1], code), np.nan)
            if np.isnan(theirs):
                self.assertTrue(np.isnan(value))
            else:
                self.assertAlmostEqual(value, theirs, places=4)

    def test_blend_matches_the_backtest_blend(self):
        script = export_gru._load(ROOT / "scripts/analysis/minute_gru.py", "minute_gru_script_test")
        rng = np.random.default_rng(2)
        codes = [f"S{k}" for k in range(30)]
        gru, jq = pd.Series(rng.normal(size=30), index=codes), pd.Series(rng.normal(size=30), index=codes)
        frame = pd.DataFrame({"datetime": pd.Timestamp("2026-12-08"), "instrument": codes, "g": gru.values,
                              "j": jq.values})
        expected = pd.Series(script.blend(frame, "g", "j").to_numpy(), index=codes)
        pd.testing.assert_series_equal(core()["gru_blend"](gru, jq).sort_index(), expected.sort_index(),
                                       check_names=False)


@unittest.skipUnless(importlib.util.find_spec("torch") is not None, "PyTorch is required")
class ForwardTest(unittest.TestCase):
    def test_numpy_forward_matches_torch(self):
        from rquant.workflow.minute_gru import DailyGRU

        rng = np.random.default_rng(4)
        x = rng.normal(size=(64, 48, 9)).astype(np.float32)
        net = DailyGRU(9, seed=0, hidden=16, linear=(12, 6), device="cpu")
        expected = net.predict(x)
        params = {name: value.detach().numpy() for name, value in net.net.state_dict().items()}
        model = {"mean": [0.0] * 9, "std": [1.0] * 9,
                 "seeds": [{"params": {name: export_gru.pack(value) for name, value in params.items()}}]}
        mine = core()["gru_scores"](model, x)
        self.assertGreater(np.corrcoef(mine, expected)[0, 1], 0.9999)
        np.testing.assert_allclose(mine, expected, atol=2e-3)


class BundleTest(unittest.TestCase):
    def test_live_bundle_builds_with_the_gru_scoring_last(self):
        tiny = {"run": "test", "prediction_year": 2026, "mean": [0.0] * 9, "std": [1.0] * 9, "seeds": []}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "gru.json"
            path.write_text(json.dumps(tiny), encoding="ascii")
            source = build_microcap_gru.build_live(path)
        self.assertIn('LIVE_UNIVERSE = "main"', source)
        self.assertIn("LIVE_DRY_RUN = True", source)
        gru, pool = source.index("def gru_blend"), source.index("_blend_plan_scores = plan_scores")
        self.assertLess(source.rindex("def plan_scores(inputs, last, clock):\n    \"\"\"The GRU"), pool)
        self.assertLess(gru, pool)


class PackingTest(unittest.TestCase):
    """PTrade refuses to save a strategy with a shell word such as rm anywhere, also inside the weights' text."""

    def test_packed_weights_are_one_word_each_and_decode_to_the_same_bits(self):
        rng = np.random.default_rng(1)
        item = export_gru.pack(rng.normal(0, 0.5, (64, 700)))
        self.assertRegex(item[1], "[+/]")
        packed = build_microcap_gru.packed(item)
        self.assertRegex(packed[1], r"\A\w+=*\Z")
        mine, original = core()["gru_array"](packed), core()["gru_array"](item)
        self.assertEqual(mine.shape, (64, 700))
        self.assertEqual(mine.tobytes(), original.tobytes())

    def test_a_shell_word_stops_the_build(self):
        build_microcap_gru.check_words("form = 'norm rm_x'\n")
        with self.assertRaisesRegex(ValueError, "rm"):
            build_microcap_gru.check_words("x = 'Ww/rm+BR'\n")


def tiny_gru(hidden: int = 4, seed: int = 0) -> dict:
    """A random one-seed GRU_MODEL with ``hidden`` units, as export_gru packs it."""
    rng = np.random.default_rng(seed)
    shapes = {"gru.weight_ih_l0": (3 * hidden, 9), "gru.weight_hh_l0": (3 * hidden, hidden),
              "gru.bias_ih_l0": (3 * hidden,), "gru.bias_hh_l0": (3 * hidden,), "head.1.weight": (3, hidden),
              "head.1.bias": (3,), "head.4.weight": (1, 3), "head.4.bias": (1,)}
    params = {name: export_gru.pack(rng.normal(0, 0.5, shape)) for name, shape in shapes.items()}
    return {"run": "fake-gru", "prediction_year": 2011, "mean": [0.0] * 9, "std": [1.0] * 9,
            "seeds": [{"seed": 0, "params": params}]}


def fake_minutes(close: float, day: str, fields, seed: int):
    """241 one-minute bars of ``day`` (09:30 auction, 09:31-11:30, 13:01-15:00) around ``close``."""
    rng = np.random.default_rng(seed)
    times = [930] + [h * 100 + m for h, m in ((9 + (30 + k) // 60, (30 + k) % 60) for k in range(1, 121))]
    times += [h * 100 + m for h, m in ((13 + k // 60, k % 60) for k in range(1, 121))]
    price = close * np.exp(np.cumsum(rng.normal(0, 0.001, len(times))))
    columns = {"open": price, "high": price * 1.001, "low": price * 0.999, "close": price,
               "volume": rng.integers(1, 50, len(times)) * 100.0}
    columns["money"] = columns["volume"] * price
    bars = np.zeros(len(times), dtype=[("datetime", "<i8")] + [(name, "<f8") for name in fields])
    bars["datetime"] = [int(day) * 1_000_000 + t * 100 for t in times]
    for name in fields:
        bars[name] = columns[name]
    return bars


class GRULive:
    """The micro-cap GRU/jq240 live bundle on the jq240 tests' fake market, with ``tiny_gru`` and 1-minute bars."""

    def __init__(self, positions: dict, pool: int = 2, source: str = "after_close") -> None:
        import test_ptrade_main_blend as tmb

        self.live = tmb.MicrocapLive(positions, pool=pool)
        live = self.live
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "gru.json"
            path.write_text(json.dumps(tiny_gru()), encoding="ascii")
            source_code = build_microcap_gru.build_live(path)
        names: dict = {"log": live.logger, "g": live.g}
        exec(compile(source_code, "gru_live_bundle", "exec"), names)  # noqa: S102 - our own generated file
        fake = live.fake
        self.minute_calls = 0

        def get_price(security, start_date=None, end_date=None, frequency="1d", fields=None, fq=None, count=None,
                      is_dict=False):
            if frequency != "1m":
                return fake.get_price(security, start_date=start_date, end_date=end_date, frequency=frequency,
                                      fields=fields, fq=fq, count=count, is_dict=is_dict)
            if start_date >= live.names["beijing_clock"]()[:8]:
                return None  # PTrade logs "start_date ... " and gives nothing for the day itself, also after the close
            return minute_bars(security, start_date, fields)

        def get_history(count, frequency="1d", field=None, security_list=None, fq=None, include=False, fill="nan",
                        is_dict=False):
            data = minute_bars(security_list, live.names["beijing_clock"]()[:8], field)
            return {code: bars[-count:] for code, bars in data.items()}

        def minute_bars(codes, day, fields):
            self.minute_calls += 1
            return {code: fake_minutes(float(fake.bars[code]["close"].iloc[-1]), day, fields, number)
                    for number, code in enumerate(codes) if code in fake.bars}

        for name in ("get_trade_days", "get_Ashares", "get_fundamentals", "get_stock_info", "get_stock_status"):
            names[name] = getattr(fake, name)
        names["get_price"], names["get_history"] = get_price, get_history
        kept = {key: live.names[key] for key in ("beijing_clock", "get_snapshot", "order", "get_all_orders",
                                                 "run_daily", "get_user_name", "MODEL", "LIVE_DAYS",
                                                 "LIVE_CAPITAL", "LIVE_DRY_RUN", "LIVE_TOPK", "LIVE_N_DROP",
                                                 "MARKET_MIN_STOCKS", "MICROCAP_POOL", "MICROCAP_MIN_AMOUNT")}
        names.update(kept)
        names.update(GRU_MINUTE_SOURCE=source)
        live.names = names


def check_cut_session(test, live) -> None:
    """At 15:10 PTrade only has the planned session's bars up to 14:00; at 15:40 it has them all."""
    whole = live.names["get_history"]

    def cut(count, **kwargs):
        return {code: bars[bars["datetime"] <= 20110701140000] for code, bars in whole(count, **kwargs).items()}

    live.names["get_history"] = cut
    live.run("initialize", "20110701080000")
    live.run("rq_session_close", "20110701151000")
    test.assertTrue(any("live.error" in line and "minute bars of 20110701" in line for line in live.lines()),
                    live.lines()[-6:])
    test.assertFalse(getattr(live.g, "rq_plan", None))
    live.names["get_history"] = whole
    live.run("rq_session_close", "20110701154000")
    test.assertEqual("20110701", live.g.rq_plan["date"])


class FillGapsTest(unittest.TestCase):
    def test_empty_minutes_get_the_last_close_and_no_volume(self):
        empty = float("nan")
        bars = (np.array([571, 572, 573, 574]), np.array([empty, 10.0, empty, 11.0]),
                np.array([empty, 10.2, empty, 11.0]),
                np.array([empty, 9.9, empty, 10.8]), np.array([empty, 10.1, empty, 10.9]),
                np.array([empty, 300.0, empty, 100.0]), np.array([empty, 3030.0, empty, 1090.0]))
        filled = core()["gru_fill_gaps"](bars)
        self.assertEqual([572, 573, 574], filled[0].tolist())
        self.assertEqual([[10.0, 10.1, 11.0], [10.2, 10.1, 11.0], [9.9, 10.1, 10.8], [10.1, 10.1, 10.9]],
                         [prices.tolist() for prices in filled[1:5]])
        self.assertEqual([[300.0, 0.0, 100.0], [3030.0, 0.0, 1090.0]], [traded.tolist() for traded in filled[5:]])


class LiveBundleTest(unittest.TestCase):
    def test_gru_bundle_plans_from_minute_bars_and_buys_inside_the_pool(self):
        runner = GRULive({"600002.SS": (300, 300)}, pool=2)
        live = runner.live
        live.run("initialize", "20110701080000")
        live.run("rq_session_close", "20110701151000")
        lines = live.lines()
        self.assertFalse(any("error" in line for line in lines), lines[-8:])
        self.assertGreater(runner.minute_calls, 0)
        self.assertTrue(any(line.startswith("[RQ] gru.scored=") for line in lines), lines[-12:])
        self.assertTrue(any(line.startswith("[RQ] live.microcap_pool=2 stocks, 2 scored") for line in lines))
        live.run("rq_auction", "20110704092100")
        buys = {code for code, amount, _ in live.sent if amount > 0}
        top = next(line for line in live.lines() if line.startswith("[RQ] live.top10_microcap="))
        picked = {code.replace(".SH", ".SS") for code in top.split("=")[1].split(",")}
        self.assertTrue(buys and buys <= picked)

    def test_gru_bundle_without_minute_bars_does_not_plan(self):
        runner = GRULive({"600002.SS": (300, 300)}, pool=2)
        live = runner.live
        live.names["get_history"] = lambda count, **kw: {}
        live.run("initialize", "20110701080000")
        live.run("rq_session_close", "20110701151000")
        self.assertTrue(any("minute bars of 20110701" in line for line in live.lines()), live.lines()[-6:])
        self.assertFalse(getattr(live.g, "rq_plan", None))

    def test_a_morning_plan_takes_the_finished_session_from_get_price(self):
        live = GRULive({"600002.SS": (300, 300)}, pool=2).live
        live.names["get_history"] = lambda count, **kw: {}
        live.run("initialize", "20110701080000")
        live.run("rq_prepare", "20110701091200")
        self.assertEqual("20110630", live.g.rq_plan["date"])

    def test_a_session_cut_short_is_not_planned_until_its_minute_bars_are_complete(self):
        runner = GRULive({"600002.SS": (300, 300)}, pool=2)
        check_cut_session(self, runner.live)

    def test_intraday_source_schedules_the_collection(self):
        runner = GRULive({"600002.SS": (300, 300)}, source="intraday")
        runner.live.run("initialize", "20110701080000")
        self.assertIn(("rq_gru_collect", "09:35"), runner.live.jobs)
        self.assertIn(("rq_gru_collect", "15:00"), runner.live.jobs)


if __name__ == "__main__":
    unittest.main()
