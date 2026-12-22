from __future__ import annotations

import importlib.util
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from rquant.data.collector import TushareCollector
from rquant.data.minutes import (
    HF_MIN_STATISTICS,
    MINUTE_DAILY_NAMES,
    SYNC_INDEX,
    MinuteDailyBuilder,
    bar_end_times,
    intraday_bars,
    load_intraday_bars,
    minute_daily_panels,
    minute_daily_stats,
    minute_partition,
    minute_slots,
    plan_minute_months,
    sync_minutes,
)
from rquant.errors import DataContractError
from rquant.factors.catalog import get_catalog
from rquant.factors.engine import FactorBuildConfig, KunQuantFactorEngine, cpp_compiler_available
from rquant.factors.libraries.hf_min import HF_MIN, HF_MIN_NAMES, HFMinLibrary
from rquant.factors.libraries.registry import get_library_registry

KUNQUANT_READY = importlib.util.find_spec("KunQuant") is not None and cpp_compiler_available()


def session_stamps(day: str) -> list[pd.Timestamp]:
    """Tushare bar end times of one day: the 09:30 auction, 09:31-11:30 and 13:01-15:00."""
    base = pd.Timestamp(day)
    morning = [base + pd.Timedelta(hours=9, minutes=30 + offset) for offset in range(121)]
    afternoon = [base + pd.Timedelta(hours=13, minutes=1 + offset) for offset in range(120)]
    return morning + afternoon


def minute_frame(code: str, day: str, seed: int, *, skip: tuple[int, ...] = ()) -> pd.DataFrame:
    """One stock-day of raw ``stk_mins`` rows, newest first like Tushare, with the minutes in ``skip`` missing."""
    rng = np.random.default_rng(seed)
    stamps = session_stamps(day)
    returns = rng.normal(0.0, 0.002, len(stamps))
    close = 10.0 * np.exp(np.cumsum(returns))
    volume = rng.integers(1, 50, len(stamps)).astype(float) * 100.0
    frame = pd.DataFrame(
        {
            "ts_code": code,
            "trade_time": [stamp.strftime("%Y-%m-%d %H:%M:%S") for stamp in stamps],
            "open": close * (1.0 + rng.normal(0.0, 0.0005, len(stamps))),
            "close": close,
            "high": close * 1.001,
            "low": close * 0.999,
            "vol": volume,
            "amount": volume * close,
        }
    )
    frame = frame.drop(index=list(skip))
    return frame.iloc[::-1].reset_index(drop=True)


class MinuteStatisticsTests(unittest.TestCase):
    def test_slots_follow_tushare_bar_end_times(self) -> None:
        stamps = pd.to_datetime(
            ["2024-01-02 09:25", "2024-01-02 09:30", "2024-01-02 09:31", "2024-01-02 11:30", "2024-01-02 13:00",
             "2024-01-02 13:01", "2024-01-02 14:59", "2024-01-02 15:00", "2024-01-02 15:01"]
        )
        self.assertEqual([0, 0, 1, 120, 121, 121, 239, 240, 240], minute_slots(stamps).tolist())

    # Break caught: statistics that misplace the auction bars, use other days' bars or mis-weight the minutes.
    def test_statistics_match_direct_definitions(self) -> None:
        frame = pd.concat(
            [minute_frame("600000.SH", "2024-01-02", 1), minute_frame("600000.SH", "2024-01-03", 2),
             minute_frame("000001.SZ", "2024-01-02", 3, skip=(5, 6, 7))],
            ignore_index=True,
        )
        stats = minute_daily_stats(frame).set_index(["instrument", "datetime"])
        self.assertEqual(3, len(stats))
        self.assertEqual(MINUTE_DAILY_NAMES, tuple(stats.columns))

        day = minute_frame("600000.SH", "2024-01-03", 2).iloc[::-1].reset_index(drop=True)
        price = day["close"].to_numpy()
        volume = day["vol"].to_numpy()
        amount = day["amount"].to_numpy()
        r = np.diff(np.log(price))
        v = volume[1:]
        row = stats.loc[("SH600000", pd.Timestamp("2024-01-03"))]
        rv = math.sqrt((r**2).sum())
        self.assertAlmostEqual(rv, row["rv"])
        self.assertAlmostEqual(math.sqrt(240) * (r**3).sum() / rv**3, row["rskew"])
        self.assertAlmostEqual(240 * (r**4).sum() / rv**4, row["rkurt"])
        self.assertAlmostEqual((r[r < 0] ** 2).sum() / rv**2, row["down_share"])
        bipower = math.pi / 2 * (np.abs(r[1:]) * np.abs(r[:-1])).sum()
        self.assertAlmostEqual(max(rv**2 - bipower, 0.0) / rv**2, row["jump_share"])
        self.assertAlmostEqual(math.log(price[30] / price[0]), row["ret_open30"])
        self.assertAlmostEqual(math.log(price[240] / price[210]), row["ret_close30"])
        self.assertAlmostEqual(math.log(price[240] / price[120]), row["ret_pm"])
        self.assertAlmostEqual(volume[0] / volume.sum(), row["auction_open_share"])
        self.assertAlmostEqual(volume[240] / volume.sum(), row["auction_close_share"])
        self.assertAlmostEqual(volume[:31].sum() / volume.sum(), row["vol_open30_share"])
        self.assertAlmostEqual(volume[211:].sum() / volume.sum(), row["vol_close30_share"])
        self.assertAlmostEqual(((v / v.sum()) ** 2).sum(), row["vol_hhi"])
        self.assertAlmostEqual(np.corrcoef(price[1:], v)[0, 1], row["corr_pv"])
        self.assertAlmostEqual(np.corrcoef(r, v)[0, 1], row["corr_rv"])
        self.assertAlmostEqual(np.corrcoef(np.abs(r), v)[0, 1], row["corr_absr_v"])
        self.assertAlmostEqual(math.log(price[240] / price[0]) / np.abs(r).sum(), row["efficiency"])
        top = np.argsort(-v, kind="stable")[:24]
        self.assertAlmostEqual(r[top].sum(), row["ret_high_vol"])
        self.assertAlmostEqual(r.sum() - r[top].sum(), row["ret_low_vol"])
        self.assertAlmostEqual(math.log(price[240] / (amount.sum() / volume.sum())), row["vwap_gap"])
        self.assertAlmostEqual(np.abs(r).sum() / (amount.sum() / 1e8), row["illiq"])
        self.assertAlmostEqual(r.max(), row["max_ret"])
        self.assertAlmostEqual(r.min(), row["min_ret"])
        self.assertAlmostEqual((r > 0).sum() / (r != 0).sum(), row["up_share"])
        self.assertAlmostEqual(1.0, row["traded_share"])

        # Smart money: minutes by |r| / sqrt(v) until they reach 20% of the minutes' volume, crossing minute included.
        score = np.abs(r) / np.sqrt(v)
        order = np.argsort(-score, kind="stable")
        before = np.cumsum(v[order]) - v[order]
        chosen = order[before < 0.2 * v.sum()]
        smart = amount[1:][chosen].sum() / v[chosen].sum()
        self.assertAlmostEqual(smart / (amount.sum() / volume.sum()), row["smart_q"])

        # Missing minutes carry the last close forward with no volume.
        gappy = stats.loc[("SZ000001", pd.Timestamp("2024-01-02"))]
        self.assertAlmostEqual(237 / 240, gappy["traded_share"])

    def test_days_without_enough_trading_have_no_distribution_statistics(self) -> None:
        frame = minute_frame("600000.SH", "2024-01-02", 4).iloc[::-1].reset_index(drop=True)
        thin = frame.iloc[[0, 5, 9, 240]].copy()
        stats = minute_daily_stats(thin)
        self.assertEqual(1, len(stats))
        self.assertTrue(np.isnan(stats["rskew"].iloc[0]))
        self.assertTrue(np.isfinite(stats["rv"].iloc[0]))
        silent = frame.assign(vol=0.0, amount=0.0)
        self.assertTrue(minute_daily_stats(silent).empty)


class IntradayBarTests(unittest.TestCase):
    def test_bar_end_times_cover_both_sessions(self) -> None:
        self.assertEqual(
            ["10:00", "10:30", "11:00", "11:30", "13:30", "14:00", "14:30", "15:00"], bar_end_times(30)
        )
        self.assertEqual(["11:30", "15:00"], bar_end_times(120))
        with self.assertRaises(ValueError):
            bar_end_times(7)

    # Break caught: auctions put in their own bar or a neighbouring one, bars that mix days, unsorted minutes
    # (Tushare sends newest first) giving the wrong open/close.
    def test_thirty_minute_bars_hold_the_auctions_and_add_up_to_the_day(self) -> None:
        days = [minute_frame("600000.SH", "2024-01-02", 1), minute_frame("600000.SH", "2024-01-03", 2)]
        frame = pd.concat(days, ignore_index=True)
        bars = intraday_bars(frame, 30)
        self.assertEqual(16, len(bars))
        self.assertEqual({"SH600000"}, set(bars["instrument"]))
        first_day = bars[bars["datetime"].dt.normalize() == pd.Timestamp("2024-01-02")].set_index("datetime")
        self.assertEqual(pd.Timestamp("2024-01-02 10:00"), first_day.index[0])
        self.assertEqual(pd.Timestamp("2024-01-02 15:00"), first_day.index[-1])
        raw = days[0].iloc[::-1].reset_index(drop=True)  # oldest first
        stamps = pd.to_datetime(raw["trade_time"])
        # The first bar opens at the 09:30 auction print and runs to 10:00 (31 rows).
        self.assertAlmostEqual(raw["open"].iloc[0], first_day["open"].iloc[0])
        opening = raw[stamps <= "2024-01-02 10:00"]
        self.assertEqual(31, len(opening))
        self.assertAlmostEqual(opening["vol"].sum(), first_day["volume"].iloc[0])
        self.assertAlmostEqual(opening["high"].max(), first_day["high"].iloc[0])
        self.assertAlmostEqual(opening["close"].iloc[-1], first_day["close"].iloc[0])
        # The 13:30 bar starts at 13:01, not with the morning's last minute.
        afternoon = raw[(stamps > "2024-01-02 13:00") & (stamps <= "2024-01-02 13:30")]
        self.assertAlmostEqual(afternoon["amount"].sum(), first_day.loc["2024-01-02 13:30", "amount"])
        # The last bar ends with the closing auction.
        self.assertAlmostEqual(raw["close"].iloc[-1], first_day["close"].iloc[-1])
        self.assertAlmostEqual(raw["vol"].sum(), first_day["volume"].sum())


class FakeMinuteClient:
    def __init__(self) -> None:
        self.calls: list[dict[str, str]] = []

    def stk_mins(self, **query: str) -> pd.DataFrame:
        self.calls.append(query)
        start = pd.Timestamp(query["start_date"]).normalize()
        end = pd.Timestamp(query["end_date"]).normalize()
        days = [day for day in pd.bdate_range(start, end)]
        seed = int(query["ts_code"][:6]) % 1000
        return pd.concat(
            [minute_frame(query["ts_code"], f"{day:%Y-%m-%d}", seed + index) for index, day in enumerate(days)],
            ignore_index=True,
        )


def write_canonical_bars(root: Path) -> None:
    dates = pd.bdate_range("2024-01-02", "2024-03-29")
    rows = []
    for instrument in ("SH600000", "SZ000001", "SZ300750"):
        for day in dates:
            rows.append({"instrument": instrument, "datetime": day, "raw_volume": 1000.0})
    frame = pd.DataFrame(rows)
    frame.loc[(frame["instrument"] == "SZ000001") & (frame["datetime"] >= "2024-03-01"), "raw_volume"] = 0.0
    target = root / "bars" / "year=2024" / "bars.parquet"
    target.parent.mkdir(parents=True)
    frame.to_parquet(target, index=False)


class MinutePipelineTests(unittest.TestCase):
    # Break caught: requests for boards outside the universe or untraded months, an index that loses partitions, a
    # build that rereads unchanged months, and panels that read statistics from outside their dates.
    def test_plan_sync_build_and_load(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            canonical, raw = root / "canonical", root / "raw"
            write_canonical_bars(canonical)
            plan = plan_minute_months(canonical, ("SH60", "SZ00"), pd.Timestamp("2024-01-15").date(),
                                      pd.Timestamp("2024-03-29").date())
            self.assertEqual(
                [("SH600000", "202401"), ("SZ000001", "202401"), ("SH600000", "202402"), ("SZ000001", "202402"),
                 ("SH600000", "202403")],
                list(zip(plan["instrument"], plan["month"], strict=True)),
            )
            self.assertEqual(pd.Timestamp("2024-01-15"), plan["first_day"].iloc[0])

            client = FakeMinuteClient()
            collector = TushareCollector(raw, client=client, max_requests_per_minute=10_000)
            manifest = sync_minutes(collector, plan, workers=2)
            self.assertEqual(5, manifest["requests"])
            self.assertEqual(5, manifest["fetched"])
            self.assertEqual({"ts_code": "600000.SH", "freq": "1min", "start_date": "2024-01-01 09:00:00",
                              "end_date": "2024-01-31 15:30:00"},
                             next(call for call in client.calls if call["ts_code"] == "600000.SH"))
            # A partition cached on another machine records that machine's absolute path in its manifest.
            moved = raw / "stk_mins" / minute_partition("SH600000", "202401") / "manifest.json"
            record = json.loads(moved.read_text(encoding="utf-8"))
            record["path"] = "D:/old-machine/data/raw/stk_mins/elsewhere/data.parquet"
            moved.write_text(json.dumps(record), encoding="utf-8")
            again = sync_minutes(collector, plan, workers=1)
            self.assertEqual(5, again["cached"])
            index = pd.read_parquet(raw / SYNC_INDEX)
            self.assertTrue(all((raw / path).exists() for path in index["path"]))
            self.assertEqual(5, len(pd.read_parquet(raw / SYNC_INDEX)))

            bars = load_intraday_bars(
                raw, ["SH600000"], pd.Timestamp("2024-02-01").date(), pd.Timestamp("2024-02-29").date(), workers=1
            )
            february = pd.bdate_range("2024-02-01", "2024-02-29")
            self.assertEqual(8 * len(february), len(bars))
            self.assertEqual({"SH600000"}, set(bars["instrument"]))
            self.assertEqual(pd.Timestamp("2024-02-29 15:00"), bars["datetime"].max())

            builder = MinuteDailyBuilder(raw, canonical)
            built = builder.build(workers=1)
            self.assertEqual(3, built["months"])
            self.assertEqual(3, built["built"])
            self.assertEqual(0, builder.build(workers=1)["built"])

            dates = pd.bdate_range("2024-02-26", "2024-03-05")
            instruments = pd.Index(["SH600000", "SZ000001", "SZ000002"])
            panels, hashes = minute_daily_panels(canonical, dates, instruments)
            self.assertEqual({f"mf_{name}" for name in MINUTE_DAILY_NAMES}, set(panels))
            rv = panels["mf_rv"]
            self.assertTrue(np.isfinite(rv["SH600000"]).all())
            self.assertTrue(rv["SZ000002"].isna().all())
            self.assertTrue(np.isfinite(rv.loc[:"2024-02-29", "SZ000001"]).all())
            self.assertTrue(rv.loc["2024-03-01":, "SZ000001"].isna().all())
            self.assertIn("minute_daily", hashes)

            # A changed statistics file is refused.
            month_file = canonical / "minute_daily" / "month=202403" / "data.parquet"
            pd.read_parquet(month_file).head(1).to_parquet(month_file, index=False)
            with self.assertRaises(DataContractError):
                minute_daily_panels(canonical, dates, instruments)

    def test_build_refuses_an_incomplete_sync(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "raw").mkdir()
            (root / "raw" / "stk_mins_manifest.json").write_text(json.dumps({"status": "running"}), encoding="utf-8")
            with self.assertRaises(DataContractError):
                MinuteDailyBuilder(root / "raw", root / "canonical").build(workers=1)


class HFMinCatalogTests(unittest.TestCase):
    def test_catalog_is_registered_with_stable_names(self) -> None:
        catalog = get_catalog()
        names = catalog.canonical_names("hf_min")
        self.assertEqual(44, len(names))
        self.assertEqual(("hfm_001", "hfm_044"), (names[0], names[-1]))
        self.assertEqual(len(set(HF_MIN_NAMES)), len(HF_MIN_NAMES))
        self.assertEqual(1791, len(catalog.specs))
        self.assertEqual("kunquant", HFMinLibrary.backend)
        # Every statistic is published at least as a 20-day mean.
        self.assertEqual({f"{name}_20" for name in HF_MIN_STATISTICS}, {n for n in HF_MIN_NAMES if n.endswith("_20")})

    def test_union_selection_holds_every_jq240_and_hf_min_column(self) -> None:
        registry = get_library_registry()
        selection = registry.selection("jq240_hf_min")
        catalog = get_catalog()
        self.assertEqual(
            catalog.canonical_names("jq240") + catalog.canonical_names("hf_min"), selection.canonical_names
        )
        self.assertFalse(selection.criteria["returns_used"])


def synthetic_inputs(days: int = 160, stocks: int = 4, seed: int = 5) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2023-01-02", periods=days, name="datetime")
    instruments = pd.Index([f"SH{600000 + index}" for index in range(stocks)], name="instrument")
    close = pd.DataFrame(10.0 + rng.normal(0, 0.1, (days, stocks)).cumsum(axis=0), index=dates, columns=instruments)
    close.iloc[40:55, 1] = np.nan  # suspended
    close.iloc[:30, 2] = np.nan  # listed late
    inputs: dict[str, pd.DataFrame] = {"close": close}
    for name in MINUTE_DAILY_NAMES:
        values = pd.DataFrame(rng.normal(0.0, 1.0, (days, stocks)), index=dates, columns=instruments)
        values = values.mask(rng.random((days, stocks)) < 0.1)  # days without minute bars
        values.iloc[45, 1] = 3.0  # a statistic on a suspended day must be ignored
        inputs[f"mf_{name}"] = values
    inputs["mf_rv"] = inputs["mf_rv"].abs() + 0.01
    return inputs


def expected(inputs: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    trading = inputs["close"].notna()
    result = {}
    for name, field, transform, window, minimum, _ in HF_MIN:
        value = inputs[f"mf_{field}"].where(trading)
        if transform == "mean":
            out = value.rolling(window, min_periods=minimum).mean()
        elif transform == "day":
            out = value
        elif transform == "std":
            out = value.rolling(window, min_periods=minimum).std()
        else:
            out = value / value.rolling(window, min_periods=minimum).mean()
        result[name] = out.where(trading)
    return result


@unittest.skipUnless(KUNQUANT_READY, "KunQuant and a C++ compiler are required")
class HFMinCalculationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.temporary = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls.engine = KunQuantFactorEngine(cls.temporary.name, FactorBuildConfig(factor_set="hf_min", workers=2))
        cls.module = cls.engine.compile()
        cls.inputs = synthetic_inputs()
        cls.outputs = cls.calculate(cls.inputs)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.temporary.cleanup()

    @classmethod
    def calculate(cls, inputs: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
        close = inputs["close"]
        output = cls.engine.run({name: value.to_numpy(dtype=float) for name, value in inputs.items()},
                                module=cls.module)
        return {
            spec.source_name: pd.DataFrame(output[spec.canonical_name], index=close.index, columns=close.columns)
            for spec in HFMinLibrary().specs
        }

    def test_outputs_match_pandas_rolling_definitions(self) -> None:
        reference = expected(self.inputs)
        for name in HF_MIN_NAMES:
            np.testing.assert_allclose(self.outputs[name].to_numpy(), reference[name].to_numpy(), rtol=1e-9,
                                       atol=1e-12, equal_nan=True, err_msg=name)

    def test_outputs_are_aligned_and_missing_without_a_quote(self) -> None:
        close = self.inputs["close"]
        for name in HF_MIN_NAMES:
            panel = self.outputs[name]
            self.assertEqual(close.shape, panel.shape, name)
            self.assertTrue(np.isfinite(panel.to_numpy()).any(), name)
            self.assertFalse(np.isinf(panel.to_numpy()).any(), name)
            self.assertTrue(panel.where(close.isna()).isna().all().all(), name)

    # Break caught: a rolling statistic that reads a later day's minute statistics.
    def test_no_output_uses_information_after_its_row(self) -> None:
        dates = self.inputs["close"].index
        for cut in (60, 120):
            last = dates[cut]
            past = self.calculate({key: value.loc[:last] for key, value in self.inputs.items()})
            for name in HF_MIN_NAMES:
                np.testing.assert_allclose(past[name].to_numpy(), self.outputs[name].loc[:last].to_numpy(),
                                           rtol=1e-9, atol=1e-12, equal_nan=True, err_msg=name)


if __name__ == "__main__":
    unittest.main()
