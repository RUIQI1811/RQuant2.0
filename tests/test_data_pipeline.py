from __future__ import annotations

import importlib.util
import io
import json
import tempfile
import unittest
import warnings
from contextlib import redirect_stderr
from datetime import date
from pathlib import Path
from unittest.mock import patch

from rquant.data.canonical import CanonicalBuilder
from rquant.data.collector import RequestRateLimiter, TushareCollector
from rquant.data.qlib_builder import QlibProviderBuilder
from rquant.errors import DataContractError
from rquant.io import atomic_write_json
from rquant.workflow.backtest import PortfolioBacktestRunner, PortfolioConfig

HAS_PARQUET = importlib.util.find_spec("pandas") is not None and importlib.util.find_spec("pyarrow") is not None


@unittest.skipUnless(HAS_PARQUET, "pandas and pyarrow are required")
class DataPipelineTests(unittest.TestCase):
    def setUp(self) -> None:
        import pandas as pd

        self.pd = pd
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.raw = self.root / "raw"
        self.canonical = self.root / "canonical"
        self.qlib = self.root / "qlib"
        atomic_write_json(self.raw / "sync_manifest.json", {"status": "complete", "fingerprint": "fixture-v1"})
        self._write_raw_fixture()

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def _write(self, endpoint: str, frame: object) -> None:
        path = self.raw / endpoint / "fixture" / "data.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(path, index=False)

    def _write_raw_fixture(self) -> None:
        pd = self.pd
        self._write(
            "daily",
            pd.DataFrame(
                [
                    ["000001.SZ", "20200102", 10.0, 11.0, 9.0, 10.0, 9.5, 1.0, 2.0],
                    # 000001.SZ is suspended on 2020-01-03 and therefore absent from daily.
                    ["000002.SZ", "20200103", 20.0, 21.0, 19.0, 20.0, 20.0, 2.0, 4.0],
                    ["000001.SZ", "20200106", 12.0, 12.5, 11.5, 12.0, 10.0, 3.0, 6.0],
                    ["000002.SZ", "20200106", 20.5, 21.0, 20.0, 20.5, 20.0, 2.0, 4.1],
                ],
                columns=["ts_code", "trade_date", "open", "high", "low", "close", "pre_close", "vol", "amount"],
            ),
        )
        self._write(
            "adj_factor",
            pd.DataFrame(
                [
                    ["000001.SZ", "20200102", 2.0],
                    ["000002.SZ", "20200103", 1.0],
                    ["000001.SZ", "20200106", 2.4],
                    ["000002.SZ", "20200106", 1.0],
                ],
                columns=["ts_code", "trade_date", "adj_factor"],
            ),
        )
        self._write(
            "daily_basic",
            pd.DataFrame(
                [
                    ["000001.SZ", "20200102", 10.0],
                    ["000002.SZ", "20200103", 20.0],
                    ["000001.SZ", "20200106", 12.0],
                    ["000002.SZ", "20200106", 20.5],
                ],
                columns=["ts_code", "trade_date", "total_mv"],
            ),
        )
        self._write(
            "stk_limit",
            pd.DataFrame(
                [
                    ["000001.SZ", "20200102", 10.0, 9.0],
                    ["000002.SZ", "20200103", 22.0, 18.0],
                    ["000001.SZ", "20200106", 13.2, 10.8],
                    ["000002.SZ", "20200106", 22.0, 18.0],
                ],
                columns=["ts_code", "trade_date", "up_limit", "down_limit"],
            ),
        )
        self._write(
            "stock_basic",
            pd.DataFrame(
                [
                    ["000001.SZ", "000001", "A", "19910101", None, "L"],
                    ["000002.SZ", "000002", "B", "19910101", None, "L"],
                ],
                columns=["ts_code", "symbol", "name", "list_date", "delist_date", "list_status"],
            ),
        )
        self._write(
            "index_member_all",
            pd.DataFrame(
                [
                    ["000001.SZ", "20100101", None, "L1", "L2A", "L3A"],
                    ["000002.SZ", "20100101", None, "L1", "L2B", "L3B"],
                ],
                columns=["ts_code", "in_date", "out_date", "l1_code", "l2_code", "l3_code"],
            ),
        )
        self._write(
            "index_weight",
            pd.DataFrame(
                [
                    ["399300.SZ", "000001.SZ", "20200102", 1.0],
                    ["399300.SZ", "000002.SZ", "20200103", 1.0],
                    ["399300.SZ", "000001.SZ", "20200106", 1.0],
                    ["399300.SZ", "000002.SZ", "20200106", 1.0],
                ],
                columns=["index_code", "con_code", "trade_date", "weight"],
            ),
        )
        self._write(
            "trade_cal",
            pd.DataFrame(
                [["20200102", 1], ["20200103", 1], ["20200106", 1], ["20200107", 1]],
                columns=["cal_date", "is_open"],
            ),
        )
        self._write(
            "index_daily",
            pd.DataFrame(
                [
                    ["399300.SZ", "20200102", 4000.0, 4010.0, 3990.0, 4000.0, 1.0, 1.0, 0.0],
                    ["399300.SZ", "20200103", 4000.0, 4020.0, 3980.0, 4010.0, 1.0, 1.0, 0.25],
                    ["399300.SZ", "20200106", 4010.0, 4030.0, 4000.0, 4020.0, 1.0, 1.0, 0.25],
                ],
                columns=["ts_code", "trade_date", "open", "high", "low", "close", "vol", "amount", "pct_chg"],
            ),
        )

    def test_units_adjustment_membership_and_limits(self) -> None:
        import numpy as np

        manifest = CanonicalBuilder(self.raw, self.canonical).build()
        self.assertEqual("complete", manifest["status"])
        bars = self.pd.read_parquet(self.canonical / "bars")
        first = bars[(bars["instrument"] == "SZ000001") & (bars["datetime"] == self.pd.Timestamp("2020-01-02"))].iloc[0]
        self.assertEqual(100.0, first.raw_volume)
        self.assertEqual(2_000.0, first.raw_amount)
        self.assertEqual(20.0, first.raw_vwap)
        self.assertAlmostEqual(1.0, first.close)
        self.assertAlmostEqual(first.raw_close, first.close / first.factor)
        self.assertEqual(100_000.0, first.cap)
        self.assertTrue(first.limit_buy)
        self.assertTrue(first.in_csi300)
        self.assertTrue(np.isfinite(first.sector))

    def _write_name_history(self) -> None:
        pd = self.pd
        manifest = json.loads((self.raw / "sync_manifest.json").read_text(encoding="utf-8"))
        atomic_write_json(self.raw / "sync_manifest.json", {**manifest, "namechange_snapshot": "2020-01-06"})
        path = self.raw / "namechange" / "snapshot=20200106" / "ts_code=fixture" / "data.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            [
                ["000001.SZ", "深发展A", "19910403", "20200105", "19910403"],
                ["000001.SZ", "ST发展", "20200106", None, "20200103"],
                ["000002.SZ", "万科A", "20200103", None, "20200102"],
            ],
            columns=["ts_code", "name", "start_date", "end_date", "ann_date"],
        ).to_parquet(path, index=False)
        stock_basic_path = self.raw / "stock_basic" / "fixture" / "data.parquet"
        stock_basic = pd.read_parquet(stock_basic_path)
        stock_basic.loc[stock_basic["ts_code"].eq("000002.SZ"), "list_date"] = "20200103"
        stock_basic.to_parquet(stock_basic_path, index=False)

    def test_point_in_time_st_flags_and_listing_age(self) -> None:
        self._write_name_history()
        manifest = CanonicalBuilder(self.raw, self.canonical).build()
        self.assertTrue(manifest["st_history"])
        bars = self.pd.read_parquet(self.canonical / "bars").set_index(["instrument", "datetime"]).sort_index()
        day = self.pd.Timestamp
        self.assertFalse(bars.loc[("SZ000001", day("2020-01-02")), "is_st"])
        self.assertTrue(bars.loc[("SZ000001", day("2020-01-06")), "is_st"])
        self.assertFalse(bars.loc[("SZ000002", day("2020-01-06")), "is_st"])
        self.assertEqual(1, bars.loc[("SZ000002", day("2020-01-03")), "listed_days"])
        self.assertEqual(2, bars.loc[("SZ000002", day("2020-01-06")), "listed_days"])
        # Listed in 1991, before the synced calendar: aged with weekdays before 2020-01-02.
        self.assertGreater(bars.loc[("SZ000001", day("2020-01-02")), "listed_days"], 7000)

        QlibProviderBuilder(self.canonical, self.qlib).build()
        main = (self.qlib / "instruments" / "main.txt").read_text(encoding="utf-8")
        # SZ000001 turns ST on 2020-01-06 and SZ000002 is a new listing, so only one member day remains.
        self.assertEqual("SZ000001\t2020-01-02\t2020-01-02\n", main)
        # Both fixture stocks are in Shenzhen.
        self.assertEqual("", (self.qlib / "instruments" / "sh_main.txt").read_text(encoding="utf-8"))
        self.assertEqual(main, (self.qlib / "instruments" / "a_share.txt").read_text(encoding="utf-8"))

    def test_canonical_without_name_history_leaves_st_unknown(self) -> None:
        from rquant.universe import universe_mask

        manifest = CanonicalBuilder(self.raw, self.canonical).build()
        self.assertFalse(manifest["st_history"])
        bars = self.pd.read_parquet(self.canonical / "bars")
        self.assertTrue(bars["is_st"].isna().all())
        self.assertTrue(universe_mask(bars, "csi300").any())
        with self.assertRaisesRegex(DataContractError, "namechange"):
            universe_mask(bars, "main")
        QlibProviderBuilder(self.canonical, self.qlib).build()
        self.assertFalse((self.qlib / "instruments" / "main.txt").exists())

    def test_invalid_ohlc_outside_csi300_is_excluded_and_audited(self) -> None:
        daily_path = self.raw / "daily" / "fixture" / "data.parquet"
        daily = self.pd.read_parquet(daily_path)
        daily.loc[len(daily)] = ["000003.SZ", "20200102", 10.0, 10.0, 10.0, 9.0, 10.0, 1.0, 1.0]
        daily.to_parquet(daily_path, index=False)

        adjustment_path = self.raw / "adj_factor" / "fixture" / "data.parquet"
        adjustment = self.pd.read_parquet(adjustment_path)
        adjustment.loc[len(adjustment)] = ["000003.SZ", "20200102", 1.0]
        adjustment.to_parquet(adjustment_path, index=False)

        manifest = CanonicalBuilder(self.raw, self.canonical).build()

        self.assertEqual(1, manifest["quality"]["excluded_invalid_ohlc_rows"])
        bars = self.pd.read_parquet(self.canonical / "bars")
        self.assertNotIn("SZ000003", set(bars["instrument"]))
        exclusions = self.pd.read_parquet(self.canonical / "quality" / "ohlc_exclusions.parquet")
        self.assertEqual("SZ000003", exclusions.iloc[0]["instrument"])
        self.assertEqual("invalid_ohlc_outside_csi300", exclusions.iloc[0]["reason"])

    def test_invalid_ohlc_inside_csi300_is_rejected_with_identity(self) -> None:
        daily_path = self.raw / "daily" / "fixture" / "data.parquet"
        daily = self.pd.read_parquet(daily_path)
        daily.loc[daily["ts_code"].eq("000001.SZ") & daily["trade_date"].eq("20200102"), "low"] = 10.5
        daily.to_parquet(daily_path, index=False)

        with self.assertRaisesRegex(DataContractError, "SZ000001@2020-01-02"):
            CanonicalBuilder(self.raw, self.canonical).build()

    def test_empty_partition_and_membership_merge_do_not_emit_future_warnings(self) -> None:
        empty_path = self.raw / "index_weight" / "empty" / "data.parquet"
        empty_path.parent.mkdir(parents=True)
        self.pd.DataFrame(columns=["index_code", "con_code", "trade_date", "weight"]).to_parquet(
            empty_path,
            index=False,
        )

        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            CanonicalBuilder(self.raw, self.canonical).build()

    def test_rebuild_removes_stale_year_partitions(self) -> None:
        stale = self.canonical / "bars" / "year=1999" / "bars.parquet"
        stale.parent.mkdir(parents=True)
        stale.write_bytes(b"stale")
        CanonicalBuilder(self.raw, self.canonical).build()
        self.assertFalse(stale.exists())
        self.assertEqual(["year=2020"], sorted(path.name for path in (self.canonical / "bars").iterdir()))
        self.assertEqual([], list(self.canonical.glob(".bars.*")))

    def test_canonical_uses_only_latest_industry_snapshot(self) -> None:
        columns = ["ts_code", "in_date", "out_date", "l1_code", "l2_code", "l3_code", "is_new"]
        older = self.pd.DataFrame(
            [["000001.SZ", "20100101", None, "OLD1", "OLD2", "OLD3", "Y"]],
            columns=columns,
        )
        latest = self.pd.DataFrame(
            [["000001.SZ", "20100101", None, "NEW1", "NEW2", "NEW3", "Y"]],
            columns=columns,
        )
        for snapshot, frame in (("20200101", older), ("20200106", latest)):
            path = self.raw / "index_member_all" / f"snapshot={snapshot}" / "status=Y" / "page=0000" / "data.parquet"
            path.parent.mkdir(parents=True)
            frame.to_parquet(path, index=False)

        membership = CanonicalBuilder(self.raw, self.canonical)._read_industry_membership("2020-01-06")

        self.assertEqual(["NEW2"], membership["l2_code"].tolist())

    def test_qlib_binary_has_suspension_gap_and_raw_price_recovery(self) -> None:
        import numpy as np
        import qlib
        from qlib.constant import REG_CN
        from qlib.data import D

        CanonicalBuilder(self.raw, self.canonical).build()
        manifest = QlibProviderBuilder(self.canonical, self.qlib).build()
        self.assertEqual("complete", manifest["status"])
        feature_root = self.qlib / "features" / "sz000001"
        close = np.fromfile(feature_root / "close.day.bin", dtype=np.float32)
        factor = np.fromfile(feature_root / "factor.day.bin", dtype=np.float32)
        self.assertEqual(0.0, close[0])
        self.assertAlmostEqual(1.0, close[1])
        self.assertTrue(np.isnan(close[2]))
        self.assertAlmostEqual(12.0, close[3] / factor[3], places=5)
        qlib.init(provider_uri=str(self.qlib), region=REG_CN)
        queried = D.features(
            ["SZ000001"],
            ["$close", "$factor"],
            start_time="2020-01-02",
            end_time="2020-01-06",
            freq="day",
        )
        self.assertEqual(3, len(queried))
        self.assertTrue(np.isnan(queried.loc[("SZ000001", self.pd.Timestamp("2020-01-03")), "$close"]))

    def test_small_qlib_portfolio_backtest_writes_auditable_artifacts(self) -> None:
        CanonicalBuilder(self.raw, self.canonical).build()
        QlibProviderBuilder(self.canonical, self.qlib).build()
        run_directory = self.root / "run"
        run_directory.mkdir()
        self.pd.DataFrame(
            [
                [self.pd.Timestamp("2020-01-02"), "SZ000002", 1.0],
                [self.pd.Timestamp("2020-01-03"), "SZ000001", 1.0],
            ],
            columns=["datetime", "instrument", "score"],
        ).to_parquet(run_directory / "predictions.parquet", index=False)
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            result = PortfolioBacktestRunner(
                qlib_root=self.qlib,
                run_directory=run_directory,
                config=PortfolioConfig(initial_capital=100_000, topk=1, n_drop=1),
            ).run()
        self.assertEqual("complete", result["status"])
        self.assertTrue((run_directory / "portfolio.parquet").exists())
        self.assertTrue((run_directory / "positions.parquet").exists())
        self.assertTrue((run_directory / "trades.parquet").exists())
        indicators = self.pd.read_parquet(run_directory / "trade_indicators.parquet")
        zero_order_day = indicators.iloc[0]
        self.assertTrue(self.pd.isna(zero_order_day["ffr"]))
        self.assertTrue(self.pd.isna(zero_order_day["pa"]))
        self.assertTrue(self.pd.isna(zero_order_day["pos"]))
        self.assertEqual(0.0, zero_order_day["deal_amount"])
        self.assertEqual(0.0, zero_order_day["value"])
        self.assertEqual(0, zero_order_day["count"])
        self.assertTrue(result["terminal_liquidation"]["complete"])
        trades = self.pd.read_parquet(run_directory / "trades.parquet")
        self.assertEqual("sell", trades.iloc[-1]["direction"])

    def test_portfolio_backtest_ignores_signals_between_rebalance_dates(self) -> None:
        CanonicalBuilder(self.raw, self.canonical).build()
        QlibProviderBuilder(self.canonical, self.qlib).build()
        run_directory = self.root / "run"
        run_directory.mkdir()
        self.pd.DataFrame(
            [
                [self.pd.Timestamp("2020-01-02"), "SZ000002", 1.0],
                [self.pd.Timestamp("2020-01-03"), "SZ000001", 1.0],
            ],
            columns=["datetime", "instrument", "score"],
        ).to_parquet(run_directory / "predictions.parquet", index=False)
        result = PortfolioBacktestRunner(
            qlib_root=self.qlib,
            run_directory=run_directory,
            config=PortfolioConfig(initial_capital=100_000, topk=1, n_drop=1, rebalance_days=2),
        ).run()
        self.assertEqual(1, result["signal_days"])
        trades = self.pd.read_parquet(run_directory / "trades.parquet")
        self.assertEqual({"SZ000002"}, set(trades["instrument"]))

    def _add_trading_day_2020_01_07(self) -> None:
        """Bars for both stocks on 2020-01-07 (and a calendar day after it), so a buy on 2020-01-06 is not the
        backtest's final (liquidation) step."""
        pd = self.pd
        new_rows = {
            "daily": [
                ["000001.SZ", "20200107", 12.1, 12.5, 11.9, 12.2, 12.0, 3.0, 6.0],
                ["000002.SZ", "20200107", 20.6, 21.0, 20.4, 20.8, 20.5, 2.0, 4.2],
            ],
            "adj_factor": [["000001.SZ", "20200107", 2.4], ["000002.SZ", "20200107", 1.0]],
            "daily_basic": [["000001.SZ", "20200107", 12.2], ["000002.SZ", "20200107", 20.8]],
            "stk_limit": [["000001.SZ", "20200107", 13.2, 10.8], ["000002.SZ", "20200107", 22.55, 18.45]],
            "index_weight": [["399300.SZ", "000001.SZ", "20200107", 1.0], ["399300.SZ", "000002.SZ", "20200107", 1.0]],
            "index_daily": [["399300.SZ", "20200107", 4020.0, 4040.0, 4010.0, 4030.0, 1.0, 1.0, 0.25]],
            # Qlib reads the calendar day after a backtest's last step.
            "trade_cal": [["20200108", 1]],
        }
        for endpoint, rows in new_rows.items():
            path = self.raw / endpoint / "fixture" / "data.parquet"
            frame = pd.read_parquet(path)
            pd.concat([frame, pd.DataFrame(rows, columns=frame.columns)], ignore_index=True).to_parquet(
                path, index=False
            )

    def _backtest_trades(
        self, rows: list[tuple[str, str, float]], no_buy: object = None, **options: object
    ) -> object:
        run_directory = self.root / f"run-{len(list(self.root.glob('run-*')))}"
        run_directory.mkdir()
        self.pd.DataFrame(
            [[self.pd.Timestamp(day), code, score] for day, code, score in rows],
            columns=["datetime", "instrument", "score"],
        ).to_parquet(run_directory / "predictions.parquet", index=False)
        result = PortfolioBacktestRunner(
            qlib_root=self.qlib,
            run_directory=run_directory,
            config=PortfolioConfig(initial_capital=100_000, topk=1, n_drop=1, **options),
            no_buy=no_buy,
        ).run()
        return result, self.pd.read_parquet(run_directory / "trades.parquet")

    # Break caught: an open-gap rule Qlib cannot evaluate (its And/Or fail on float series), or one that blocks the
    # wrong stock instead of letting TopkDropout take the next-ranked one.
    def test_max_open_gap_skips_a_stock_that_opens_too_far_above_its_previous_close(self) -> None:
        self._add_trading_day_2020_01_07()
        CanonicalBuilder(self.raw, self.canonical).build()
        QlibProviderBuilder(self.canonical, self.qlib).build()
        # Traded at the 2020-01-06 open: SZ000002 opens 20.5 after a 20.0 close (+2.5%); SZ000001 has no previous
        # close (suspended on 2020-01-03), so no gap.
        rows = [("2020-01-03", "SZ000002", 2.0), ("2020-01-03", "SZ000001", 1.0), ("2020-01-06", "SZ000002", 1.0)]
        _, plain = self._backtest_trades(rows)
        result, gapped = self._backtest_trades(rows, max_open_gap=0.02)
        _, loose = self._backtest_trades(rows, max_open_gap=0.03)

        def bought(trades: object) -> set[str]:
            return set(trades.loc[trades["direction"] == "buy", "instrument"])

        self.assertEqual({"SZ000002"}, bought(plain))
        self.assertEqual({"SZ000001"}, bought(gapped))
        self.assertEqual({"SZ000002"}, bought(loose))
        self.assertIn("2.0% above the previous close", result["constraints"]["price_limit"])

    # Break caught: a blocked stock still bought, or the next-ranked one not taking its place.
    def test_no_buy_rows_are_replaced_by_the_next_ranked_stock(self) -> None:
        self._add_trading_day_2020_01_07()
        CanonicalBuilder(self.raw, self.canonical).build()
        QlibProviderBuilder(self.canonical, self.qlib).build()
        rows = [("2020-01-03", "SZ000002", 2.0), ("2020-01-03", "SZ000001", 1.0), ("2020-01-06", "SZ000002", 1.0)]
        no_buy = self.pd.DataFrame({"datetime": [self.pd.Timestamp("2020-01-03")], "instrument": ["SZ000002"]})
        result, trades = self._backtest_trades(rows, no_buy=no_buy)

        self.assertEqual({"SZ000001"}, set(trades.loc[trades["direction"] == "buy", "instrument"]))
        self.assertEqual(1, result["no_buy_rows"])
        with self.assertRaises(DataContractError):
            self._backtest_trades(rows, no_buy=no_buy, exit_rank_pct=0.9)

    # Break caught: impact read from the trade day itself, not charged, or not reserved from the cash of a buy.
    def test_square_root_impact_is_charged_from_earlier_days(self) -> None:
        pd = self.pd
        self._add_trading_day_2020_01_07()
        later = {
            "daily": [
                ["000002.SZ", "20200108", 20.9, 21.5, 20.5, 21.4, 20.8, 2.0, 4.3],
                ["000002.SZ", "20200109", 21.0, 21.6, 20.6, 21.2, 21.4, 2.0, 9.9],
            ],
            "adj_factor": [["000002.SZ", "20200108", 1.0], ["000002.SZ", "20200109", 1.0]],
            "daily_basic": [["000002.SZ", "20200108", 21.4], ["000002.SZ", "20200109", 21.2]],
            "stk_limit": [["000002.SZ", "20200108", 22.88, 18.72], ["000002.SZ", "20200109", 23.54, 19.26]],
            "index_daily": [
                ["399300.SZ", "20200108", 4030.0, 4040.0, 4010.0, 4030.0, 1.0, 1.0, 0.0],
                ["399300.SZ", "20200109", 4030.0, 4040.0, 4010.0, 4030.0, 1.0, 1.0, 0.0],
            ],
            "trade_cal": [["20200109", 1], ["20200110", 1]],
        }
        for endpoint, rows in later.items():
            path = self.raw / endpoint / "fixture" / "data.parquet"
            frame = pd.read_parquet(path)
            pd.concat([frame, pd.DataFrame(rows, columns=frame.columns)], ignore_index=True).to_parquet(
                path, index=False
            )
        CanonicalBuilder(self.raw, self.canonical).build()
        QlibProviderBuilder(self.canonical, self.qlib).build()
        rows = [("2020-01-07", "SZ000002", 1.0), ("2020-01-08", "SZ000002", 1.0)]
        plain_result, plain = self._backtest_trades(rows)
        result, charged = self._backtest_trades(rows, impact_coefficient=0.5)
        self.assertIs(False, plain_result["constraints"]["market_impact"])
        self.assertIn("0.5 * volatility_20d", result["constraints"]["market_impact"])

        # Bought at the 2020-01-08 open: closes 20.0, 20.5, 20.8 and turnovers of 4,000, 4,100 and 4,200 CNY before it.
        buy = charged.iloc[0]
        self.assertEqual(("buy", pd.Timestamp("2020-01-08")), (buy["direction"], buy["datetime"]))
        volatility = pd.Series([20.0, 20.5, 20.8]).pct_change().std()
        expected = 0.5 * volatility * (buy["value"] / 4_100.0) ** 0.5
        commission = max(5.0, buy["value"] * 0.0003)
        self.assertAlmostEqual(expected, (buy["cost"] - commission) / buy["value"], places=5)
        self.assertLessEqual(buy["value"] + buy["cost"], 100_000)
        self.assertLess(buy["shares"], plain.iloc[0]["shares"])

    # Break caught: score rules Qlib cannot build into a strategy (keyword chain through the rebalancing mixin), or a
    # score line that still buys below it.
    def test_score_line_runs_through_the_backtest(self) -> None:
        self._add_trading_day_2020_01_07()
        CanonicalBuilder(self.raw, self.canonical).build()
        QlibProviderBuilder(self.canonical, self.qlib).build()
        # Daily z-scores on 2020-01-03: SZ000002 +0.71, SZ000001 -0.71.
        rows = [("2020-01-03", "SZ000002", 2.0), ("2020-01-03", "SZ000001", 1.0), ("2020-01-06", "SZ000002", 1.0)]
        # (A line above both would place no order at all, which Qlib's indicator analysis cannot score.)
        result, low = self._backtest_trades(rows, min_score_z=0.5, exit_rank_pct=0.9)

        self.assertEqual({"SZ000002"}, set(low.loc[low["direction"] == "buy", "instrument"]))
        self.assertIn("standard deviations above the mean", result["constraints"]["rebalance"])

    # Break caught: the score-line strategy not wired into the backtest (unknown class, ignored line).
    def test_score_line_strategy_runs_through_the_backtest(self) -> None:
        self._add_trading_day_2020_01_07()
        CanonicalBuilder(self.raw, self.canonical).build()
        QlibProviderBuilder(self.canonical, self.qlib).build()
        rows = [("2020-01-03", "SZ000002", 2.0), ("2020-01-03", "SZ000001", 1.0), ("2020-01-06", "SZ000002", 1.0)]
        result, low = self._backtest_trades(rows, strategy="score-line", min_score_z=0.5)

        self.assertEqual({"SZ000002"}, set(low.loc[low["direction"] == "buy", "instrument"]))
        self.assertEqual("ScoreLineEqualWeightStrategy", result["strategy"])
        self.assertIn("above the score line", result["constraints"]["rebalance"])

    # Break caught: an option silently ignored where it cannot apply.
    def test_entry_options_reject_combinations_they_do_not_support(self) -> None:
        for options in (
            {"entry": "auction"},
            {"entry": "close", "max_open_gap": 0.03},
            {"max_open_gap": 0.0},
            {"strategy": "enhanced-indexing", "entry": "close"},
            {"strategy": "score-line"},
            {"strategy": "score-line", "min_score_z": 2.0, "exit_rank_pct": 0.2},
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                PortfolioConfig(**options)

    # Break caught: a close entry that still trades at the next open (signal not re-dated), or a close-limit rule
    # Qlib cannot evaluate.
    def test_close_entry_trades_the_signal_at_its_own_close(self) -> None:
        self._add_trading_day_2020_01_07()
        CanonicalBuilder(self.raw, self.canonical).build()
        QlibProviderBuilder(self.canonical, self.qlib).build()
        rows = [("2020-01-03", "SZ000002", 1.0), ("2020-01-06", "SZ000002", 1.0)]
        _, at_open = self._backtest_trades(rows)
        result, at_close = self._backtest_trades(rows, entry="close")

        def first_buy(trades: object) -> object:
            return trades.loc[trades["direction"] == "buy", "datetime"].min()

        self.assertEqual(self.pd.Timestamp("2020-01-06"), first_buy(at_open))
        self.assertEqual(self.pd.Timestamp("2020-01-03"), first_buy(at_close))
        self.assertTrue(result["constraints"]["deal_price"].startswith("signal day close"))
        self.assertEqual("2020-01-02", result["start"])


@unittest.skipUnless(HAS_PARQUET, "pandas and pyarrow are required")
class CollectorResumeTests(unittest.TestCase):
    def test_global_rate_limiter_enforces_rolling_minute(self) -> None:
        class Time:
            def __init__(self) -> None:
                self.now = 0.0
                self.sleeps: list[float] = []

            def clock(self) -> float:
                return self.now

            def sleep(self, seconds: float) -> None:
                self.sleeps.append(seconds)
                self.now += seconds

        fake_time = Time()
        limiter = RequestRateLimiter(190, clock=fake_time.clock, sleeper=fake_time.sleep)
        for _ in range(190):
            limiter.acquire()
        self.assertEqual([], fake_time.sleeps)

        limiter.acquire()
        self.assertEqual([60.0], fake_time.sleeps)
        self.assertEqual(60.0, fake_time.now)

    def test_rate_limiter_rejects_invalid_limits(self) -> None:
        for value in (0, -1, True, 190.5):
            with self.subTest(value=value), self.assertRaises(DataContractError):
                RequestRateLimiter(value)  # type: ignore[arg-type]

    def test_retry_attempts_share_the_rate_limit(self) -> None:
        class Time:
            def __init__(self) -> None:
                self.now = 0.0
                self.sleeps: list[float] = []

            def clock(self) -> float:
                return self.now

            def sleep(self, seconds: float) -> None:
                self.sleeps.append(seconds)
                self.now += seconds

        class Client:
            def __init__(self) -> None:
                self.calls = 0

            def daily(self, **query: object) -> str:
                self.calls += 1
                if self.calls == 1:
                    raise RuntimeError("retry fixture")
                return str(query["trade_date"])

        fake_time = Time()
        limiter = RequestRateLimiter(1, clock=fake_time.clock, sleeper=fake_time.sleep)
        with tempfile.TemporaryDirectory() as temporary:
            client = Client()
            collector = TushareCollector(
                temporary,
                client=client,
                retries=2,
                base_backoff=0,
                rate_limiter=limiter,
            )
            with patch("rquant.data.collector.random.random", return_value=0):
                result = collector._call("daily", {"trade_date": "20200102"})

        self.assertEqual("20200102", result)
        self.assertEqual(2, client.calls)
        self.assertEqual([60.0], fake_time.sleeps)

    def test_hash_validated_resume_and_refetch(self) -> None:
        import pandas as pd

        class Client:
            def __init__(self) -> None:
                self.calls = 0

            def daily(self, **query: object) -> object:
                self.calls += 1
                return pd.DataFrame([["000001.SZ", query["trade_date"]]], columns=["ts_code", "trade_date"])

        with tempfile.TemporaryDirectory() as temporary:
            client = Client()
            collector = TushareCollector(temporary, client=client)
            query = {"trade_date": "20200102"}
            first = collector.fetch_partition("daily", query, "trade_date=20200102")
            second = collector.fetch_partition("daily", query, "trade_date=20200102")
            self.assertEqual(first.sha256, second.sha256)
            self.assertEqual(1, client.calls)
            Path(first.path).write_bytes(b"corrupt")
            repaired = collector.fetch_partition("daily", query, "trade_date=20200102")
            self.assertEqual(2, client.calls)
            with (Path(repaired.path).parent / "manifest.json").open("r", encoding="utf-8") as handle:
                self.assertEqual("complete", json.load(handle)["status"])

    def test_sync_progress_reports_partition_counts_and_cache_hits(self) -> None:
        import pandas as pd

        class Client:
            def __init__(self) -> None:
                self.industry_queries: list[dict[str, object]] = []
                self.name_queries: list[object] = []

            def __getattr__(self, endpoint: str) -> object:
                def fetch(**query: object) -> object:
                    if endpoint == "trade_cal":
                        return pd.DataFrame(
                            [["20200102", 1], ["20200103", 1]],
                            columns=["cal_date", "is_open"],
                        )
                    if endpoint == "index_member_all":
                        self.industry_queries.append(query)
                        return pd.DataFrame([["000001.SZ"]], columns=["ts_code"])
                    if endpoint == "namechange":
                        self.name_queries.append(query["ts_code"])
                        # A row without an announcement date must not break the partition's date range.
                        return pd.DataFrame(
                            [
                                [query["ts_code"], "平安银行", "20120801", "20120731"],
                                [query["ts_code"], "深发展A", "19910403", float("nan")],
                            ],
                            columns=["ts_code", "name", "start_date", "ann_date"],
                        )
                    if "trade_date" in query:
                        return pd.DataFrame([["000001.SZ", query["trade_date"]]], columns=["ts_code", "trade_date"])
                    return pd.DataFrame()

                return fetch

        with tempfile.TemporaryDirectory() as temporary:
            client = Client()
            collector = TushareCollector(temporary, client=client)
            first_stderr = io.StringIO()
            with redirect_stderr(first_stderr):
                first = collector.sync(
                    formal_start=date(2020, 1, 2),
                    through=date(2020, 1, 3),
                    warmup_trading_days=1,
                    show_progress=True,
                )
            self.assertEqual(first["artifacts"], first["fetched_artifacts"])
            self.assertEqual(0, first["cached_artifacts"])
            self.assertEqual(190, first["max_requests_per_minute"])
            self.assertIn("Tushare sync complete", first_stderr.getvalue())
            self.assertIn("100%", first_stderr.getvalue())
            self.assertEqual(["N", "Y"], [query["is_new"] for query in client.industry_queries])
            snapshot = Path(temporary, "index_member_all", "snapshot=20200103")
            self.assertTrue((snapshot / "status=N" / "page=0000" / "data.parquet").exists())
            self.assertTrue((snapshot / "status=Y" / "page=0000" / "data.parquet").exists())
            names = Path(temporary, "namechange", "snapshot=20200103", "ts_code=000001.SZ", "data.parquet")
            self.assertEqual("000001.SZ", pd.read_parquet(names)["ts_code"].iloc[0])
            self.assertEqual(["000001.SZ"], client.name_queries)
            self.assertEqual("2020-01-03", first["namechange_snapshot"])

            second_stderr = io.StringIO()
            with redirect_stderr(second_stderr):
                second = collector.sync(
                    formal_start=date(2020, 1, 2),
                    through=date(2020, 1, 3),
                    warmup_trading_days=1,
                    show_progress=True,
                )
            self.assertEqual(second["artifacts"], second["cached_artifacts"])
            self.assertEqual(0, second["fetched_artifacts"])
            self.assertIn(f"cached={second['artifacts']} fetched=0", second_stderr.getvalue())
            self.assertEqual(2, len(client.industry_queries))
            self.assertEqual(["000001.SZ"], client.name_queries)

    def test_concurrent_sync_matches_sequential_fingerprint_and_stops_on_failure(self) -> None:
        import pandas as pd

        class Client:
            def __init__(self) -> None:
                self.fail_date: str | None = None

            def __getattr__(self, endpoint: str) -> object:
                def fetch(**query: object) -> object:
                    if endpoint == "trade_cal":
                        return pd.DataFrame(
                            [[f"202001{day:02d}", 1] for day in range(2, 10)],
                            columns=["cal_date", "is_open"],
                        )
                    if endpoint == "index_member_all":
                        return pd.DataFrame([["000001.SZ"]], columns=["ts_code"])
                    if "trade_date" in query:
                        if query["trade_date"] == self.fail_date:
                            raise RuntimeError("provider outage fixture")
                        return pd.DataFrame([["000001.SZ", query["trade_date"]]], columns=["ts_code", "trade_date"])
                    return pd.DataFrame()

                return fetch

        with tempfile.TemporaryDirectory() as temporary:
            client = Client()
            collector = TushareCollector(temporary, client=client, retries=1)
            arguments = {"formal_start": date(2020, 1, 3), "through": date(2020, 1, 9), "warmup_trading_days": 1}
            sequential = collector.sync(**arguments, workers=1)
            concurrent = collector.sync(**arguments, workers=4, force=True)
            self.assertEqual(sequential["fingerprint"], concurrent["fingerprint"])
            self.assertEqual(concurrent["artifacts"], concurrent["fetched_artifacts"])

            Path(temporary, "sync_manifest.json").unlink()
            client.fail_date = "20200106"
            with self.assertRaisesRegex(DataContractError, "provider outage fixture"):
                collector.sync(**arguments, workers=4, force=True)
            self.assertFalse(Path(temporary, "sync_manifest.json").exists())
            with self.assertRaisesRegex(DataContractError, "positive integer"):
                collector.sync(**arguments, workers=0)

    def test_empty_trading_day_is_rejected_and_never_cached(self) -> None:
        import pandas as pd

        class Client:
            def __init__(self) -> None:
                self.published = False
                self.calls = 0

            def daily(self, **query: object) -> object:
                self.calls += 1
                if not self.published:
                    return pd.DataFrame(columns=["ts_code", "trade_date"])
                return pd.DataFrame([["000001.SZ", query["trade_date"]]], columns=["ts_code", "trade_date"])

        with tempfile.TemporaryDirectory() as temporary:
            client = Client()
            collector = TushareCollector(temporary, client=client)
            query = {"trade_date": "20200102"}
            with self.assertRaisesRegex(DataContractError, "not be published yet"):
                collector.fetch_partition("daily", query, "trade_date=20200102", require_rows=True)
            self.assertFalse(Path(temporary, "daily", "trade_date=20200102", "manifest.json").exists())

            client.published = True
            artifact = collector.fetch_partition("daily", query, "trade_date=20200102", require_rows=True)
            self.assertEqual(1, artifact.rows)
            self.assertEqual(2, client.calls)

    def test_empty_partition_cached_by_older_versions_is_refetched(self) -> None:
        import pandas as pd

        class Client:
            def __init__(self) -> None:
                self.rows = 0
                self.calls = 0

            def daily(self, **query: object) -> object:
                self.calls += 1
                return pd.DataFrame(
                    [["000001.SZ", query["trade_date"]]] * self.rows, columns=["ts_code", "trade_date"]
                )

        with tempfile.TemporaryDirectory() as temporary:
            client = Client()
            collector = TushareCollector(temporary, client=client)
            query = {"trade_date": "20200102"}
            stale = collector.fetch_partition("daily", query, "trade_date=20200102")
            self.assertEqual(0, stale.rows)
            client.rows = 1
            repaired = collector.fetch_partition("daily", query, "trade_date=20200102", require_rows=True)
            self.assertEqual(1, repaired.rows)
            self.assertEqual(2, client.calls)

    # Break caught: a project copied to another drive or machine still pointing its cached partitions at the old
    # absolute paths, so the next sync fails reading files that are not there.
    def test_cached_partition_is_found_after_the_project_moves(self) -> None:
        import shutil

        import pandas as pd

        class Client:
            def __init__(self) -> None:
                self.calls = 0

            def daily(self, **query: object) -> object:
                self.calls += 1
                return pd.DataFrame([["000001.SZ", query["trade_date"]]], columns=["ts_code", "trade_date"])

        with tempfile.TemporaryDirectory() as temporary:
            old_root, new_root = Path(temporary, "old"), Path(temporary, "new")
            client = Client()
            query = {"trade_date": "20200102"}
            TushareCollector(old_root, client=client).fetch_partition("daily", query, "trade_date=20200102")
            shutil.move(str(old_root), str(new_root))
            artifact = TushareCollector(new_root, client=client).fetch_partition(
                "daily", query, "trade_date=20200102"
            )
            self.assertEqual(1, client.calls)
            self.assertEqual(new_root / "daily" / "trade_date=20200102" / "data.parquet", Path(artifact.path))
            self.assertEqual(1, len(pd.read_parquet(artifact.path)))

    def test_keyboard_interrupt_is_not_retried(self) -> None:
        class Client:
            def __init__(self) -> None:
                self.calls = 0

            def daily(self, **query: object) -> object:
                self.calls += 1
                raise KeyboardInterrupt

        with tempfile.TemporaryDirectory() as temporary:
            client = Client()
            collector = TushareCollector(temporary, client=client, retries=3, base_backoff=0)
            with self.assertRaises(KeyboardInterrupt):
                collector._call("daily", {"trade_date": "20200102"})
        self.assertEqual(1, client.calls)


if __name__ == "__main__":
    unittest.main()
