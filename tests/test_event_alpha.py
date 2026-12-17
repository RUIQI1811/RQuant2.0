from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from rquant.data.alt_daily import ALT_MANIFEST, EVENT_ENDPOINTS, month_starts, sync_alt_daily
from rquant.data.event_panels import EVENT_PANELS, event_panels
from rquant.factors.catalog import get_catalog
from rquant.factors.engine import FactorBuildConfig, KunQuantFactorEngine, cpp_compiler_available
from rquant.factors.libraries.event_alpha import EVENT_ALPHA_NAMES, EventAlphaLibrary
from rquant.factors.libraries.registry import get_library_registry
from rquant.io import sha256_file

KUNQUANT_READY = importlib.util.find_spec("KunQuant") is not None and cpp_compiler_available()
nan = np.nan


class EventAlphaCatalogTests(unittest.TestCase):
    def test_catalog_and_union(self) -> None:
        catalog = get_catalog()
        self.assertEqual(tuple(f"evta_{index:03d}" for index in range(1, 20)), catalog.canonical_names("event_alpha"))
        self.assertEqual(len(EVENT_ALPHA_NAMES), len(set(EVENT_ALPHA_NAMES)))
        self.assertEqual("kunquant", EventAlphaLibrary().backend)
        selection = get_library_registry().selection("jq240_event_alpha")
        self.assertEqual(catalog.canonical_names("jq240") + catalog.canonical_names("event_alpha"),
                         selection.canonical_names)
        self.assertFalse(selection.criteria["returns_used"])


class FakeCollector:
    def __init__(self, root: Path, rows: dict[str, int], duplicates: float | None = None) -> None:
        self.raw_root = root
        self.rows = rows
        # With ``duplicates``, artifacts report the rows sent and keep only this share after dropping repeats.
        self.duplicates = duplicates
        self.queries: list[dict] = []

    def _fetch_partition(self, endpoint, query, partition, *, force=False, require_rows=False):
        from rquant.data.collector import FetchArtifact

        self.queries.append(query)
        total = self.rows.get(query.get("start_date") or next(iter(query.values())), 0)
        count = max(0, min(query["limit"], total - query["offset"]))
        path = self.raw_root / endpoint / partition / "data.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"ts_code": ["600000.SH"] * count}).to_parquet(path)
        if self.duplicates is None:
            return FetchArtifact(endpoint, query, str(path), count, None, None, sha256_file(path)), False
        kept = int(count * self.duplicates)
        return FetchArtifact(endpoint, query, str(path), kept, None, None, sha256_file(path), fetched_rows=count), False


class EventSyncTests(unittest.TestCase):
    def test_monthly_pages_and_near_full_pages(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            spec = EVENT_ENDPOINTS["report_rc"]
            object.__setattr__(spec, "min_interval", 0.0)
            try:
                collector = FakeCollector(root, {"20240101": 3000 + 2900})
                sync_alt_daily(collector, ["report_rc"], month_starts(date(2024, 1, 15), date(2024, 2, 3)))
            finally:
                object.__setattr__(spec, "min_interval", 370.0)
            january = [query for query in collector.queries if query["start_date"] == "20240101"]
            # 2,900 rows (above 95% of a 3,000-row page) asks for a third page.
            self.assertEqual([0, 3000, 6000], [query["offset"] for query in january])
            self.assertEqual("20240131", january[0]["end_date"])
            self.assertEqual(["20240101", "20240201"], sorted({query["start_date"] for query in collector.queries}))


    # Break caught: a full page that loses repeated rows (stk_holdertrade repeats up to ~45%) ending paging early.
    def test_pages_follow_the_rows_sent_not_the_rows_kept(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            collector = FakeCollector(Path(temporary), {"20240105": 2500}, duplicates=0.55)
            sync_alt_daily(collector, ["stk_holdertrade"], [date(2024, 1, 5)])
            self.assertEqual([0, 1000, 2000], [query["offset"] for query in collector.queries])


class EventPanelTests(unittest.TestCase):
    """Dates, windows and fills of the event panels, against hand-computed values."""

    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        # Business days 2020-01-02 .. 2020-03-31.
        self.dates = pd.bdate_range("2020-01-02", "2020-03-31")
        self.instruments = ["SH600000", "SZ000001"]
        a, b = "600000.SH", "000001.SZ"
        endpoints = {
            "forecast": {"20200101": pd.DataFrame(), "20200104": pd.DataFrame(
                {"ts_code": [a, a], "ann_date": "20200104", "end_date": "20191231", "type": "预增",
                 "p_change_min": [50.0, 50.0], "p_change_max": [150.0, 150.0]})},
            "express": {"20200101": pd.DataFrame(
                {"ts_code": [b], "ann_date": "20200101", "end_date": "20191231", "yoy_net_profit": [-50.0]})},
            "stk_holdernumber": {"20200101": pd.DataFrame(
                {"ts_code": [a, a, a], "ann_date": ["20200101", "20200101", "20200110"],
                 "end_date": ["20190630", "20190930", "20191231"], "holder_num": [100.0, 80.0, 60.0]})},
            "stk_holdertrade": {"20200101": pd.DataFrame(), "20200106": pd.DataFrame(
                {"ts_code": [a, a], "ann_date": "20200106", "holder_name": ["x", "y"], "holder_type": ["G", "C"],
                 "in_de": ["IN", "DE"], "change_ratio": [1.0, 0.25]})},
            "repurchase": {"20200101": pd.DataFrame(), "20200102": pd.DataFrame(
                {"ts_code": [b, b], "ann_date": "20200102", "proc": ["预案", "预案"], "amount": [5e8, 3e8]})},
            "share_float": {"20200101": pd.DataFrame(
                {"ts_code": [a], "ann_date": "20200101", "float_date": "20200210", "float_ratio": [10.0]})},
            "block_trade": {"20200102": pd.DataFrame(
                {"ts_code": [a, a], "trade_date": "20200102", "price": 1.0, "vol": 1.0, "amount": [2.0, 3.0]})},
            "top_inst": {"20200103": pd.DataFrame(
                {"trade_date": "20200103", "ts_code": [a, a, a], "exalter": ["机构专用", "机构专用", "某营业部"],
                 "side": ["0", "0", "0"], "buy": [100.0, 100.0, 50.0], "sell": [30.0, 30.0, 0.0], "reason": "r"})},
            "hk_hold": {"20200102": pd.DataFrame(
                {"code": "x", "trade_date": "20200102", "ts_code": [a, "00700.HK"], "ratio": [5.0, 1.0],
                 "exchange": "SH"})},
            "pledge_stat": {"20200103": pd.DataFrame(
                {"ts_code": [b], "end_date": "20200103", "pledge_ratio": [20.0]})},
        }
        manifest: dict = {"status": "complete", "endpoints": {}}
        for endpoint, days in endpoints.items():
            files = []
            for day, frame in days.items():
                path = self.root / endpoint / day / "data.parquet"
                path.parent.mkdir(parents=True)
                frame.to_parquet(path)
                iso = f"{day[:4]}-{day[4:6]}-{day[6:]}"
                files.append({"date": iso, "page": 0, "path": f"{endpoint}/{day}/data.parquet", "rows": len(frame),
                              "sha256": sha256_file(path)})
            manifest["endpoints"][endpoint] = {"first": files[0]["date"], "fingerprint": endpoint, "files": files}
        (self.root / ALT_MANIFEST).write_text(json.dumps(manifest), encoding="utf-8")
        self.panels, self.hashes = event_panels(self.root, self.dates, self.instruments)

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def at(self, name: str, day: str) -> list[float]:
        return self.panels[name].loc[day].tolist()

    def test_every_panel_and_hash(self) -> None:
        self.assertEqual(set(EVENT_PANELS), set(self.panels))
        self.assertEqual(10, len(self.hashes))

    def test_forecast(self) -> None:
        # A Saturday announcement sits on Monday 6 January; the duplicate row counts once.
        self.assertTrue(np.isnan(self.at("ev_fc_pchg", "2020-01-03")[0]))
        self.assertAlmostEqual(np.log1p(1.0), self.at("ev_fc_pchg", "2020-01-06")[0])
        self.assertEqual([1.0, 0.0], self.at("ev_fc_event", "2020-01-06"))
        self.assertEqual([0.0, 0.0], self.at("ev_fc_event", "2020-01-07"))
        self.assertEqual(1.0, self.at("ev_fc_type", "2020-03-31")[0])
        self.assertTrue(np.isnan(self.at("ev_fc_type", "2020-03-31")[1]))
        self.assertAlmostEqual(-np.log1p(0.5), self.at("ev_ex_yoy", "2020-01-02")[1])

    def test_holders(self) -> None:
        # 2019-12-31's 60 holders against 80 (previous report) and 100 (two earlier), public 10 January.
        self.assertAlmostEqual(-0.2, self.at("ev_hn_chg", "2020-01-09")[0])
        self.assertAlmostEqual(-0.25, self.at("ev_hn_chg", "2020-01-10")[0])
        self.assertAlmostEqual(-0.4, self.at("ev_hn_chg2", "2020-01-10")[0])
        self.assertEqual([0.75, 0.0], self.at("ev_ht_net_90", "2020-01-06"))
        self.assertEqual([1.0, 0.0], self.at("ev_ht_exec_180", "2020-03-31"))
        # Kept 90 calendar days after 6 January: through 5 April, so still in March.
        self.assertEqual([0.75, 0.0], self.at("ev_ht_net_90", "2020-03-31"))
        self.assertEqual([0.0, 0.0], self.at("ev_ht_event", "2020-01-06"))

    def test_repurchase_unlock_block_institution(self) -> None:
        self.assertEqual([0.0, 1.0], self.at("ev_rp_count_180", "2020-01-02"))
        self.assertEqual([0.0, 5e8], self.at("ev_rp_amount_180", "2020-03-31"))
        # Unlock on 10 February: the next-30-day window starts 11 January (the 13th on the grid).
        self.assertEqual(0.0, self.at("ev_sf_next_30", "2020-01-10")[0])
        self.assertEqual(10.0, self.at("ev_sf_next_30", "2020-01-13")[0])
        self.assertEqual(10.0, self.at("ev_sf_next_30", "2020-02-07")[0])
        self.assertEqual(0.0, self.at("ev_sf_next_30", "2020-02-10")[0])
        self.assertEqual(10.0, self.at("ev_sf_last_30", "2020-02-10")[0])
        self.assertEqual(0.0, self.at("ev_sf_last_30", "2020-03-11")[0])
        self.assertEqual([50_000.0, 0.0], self.at("ev_bt_amount", "2020-01-02"))
        self.assertEqual([1.0, 0.0], self.at("ev_bt_day", "2020-01-02"))
        # Before the first synced day (3 January) the institution panel is missing.
        self.assertTrue(np.isnan(self.at("ev_ti_net", "2020-01-02")[0]))
        self.assertEqual([70.0, 0.0], self.at("ev_ti_net", "2020-01-03"))

    def test_hk_and_pledge_lags(self) -> None:
        self.assertTrue(np.isnan(self.at("ev_hk_ratio", "2020-01-02")[0]))
        self.assertEqual([5.0, 0.0], self.at("ev_hk_ratio", "2020-01-03"))
        self.assertEqual([5.0, 0.0], self.at("ev_hk_ratio", "2020-03-31"))
        # Friday 3 January's pledge figures wait five trading days.
        self.assertTrue(np.isnan(self.at("ev_pl_ratio", "2020-01-09")[1]))
        self.assertEqual([0.0, 20.0], self.at("ev_pl_ratio", "2020-01-10"))
        self.assertEqual([0.0, 0.0], self.at("ev_pl_ratio", "2020-03-31"))

    # Break caught: a panel that reads an event before it is public (unlock dates lie in the future).
    def test_truncated_dates_give_the_same_panels(self) -> None:
        for cut in (5, 30):
            past, _ = event_panels(self.root, self.dates[: cut + 1], self.instruments)
            for name in EVENT_PANELS:
                np.testing.assert_array_equal(past[name].to_numpy(), self.panels[name].iloc[: cut + 1].to_numpy(),
                                              err_msg=name)


def synthetic_inputs() -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(7)
    dates = pd.bdate_range("2020-01-02", periods=90)
    columns = [f"SH60000{index}" for index in range(5)]
    shape = (len(dates), len(columns))

    def frame(values: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame(values, index=dates, columns=columns)

    close = rng.uniform(5, 20, shape)
    close[10:13, 1] = nan  # suspended
    amount = rng.uniform(1e7, 5e7, shape)
    inputs = {"close": frame(close), "amount": frame(amount), "cap": frame(rng.uniform(1e9, 5e9, shape))}
    for name in EVENT_PANELS:
        sparse = np.where(rng.uniform(size=shape) < 0.1, rng.normal(size=shape), 0.0)
        sparse[:5] = nan  # before the data starts
        inputs[name] = frame(sparse * (1e6 if name in ("ev_bt_amount", "ev_ti_net", "ev_rp_amount_180") else 1.0))
    return inputs


def expected(inputs: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Pandas definitions of the KunQuant columns, per stock over its own trading rows."""
    close, amount, cap = inputs["close"], inputs["amount"], inputs["cap"]
    trading = close.notna()
    result: dict[str, pd.DataFrame] = {}
    for name in ("fc_pchg", "fc_type", "ex_yoy", "hn_chg", "hn_chg2", "ht_net_90", "ht_exec_180", "rp_count_180",
                 "sf_next_30", "sf_last_30", "hk_ratio", "pl_ratio"):
        result[name] = inputs[f"ev_{name}"]
    result["rp_amount_cap"] = inputs["ev_rp_amount_180"] / cap
    result["hk_ratio_chg_20"] = inputs["ev_hk_ratio"] - inputs["ev_hk_ratio"].shift(20)
    counts = {"fc_event_20": "ev_fc_event", "ht_event_20": "ev_ht_event", "bt_days_20": "ev_bt_day"}
    ratios = {"bt_amount_20": "ev_bt_amount", "ti_net_20": "ev_ti_net"}
    for name in (*counts, *ratios):
        result[name] = pd.DataFrame(nan, index=close.index, columns=close.columns)
    for column in close.columns:
        rows = trading[column]
        for name, source in counts.items():
            own = inputs[source].loc[rows, column]
            result[name].loc[rows, column] = own.rolling(20, min_periods=20).sum()
        for name, source in ratios.items():
            value, turnover = inputs[source].loc[rows, column], amount.loc[rows, column]
            both = value.notna() & turnover.notna()
            top = value.where(both).rolling(20, min_periods=1).sum()
            bottom = turnover.where(both).rolling(20, min_periods=1).sum()
            present = both.astype(float).rolling(20, min_periods=1).sum()
            result[name].loc[rows, column] = (top / bottom).where(present >= 10)
    return {name: value.where(trading) for name, value in result.items()}


@unittest.skipUnless(KUNQUANT_READY, "KunQuant and a C++ compiler are required")
class EventAlphaCalculationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.temporary = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls.engine = KunQuantFactorEngine(cls.temporary.name, FactorBuildConfig(factor_set="event_alpha", workers=2))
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
            for spec in EventAlphaLibrary().specs
        }

    def test_outputs_match_pandas_reference(self) -> None:
        reference = expected(self.inputs)
        for name in EVENT_ALPHA_NAMES:
            panel = self.outputs[name]
            self.assertTrue(np.isfinite(panel.to_numpy()).any(), name)
            self.assertFalse(np.isinf(panel.to_numpy()).any(), name)
            np.testing.assert_allclose(panel.to_numpy(), reference[name].to_numpy(), rtol=1e-5, atol=1e-9,
                                       equal_nan=True, err_msg=name)

    def test_no_output_uses_information_after_its_row(self) -> None:
        dates = self.inputs["close"].index
        last = dates[50]
        past = self.calculate({key: value.loc[:last] for key, value in self.inputs.items()})
        for name in EVENT_ALPHA_NAMES:
            np.testing.assert_allclose(past[name].to_numpy(), self.outputs[name].loc[:last].to_numpy(),
                                       rtol=1e-9, atol=1e-12, equal_nan=True, err_msg=name)


if __name__ == "__main__":
    unittest.main()
