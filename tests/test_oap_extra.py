from __future__ import annotations

import json
import sys
import tempfile
import unittest
import warnings
from datetime import date
from functools import cache
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import pytest

from rquant.data import oap_extra as data
from rquant.data.alt_daily import ALT_MANIFEST
from rquant.errors import DataContractError
from rquant.factors.catalog import get_catalog
from rquant.factors.engine import FactorBuildConfig, KunQuantFactorEngine, cpp_compiler_available
from rquant.factors.extensions import kunquant_oap as op
from rquant.factors.extensions import kunquant_oap_extra as extra_op
from rquant.factors.libraries.oap import OAP_NAMES, OAP_SKIPPED, OAPLibrary
from rquant.factors.libraries.oap_analyst import OAPAnalystLibrary
from rquant.factors.libraries.oap_extra import (
    OAP_ANALYST_NAMES,
    OAP_EXTRA_NAMES,
    OAP_STILL_SKIPPED,
    OAPExtraLibrary,
    OAPExtraSignals,
)
from rquant.factors.libraries.registry import get_library_registry
from rquant.io import sha256_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_kunquant_oap import run_library  # noqa: E402
from test_oap import synthetic_inputs, truncated  # noqa: E402

needs_compiler = pytest.mark.skipif(not cpp_compiler_available(), reason="C++ compiler required")


class CatalogTests(unittest.TestCase):
    def test_new_and_skipped_signals_complete_the_212_predictors(self) -> None:
        catalog = get_catalog()
        self.assertEqual(tuple(f"oapx_{i:03d}" for i in range(1, 10)), catalog.canonical_names("oap_extra"))
        self.assertEqual(tuple(f"oapa_{i:03d}" for i in range(1, 14)), catalog.canonical_names("oap_analyst"))
        added = {*OAP_EXTRA_NAMES, *OAP_ANALYST_NAMES}
        self.assertEqual(22, len(added))
        self.assertLessEqual(added, set(OAP_SKIPPED))
        self.assertEqual(212, len({*OAP_NAMES, *added, *OAP_STILL_SKIPPED}))
        self.assertEqual(48, len(OAP_STILL_SKIPPED))

    # Break caught: the additions changing the oap module, which would invalidate the built 142-column stores.
    def test_libraries_differ_in_fingerprint_and_read_only_what_they_use(self) -> None:
        extra, analyst = OAPExtraLibrary(), OAPAnalystLibrary()
        self.assertEqual(3, len({OAPLibrary().implementation_fingerprint, extra.implementation_fingerprint,
                                 analyst.implementation_fingerprint}))
        self.assertNotIn("contract_liab", analyst.statement_fields)
        self.assertFalse([name for name in extra.reference_inputs if name.startswith("an_")])

    def test_union_keeps_every_column_of_the_three_sources(self) -> None:
        catalog = get_catalog()
        selection = get_library_registry().selection("jq240_paper_alpha_oap_extra")
        base = catalog.canonical_names("jq240") + catalog.canonical_names("paper_alpha")
        self.assertEqual(base + catalog.canonical_names("oap_extra"), selection.canonical_names)
        self.assertEqual(276, len(set(selection.canonical_names)))
        self.assertFalse(selection.criteria["returns_used"])


# ------------------------------------------------------------------------------------------------------------- sync
class FakeTushare:
    """Serves small tables and counts requests; ``quota`` limits report_rc like the account's daily limit."""

    def __init__(self, quota: int = 10**6, page_rows: dict[str, int] | None = None) -> None:
        self.quota, self.page_rows, self.calls = quota, page_rows or {}, []

    def query(self, endpoint: str, **query):
        self.calls.append((endpoint, query))
        return getattr(self, "_" + endpoint)(query)

    def __getattr__(self, name: str):
        if name.startswith("_") or name not in {
            "trade_cal", "daily", "adj_factor", "balancesheet", "stock_company", "report_rc",
        }:
            raise AttributeError(name)
        return lambda **query: self.query(name, **query)

    def _trade_cal(self, query):
        days = pd.bdate_range("2008-10-01", "2008-12-31")
        return pd.DataFrame({"cal_date": days.strftime("%Y%m%d"), "is_open": 1})

    def _daily(self, query):
        if query["ts_code"] != "600000.SH":
            return pd.DataFrame()
        return pd.DataFrame({"ts_code": "600000.SH", "trade_date": ["20081006", "20081007"], "close": [10.0, 5.5]})

    def _adj_factor(self, query):
        return pd.DataFrame({"ts_code": "600000.SH", "trade_date": ["20081006", "20081007"], "adj_factor": [1.0, 2.0]})

    def _balancesheet(self, query):
        if query["ts_code"] != "600000.SH" or not query["start_date"].startswith("2018"):
            return pd.DataFrame()
        # The second version is a later correction and must not replace the first.
        return pd.DataFrame(
            {"ts_code": "600000.SH", "ann_date": ["20180425", "20180820"], "f_ann_date": ["20180425", "20180820"],
             "end_date": "20180331", "report_type": "1", "update_flag": ["0", "1"], "contract_liab": [7.0, 9.0]}
        )

    def _stock_company(self, query):
        code, day = ("600000.SH", "19921019") if query["exchange"] == "SSE" else ("000001.SZ", None)
        return pd.DataFrame({"ts_code": [code], "setup_date": [day]})

    def _report_rc(self, query):
        self.quota -= 1
        if self.quota < 0:
            raise RuntimeError("频率超限(10次/天)")
        rows = self.page_rows.get(query["start_date"], 1) - query["offset"]
        rows = max(0, min(rows, query["limit"]))
        return pd.DataFrame(
            {"ts_code": "600000.SH", "report_date": query["start_date"], "quarter": "2026Q4", "np": 1.0,
             "org_name": [f"b{query['offset'] + i}" for i in range(rows)], "rating": "买入", "eps": 0.1}
        )


class SyncTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.raw = Path(temporary.name)
        path = self.raw / "stock_basic" / "status=L" / "data.parquet"
        path.parent.mkdir(parents=True)
        pd.DataFrame(
            {"ts_code": ["600000.SH", "000001.SZ", "300001.SZ", "600999.SH"],
             "list_date": ["19991110", "19910403", "20091030", "20091117"]}
        ).to_parquet(path)
        # The rate limiter would really wait a minute between two report_rc calls.
        patch = mock.patch("rquant.data.collector.RequestRateLimiter.acquire")
        patch.start()
        self.addCleanup(patch.stop)

    def sync(self, client, parts, **options):
        return data.sync_oap_extra(self.raw, parts, client=client, **{"through": date(2026, 12, 8), **options})["parts"]

    def test_history_parts_are_merged_and_resume_without_requests(self) -> None:
        client = FakeTushare()
        parts = ("early_prices", "contract_liab", "founding")
        self.sync(client, parts)
        prices, _ = data.load_part(self.raw, "early_prices")
        # ChiNext and stocks listed after 2008 are not fetched; prices carry the adjustment factor.
        self.assertEqual({"SH600000", "SZ000001"}, set(prices.columns))
        self.assertEqual([10.0, 11.0], prices["SH600000"].dropna().tolist())
        contracts, _ = data.load_part(self.raw, "contract_liab")
        self.assertEqual(1, len(contracts))
        row = contracts.iloc[0]
        self.assertEqual(("SH600000", 7.0, pd.Timestamp("2018-04-25")),
                         (row["instrument"], row["contract_liab"], row["available"]))
        founding, _ = data.load_part(self.raw, "founding")
        self.assertEqual(pd.Timestamp("1992-10-19"), founding.set_index("instrument")["founded"]["SH600000"])
        self.assertTrue((self.raw / "daily").exists() is False)

        count = len(client.calls)
        self.sync(client, parts)
        self.assertEqual(count, len(client.calls))

    # Break caught: retrying a refused call, losing pages at the quota, or using a quarter with missing pages.
    def test_forecasts_stop_at_the_quota_and_resume(self) -> None:
        rows = {"20261001": 3000 + 5, "20260701": 3000 + 7}
        client = FakeTushare(quota=3, page_rows=rows)
        first = self.sync(client, ["forecasts"])["forecasts"]
        self.assertEqual(4, first["requests"])
        self.assertIn("频率超限", first["stopped"])
        self.assertEqual("2026-10-01", first["first"])
        frame, _ = data.load_part(self.raw, "forecasts")
        self.assertEqual(3005, len(frame))

        client.quota = 100
        second = self.sync(client, ["forecasts"], max_requests=2)["forecasts"]
        self.assertEqual(("2026-04-01", 2), (second["first"], second["requests"]))
        self.assertEqual(3005 + 3007 + 1, len(data.load_part(self.raw, "forecasts")[0]))
        final = self.sync(client, ["forecasts"], max_requests=90)["forecasts"]
        self.assertEqual((0, None, "2010-01-01"), (final["remaining_quarters"], final["stopped"], final["first"]))

    def test_no_forecast_quarter_yet_leaves_nothing_to_load(self) -> None:
        self.sync(FakeTushare(quota=0), ["forecasts"])
        with self.assertRaisesRegex(DataContractError, "sync-oap-extra --parts forecasts"):
            data.load_part(self.raw, "forecasts")

    def test_unknown_part_is_refused(self) -> None:
        with self.assertRaises(DataContractError):
            self.sync(FakeTushare(), ["prices"])


# Break caught: a second report_rc call exactly a minute after the first, which Tushare refused.
def test_forecast_requests_are_more_than_a_minute_apart():
    now = [0.0]
    limiter = data.forecast_limiter(clock=lambda: now[0], sleeper=lambda delay: now.__setitem__(0, now[0] + delay))
    times = []
    for _ in range(3):
        limiter.acquire()
        times.append(now[0])
    assert times == [0.0, 70.0, 140.0]


# ----------------------------------------------------------------------------------------------------------- panels
class PanelTests(unittest.TestCase):
    def test_contract_liabilities_need_a_statement_public_by_the_same_day(self) -> None:
        ends = pd.to_datetime(["2017-12-31", "2018-03-31", "2018-06-30", "2018-09-30", "2018-12-31"])
        fundamentals = pd.DataFrame(
            {"instrument": "SH600000", "end_date": ends, "ann_date": pd.to_datetime(
                ["2018-03-20", "2018-04-25", "2018-08-20", "2018-10-25", "2019-03-20"])}
        )
        contracts = pd.DataFrame(
            {"instrument": "SH600000", "end_date": ends[1:4], "contract_liab": [7.0, np.nan, 9.0],
             "available": pd.to_datetime(["2018-04-25", "2018-08-20", "2018-10-26"])}
        )
        result = data.with_contract_liabilities(fundamentals, contracts)["contract_liab"]
        np.testing.assert_array_equal([0.0, 7.0, 0.0, np.nan, np.nan], result)

    def test_repurchase_counts_stages_under_way_for_a_year(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = root / "repurchase" / "data.parquet"
            path.parent.mkdir()
            pd.DataFrame(
                {"ts_code": ["600000.SH", "000001.SZ"], "ann_date": ["20200302", "20200302"],
                 "proc": ["实施", "预案"], "amount": 1.0}
            ).to_parquet(path)
            entry = {"date": "2019-01-01", "path": "repurchase/data.parquet", "rows": 2, "sha256": sha256_file(path)}
            (root / ALT_MANIFEST).write_text(json.dumps(
                {"status": "complete",
                 "endpoints": {"repurchase": {"first": "2019-01-01", "fingerprint": "f", "files": [entry]}}}
            ))
            dates = pd.bdate_range("2019-12-02", "2021-06-30")
            values, fingerprint = data.repurchase_year(root, dates, ["SH600000", "SZ000001"])
        panel = pd.DataFrame(values, index=dates)
        self.assertEqual("f", fingerprint)
        self.assertTrue(panel.loc[:"2019-12-31"].isna().all().all())
        self.assertEqual(0.0, panel.loc["2020-02-28", 0])
        self.assertEqual(1.0, panel.loc["2020-03-03", 0])
        self.assertEqual(1.0, panel.loc["2021-02-26", 0])
        self.assertEqual(0.0, panel.loc["2021-03-10", 0])
        self.assertTrue((panel.loc["2020-01-01":, 1] == 0).all())


REPORT_DATES = pd.bdate_range("2019-01-01", "2020-12-31")


def reports(*rows: tuple) -> pd.DataFrame:
    frame = pd.DataFrame(rows, columns=["report_date", "org_name", "quarter", "np", "rating"])
    return frame.assign(ts_code="600000.SH")


def annuals(*rows: tuple) -> pd.DataFrame:
    frame = pd.DataFrame(rows, columns=["end_date", "ann_date", "n_income_attr_p"]).assign(instrument="SH600000")
    return frame.assign(end_date=pd.to_datetime(frame["end_date"]), ann_date=pd.to_datetime(frame["ann_date"]))


class ForecastPanelTests(unittest.TestCase):
    REPORTS = reports(
        ("20191008", "A", "2019Q4", 100.0, "买入-A"),
        ("20191008", "A", "2020Q4", 140.0, "买进"),
        ("20191015", "B", "2019Q4", 200.0, "中性"),
        ("20191119", "A", "2019Q4", 120.0, "增持"),
        ("20191119", "C", "2019Q3", 999.0, "无评级"),
        ("20200302", "B", "2020Q4", 260.0, "中性"),
    )
    ANNUALS = annuals(("2018-12-31", "2019-03-20", 5e5), ("2019-12-31", "2020-03-20", 2e6))

    def panels(self, last="2020-12-31", first="2019-01-01"):
        known = self.REPORTS[pd.to_datetime(self.REPORTS["report_date"]) <= last]
        annual = self.ANNUALS[self.ANNUALS["ann_date"] <= last]
        dates = REPORT_DATES[REPORT_DATES <= last]
        arrays = data.forecast_panels(known, first, annual, dates, ["SH600000"])
        self.assertEqual(set(data.FORECAST_PANELS), set(arrays))
        return pd.DataFrame({name: values[:, 0] for name, values in arrays.items()}, index=dates)

    def test_consensus_values(self) -> None:
        panel = self.panels()
        # Usable the day after the report.
        self.assertTrue(np.isnan(panel["an_np"]["2019-10-08"]))
        self.assertEqual(1e6, panel["an_np"]["2019-10-09"])
        day = panel.loc["2019-10-16"]
        self.assertEqual((1.5e6, 2.0, 2.0), (day["an_np"], day["an_brokers"], day["an_rating"]))
        self.assertAlmostEqual(np.std([1e6, 2e6], ddof=1), day["an_np_std"], places=3)
        # A's new forecast replaces the old one, and the month-ago mean is the previous consensus.
        day = panel.loc["2019-11-20"]
        self.assertEqual((1.6e6, 1.5e6, 2.0, 2.5), tuple(day[["an_np", "an_np_before", "an_brokers", "an_rating"]]))

    def test_annual_report_moves_the_year_and_gives_the_surprise(self) -> None:
        panel = self.panels()
        # Reported 2.0 million against 1.6 million expected the day before.
        self.assertAlmostEqual(0.4e6, panel["an_surprise"]["2020-03-20"], places=3)
        self.assertEqual(1, panel["an_surprise"].notna().sum())
        self.assertAlmostEqual(1.6e6, panel["an_np"]["2020-03-19"], places=3)
        # From the report on, the 2020 forecasts of A (140) and B (260) count, also in the month-ago mean.
        self.assertEqual((2e6, 1.4e6), tuple(panel.loc["2020-03-20", ["an_np", "an_np_before"]]))
        # A's October forecast expires after 180 days (2020-04-05), B's in August.
        self.assertEqual(2.6e6, panel["an_np"]["2020-04-06"])
        self.assertTrue(np.isnan(panel["an_np"]["2020-09-01"]))
        self.assertTrue(np.isnan(panel["an_rating"]["2020-09-01"]))

    def test_first_half_year_after_the_first_synced_report_is_missing(self) -> None:
        panel = self.panels(first="2019-10-01")
        self.assertTrue(panel.loc[:"2020-03-28"].isna().all().all())
        self.assertTrue(np.isfinite(panel["an_np"]["2020-03-30"]))

    def test_truncated_data_gives_the_same_panels(self) -> None:
        full = self.panels()
        for last in ("2019-11-18", "2020-03-19", "2020-03-20", "2020-05-29"):
            pd.testing.assert_frame_equal(full.loc[:last], self.panels(last=last), rtol=1e-12)


def monthly_mean(price: pd.DataFrame, lags: list[int], minimum: int) -> np.ndarray:
    monthly = price / price.shift(21) - 1
    values = np.stack([monthly.shift(21 * (j - 1)).to_numpy() for j in lags])
    count = np.isfinite(values).sum(axis=0)
    total = np.where(np.isfinite(values), values, 0).sum(axis=0)
    return np.where(count >= minimum, total / np.maximum(count, 1), np.nan)


def season_panels(price: pd.DataFrame, start: int) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Canonical closes from row ``start`` on and the panels loaded from files split at that day."""
    dates = price.index[start:]
    names = list(price.columns)
    # Adjustment factors differ from 1, and canonical closes start at 1 for every stock, as CanonicalBuilder makes them.
    factor = pd.Series(np.arange(1, len(names) + 1) * 1.5, index=names)
    bars = price.iloc[start:]
    close = bars / bars.bfill().iloc[0]
    with tempfile.TemporaryDirectory() as temporary:
        canonical, raw = Path(temporary) / "canonical", Path(temporary) / "raw"
        long = bars.stack().rename("price").rename_axis(["datetime", "instrument"]).reset_index()
        long["close"] = close.stack().to_numpy()
        long["raw_close"] = long["price"] / long["instrument"].map(factor)
        for year, frame in long.groupby(long["datetime"].dt.year):
            path = canonical / "bars" / f"year={year}" / "bars.parquet"
            path.parent.mkdir(parents=True)
            frame.drop(columns="price").to_parquet(path)
        for day in bars.apply(pd.Series.first_valid_index).dropna().unique():
            path = raw / "adj_factor" / f"trade_date={pd.Timestamp(day):%Y%m%d}" / "data.parquet"
            path.parent.mkdir(parents=True)
            codes = [f"{name[2:]}.{name[:2]}" for name in names]
            pd.DataFrame({"ts_code": codes, "adj_factor": factor.to_numpy()}).to_parquet(path)
        early = price.iloc[: start + 40]
        return close, data.early_season_panels(canonical, raw, early, dates, names)


@needs_compiler
def test_old_seasonality_equals_the_whole_price_history():
    """Early prices and bars give the values of one unbroken history, on every day and for every stock."""
    rng = np.random.default_rng(4)
    days = pd.bdate_range("1993-01-04", periods=6200)
    names = [f"SH60000{i}" for i in range(6)]
    walk = 20 * np.exp(np.cumsum(rng.normal(0, 0.01, (6200, 6)), axis=0))
    price = pd.DataFrame(walk, index=days, columns=names)
    start = 3900
    price.iloc[:1500, 1] = np.nan  # listed later
    price.iloc[start - 30 : start + 10, 2] = np.nan  # suspended when the bars start, back within the shared days
    price.iloc[start - 300 : start + 200, 3] = np.nan  # back after the early prices end
    price.iloc[start - 100 :, 4] = np.nan  # delisted before the bars start
    price.iloc[: start + 500, 5] = np.nan  # listed after the early prices
    close, panels = season_panels(price, start)
    # The test library only takes bar fields: three of them carry one signal's two panels at a time.
    filled = price.ffill()
    for name, (lags, minimum) in data.OLD_MONTHS.items():
        carrier = {"close": "close", f"early_sum_{name}": "volume", f"early_count_{name}": "amount"}
        arrays = {"close": close.to_numpy(), "volume": panels[f"early_sum_{name}"],
                  "amount": panels[f"early_count_{name}"]}

        def build(inputs, name=name, carrier=carrier):
            graph = OAPExtraSignals()
            value = op.where(graph.trading, getattr(graph, "_s_" + name)(), np.nan)
            return op.lower(value, {key: inputs[field] for key, field in carrier.items()})

        output = run_library({name: build}, arrays)[name]
        expected = np.where(price.notna(), monthly_mean(filled, list(lags), minimum), np.nan)[start:]
        assert np.isfinite(expected[:, :4]).any(axis=0).all()
        np.testing.assert_allclose(output, expected, rtol=1e-8, atol=1e-11, err_msg=name)
    # The 11-15 year averages exist from the first day of the bars.
    first = monthly_mean(filled, list(data.OLD_MONTHS["MomSeason11YrPlus"][0]), 2)[start]
    assert np.isfinite(first[0])


def test_early_prices_must_overlap_the_factor_calendar():
    days = pd.bdate_range("2008-01-01", "2008-12-31")
    prices = pd.DataFrame({"a": 1.0}, index=days)
    for early, dates in (
        (prices, pd.bdate_range("2008-12-15", periods=300)),
        (prices, days[100:].delete(5)),
    ):
        with pytest.raises(DataContractError, match="must share"):
            data._shared_level(early, pd.DataFrame({"a": 1.0}, index=dates))


@needs_compiler
def test_market_series_and_last_residual_match_numpy():
    rng = np.random.default_rng(9)
    close, cap = rng.normal(size=(120, 40)), rng.normal(size=(120, 40))
    close[rng.random(close.shape) < 0.1] = np.nan
    universe = (rng.random(close.shape) < 0.95).astype(float)
    universe[7, 20:] = 0
    names = {
        "mean": lambda i: op.lower(extra_op.market(op.input_("close"), op.input_("volume") > 0, "mean"), i),
        "sum": lambda i: op.lower(extra_op.market(op.input_("close"), op.input_("volume") > 0, "sum"), i),
        "residual": lambda i: op.lower(extra_op.last_residual(op.input_("close"), [op.input_("cap")], 12, 8, 3), i),
    }
    output = run_library(names, {"close": close, "volume": universe, "cap": cap})
    member = np.where(universe > 0, close, np.nan)
    expected = pd.DataFrame(member).agg(["mean", "sum", "count"], axis=1)
    known = expected["count"] >= 30
    assert not known[7]
    for how in ("mean", "sum"):
        np.testing.assert_allclose(output[how], np.tile(expected[how].where(known).to_numpy()[:, None], (1, 40)),
                                   rtol=1e-10, atol=1e-12)
    for t in range(120):
        rows = np.arange(t, max(-1, t - 36), -3)
        for col in range(0, 40, 7):
            kept = rows[np.isfinite(close[rows, col])]
            if not np.isfinite(close[t, col]) or len(kept) < 8:
                assert np.isnan(output["residual"][t, col])
                continue
            design = np.column_stack([np.ones(len(kept)), cap[kept, col]])
            beta = np.linalg.lstsq(design, close[kept, col], rcond=None)[0]
            np.testing.assert_allclose(output["residual"][t, col], close[t, col] - design[0] @ beta, rtol=1e-7)


# ------------------------------------------------------------------------------------------------ whole libraries
@cache
def compiled(library):
    temporary = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
    engine = KunQuantFactorEngine(temporary.name, FactorBuildConfig(factor_set=library.family, workers=2))
    return temporary, engine, engine.compile(), engine.compile_statements()


def calculate(library, inputs):
    _, engine, module, statement_modules = compiled(type(library)())
    close = inputs["close"]
    prepared = library.align_reference_inputs(inputs, close.index, close.columns)
    statements = engine.run_statements(prepared, close.index, close.columns, statement_modules)
    arrays = {}
    for name in engine.input_fields:
        value = statements.daily(name) if name in statements else prepared[name]
        if isinstance(value, pd.Series):
            value = np.repeat(value.to_numpy()[:, None], len(close.columns), axis=1)
        arrays[name] = np.ascontiguousarray(value, dtype=float)
    output = engine.run(arrays, module=module, statements=statements)
    return {
        spec.source_name: pd.DataFrame(output[spec.canonical_name], index=close.index, columns=close.columns)
        for spec in library.specs
    }


@cache
def example() -> dict:
    """``oap``'s synthetic market plus the new panels; the analyst panels come from made-up broker reports."""
    inputs = synthetic_inputs()
    close = inputs["close"]
    rng = np.random.default_rng(31)
    dates, instruments = close.index, close.columns
    fundamentals = inputs["fundamentals"]
    post = fundamentals["end_date"].dt.year >= 2018
    advance = fundamentals["adv_receipts"].copy()
    fundamentals["contract_liab"] = np.where(post, 0.9 * advance, 0.0)
    fundamentals["adv_receipts"] = np.where(post, 0.1 * advance, advance)
    fundamentals.loc[fundamentals["instrument"] == instruments[6], ["contract_liab", "adv_receipts"]] = 0.0

    def frame(values):
        return pd.DataFrame(values, index=dates, columns=instruments)

    short = rng.lognormal(14, 1, close.shape)
    financed = np.ones(close.shape)
    short[:, 7] = financed[:, 7] = 0.0
    short[:, 8] = 0.0
    rows = []
    scale = inputs["cap"].iloc[100]
    for number, name in enumerate(instruments[:-2]):
        for broker in range(3 + number % 5):
            for day in rng.choice(dates[::7], 60, replace=False):
                for ahead in range(3):
                    profit = scale.iloc[number] * rng.uniform(0.01, 0.06) if np.isfinite(scale.iloc[number]) else 5e7
                    rows.append((f"{name[2:]}.SH", f"{pd.Timestamp(day):%Y%m%d}", f"b{broker}",
                                 f"{pd.Timestamp(day).year + ahead}Q4", profit / 1e4,
                                 rng.choice(["买入", "增持", "中性", "减持", "卖出", "无"])))
    forecasts = pd.DataFrame(rows, columns=["ts_code", "report_date", "org_name", "quarter", "np", "rating"])
    first = "2012-01-01"
    return {
        **inputs,
        "alt_rqye": frame(short),
        "alt_rzye": frame(financed),
        "repurchase_year": frame((rng.random(close.shape) < 0.1).astype(float)),
        "founded_day": frame(np.tile(rng.integers(5000, 14000, len(instruments)).astype(float), (len(dates), 1))),
        **{f"early_sum_{name}": frame(rng.normal(0, 0.1, close.shape)) for name in data.OLD_MONTHS},
        **{f"early_count_{name}": frame(rng.integers(0, 40, close.shape).astype(float)) for name in data.OLD_MONTHS},
        **{k: frame(v) for k, v in data.forecast_panels(forecasts, first, fundamentals, dates, instruments).items()},
        "forecasts": forecasts,
    }


def known_at(inputs, last):
    result = truncated({key: value for key, value in inputs.items() if key != "forecasts"}, last)
    reports_known = inputs["forecasts"][inputs["forecasts"]["report_date"] <= f"{last:%Y%m%d}"]
    close = result["close"]
    panels = data.forecast_panels(reports_known, "2012-01-01", result["fundamentals"], close.index, close.columns)
    return {**result, **{k: pd.DataFrame(v, index=close.index, columns=close.columns) for k, v in panels.items()}}


@cache
def outputs() -> dict:
    return {**calculate(OAPExtraLibrary(), example()), **calculate(OAPAnalystLibrary(), example())}


@needs_compiler
def test_every_signal_is_populated_and_missing_without_a_quote():
    close = example()["close"]
    assert set(outputs()) == {*OAP_EXTRA_NAMES, *OAP_ANALYST_NAMES}
    for name, panel in outputs().items():
        assert np.isfinite(panel.to_numpy()).any(), name
        assert not np.isinf(panel.to_numpy()).any(), name
        assert panel.where(close.isna()).isna().all().all(), name


# Break caught: any signal that reads a later quote, report, statement or market-wide estimate.
@needs_compiler
def test_no_signal_uses_information_after_its_row():
    dates = example()["close"].index
    for cut in (1500, 2000):
        last = dates[cut]
        past = known_at(example(), last)
        for library in (OAPExtraLibrary(), OAPAnalystLibrary()):
            for name, actual in calculate(library, past).items():
                expected = outputs()[name].loc[:last]
                np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-9, equal_nan=True, err_msg=name)


def check(name, expected, traded=True):
    actual = outputs()[name].to_numpy()
    expected = np.asarray(expected, dtype=float)
    if traded:
        expected = np.where(example()["close"].notna(), expected, np.nan)
    assert np.isfinite(expected).any(), name
    np.testing.assert_allclose(actual, expected, rtol=1e-7, atol=1e-10, equal_nan=True, err_msg=name)


def statement_panel(values: pd.Series) -> pd.DataFrame:
    """A statement value per (instrument, quarter) as known each day: the newest quarter already announced."""
    inputs = example()
    close, statements = inputs["close"], inputs["fundamentals"]
    result = pd.DataFrame(np.nan, index=close.index, columns=close.columns)
    for name, rows in statements.assign(value=values).groupby("instrument"):
        rows = rows.sort_values("end_date")
        latest = np.full(len(close), -1)
        for position, announced in enumerate(rows["ann_date"]):
            latest[close.index.searchsorted(announced):] = np.maximum(
                latest[close.index.searchsorted(announced):], position)
        column = np.r_[rows["value"].to_numpy(dtype=float), np.nan]
        result[name] = column[latest]
    return result


@needs_compiler
def test_event_and_trading_signals_match_direct_definitions():
    x = example()
    close, cap = x["close"], x["cap"]
    eligible = (x["alt_rqye"] > 0) | (x["alt_rzye"] > 0)
    short = (x["alt_rqye"] / cap.ffill().shift(1)).where(eligible)
    check("ShortInterest", short)
    assert outputs()["ShortInterest"].iloc[:, 7].isna().all()
    assert (outputs()["ShortInterest"].iloc[1:, 8].dropna() == 0).all()
    check("ShareRepurchase", x["repurchase_year"])
    days = (close.index - pd.Timestamp("1970-01-01")).days.to_numpy()[:, None]
    listed = (x["list_date"] - pd.Timestamp("1970-01-01")).dt.days.to_numpy()[None, :]
    months = (days - listed) / 30.4375
    age = (days - x["founded_day"].to_numpy()) / 365.25
    check("AgeIPO", np.where((months >= 3) & (months <= 36) & (age >= 0), age, np.nan))


@needs_compiler
def test_deferred_revenue_adds_contract_liabilities():
    x = example()
    statements = x["fundamentals"]
    deferred = statements["adv_receipts"].fillna(0) + statements["contract_liab"]
    # Quarter four back on the calendar, so a missing quarter gives a missing change.
    keyed = pd.DataFrame({"instrument": statements["instrument"], "end": statements["end_date"], "d": deferred,
                          "a": statements["total_assets"]})
    before = keyed.assign(end=keyed["end"] + pd.offsets.QuarterEnd(4))
    joined = keyed.merge(before, on=["instrument", "end"], how="left", suffixes=("", "0"))
    change = (joined["d"] - joined["d0"]) / ((joined["a"] + joined["a0"]) / 2)
    change = change.where((joined["d"] != 0) | (joined["d0"] != 0))
    expected = statement_panel(pd.Series(change.to_numpy(), index=statements.index))
    actual = outputs()["DelDRC"]
    assert actual.iloc[:, 6].isna().all()
    columns = [i for i in range(actual.shape[1]) if i != 0]  # stock 0 has a hole in its statements
    expected = expected.where(x["close"].notna())
    np.testing.assert_allclose(actual.iloc[:, columns], expected.iloc[:, columns], rtol=1e-9, equal_nan=True)
    assert np.isfinite(expected.iloc[-1]).sum() > 30


@needs_compiler
def test_liquidity_beta_matches_direct_regressions():
    x = example()
    price = x["close"].ffill()
    returns = (x["close"] / x["close"].shift(1) - 1).to_numpy()
    market = x["mkt"].to_numpy()
    abnormal = returns - market[:, None]
    signed = np.sign(abnormal) * x["amount"].to_numpy() / 1e8
    days, stocks = returns.shape
    gamma = np.full((days, stocks), np.nan)
    signed_before = np.vstack([np.full(stocks, np.nan), signed[:-1]])
    returns_before = np.vstack([np.full(stocks, np.nan), returns[:-1]])
    for t in range(20, days):
        window = np.arange(t - 20, t + 1)
        for col in range(stocks):
            y, a, b = abnormal[window, col], signed_before[window, col], returns_before[window, col]
            ok = np.isfinite(y) & np.isfinite(a) & np.isfinite(b)
            if ok.sum() >= 15:
                design = np.column_stack([np.ones(ok.sum()), a[ok], b[ok]])
                gamma[t, col] = np.linalg.solve(design.T @ design, design.T @ y[ok])[1]
    member = x["universe"].to_numpy()

    def average(values, how):
        values = np.where(member, values, np.nan)
        count = np.isfinite(values).sum(axis=1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return np.where(count >= 30, getattr(np, how)(values, axis=1), np.nan)

    def back(values, rows=21):
        return np.concatenate([np.full((rows, *values.shape[1:]), np.nan), values[:-rows]])

    value = back(average(x["cap"].to_numpy(), "nansum")) / 1e10
    change, level = average(gamma - back(gamma), "nanmean"), average(gamma, "nanmean")
    scaled = value * change
    design_all = np.column_stack([np.ones(days), back(scaled), back(value * level)])
    innovation = np.full(days, np.nan)
    for t in range(days):
        rows = np.arange(t, max(-1, t - 60 * 21), -21)
        rows = rows[np.isfinite(scaled[rows]) & np.isfinite(design_all[rows]).all(axis=1)]
        if len(rows) >= 24 and rows[0] == t:
            beta = np.linalg.lstsq(design_all[rows], scaled[rows], rcond=None)[0]
            innovation[t] = scaled[t] - design_all[t] @ beta
    months = [pd.Series(x[name]).rolling(21, min_periods=15).sum().to_numpy() for name in ("mkt", "smb", "hml")]
    monthly = (price / price.shift(21) - 1).to_numpy()
    actual = outputs()["BetaLiquidityPS"].to_numpy()
    compared = 0
    for t in range(59 * 21, days, 97):
        rows = np.arange(t - 59 * 21, t + 1, 21)
        design = np.column_stack([np.ones(60), innovation[rows], *(m[rows] for m in months)])
        for col in range(0, stocks, 6):
            ok = np.isfinite(design).all(axis=1) & np.isfinite(monthly[rows, col])
            if ok.sum() < 36 or not np.isfinite(x["close"].iloc[t, col]):
                assert np.isnan(actual[t, col])
                continue
            scale = np.abs(design[ok]).max(axis=0)
            beta = np.linalg.lstsq(design[ok] / scale, monthly[rows, col][ok], rcond=None)[0] / scale
            np.testing.assert_allclose(actual[t, col], beta[1], rtol=1e-5)
            compared += 1
    assert compared > 10


@needs_compiler
def test_analyst_signals_match_direct_definitions():
    x = example()
    np_, before, rating = x["an_np"], x["an_np_before"], x["an_rating"]
    cap = x["cap"].ffill()
    check("AnalystRevision", np_ / before.where(before > 0))
    change = rating.shift(21) - rating
    check("ChangeInRecommendation", change)
    check("UpRecomm", (change > 0).astype(float).where(change.notna()))
    check("DownRecomm", (change < 0).astype(float).where(change.notna()))
    check("FEPS", np_ / x["basic_total_share"])
    check("ForecastDispersion", x["an_np_std"] / np_.abs())
    check("sfe", np_ / x["cap"])
    check("ConsRecomm", np.where(rating > 3, 1.0, np.where(rating <= 1.5, 0.0, np.nan)))
    brokers = x["an_brokers"].where(x["an_brokers"] > 0)
    earlier = brokers.shift(63)
    check("ChNAnalyst", (brokers < earlier).astype(float).where(brokers.notna() & earlier.notna()))
    monthly = (np_ - before) / cap.shift(21)
    check("REV6", sum(monthly.shift(21 * j) for j in range(6)))


@needs_compiler
def test_earnings_streak_repeats_the_sign():
    x = example()
    surprise = (x["an_surprise"] / x["cap"].ffill().shift(1)).to_numpy()
    expected = np.full(surprise.shape, np.nan)
    for col in range(surprise.shape[1]):
        events = np.flatnonzero(np.isfinite(surprise[:, col]))
        for previous, row, following in zip(events, events[1:], [*events[2:], 10**9], strict=False):
            if row - previous <= 320 and surprise[row, col] * surprise[previous, col] > 0:
                expected[row:min(following, row + 321), col] = surprise[row, col]
    check("EarningsStreak", expected)


@needs_compiler
def test_group_signals_pick_the_right_corners():
    x = example()
    short = outputs()["ShortInterest"].where(x["an_rating"].notna() & x["universe"])
    rating = x["an_rating"].where(outputs()["ShortInterest"].notna() & x["universe"])
    both = outputs()["Recomm_ShortInterest"]
    rows, cols = np.nonzero(both.to_numpy() == 1)
    assert len(rows)
    low_short = short.rank(axis=1, pct=True).to_numpy()[rows, cols]
    best = rating.rank(axis=1, pct=True, method="min").to_numpy()[rows, cols]
    assert low_short.max() <= 0.25 and best.max() <= 0.25
    rows, cols = np.nonzero(both.to_numpy() == 0)
    assert len(rows)
    assert short.rank(axis=1, pct=True).to_numpy()[rows, cols].min() >= 0.75
    assert rating.rank(axis=1, pct=True, method="max").to_numpy()[rows, cols].min() >= 0.75


@needs_compiler
def test_forecast_direction_only_covers_the_high_accrual_half():
    from test_oap import calculate as calculate_oap

    x = example()
    accruals = calculate_oap(x)["Accruals"].where(x["universe"])
    actual = outputs()["ChForecastAccrual"]
    revision = x["an_np"] - x["an_np_before"]
    share = accruals.rank(axis=1, pct=True)
    known = actual.notna()
    assert known.to_numpy().sum() > 1000
    assert share.where(known).min().min() >= 0.45
    # Everything clearly in the upper half with a revision is there, and the sign follows the revision.
    assert known.where((share > 0.55) & revision.notna() & revision.ne(0), True).all().all()
    np.testing.assert_array_equal(actual.to_numpy()[known], (revision > 0).to_numpy()[known])


@needs_compiler
def test_loading_reads_the_synced_files():
    """The panels built from a synced raw folder reach the library with their hashes."""
    x = example()
    close = x["close"].iloc[:900]
    dates, instruments = close.index, close.columns
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary) / "raw"
        extra = root / data.EXTRA_DIRECTORY
        extra.mkdir(parents=True)
        days = pd.bdate_range("2005-01-03", dates[30])
        prices = pd.DataFrame({name: 5.0 + np.arange(len(days)) * 0.01 for name in instruments[:3]}, index=days)
        data._publish(extra, "early_prices", prices, {"first": "2005-01-03"})
        contracts = pd.DataFrame({"instrument": instruments[:1], "end_date": pd.Timestamp("2018-03-31"),
                                  "available": pd.Timestamp("2018-04-01"), "contract_liab": 1.0})
        data._publish(extra, "contract_liab", contracts, {})
        founding = pd.DataFrame({"instrument": instruments[:1], "founded": pd.Timestamp("1970-01-11")})
        data._publish(extra, "founding", founding, {})
        canonical = Path(temporary) / "canonical"
        bars = close.rename_axis(index="datetime", columns="instrument").stack().rename("close").reset_index()
        for year, frame in bars.assign(raw_close=bars["close"]).groupby(bars["datetime"].dt.year):
            path = canonical / "bars" / f"year={year}" / "bars.parquet"
            path.parent.mkdir(parents=True)
            frame.to_parquet(path)
        # The third stock trades again only after the early prices end.
        path = root / "adj_factor" / f"trade_date={close.iloc[:, 2].first_valid_index():%Y%m%d}" / "data.parquet"
        path.parent.mkdir(parents=True)
        pd.DataFrame({"ts_code": [f"{instruments[2][2:]}.SH"], "adj_factor": [1.0]}).to_parquet(path)
        with mock.patch.object(data, "repurchase_year", return_value=(np.zeros(close.shape), "r")):
            base = x["fundamentals"].drop(columns="contract_liab")
            panels, hashes = OAPExtraLibrary().load_panels(canonical, root, base, dates, instruments)
        data._publish(extra, "forecasts", x["forecasts"], {"first": "2012-01-01"})
        analyst, analyst_hashes = OAPAnalystLibrary().load_panels(canonical, root, base, dates, instruments)
        (extra / "founding.parquet").write_bytes(b"changed")
        with pytest.raises(DataContractError, match="differs from its manifest"):
            data.load_part(root, "founding")
    assert set(hashes) == {"early_prices", "contract_liab", "founding", "repurchase"}
    assert set(analyst_hashes) == {"forecasts"} and set(analyst) == set(data.FORECAST_PANELS)
    assert (panels["founded_day"][:, 0] == 10).all() and np.isnan(panels["founded_day"][:, 1]).all()
    # Eleven years before the last day the early prices have started; sixteen years before they have not.
    count = panels["early_count_MomOffSeason11YrPlus"][-1]
    assert count[0] > 0 and count[3] == 0
    assert (panels["early_count_MomOffSeason16YrPlus"] == 0).all()
    assert "contract_liab" in panels["fundamentals"]
