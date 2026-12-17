from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from rquant.data.alt_daily import ALT_MANIFEST, ALT_PANELS, alt_daily_panels
from rquant.factors.catalog import get_catalog
from rquant.factors.engine import FactorBuildConfig, KunQuantFactorEngine, cpp_compiler_available
from rquant.factors.libraries.alt_flow import ALT_FLOW_NAMES, AltFlowLibrary
from rquant.factors.libraries.registry import get_library_registry
from rquant.io import sha256_file

KUNQUANT_READY = importlib.util.find_spec("KunQuant") is not None and cpp_compiler_available()


class AltFlowCatalogTests(unittest.TestCase):
    def test_catalog_and_union(self) -> None:
        catalog = get_catalog()
        self.assertEqual(tuple(f"altf_{index:03d}" for index in range(1, 19)), catalog.canonical_names("alt_flow"))
        self.assertEqual(len(ALT_FLOW_NAMES), len(set(ALT_FLOW_NAMES)))
        self.assertEqual("kunquant", AltFlowLibrary().backend)
        selection = get_library_registry().selection("jq240_alt_flow")
        self.assertEqual(catalog.canonical_names("jq240") + catalog.canonical_names("alt_flow"),
                         selection.canonical_names)
        self.assertFalse(selection.criteria["returns_used"])


class AltDailyPanelTests(unittest.TestCase):
    """The panels' dates, units and zero filling, read from raw partitions."""

    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.dates = pd.DatetimeIndex(["2020-01-02", "2020-01-03", "2020-01-06", "2020-01-07"])
        flow = {f"{side}_{size}_amount": 2.0 for side in ("buy", "sell") for size in ("sm", "lg", "elg")}
        endpoints = {
            "moneyflow": [("2020-01-03", pd.DataFrame(
                {"ts_code": ["600000.SH"], "trade_date": "20200103", "net_mf_amount": [-1.5], **flow}))],
            "margin_detail": [(day, pd.DataFrame(
                {"ts_code": ["600000.SH"], "trade_date": day.replace("-", ""), "rzye": [value], "rzmre": [1.0],
                 "rqye": [np.nan]})) for day, value in (("2020-01-03", 7.0), ("2020-01-06", 8.0))],
            "top_list": [
                ("2020-01-03", pd.DataFrame()),
                ("2020-01-06", pd.DataFrame(
                    {"ts_code": ["000001.SZ"] * 2, "trade_date": "20200106", "l_buy": 1.0, "l_sell": 1.0,
                     "l_amount": 2.0, "net_amount": [10.0, 30.0], "net_rate": 1.0, "amount_rate": 1.0})),
            ],
        }
        manifest: dict = {"status": "complete", "endpoints": {}}
        for endpoint, days in endpoints.items():
            files = []
            for day, frame in days:
                path = self.root / endpoint / day / "data.parquet"
                path.parent.mkdir(parents=True)
                frame.to_parquet(path)
                files.append({"date": day, "page": 0, "path": f"{endpoint}/{day}/data.parquet", "rows": len(frame),
                              "sha256": sha256_file(path)})
            manifest["endpoints"][endpoint] = {"fingerprint": endpoint, "files": files}
        (self.root / ALT_MANIFEST).write_text(json.dumps(manifest), encoding="utf-8")

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_panels(self) -> None:
        panels, hashes = alt_daily_panels(self.root, self.dates, ["SH600000", "SZ000001"])
        self.assertEqual(set(ALT_PANELS), set(panels))
        self.assertEqual({"alt_moneyflow", "alt_margin", "alt_top_list"}, set(hashes))
        nan = np.nan
        expected = {
            # 10,000 CNY becomes CNY; a stock-day without a money-flow row stays missing.
            "alt_net_mf": [[nan, nan], [-15_000.0, nan], [nan, nan], [nan, nan]],
            # 3 January's balance is known on 6 January; the stock that is not eligible has 0 on covered days only.
            "alt_rzye": [[nan, nan], [nan, nan], [7.0, 0.0], [8.0, 0.0]],
            "alt_rqye": [[nan, nan], [nan, nan], [0.0, 0.0], [0.0, 0.0]],
            # A synced day with nobody on the list is 0, a day that was not synced is missing.
            "alt_lhb_entries": [[nan, nan], [0.0, 0.0], [0.0, 2.0], [nan, nan]],
            "alt_lhb_net": [[nan, nan], [0.0, 0.0], [0.0, 20.0], [nan, nan]],
        }
        for name, values in expected.items():
            np.testing.assert_allclose(panels[name].to_numpy(), values, err_msg=name)


def synthetic_inputs(days: int = 140, stocks: int = 6, seed: int = 5) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2023-01-02", periods=days, name="datetime")
    instruments = pd.Index([f"SH{600000 + index}" for index in range(stocks)], name="instrument")

    def panel(values: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame(values, index=dates, columns=instruments)

    close = panel(10.0 * np.exp(rng.normal(0, 0.02, (days, stocks)).cumsum(axis=0)))
    close.iloc[60:67, 1] = np.nan  # suspended
    close.iloc[:45, 2] = np.nan  # listed late
    quoted = close.notna()
    inputs = {
        "close": close,
        "amount": panel(rng.uniform(1e8, 3e8, (days, stocks))).where(quoted),
        "cap": (close * 1e9).where(quoted),
    }
    for name, (endpoint, _) in ALT_PANELS.items():
        if endpoint == "moneyflow":
            values = panel(rng.uniform(-4e7, 4e7, (days, stocks)) if name == "alt_net_mf"
                           else rng.uniform(0, 4e7, (days, stocks)))
            values = values.mask(rng.random((days, stocks)) < 0.02)
            values.iloc[63, 1] = 9e9  # a value on a suspended day must be ignored
        elif endpoint == "margin_detail":
            values = panel(rng.uniform(1e7, 2e7, (days, stocks)))
            values.iloc[:, 3] = 0.0  # never eligible
            values.iloc[:80, 4] = 0.0  # becomes eligible
            values.iloc[110:, 5] = 0.0  # leaves the list
        else:
            listed = rng.random((days, stocks)) < 0.05
            values = panel(np.where(listed, 1.0 if name.endswith("entries") else rng.uniform(-2e7, 2e7), 0.0))
        values.iloc[:15] = np.nan  # before the data starts
        inputs[name] = values
    inputs["alt_buy_elg"].iloc[90:112, 0] = inputs["alt_sell_elg"].iloc[90:112, 0]
    inputs["alt_buy_lg"].iloc[90:112, 0] = inputs["alt_sell_lg"].iloc[90:112, 0]  # flat main flow: no z-score
    return inputs


def expected(inputs: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Pandas reference written from the definitions in the module docstring."""
    minimum = {1: 1, 5: 3, 20: 10}
    close = inputs["close"]
    result = {name: pd.DataFrame(np.nan, index=close.index, columns=close.columns) for name in ALT_FLOW_NAMES}

    def ratio(top: pd.Series, bottom: pd.Series, window: int) -> pd.Series:
        both = top.notna() & bottom.notna()
        rolling = [s.where(both).rolling(window, min_periods=minimum[window]).sum() for s in (top, bottom)]
        return rolling[0] / rolling[1]

    for column in close.columns:
        traded = close[column].notna()
        rows = {name: value.loc[traded, column] for name, value in inputs.items()}
        elg = rows["alt_buy_elg"] - rows["alt_sell_elg"]
        main = elg + rows["alt_buy_lg"] - rows["alt_sell_lg"]
        small = rows["alt_buy_sm"] - rows["alt_sell_sm"]
        daily = (main / rows["amount"]).rolling(20, min_periods=20)
        flat = daily.max() - daily.min() == 0
        values = {
            **{f"elg_net_{w}": ratio(elg, rows["amount"], w) for w in (1, 5, 20)},
            **{f"main_net_{w}": ratio(main, rows["amount"], w) for w in (1, 5, 20)},
            "main_small_gap_5": ratio(main - small, rows["amount"], 5),
            "main_net_z20": ((main / rows["amount"] - daily.mean()) / daily.std()).mask(flat),
            "active_net_5": ratio(rows["alt_net_mf"], rows["amount"], 5),
            "lhb_net_20": ratio(rows["alt_lhb_net"], rows["amount"], 20),
            "lhb_entries_20": rows["alt_lhb_entries"].rolling(20, min_periods=20).sum(),
        }
        # Margin figures run over calendar rows and describe the previous one.
        amount = inputs["amount"][column].shift(1)
        turnover = amount.rolling(20, min_periods=10).mean()
        for label, field in (("fin", "alt_rzye"), ("short", "alt_rqye")):
            balance = inputs[field][column]
            for window in (5, 20):
                before = balance.shift(window)
                change = (balance - before).where((balance > 0) & (before > 0), 0.0)
                values[f"{label}_balance_chg_{window}"] = (
                    change.where(balance.notna() & before.notna()) / turnover
                )
        for window in (5, 20):
            values[f"fin_buy_{window}"] = ratio(inputs["alt_rzmre"][column], amount, window)
        values["fin_balance_cap"] = inputs["alt_rzye"][column] / inputs["cap"][column].shift(1)
        for name, series in values.items():
            result[name][column] = series.reindex(close.index).where(traded)
    return result


@unittest.skipUnless(KUNQUANT_READY, "KunQuant and a C++ compiler are required")
class AltFlowCalculationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.temporary = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls.engine = KunQuantFactorEngine(cls.temporary.name, FactorBuildConfig(factor_set="alt_flow", workers=2))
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
            for spec in AltFlowLibrary().specs
        }

    def test_outputs_match_pandas_reference(self) -> None:
        reference = expected(self.inputs)
        for name in ALT_FLOW_NAMES:
            panel = self.outputs[name]
            self.assertTrue(np.isfinite(panel.to_numpy()).any(), name)
            self.assertFalse(np.isinf(panel.to_numpy()).any(), name)
            self.assertTrue(panel.where(self.inputs["close"].isna()).isna().all().all(), name)
            np.testing.assert_allclose(panel.to_numpy(), reference[name].to_numpy(), rtol=1e-6, atol=1e-9,
                                       equal_nan=True, err_msg=name)

    def test_joining_or_leaving_the_margin_list_is_not_a_flow(self) -> None:
        for name in ("fin_balance_chg_5", "short_balance_chg_20"):
            panel = self.outputs[name]
            self.assertTrue((panel.iloc[40:, 3] == 0).all(), name)
            self.assertEqual(0.0, panel.iloc[80, 4], name)  # first eligible day
            self.assertEqual(0.0, panel.iloc[110, 5], name)  # first day off the list

    # Break caught: a window, a lag or the margin shift that reads a later row.
    def test_no_output_uses_information_after_its_row(self) -> None:
        dates = self.inputs["close"].index
        for cut in (70, 105):
            last = dates[cut]
            past = self.calculate({key: value.loc[:last] for key, value in self.inputs.items()})
            for name in ALT_FLOW_NAMES:
                np.testing.assert_allclose(past[name].to_numpy(), self.outputs[name].loc[:last].to_numpy(),
                                           rtol=1e-9, atol=1e-12, equal_nan=True, err_msg=name)


if __name__ == "__main__":
    unittest.main()
