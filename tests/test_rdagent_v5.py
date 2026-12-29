from __future__ import annotations

import importlib.util
import tempfile
import unittest

import numpy as np
import pandas as pd

from rquant.factors.catalog import get_catalog
from rquant.factors.engine import FactorBuildConfig, KunQuantFactorEngine, cpp_compiler_available
from rquant.factors.libraries.rdagent_v5 import MINUTE_STATISTICS, RDAGENT_V5_NAMES, RDAgentV5Library
from rquant.factors.libraries.registry import get_library_registry

KUNQUANT_READY = importlib.util.find_spec("KunQuant") is not None and cpp_compiler_available()


class RDAgentV5CatalogTests(unittest.TestCase):
    def test_catalog_and_union(self) -> None:
        catalog = get_catalog()
        self.assertEqual(("rda5_001", "rda5_002", "rda5_003"), catalog.canonical_names("rdagent_v5"))
        self.assertEqual("kunquant", RDAgentV5Library().backend)
        selection = get_library_registry().selection("jq240_rdagent_v5")
        self.assertEqual(catalog.canonical_names("jq240") + catalog.canonical_names("rdagent_v5"),
                         selection.canonical_names)
        self.assertEqual(236, len(selection.canonical_names))
        self.assertTrue(selection.criteria["returns_used"])


def synthetic_inputs(days: int = 120, stocks: int = 6, seed: int = 5) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2023-01-02", periods=days, name="datetime")
    instruments = pd.Index([f"SH{600000 + index}" for index in range(stocks)], name="instrument")

    def panel(values: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame(values, index=dates, columns=instruments)

    close = panel(10.0 * np.exp(rng.normal(0, 0.02, (days, stocks)).cumsum(axis=0)))
    close.iloc[40:47, 1] = np.nan  # suspended
    close.iloc[:25, 2] = np.nan  # listed late
    open_ = (close.shift(1) * (1.0 + rng.normal(0, 0.01, (days, stocks)))).where(close.notna())
    open_.iloc[0] = close.iloc[0]
    amount = panel(rng.uniform(1e7, 1e8, (days, stocks))).where(close.notna())
    inputs = {"open": open_, "close": close, "amount": amount}
    minute_row = close.notna() & (rng.random((days, stocks)) > 0.03)  # some trading days without minute bars
    inputs["mf_traded_share"] = panel(rng.uniform(0.5, 1.0, (days, stocks))).where(minute_row)
    inputs["mf_up_share"] = panel(rng.uniform(0.3, 0.7, (days, stocks))).where(minute_row)
    down = panel(rng.uniform(0.3, 0.7, (days, stocks))).where(minute_row)
    down.iloc[70, 3] = np.nan  # a minute row whose distribution statistics are missing
    inputs["mf_down_share"] = down
    entries = panel(np.where(rng.random((days, stocks)) < 0.08, rng.integers(1, 4, (days, stocks)), 0.0))
    entries.iloc[:10] = np.nan  # before the synced data starts
    inputs["alt_lhb_entries"] = entries
    return inputs


def expected(inputs: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """RD-Agent's pandas code: price windows over every calendar row, the minute window over minute rows only."""
    close, open_, amount = inputs["close"], inputs["open"], inputs["amount"]
    overnight = np.log(open_ / close.shift(1)).rolling(5, min_periods=5).mean()
    intraday = np.log(close / open_).rolling(5, min_periods=5).mean()
    gap = overnight - intraday
    up_down = pd.DataFrame(np.nan, index=close.index, columns=close.columns)
    for column in close.columns:
        rows = inputs["mf_traded_share"][column].notna()
        diff = inputs["mf_up_share"].loc[rows, column] - inputs["mf_down_share"].loc[rows, column]
        up_down.loc[rows, column] = diff.rolling(10, min_periods=10).mean()
    entries = inputs["alt_lhb_entries"].fillna(0.0)
    intensity = entries.rolling(20, min_periods=20).sum() / amount.rolling(20, min_periods=20).sum()
    trading = close.notna()
    return {
        "overnight_intraday_gap_5d": gap.where(trading),
        "up_down_share_diff_10d": up_down.where(trading),
        "lhb_count_intensity_20d": intensity.where(trading),
    }


@unittest.skipUnless(KUNQUANT_READY, "KunQuant and a C++ compiler are required")
class RDAgentV5CalculationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.temporary = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls.engine = KunQuantFactorEngine(cls.temporary.name, FactorBuildConfig(factor_set="rdagent_v5", workers=2))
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
            for spec in RDAgentV5Library().specs
        }

    def test_outputs_match_rdagent_pandas_code(self) -> None:
        reference = expected(self.inputs)
        for name in RDAGENT_V5_NAMES:
            panel = self.outputs[name]
            self.assertTrue(np.isfinite(panel.to_numpy()).any(), name)
            self.assertTrue(panel.where(self.inputs["close"].isna()).isna().all().all(), name)
            np.testing.assert_allclose(panel.to_numpy(), reference[name].to_numpy(), rtol=1e-6, atol=1e-12,
                                       equal_nan=True, err_msg=name)
        # The suspension blanks the price windows for the next rows; the minute window skips days without bars.
        self.assertTrue(np.isnan(self.outputs["overnight_intraday_gap_5d"].iloc[47:52, 1]).all())
        self.assertEqual(MINUTE_STATISTICS[-1], "traded_share")

    # Break caught: a window or the previous close that reads a later row.
    def test_no_output_uses_information_after_its_row(self) -> None:
        dates = self.inputs["close"].index
        for cut in (50, 90):
            last = dates[cut]
            past = self.calculate({key: value.loc[:last] for key, value in self.inputs.items()})
            for name in RDAGENT_V5_NAMES:
                np.testing.assert_allclose(past[name].to_numpy(), self.outputs[name].loc[:last].to_numpy(),
                                           rtol=1e-9, atol=1e-15, equal_nan=True, err_msg=name)


if __name__ == "__main__":
    unittest.main()
