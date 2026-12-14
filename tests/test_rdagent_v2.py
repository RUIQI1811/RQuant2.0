from __future__ import annotations

import importlib.util
import tempfile
import unittest

import numpy as np
import pandas as pd

from rquant.factors.catalog import get_catalog
from rquant.factors.engine import FactorBuildConfig, KunQuantFactorEngine, cpp_compiler_available
from rquant.factors.libraries.rdagent_v2 import MINUTE_STATISTICS, RDAGENT_V2_NAMES, RDAgentV2Library
from rquant.factors.libraries.registry import get_library_registry

KUNQUANT_READY = importlib.util.find_spec("KunQuant") is not None and cpp_compiler_available()


class RDAgentV2CatalogTests(unittest.TestCase):
    def test_catalog_and_union(self) -> None:
        catalog = get_catalog()
        self.assertEqual(tuple(f"rda2_{index:03d}" for index in range(1, 9)), catalog.canonical_names("rdagent_v2"))
        selection = get_library_registry().selection("jq240_rdagent_v2")
        self.assertEqual(catalog.canonical_names("jq240") + catalog.canonical_names("rdagent_v2"),
                         selection.canonical_names)
        self.assertTrue(selection.criteria["returns_used"])


def synthetic_inputs(days: int = 120, stocks: int = 6, seed: int = 13) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2023-01-02", periods=days, name="datetime")
    instruments = pd.Index([f"SH{600000 + index}" for index in range(stocks)], name="instrument")

    def panel(values: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame(values, index=dates, columns=instruments)

    close = panel(10.0 * np.exp(rng.normal(0, 0.02, (days, stocks)).cumsum(axis=0)))
    close.iloc[40:47, 1] = np.nan  # suspended
    close.iloc[:25, 2] = np.nan  # listed late
    open_ = close.shift(1) * (1.0 + rng.normal(0, 0.01, (days, stocks)))
    open_.iloc[0] = close.iloc[0]
    open_ = open_.where(close.notna())
    inputs = {"open": open_, "close": close}
    for name in MINUTE_STATISTICS:
        values = panel(rng.normal(0.0, 0.2, (days, stocks)))
        values = values.mask(rng.random((days, stocks)) < 0.03)  # days without minute bars
        values.iloc[43, 1] = 3.0  # a statistic on a suspended day must be ignored
        inputs[f"mf_{name}"] = values
    inputs["mf_vol_hhi"].iloc[60:80, 3] = 0.01  # a flat window: no z-score
    inputs["mf_ret_close30"].iloc[60:80, 4] = 0.02  # a flat window: no correlation
    return inputs


def expected(inputs: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Pandas reference: windows run over each stock's own quotes, as in RD-Agent's grouped code."""
    close = inputs["close"]
    trading = close.notna()
    result = {name: pd.DataFrame(np.nan, index=close.index, columns=close.columns) for name in RDAGENT_V2_NAMES}

    def clean(series: pd.Series) -> pd.Series:
        return series.replace([np.inf, -np.inf], np.nan)

    def zscore(series: pd.Series) -> pd.Series:
        rolling = series.rolling(20, min_periods=20)
        std = rolling.std()
        return clean((series - rolling.mean()) / std.where(std > 0))

    for column in close.columns:
        rows = trading[column]
        m = {name: inputs[f"mf_{name}"].loc[rows, column] for name in MINUTE_STATISTICS}
        o, c = inputs["open"].loc[rows, column], close.loc[rows, column]
        intraday, overnight = np.log(c / o), np.log(o / c.shift(1))
        values = {
            "corr_high_vol_close30_20": clean(m["ret_high_vol"].rolling(20, min_periods=20).corr(m["ret_close30"])),
            "corr_corr_rv_corr_pv_20": clean(m["corr_rv"].rolling(20, min_periods=20).corr(m["corr_pv"])),
            "smart_q_change_10": m["smart_q"].diff(10),
            "beta_intraday_overnight_20": clean(
                intraday.rolling(20, min_periods=20).cov(overnight)
                / overnight.where(intraday.notna()).rolling(20, min_periods=20).var()
            ),
        }
        values["corr_high_vol_close30_20_x_z_vol_hhi"] = values["corr_high_vol_close30_20"] * zscore(m["vol_hhi"])
        values["corr_corr_rv_corr_pv_20_x_z_efficiency"] = values["corr_corr_rv_corr_pv_20"] * zscore(m["efficiency"])
        values["smart_q_change_10_x_z_vol_hhi"] = values["smart_q_change_10"] * zscore(m["vol_hhi"])
        values["beta_intraday_overnight_20_x_z_efficiency"] = (
            values["beta_intraday_overnight_20"] * zscore(m["efficiency"])
        )
        for name, series in values.items():
            result[name].loc[rows, column] = series
    return result


@unittest.skipUnless(KUNQUANT_READY, "KunQuant and a C++ compiler are required")
class RDAgentV2CalculationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.temporary = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls.engine = KunQuantFactorEngine(cls.temporary.name, FactorBuildConfig(factor_set="rdagent_v2", workers=2))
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
            for spec in RDAgentV2Library().specs
        }

    def test_outputs_match_pandas_reference(self) -> None:
        reference = expected(self.inputs)
        for name in RDAGENT_V2_NAMES:
            panel = self.outputs[name]
            self.assertTrue(np.isfinite(panel.to_numpy()).any(), name)
            self.assertTrue(panel.where(self.inputs["close"].isna()).isna().all().all(), name)
            np.testing.assert_allclose(panel.to_numpy(), reference[name].to_numpy(), rtol=1e-6, atol=1e-9,
                                       equal_nan=True, err_msg=name)

    # Break caught: a window, a lag or the previous close that reads a later row.
    def test_no_output_uses_information_after_its_row(self) -> None:
        dates = self.inputs["close"].index
        for cut in (50, 90):
            last = dates[cut]
            past = self.calculate({key: value.loc[:last] for key, value in self.inputs.items()})
            for name in RDAGENT_V2_NAMES:
                np.testing.assert_allclose(past[name].to_numpy(), self.outputs[name].loc[:last].to_numpy(),
                                           rtol=1e-9, atol=1e-12, equal_nan=True, err_msg=name)


if __name__ == "__main__":
    unittest.main()
