from __future__ import annotations

import importlib.util
import tempfile
import unittest

import numpy as np
import pandas as pd

from rquant.data.minutes import minute_daily_stats
from rquant.factors.catalog import get_catalog
from rquant.factors.engine import FactorBuildConfig, KunQuantFactorEngine, cpp_compiler_available
from rquant.factors.libraries.rdagent_v1 import RDAGENT_V1_NAMES, RDAgentV1Library
from rquant.factors.libraries.registry import get_library_registry
from tests.test_hf_min import minute_frame

KUNQUANT_READY = importlib.util.find_spec("KunQuant") is not None and cpp_compiler_available()


def direct_asymmetry(day: pd.DataFrame) -> float:
    """``bar_vol_asym`` of one complete stock-day (oldest first, 241 rows) from its definition."""
    edges = [0, 31, 61, 91, 121, 151, 181, 211, 241]
    returns, volumes = [], []
    for start, stop in zip(edges[:-1], edges[1:], strict=True):
        bar = day.iloc[start:stop]
        returns.append(bar["close"].iloc[-1] / bar["open"].iloc[0] - 1.0)
        volumes.append(bar["vol"].sum())
    ret, vol = np.array(returns), np.array(volumes)
    high = np.argsort(-vol, kind="stable")[:3]
    low = np.argsort(vol, kind="stable")[:3]
    return float((ret[high] * vol[high]).sum() / vol[high].sum() - (ret[low] * vol[low]).sum() / vol[low].sum())


class BarVolumeAsymmetryTests(unittest.TestCase):
    # Break caught: half-hour bars cut at the wrong minutes, or the high and low volume groups swapped.
    def test_matches_direct_definition(self) -> None:
        frame = minute_frame("600000.SH", "2024-01-03", 7)
        stats = minute_daily_stats(frame).set_index(["instrument", "datetime"])
        day = frame.iloc[::-1].reset_index(drop=True)
        self.assertAlmostEqual(direct_asymmetry(day), stats.loc[("SH600000", pd.Timestamp("2024-01-03")),
                                                                "bar_vol_asym"])

    def test_missing_with_fewer_than_six_bars(self) -> None:
        frame = minute_frame("600000.SH", "2024-01-03", 8)
        day = frame.iloc[::-1].reset_index(drop=True)
        # Keep only the morning session: four half-hour bars.
        stats = minute_daily_stats(day.iloc[:121])
        self.assertTrue(np.isnan(stats["bar_vol_asym"].iloc[0]))


class RDAgentV1CatalogTests(unittest.TestCase):
    def test_catalog_and_union(self) -> None:
        catalog = get_catalog()
        self.assertEqual(("rda1_001", "rda1_002", "rda1_003"), catalog.canonical_names("rdagent_v1"))
        selection = get_library_registry().selection("jq240_rdagent_v1")
        self.assertEqual(catalog.canonical_names("jq240") + catalog.canonical_names("rdagent_v1"),
                         selection.canonical_names)
        self.assertTrue(selection.criteria["returns_used"])


def synthetic_inputs(days: int = 120, stocks: int = 6, seed: int = 11) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2023-01-02", periods=days, name="datetime")
    instruments = pd.Index([f"SH{600000 + index}" for index in range(stocks)], name="instrument")

    def panel(values: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame(values, index=dates, columns=instruments)

    close = panel(10.0 * np.exp(rng.normal(0, 0.02, (days, stocks)).cumsum(axis=0)))
    close.iloc[40:47, 1] = np.nan  # suspended
    close.iloc[:25, 2] = np.nan  # listed late
    open_ = close * (1.0 + rng.normal(0, 0.01, (days, stocks)))
    high = np.maximum(open_, close) * (1.0 + rng.uniform(0, 0.02, (days, stocks)))
    low = np.minimum(open_, close) * (1.0 - rng.uniform(0, 0.02, (days, stocks)))
    high.iloc[60, 3] = low.iloc[60, 3]  # a day without range
    universe = panel(np.ones((days, stocks)))
    universe.iloc[70:80, 4] = 0.0  # out of the universe for a while
    inputs = {"open": open_, "high": high, "low": low, "close": close, "universe": universe}
    for name in ("bar_vol_asym", "corr_rv", "corr_absr_v"):
        values = panel(rng.normal(0.0, 0.2, (days, stocks)))
        values = values.mask(rng.random((days, stocks)) < 0.03)  # days without minute bars
        values.iloc[43, 1] = 3.0  # a statistic on a suspended day must be ignored
        inputs[f"mf_{name}"] = values
    return inputs


def expected(inputs: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Pandas reference: windows run over each stock's own quotes, as in the code RD-Agent wrote."""
    close = inputs["close"]
    trading = close.notna()
    members = trading & (inputs["universe"] == 1)
    rank = inputs["mf_bar_vol_asym"].where(members).rank(axis=1, method="average", pct=True)
    difference = (inputs["mf_corr_rv"] - inputs["mf_corr_absr_v"]).where(trading)
    result = {name: pd.DataFrame(np.nan, index=close.index, columns=close.columns) for name in RDAGENT_V1_NAMES}

    def zscore(series: pd.Series) -> pd.Series:
        rolling = series.rolling(20, min_periods=20)
        return ((series - rolling.mean()) / rolling.std()).replace([np.inf, -np.inf], np.nan)

    for column in close.columns:
        rows = trading[column]
        quotes = {name: inputs[name].loc[rows, column] for name in ("open", "high", "low", "close")}
        gap = (quotes["open"] - quotes["close"].shift(1)) / (quotes["high"].shift(1) - quotes["low"].shift(1))
        gap = gap.replace([np.inf, -np.inf], np.nan)
        result["gap_prev_range_10"].loc[rows, column] = gap.rolling(10, min_periods=10).mean()
        result["vol_bar_asym_rank_z20"].loc[rows, column] = zscore(rank.loc[rows, column])
        result["corr_rv_absr_diff_z20"].loc[rows, column] = zscore(difference.loc[rows, column])
    return result


@unittest.skipUnless(KUNQUANT_READY, "KunQuant and a C++ compiler are required")
class RDAgentV1CalculationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.temporary = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls.engine = KunQuantFactorEngine(cls.temporary.name, FactorBuildConfig(factor_set="rdagent_v1", workers=2))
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
            for spec in RDAgentV1Library().specs
        }

    def test_outputs_match_pandas_reference(self) -> None:
        reference = expected(self.inputs)
        for name in RDAGENT_V1_NAMES:
            panel = self.outputs[name]
            self.assertTrue(np.isfinite(panel.to_numpy()).any(), name)
            self.assertTrue(panel.where(self.inputs["close"].isna()).isna().all().all(), name)
            np.testing.assert_allclose(panel.to_numpy(), reference[name].to_numpy(), rtol=1e-7, atol=1e-10,
                                       equal_nan=True, err_msg=name)

    # Break caught: a window or the previous-day state that reads a later row.
    def test_no_output_uses_information_after_its_row(self) -> None:
        dates = self.inputs["close"].index
        for cut in (50, 90):
            last = dates[cut]
            past = self.calculate({key: value.loc[:last] for key, value in self.inputs.items()})
            for name in RDAGENT_V1_NAMES:
                np.testing.assert_allclose(past[name].to_numpy(), self.outputs[name].loc[:last].to_numpy(),
                                           rtol=1e-9, atol=1e-12, equal_nan=True, err_msg=name)


if __name__ == "__main__":
    unittest.main()
