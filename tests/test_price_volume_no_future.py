"""Every library that needs nothing but bars must not read later days nor publish infinities.

The list comes from the registry, so a new library of this kind is tested without writing anything here.
"""

from __future__ import annotations

import tempfile
import unittest

import numpy as np

from rquant.factors.engine import FactorBuildConfig, KunQuantFactorEngine, cpp_compiler_available
from rquant.factors.libraries.base import CANONICAL_INPUT_FIELDS
from rquant.factors.libraries.registry import get_library_registry

DAYS, STOCKS = 640, 16
BARS_AND_INDEX = {*CANONICAL_INPUT_FIELDS, "benchmark_open", "benchmark_close", "universe"}
# Recomputed on truncated data with fuller inputs in test_talib_indicators.py and test_tushare_tech.py.
TESTED_ELSEWHERE = {"talib", "tushare_tech"}
BAR_LIBRARIES = tuple(
    library.family for library in get_library_registry().libraries()
    if set(library.reference_inputs) <= BARS_AND_INDEX and library.family not in TESTED_ELSEWHERE
)


def synthetic_inputs() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(3)
    shape = (DAYS, STOCKS)
    close = 10 * np.exp(np.cumsum(rng.normal(0, 0.02, shape), axis=0))
    open_ = close * np.exp(rng.normal(0, 0.008, shape))
    high = np.maximum(open_, close) * (1 + rng.uniform(0, 0.01, shape))
    low = np.minimum(open_, close) * (1 - rng.uniform(0, 0.01, shape))
    volume = rng.lognormal(12, 0.5, shape)
    vwap = (high + low + close) / 3
    index = np.repeat(100 * np.cumprod(1 + rng.normal(0, 0.01, (DAYS, 1)), axis=0), STOCKS, axis=1)
    groups = np.repeat(np.arange(STOCKS)[None, :] % 4, DAYS, axis=0).astype(float)
    return {
        "open": open_, "high": high, "low": low, "close": close, "volume": volume, "vwap": vwap,
        "amount": volume * vwap, "cap": close * 1e8, "sector": groups, "industry": groups, "subindustry": groups,
        "benchmark_open": index * 0.999, "benchmark_close": index, "universe": np.ones(shape),
    }


@unittest.skipUnless(cpp_compiler_available(), "a C++ compiler is required")
class NoFutureTests(unittest.TestCase):
    # Break caught: a formula that reads a later row, which would inflate every backtest that uses the library.
    def test_dropping_later_days_does_not_change_earlier_values(self) -> None:
        inputs = synthetic_inputs()
        for factor_set in BAR_LIBRARIES:
            with self.subTest(factor_set), tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
                engine = KunQuantFactorEngine(folder, FactorBuildConfig(factor_set=factor_set, workers=2))
                module = engine.compile()
                arrays = {name: inputs[name] for name in engine.input_fields}
                full = {name: np.array(values) for name, values in engine.run(arrays, module=module).items()}
                for name, values in full.items():
                    # Alpha158 divides by zero where Qlib's own does; the training processors drop those values.
                    if factor_set != "qlib_alpha158":
                        self.assertFalse(np.isinf(values).any(), f"{factor_set} {name} publishes an infinity")
                for cut in (400, 520):
                    past = engine.run({name: values[:cut].copy() for name, values in arrays.items()}, module=module)
                    self.assertEqual(full.keys(), past.keys())
                    for name, values in past.items():
                        np.testing.assert_allclose(np.asarray(values), full[name][:cut], rtol=1e-6, atol=1e-8,
                                                   equal_nan=True, err_msg=f"{factor_set} {name} cut {cut}")


if __name__ == "__main__":
    unittest.main()
