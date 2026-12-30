"""The price and volume libraries without a no-future test of their own must not read later days."""

from __future__ import annotations

import tempfile
import unittest

import numpy as np

from rquant.factors.engine import FactorBuildConfig, KunQuantFactorEngine, cpp_compiler_available

DAYS, STOCKS = 640, 16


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
        "benchmark_open": index * 0.999, "benchmark_close": index,
    }


@unittest.skipUnless(cpp_compiler_available(), "a C++ compiler is required")
class NoFutureTests(unittest.TestCase):
    # Break caught: a formula that reads a later row, which would inflate every backtest that uses the library.
    def test_dropping_later_days_does_not_change_earlier_values(self) -> None:
        inputs = synthetic_inputs()
        for factor_set in ("qlib_alpha158", "wq_alpha101", "gtja191"):
            with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
                engine = KunQuantFactorEngine(folder, FactorBuildConfig(factor_set=factor_set, workers=2))
                module = engine.compile()
                arrays = {name: inputs[name] for name in engine.input_fields}
                full = {name: np.array(values) for name, values in engine.run(arrays, module=module).items()}
                for cut in (400, 520):
                    past = engine.run({name: values[:cut].copy() for name, values in arrays.items()}, module=module)
                    self.assertEqual(full.keys(), past.keys())
                    for name, values in past.items():
                        np.testing.assert_allclose(np.asarray(values), full[name][:cut], rtol=1e-6, atol=1e-8,
                                                   equal_nan=True, err_msg=f"{factor_set} {name} cut {cut}")


if __name__ == "__main__":
    unittest.main()
