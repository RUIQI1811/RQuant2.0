from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from rquant.factors.catalog import get_catalog
from rquant.factors.engine import FactorBuildConfig, KunQuantFactorEngine, cpp_compiler_available
from rquant.factors.libraries.jq240_paper_alpha2_dedup import REPEATED
from rquant.factors.libraries.jq240_paper_alpha2_ic import PASSED
from rquant.factors.libraries.paper_alpha2 import CH3, PAPER_ALPHA2_NAMES, PAPER_ALPHA2_SKIPPED, PaperAlpha2Library
from rquant.factors.libraries.registry import get_library_registry

KUNQUANT_READY = importlib.util.find_spec("KunQuant") is not None and cpp_compiler_available()
nan = np.nan


class PaperAlpha2CatalogTests(unittest.TestCase):
    def test_catalog_and_union(self) -> None:
        catalog = get_catalog()
        self.assertEqual(tuple(f"pp2_{index:03d}" for index in range(1, 24)), catalog.canonical_names("paper_alpha2"))
        self.assertEqual(len(PAPER_ALPHA2_NAMES), len(set(PAPER_ALPHA2_NAMES)))
        self.assertFalse(set(PAPER_ALPHA2_NAMES) & set(PAPER_ALPHA2_SKIPPED))
        selection = get_library_registry().selection("jq240_paper_alpha2")
        self.assertEqual(
            catalog.canonical_names("jq240") + catalog.canonical_names("paper_alpha")
            + catalog.canonical_names("paper_alpha2"),
            selection.canonical_names,
        )
        self.assertFalse(selection.criteria["returns_used"])

    def test_dedup_union_drops_only_the_repeated_columns(self) -> None:
        catalog = get_catalog()
        self.assertEqual(8, len(REPEATED))
        self.assertLessEqual(set(REPEATED), set(PAPER_ALPHA2_NAMES))
        full = get_library_registry().selection("jq240_paper_alpha2").canonical_names
        kept = get_library_registry().selection("jq240_paper_alpha2_dedup").canonical_names
        dropped = {spec.canonical_name for spec in catalog.select("paper_alpha2") if spec.source_name in REPEATED}
        self.assertEqual(282, len(kept))
        self.assertEqual(tuple(name for name in full if name not in dropped), kept)

    def test_ic_union_keeps_the_nine_columns_that_passed_the_screen(self) -> None:
        catalog = get_catalog()
        self.assertEqual(9, len(PASSED))
        self.assertTrue(all(abs(rank_ic) >= 0.01 and years >= 6 for rank_ic, years in PASSED.values()))
        self.assertFalse(set(PASSED) & set(REPEATED))
        selection = get_library_registry().selection("jq240_paper_alpha2_ic")
        passed = tuple(spec.canonical_name for spec in catalog.select("paper_alpha2") if spec.source_name in PASSED)
        self.assertEqual(
            catalog.canonical_names("jq240") + catalog.canonical_names("paper_alpha") + passed,
            selection.canonical_names,
        )
        self.assertEqual(276, len(selection.canonical_names))
        self.assertTrue(selection.criteria["returns_used"])


def synthetic_inputs() -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(23)
    # Two market holidays, so that five rows back is not always the same weekday.
    dates = pd.bdate_range("2020-01-02", periods=332).delete([100, 101])
    shape = (len(dates), 45)
    codes = [f"SH{600000 + index}" for index in range(shape[1])]

    def frame(values: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame(values, index=dates, columns=codes)

    market = rng.normal(0, 0.012, (len(dates), 1))
    close = 10 * np.exp(np.cumsum(market * rng.uniform(0.5, 1.5, 45) + rng.normal(0, 0.02, shape), axis=0))
    open_ = close * np.exp(rng.normal(0, 0.01, shape))
    quiet = np.zeros(shape, dtype=bool)
    quiet[70:76, 1] = quiet[:20, 40] = quiet[300:, 2] = True  # suspended, listed later, delisted
    basic = {
        "basic_turnover_rate": rng.lognormal(0, 0.6, shape),
        "basic_pb": np.exp(0.5 + np.cumsum(rng.normal(0, 0.02, shape), axis=0)),
        "basic_ps_ttm": np.exp(1.0 + np.cumsum(rng.normal(0, 0.02, shape), axis=0)),
    }
    basic["basic_pb"][:, 7] = -1.0  # negative equity
    values = {"open": open_, "close": close, "amount": rng.lognormal(18, 0.7, shape),
              "cap": rng.lognormal(22, 1, shape), **basic,
              "sector": np.tile(np.arange(45) % 6 + 480000.0, (len(dates), 1)),
              "pp_up_hit": (rng.random(shape) < 0.05).astype(float)}
    inputs = {name: frame(np.where(quiet, nan, value)) for name, value in values.items()}
    inputs["sector"].iloc[:, 9] = nan
    universe = np.ones(shape)
    universe[80:100, 4] = 0.0
    inputs["universe"] = frame(universe)
    inputs["p2_weekday"] = frame(np.repeat(dates.weekday.to_numpy(dtype=float)[:, None], 45, axis=1))
    for name, noise in (("mkt", 0.002), ("smb", 0.006), ("vmg", 0.006)):
        series = rng.normal(0, noise, (len(dates), 1)) + (market if name == "mkt" else 0)
        inputs[f"ch4_{name}"] = frame(np.repeat(series, 45, axis=1))
    return inputs


def windows(days: int, calc, *panels: pd.DataFrame) -> pd.DataFrame:
    """``calc`` of each stock's last ``days`` rows on which every panel has a value."""
    out = pd.DataFrame(nan, index=panels[0].index, columns=panels[0].columns)
    for column in out.columns:
        data = np.column_stack([panel[column].to_numpy() for panel in panels])
        rows = np.flatnonzero(np.isfinite(data).all(axis=1))
        for end in range(days, len(rows) + 1):
            out.iat[rows[end - 1], out.columns.get_loc(column)] = calc(*data[rows[end - days:end]].T)
    return out


def prospect(returns: np.ndarray, reference: np.ndarray) -> float:
    """Barberis, Mukherjee and Wang (2016), equation by equation."""
    x = np.sort(returns - reference)
    count, losses = len(x), int((x < 0).sum())

    def w_gain(p: float) -> float:
        return p**0.61 / (p**0.61 + (1 - p) ** 0.61) ** (1 / 0.61)

    def w_loss(p: float) -> float:
        return p**0.69 / (p**0.69 + (1 - p) ** 0.69) ** (1 / 0.69)

    total = 0.0
    for rank, value in enumerate(x, 1):
        if rank <= losses:
            total += -2.25 * (-value) ** 0.88 * (w_loss(rank / count) - w_loss((rank - 1) / count))
        else:
            total += value**0.88 * (w_gain((count - rank + 1) / count) - w_gain((count - rank) / count))
    return total


def beta_dispersion(stock: np.ndarray, equal: np.ndarray, value: np.ndarray) -> float:
    betas = []
    for days in (60, 120, 250):
        for step in (1, 5):
            y = stock[-days:].reshape(-1, step).sum(axis=1)
            for market in (equal, value):
                betas.append(np.polyfit(market[-days:].reshape(-1, step).sum(axis=1), y, 1)[0])
    return np.std(betas, ddof=1)


def largest_residual(y: np.ndarray, *factors: np.ndarray) -> float:
    x = np.column_stack([np.ones(len(y)), *factors])
    return (y - x @ np.linalg.lstsq(x, y, rcond=None)[0])[-20:].max()


def expected(inputs: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """NumPy and pandas definitions of the KunQuant columns."""
    open_, close, cap, sector = (inputs[name] for name in ("open", "close", "cap", "sector"))
    trading, member = close.notna(), inputs["universe"] == 1
    previous = close.ffill().shift(1)
    simple = (close / previous - 1).where(trading)
    log_daily = np.log1p(simple)
    intraday, overnight = np.log(close / open_), np.log(open_ / previous)
    average = simple.where(member).mean(axis=1)
    equal = pd.DataFrame(np.repeat(average.to_numpy()[:, None], simple.shape[1], axis=1), simple.index, simple.columns)
    month = (close / close.ffill().shift(20) - 1).where(trading)
    turnover = inputs["basic_turnover_rate"]
    result: dict[str, pd.DataFrame] = {}

    result["intraday_20"] = windows(20, np.mean, intraday)
    result["overnight_20"] = windows(20, np.mean, overnight)
    result["intraday_mom_240"] = windows(240, lambda x: x[:220].mean(), intraday)
    result["overnight_mom_240"] = windows(240, lambda x: x[:220].mean(), overnight)
    result["low_open_high_20"] = windows(20, lambda a, b: ((a < 0) & (b > 0)).mean(), overnight, intraday)
    result["mom_no_limit_240"] = windows(240, lambda x, hit: x[:220][hit[:220] == 0].sum(), log_daily,
                                         inputs["pp_up_hit"])
    weekday = close.index.weekday
    same = pd.DataFrame(nan, index=close.index, columns=close.columns)
    for row in range(len(close)):
        rows = [r for r in range(max(0, row - 59), row + 1) if weekday[r] == (weekday[row] + 1) % 5]
        part = log_daily.iloc[rows]
        same.iloc[row] = part.mean().where(part.count() >= 8)
    result["same_weekday_60"] = same
    result["turn_order_60"] = windows(60, lambda x: np.corrcoef(x, np.arange(60))[0, 1], turnover)
    result["turn_reversal_20"] = windows(20, lambda r, t: np.average(r, weights=t), simple, turnover)

    sector_mean, sector_max, size_max = (month * nan for _ in range(3))
    for row in range(len(close)):
        r, inside = month.iloc[row], member.iloc[row]
        groups = r.where(inside).groupby(sector.iloc[row])
        sector_mean.iloc[row] = sector.iloc[row].map(groups.mean())
        sector_max.iloc[row] = sector.iloc[row].map(groups.max())
        sizes = np.sort(cap.iloc[row].where(inside).dropna().to_numpy())
        group = cap.iloc[row].dropna().map(lambda own: min((sizes < own).sum() * 20 // len(sizes), 19))  # noqa: B023
        size_max.iloc[row] = group.map(r.where(inside).reindex(group.index).groupby(group).max()).reindex(r.index)
    result["dev_salience_20"] = (month - sector_mean) / (month.abs() + sector_mean.abs() + 0.1)
    result["regret_sector_20"] = sector_max - month
    result["regret_size_20"] = size_max - month

    result["prospect_250"] = windows(250, prospect, simple, equal)
    result["imax_20"] = windows(60, largest_residual, simple, *(inputs[f"ch4_{name}"] for name in CH3))
    result["es5_250"] = windows(250, lambda x: np.sort(x)[:12].mean(), simple)
    result["tail_asym_250"] = windows(
        250, lambda x: (x > x.mean() + x.std(ddof=1)).mean() - (x < x.mean() - x.std(ddof=1)).mean(), simple)
    result["beta_disp_250"] = windows(250, beta_dispersion, simple, equal, inputs["ch4_mkt"])

    book = (1 / inputs["basic_pb"]).where(inputs["basic_pb"] > 0)
    illiquidity = simple.abs() / inputs["amount"]
    for name, value in {
        "dev_bp": book,
        "dev_sp": 1 / inputs["basic_ps_ttm"],
        "dev_turn": windows(20, np.mean, turnover),
        "dev_vol": windows(20, lambda x: x.std(ddof=1), simple),
        "dev_illiq": windows(20, np.mean, illiquidity),
    }.items():
        result[name] = windows(250, lambda x: np.log(x[-1] / x.mean()), value)
    result["bp_chg_20"] = windows(21, lambda x: x[-1] - x[0], book)
    return {name: value.where(trading) for name, value in result.items()}


@unittest.skipUnless(KUNQUANT_READY, "KunQuant and a C++ compiler are required")
class PaperAlpha2CalculationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.temporary = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls.engine = KunQuantFactorEngine(cls.temporary.name, FactorBuildConfig(factor_set="paper_alpha2", workers=2))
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
            for spec in PaperAlpha2Library().specs
        }

    def test_declared_inputs(self) -> None:
        library = PaperAlpha2Library()
        self.assertEqual(set(self.inputs), {*library.required_inputs, *library.reference_inputs})

    def test_outputs_match_reference(self) -> None:
        reference = expected(self.inputs)
        self.assertEqual(set(PAPER_ALPHA2_NAMES), set(reference))
        for name in PAPER_ALPHA2_NAMES:
            with self.subTest(name=name):
                panel = self.outputs[name].to_numpy()
                self.assertGreater(np.isfinite(panel).mean(), 0.15)
                self.assertFalse(np.isinf(panel).any())
                np.testing.assert_allclose(panel, reference[name].to_numpy(), rtol=1e-6, atol=1e-9, equal_nan=True)

    def test_no_output_uses_information_after_its_row(self) -> None:
        for cut in (120, 290):
            last = self.inputs["close"].index[cut]
            past = self.calculate({key: value.loc[:last] for key, value in self.inputs.items()})
            for name in PAPER_ALPHA2_NAMES:
                np.testing.assert_allclose(past[name].to_numpy(), self.outputs[name].loc[:last].to_numpy(),
                                           rtol=1e-9, atol=1e-12, equal_nan=True, err_msg=f"{name} {cut}")

    # Break caught: a declared lookback shorter than the real one, which would let the engine start too late.
    def test_declared_lookback_is_enough(self) -> None:
        start = len(self.inputs["close"]) - 1 - max(spec.max_lookback for spec in PaperAlpha2Library().specs)
        recent = self.calculate({key: value.iloc[start:] for key, value in self.inputs.items()})
        quoted = self.inputs["close"].iloc[start:].notna().all()
        whole = quoted.index[quoted]
        for name in PAPER_ALPHA2_NAMES:
            np.testing.assert_allclose(recent[name][whole].iloc[-1], self.outputs[name][whole].iloc[-1],
                                       rtol=1e-6, atol=1e-9, equal_nan=True, err_msg=name)


class PaperAlpha2ReferenceTests(unittest.TestCase):
    def test_load_reference_inputs(self) -> None:
        library = PaperAlpha2Library()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "canonical"
            write_stores(root)
            dates = pd.bdate_range("2024-01-02", "2024-01-31")
            inputs, hashes = library.load_reference_inputs(root, dates, pd.Index(["SH600000", "SZ000001"]))
        self.assertEqual(set(library.reference_inputs) - {"universe"}, set(inputs))
        self.assertEqual([1.0, 0.0], inputs["pp_up_hit"].iloc[3].tolist())
        self.assertEqual([1.0, 1.0], inputs["p2_weekday"].iloc[0].tolist())  # 2024-01-02 was a Tuesday
        self.assertEqual([2.0, 2.0], inputs["basic_pb"].iloc[3].tolist())
        self.assertEqual(0.01, inputs["ch4_smb"].iloc[5])
        self.assertTrue(all(len(panel) == len(dates) for panel in inputs.values()))
        self.assertTrue(hashes)


def write_stores(root: Path) -> None:
    """Minimal canonical bars, price limits, daily_basic and CH-3 factor stores of January 2024."""
    from rquant.io import sha256_file, stable_hash

    dates = pd.bdate_range("2024-01-02", "2024-01-31")
    keys = pd.MultiIndex.from_product([["SH600000", "SZ000001"], dates], names=["instrument", "datetime"]).to_frame(
        index=False)
    price = np.where(keys["instrument"] == "SH600000", 10.0, 20.0)
    (root / "bars" / "year=2024").mkdir(parents=True)
    keys.assign(raw_close=price, raw_high=price, raw_low=price).to_parquet(
        root / "bars" / "year=2024" / "bars.parquet")
    (root / "manifest.json").write_text(json.dumps({"status": "complete", "fingerprint": "c"}), encoding="utf-8")
    for day in dates:
        path = root.parent / "raw" / "stk_limit" / f"trade_date={day:%Y%m%d}" / "data.parquet"
        path.parent.mkdir(parents=True)
        pd.DataFrame({"ts_code": ["600000.SH", "000001.SZ"], "trade_date": f"{day:%Y%m%d}", "up_limit": [10.0, 22.0],
                      "down_limit": [9.0, 18.0]}).to_parquet(path)
    reference = root / "reference"
    (reference / "daily_basic").mkdir(parents=True)
    keys.assign(pb=2.0, ps_ttm=3.0, turnover_rate=1.0).to_parquet(reference / "daily_basic" / "year=2024.parquet")
    pd.DataFrame({"datetime": dates, "mkt": 0.0, "smb": 0.01, "vmg": 0.0}).to_parquet(
        reference / "ch4_factors.parquet")
    names = ("daily_basic/year=2024.parquet", "ch4_factors.parquet")
    manifest = {"status": "complete", "files": {name: sha256_file(reference / name) for name in names}}
    manifest["fingerprint"] = stable_hash(manifest)
    (reference / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


if __name__ == "__main__":
    unittest.main()
