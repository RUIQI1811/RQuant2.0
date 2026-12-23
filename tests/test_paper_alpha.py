from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from rquant.data.paper_minutes import PAPER_MINUTE_NAMES
from rquant.data.paper_panels import limit_panels, peer_panels, rolling_mean_abs_correlation
from rquant.factors.catalog import get_catalog
from rquant.factors.engine import FactorBuildConfig, KunQuantFactorEngine, cpp_compiler_available
from rquant.factors.libraries.paper_alpha import PAPER_ALPHA_NAMES, PAPER_ALPHA_SKIPPED, PaperAlphaLibrary
from rquant.factors.libraries.registry import get_library_registry

KUNQUANT_READY = importlib.util.find_spec("KunQuant") is not None and cpp_compiler_available()
nan = np.nan


class PaperAlphaCatalogTests(unittest.TestCase):
    def test_catalog_and_union(self) -> None:
        catalog = get_catalog()
        self.assertEqual(tuple(f"ppr_{index:03d}" for index in range(1, 35)), catalog.canonical_names("paper_alpha"))
        self.assertEqual(len(PAPER_ALPHA_NAMES), len(set(PAPER_ALPHA_NAMES)))
        self.assertFalse(set(PAPER_ALPHA_NAMES) & set(PAPER_ALPHA_SKIPPED))
        selection = get_library_registry().selection("jq240_paper_alpha")
        self.assertEqual(catalog.canonical_names("jq240") + catalog.canonical_names("paper_alpha"),
                         selection.canonical_names)
        self.assertFalse(selection.criteria["returns_used"])

    def test_union_with_minute_factors_only_adds_hf_min(self) -> None:
        catalog = get_catalog()
        registry = get_library_registry()
        base = registry.selection("jq240_paper_alpha").canonical_names
        selection = registry.selection("jq240_paper_alpha_hf_min")
        self.assertEqual(base + catalog.canonical_names("hf_min"), selection.canonical_names)
        self.assertEqual(311, len(set(selection.canonical_names)))
        self.assertFalse(selection.criteria["returns_used"])


class PanelTests(unittest.TestCase):
    # Break caught: peers chosen with returns of the month they are used in, the stock as its own peer, a wrong beta.
    def test_peers_come_from_the_window_before_the_month(self) -> None:
        rng = np.random.default_rng(3)
        dates = pd.bdate_range("2020-01-01", "2020-06-30")
        common = rng.normal(0, 0.01, (len(dates), 2))
        load = np.array([[1, 0], [1, 0], [1, 0], [0, 1], [0, 1], [0, 1], [1, 1]], dtype=float)
        values = common @ load.T + rng.normal(0, 0.004, (len(dates), 7))
        values[:, 6] = np.where(np.arange(len(dates)) < 60, nan, values[:, 6])  # listed later
        returns = pd.DataFrame(values, index=dates, columns=[f"SH60000{i}" for i in range(7)])
        returns.iloc[90, 1] = nan  # one suspended day
        mean, beta = peer_panels(returns, peers=2, window=40, minimum=30)
        may = dates.get_loc(dates[dates >= "2020-05-01"][0])
        past = returns.iloc[may - 40:may]
        candidates = past.columns[past.notna().sum() >= 30]
        self.assertNotIn("SH600006", candidates)
        filled = ((past - past.mean()) / past.std(ddof=0)).fillna(0.0)
        for stock in candidates:
            corr = (filled[candidates].T @ filled[stock]).drop(stock)
            chosen = corr.nlargest(2).index
            for row in (may, may + 5):
                self.assertAlmostEqual(returns.iloc[row][chosen].mean(), mean.iloc[row][stock], places=12)
            peer = past[chosen].mean(axis=1)
            both = past[stock].notna() & peer.notna()
            expected = np.cov(past[stock][both], peer[both])[0, 1] / peer[both].var()
            self.assertAlmostEqual(expected, beta.iloc[may + 5][stock], places=12)
        self.assertTrue(mean.iloc[may]["SH600006":].isna().all())
        self.assertTrue(mean.iloc[:40].isna().all().all())
        short, _ = peer_panels(returns.iloc[: may + 3], peers=2, window=40, minimum=30)
        pd.testing.assert_frame_equal(short, mean.iloc[: may + 3])

    def test_limit_flags(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for day in ("20200102", "20200103"):
                path = root / "stk_limit" / f"trade_date={day}" / "data.parquet"
                path.parent.mkdir(parents=True)
                pd.DataFrame({"ts_code": ["600000.SH", "000001.SZ", "300001.SZ"], "trade_date": day,
                              "up_limit": [11.0, 22.0, 3.0], "down_limit": [9.0, 18.0, 1.0]}).to_parquet(path)
            dates = pd.DatetimeIndex(["2020-01-02", "2020-01-03", "2020-01-06"])
            names = ["SH600000", "SZ000001"]

            def frame(rows: list[list[float]]) -> pd.DataFrame:
                return pd.DataFrame(rows, index=dates, columns=names)

            panels = limit_panels(root, frame([[11.0, 22.0], [10.0, nan], [11.0, 22.0]]),
                                  frame([[10.0, 19.0], [9.0, nan], [10.0, 19.0]]),
                                  frame([[11.0, 21.0], [9.0, nan], [11.0, 22.0]]))
        expected = {
            "pp_up_close": [[1, 0], [0, nan], [nan, nan]],
            "pp_up_fail": [[0, 1], [0, nan], [nan, nan]],
            "pp_up_hit": [[1, 1], [0, nan], [nan, nan]],
            "pp_down_close": [[0, 0], [1, nan], [nan, nan]],
            "pp_any_hit": [[1, 1], [1, nan], [nan, nan]],
        }
        self.assertEqual(set(expected), set(panels))
        for name, values in expected.items():
            np.testing.assert_array_equal(np.array(values, dtype=float), panels[name].to_numpy(), err_msg=name)

    def test_rolling_mean_abs_correlation(self) -> None:
        rng = np.random.default_rng(5)
        values = pd.DataFrame(rng.normal(size=(30, 6)))
        values.iloc[12, 2] = nan
        got = rolling_mean_abs_correlation(values, 10)
        self.assertTrue(got.iloc[:9].isna().all().all())
        for row in (15, 25):
            window = values.iloc[row - 9:row + 1].dropna(axis=1)
            corr = window.corr().abs().to_numpy()
            expected = (corr.sum(axis=0) - 1) / (len(corr) - 1)
            np.testing.assert_allclose(got.iloc[row][window.columns], expected, rtol=1e-10)
        self.assertTrue(np.isnan(got.iloc[15, 2]))


def synthetic_inputs() -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(11)
    dates = pd.bdate_range("2020-01-02", periods=160)
    codes = [f"SH{600000 + 4 * index}" for index in range(36)] + [f"SZ{index + 1:06d}" for index in range(24)]
    shape = (len(dates), len(codes))

    def frame(values: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame(values, index=dates, columns=codes)

    close = 10 * np.exp(np.cumsum(rng.normal(0, 0.02, shape), axis=0))
    open_ = close * np.exp(rng.normal(0, 0.01, shape))
    high = np.maximum(open_, close) * (1 + rng.uniform(0.001, 0.02, shape))
    low = np.minimum(open_, close) * (1 - rng.uniform(0.001, 0.02, shape))
    quiet = np.zeros(shape, dtype=bool)
    quiet[70:76, 1] = quiet[:20, 45] = quiet[130:, 2] = True  # suspended, listed later, delisted
    inputs = {name: frame(np.where(quiet, nan, value)) for name, value in
              {"open": open_, "high": high, "low": low, "close": close, "cap": rng.lognormal(22, 1, shape)}.items()}
    universe = np.ones(shape)
    universe[80:100, 4] = 0.0
    inputs["universe"] = frame(universe)
    inputs["pp_code"] = frame(np.tile([float(c[2:]) + (1e7 if c[:2] == "SZ" else 0) for c in codes], (len(dates), 1)))
    inputs["pp_price"] = inputs["close"] * 1.5
    inputs["basic_pb"] = frame(np.where(quiet, nan, rng.lognormal(0.5, 0.5, shape)))
    up_hit, down = rng.random(shape) < 0.08, rng.random(shape) < 0.04
    close_up = up_hit & (rng.random(shape) < 0.5)
    for name, value in {"pp_up_close": close_up, "pp_up_fail": up_hit & ~close_up, "pp_up_hit": up_hit,
                        "pp_down_close": down, "pp_any_hit": up_hit | down}.items():
        inputs[name] = frame(np.where(quiet, nan, value.astype(float)))
    peer = rng.normal(0, 0.015, shape)
    peer[:30] = nan
    inputs["pp_peer_ret"], inputs["pp_peer_beta"] = frame(peer), frame(np.where(np.isnan(peer), nan, 1.1))
    for name in (*(f"pm_{field}" for field in PAPER_MINUTE_NAMES), "pm_frost", "mf_ret_pm", "mf_rv"):
        value = rng.normal(0, 0.01, shape)
        value[rng.random(shape) < 0.05] = nan
        value[:20] = nan
        inputs[name] = frame(np.abs(value) if name in ("mf_rv", "pm_surge_vol", "pm_jump_degree") else value)
    inputs["mf_jump_share"] = frame(np.where(np.isnan(inputs["mf_rv"]), nan, rng.uniform(0, 0.4, shape)))
    return inputs


def own_rows(value: pd.DataFrame, trading: pd.DataFrame, calc) -> pd.DataFrame:
    """Apply ``calc`` to each stock's series over its own trading rows and put the result back on the grid."""
    out = pd.DataFrame(nan, index=value.index, columns=value.columns)
    for column in value.columns:
        rows = trading[column]
        out.loc[rows, column] = calc(column, value.loc[rows, column]).to_numpy()
    return out


def expected(inputs: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Pandas and plain-loop definitions of the KunQuant columns."""
    open_, high, low, close, cap = (inputs[name] for name in ("open", "high", "low", "close", "cap"))
    member = inputs["universe"] == 1
    trading = close.notna()
    blank = pd.DataFrame(nan, index=close.index, columns=close.columns)
    market = lambda value: value.where(member).mean(axis=1)  # noqa: E731
    previous = close.ffill().shift(1)
    simple = close / previous - 1
    logret = np.log1p(simple)
    result: dict[str, pd.DataFrame] = {}

    def past_return(days: int) -> pd.DataFrame:
        return (close / close.ffill().shift(days) - 1).where(trading)

    ret10, ret21, ret20 = past_return(10), past_return(21), past_return(20)
    codes = inputs["pp_code"].iloc[0].to_numpy()
    neighbours = blank.copy()
    for t in range(len(close)):
        r, w = ret10.iloc[t].to_numpy(), cap.iloc[t].to_numpy()
        usable = np.isfinite(r) & np.isfinite(w)
        for i in range(len(codes)):
            same = usable & ((codes >= 1e7) == (codes[i] >= 1e7))
            below = [j for j in np.argsort(-codes) if same[j] and codes[j] < codes[i]][:5]
            above = [j for j in np.argsort(codes) if same[j] and codes[j] > codes[i]][:5]
            chosen = below + above
            if len(chosen) >= 5:
                neighbours.iloc[t, i] = np.average(r[chosen], weights=w[chosen])

    def residual(y: pd.DataFrame, x: pd.DataFrame) -> pd.DataFrame:
        both = y.notna() & x.notna() & member
        y_mean, x_mean = y.where(both).mean(axis=1), x.where(both).mean(axis=1)
        dx, dy = x.sub(x_mean, axis=0), y.sub(y_mean, axis=0)
        slope = (dx * dy).where(both).sum(axis=1) / (dx * dx).where(both).sum(axis=1)
        return dy - dx.mul(slope, axis=0)

    result["code_nb_10"] = neighbours
    result["code_nb_res_10"] = residual(neighbours.where(trading), ret10)
    for days, minimum in ((1, 1), (5, 3), (21, 13)):
        own = logret.fillna(0.0).rolling(days).sum().where(logret.rolling(days, min_periods=1).count() >= minimum)
        peers = inputs["pp_peer_ret"].rolling(days).sum()
        result[f"peer_gap_{days}"] = inputs["pp_peer_beta"] * peers - own
    similar = blank.copy()
    traits = [np.log(inputs["pp_price"]), np.log(cap), 1 / inputs["basic_pb"]]
    scored = [trait.sub(market(trait), axis=0).div(trait.where(member).std(axis=1), axis=0) for trait in traits]
    for t in range(len(close)):
        z = np.column_stack([trait.iloc[t].to_numpy() for trait in scored])
        r, w = ret21.iloc[t].to_numpy(), cap.iloc[t].to_numpy()
        usable = np.isfinite(z).all(axis=1) & np.isfinite(r) & np.isfinite(w) & member.iloc[t].to_numpy()
        for i in np.flatnonzero(np.isfinite(z).all(axis=1)):
            others = np.array([j for j in np.flatnonzero(usable) if j != i])
            if len(others) < 50:
                continue
            nearest = others[np.argsort(((z[others] - z[i]) ** 2).sum(axis=1), kind="stable")[:50]]
            similar.iloc[t, i] = np.average(r[nearest], weights=w[nearest])
    result["similar_ret_21"] = similar

    def share(name: str, days: int) -> pd.DataFrame:
        return own_rows(inputs[name], trading, lambda _, own: own.rolling(days, min_periods=days).mean())

    result["up_close_20"] = share("pp_up_close", 20)
    result["up_fail_20"] = share("pp_up_fail", 20)
    result["down_close_20"] = share("pp_down_close", 20)
    result["up_hit_120"] = share("pp_up_hit", 120)
    average, crowd = market(simple), market(inputs["pp_any_hit"])

    def attention(_, own: pd.Series) -> pd.Series:
        out = pd.Series(nan, index=own.index)
        data = pd.DataFrame({"y": own, "m": average.reindex(own.index), "s": crowd.reindex(own.index)}).dropna()
        for end in range(120, len(data) + 1):
            part = data.iloc[end - 120:end]
            x = np.column_stack([np.ones(120), part["m"], part["s"]])
            out[part.index[-1]] = abs(np.linalg.lstsq(x, part["y"], rcond=None)[0][2])
        return out

    result["limit_beta_120"] = own_rows(simple, trading, attention)

    def salience(_, own: pd.Series) -> pd.Series:
        out = pd.Series(nan, index=own.index)
        valid = own.dropna()
        for end in range(20, len(valid) + 1):
            part = valid.iloc[end - 20:end].to_numpy()
            m = average.reindex(valid.index[end - 20:end]).to_numpy()
            sigma = np.abs(part - m) / (np.abs(part) + np.abs(m) + 0.1)
            weight = 0.7 ** (1.0 + np.argsort(np.argsort(-sigma)))
            weight /= weight.mean()
            out[valid.index[end - 1]] = np.cov(weight, part, ddof=0)[0, 1]
        return out

    result["salience_20"] = own_rows(simple, trading, salience)
    result["salience_chg_20"] = result["salience_20"] - result["salience_20"].shift(20)

    def ideal(column: str, own: pd.Series) -> pd.Series:
        amplitude = (high[column] / low[column] - 1).reindex(own.index)
        out = pd.Series(nan, index=own.index)
        for end in range(20, len(own) + 1):
            order = own.iloc[end - 20:end].sort_values().index
            out.iloc[end - 1] = amplitude[order[-5:]].mean() - amplitude[order[:5]].mean()
        return out

    result["ideal_amp_20"] = own_rows(close, trading, ideal)
    overnight, afternoon = np.log(open_ / previous), inputs["mf_ret_pm"].where(trading)
    m_night, m_noon = market(overnight), market(afternoon)

    def apm(column: str, own: pd.Series) -> pd.Series:
        out = pd.Series(nan, index=own.index)
        data = pd.DataFrame({"a": own, "b": afternoon[column].reindex(own.index), "ma": m_night.reindex(own.index),
                             "mb": m_noon.reindex(own.index)}).dropna()
        for end in range(20, len(data) + 1):
            part = data.iloc[end - 20:end]
            x, y = np.r_[part["ma"], part["mb"]], np.r_[part["a"], part["b"]]
            slope, level = np.polyfit(x, y, 1)
            errors = y - level - slope * x
            gap = errors[:20] - errors[20:]
            out[part.index[-1]] = gap.mean() / (gap.std(ddof=1) / np.sqrt(20))
        return out

    result["apm_20"] = residual(own_rows(overnight, trading, apm), ret20)
    mean20 = lambda value, days=20, least=10: value.where(trading).rolling(days, min_periods=least).mean()  # noqa: E731
    std20 = lambda value: value.where(trading).rolling(20, min_periods=10).std()  # noqa: E731
    away = lambda value: value.sub(market(value.where(trading)), axis=0).abs()  # noqa: E731
    minute = {field: inputs[f"pm_{field}"].where(trading) for field in PAPER_MINUTE_NAMES}
    result["signed_jump_20"] = mean20(np.sign(close / open_ - 1) * inputs["mf_rv"] * np.sqrt(inputs["mf_jump_share"]))
    for name in ("surge_vol", "surge_ret"):
        result[f"{name}_mean_20"], result[f"{name}_std_20"] = mean20(away(minute[name])), std20(away(minute[name]))
    result["tide_full_20"] = mean20(minute["tide_full"])
    result["tide_strong_20"] = mean20(minute["tide_strong"])
    result["tide_weak_std_20"] = std20(minute["tide_weak"])
    for name, field in (("follow", "follow"), ("goose", "lone_goose"), ("jump", "jump_degree")):
        result[f"{name}_mean_20"], result[f"{name}_std_20"] = mean20(minute[field]), std20(minute[field])
    result["fog_20"] = mean20(minute["fog_std"])

    def flip(value: pd.DataFrame, by: pd.DataFrame) -> pd.DataFrame:
        below = by.lt(market(by), axis=0)
        return value.where(~below, -value).where(by.notna())

    result["tree_20"] = mean20(flip(minute["reg_t0"].abs(), minute["reg_f"]))
    result["frost_20"] = inputs["pm_frost"]
    result["amp_flip_20"] = mean20(flip(high / low - 1, minute["jump_degree"]))
    result["amp_cut_10"] = mean20(minute["amp_cut"], 10, 5)
    return {name: value.where(trading) for name, value in result.items()}


@unittest.skipUnless(KUNQUANT_READY, "KunQuant and a C++ compiler are required")
class PaperAlphaCalculationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.temporary = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls.engine = KunQuantFactorEngine(cls.temporary.name, FactorBuildConfig(factor_set="paper_alpha", workers=2))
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
            for spec in PaperAlphaLibrary().specs
        }

    def test_declared_inputs(self) -> None:
        library = PaperAlphaLibrary()
        self.assertEqual(set(self.inputs), {*library.required_inputs, *library.reference_inputs})

    def test_outputs_match_reference(self) -> None:
        reference = expected(self.inputs)
        self.assertEqual(set(PAPER_ALPHA_NAMES), set(reference))
        for name in PAPER_ALPHA_NAMES:
            with self.subTest(name=name):
                panel = self.outputs[name].to_numpy()
                self.assertGreater(np.isfinite(panel).mean(), 0.2)
                self.assertFalse(np.isinf(panel).any())
                np.testing.assert_allclose(panel, reference[name].to_numpy(), rtol=1e-6, atol=1e-9, equal_nan=True)

    def test_no_output_uses_information_after_its_row(self) -> None:
        for cut in (90, 140):
            last = self.inputs["close"].index[cut]
            past = self.calculate({key: value.loc[:last] for key, value in self.inputs.items()})
            for name in PAPER_ALPHA_NAMES:
                np.testing.assert_allclose(past[name].to_numpy(), self.outputs[name].loc[:last].to_numpy(),
                                           rtol=1e-9, atol=1e-12, equal_nan=True, err_msg=f"{name} {cut}")


class PaperAlphaReferenceTests(unittest.TestCase):
    """The reference inputs are read from the canonical, raw and reference roots on the requested grid."""

    def test_load_reference_inputs(self) -> None:
        library = PaperAlphaLibrary()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "canonical"
            write_stores(root)
            dates = pd.bdate_range("2024-01-02", "2024-01-31")
            inputs, hashes = library.load_reference_inputs(root, dates, pd.Index(["SH600000", "SZ000001"]))
        self.assertEqual(set(library.reference_inputs) - {"universe"}, set(inputs))
        self.assertEqual([600000.0, 10000001.0], inputs["pp_code"].iloc[0].tolist())
        self.assertEqual([10.0, 20.0], inputs["pp_price"].iloc[3].tolist())
        self.assertEqual([1.0, 0.0], inputs["pp_up_close"].iloc[3].tolist())
        self.assertEqual([2.0, 2.0], inputs["basic_pb"].iloc[3].tolist())
        self.assertTrue(all(panel.shape == (len(dates), 2) for panel in inputs.values()))
        self.assertTrue(hashes)


def write_stores(root: Path) -> None:
    """Minimal canonical bars, limits, daily_basic, minute_daily and paper_minutes stores of January 2024."""
    from rquant.data.minutes import MINUTE_DAILY_NAMES, MINUTE_DAILY_VERSION
    from rquant.data.paper_minutes import PAPER_MINUTES_VERSION
    from rquant.io import sha256_file, stable_hash

    dates = pd.bdate_range("2024-01-02", "2024-01-31")
    keys = pd.MultiIndex.from_product([["SH600000", "SZ000001"], dates], names=["instrument", "datetime"]).to_frame(
        index=False)
    price = np.where(keys["instrument"] == "SH600000", 10.0, 20.0)
    bars = keys.assign(close=price, raw_close=price, raw_high=price, raw_low=price)
    (root / "bars" / "year=2024").mkdir(parents=True)
    bars.to_parquet(root / "bars" / "year=2024" / "bars.parquet")
    (root / "manifest.json").write_text(json.dumps({"status": "complete", "fingerprint": "c"}), encoding="utf-8")
    for day in dates:
        path = root.parent / "raw" / "stk_limit" / f"trade_date={day:%Y%m%d}" / "data.parquet"
        path.parent.mkdir(parents=True)
        pd.DataFrame({"ts_code": ["600000.SH", "000001.SZ"], "trade_date": f"{day:%Y%m%d}", "up_limit": [10.0, 22.0],
                      "down_limit": [9.0, 18.0]}).to_parquet(path)
    basic = root / "reference" / "daily_basic" / "year=2024.parquet"
    basic.parent.mkdir(parents=True)
    keys.assign(pb=2.0).to_parquet(basic)
    reference = {"status": "complete", "files": {"daily_basic/year=2024.parquet": sha256_file(basic)}}
    reference["fingerprint"] = stable_hash(reference)
    (root / "reference" / "manifest.json").write_text(json.dumps(reference), encoding="utf-8")
    for folder, names, version in (("minute_daily", MINUTE_DAILY_NAMES, MINUTE_DAILY_VERSION),
                                   ("paper_minutes", PAPER_MINUTE_NAMES, PAPER_MINUTES_VERSION)):
        path = root / folder / "month=202401" / "data.parquet"
        path.parent.mkdir(parents=True)
        keys.assign(**dict.fromkeys(names, 1.0)).to_parquet(path)
        manifest = {"status": "complete", "version": version, "fields": list(names),
                    "months": {"202401": {"sha256": sha256_file(path)}}}
        manifest["fingerprint"] = stable_hash(manifest)
        (root / folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


if __name__ == "__main__":
    unittest.main()
