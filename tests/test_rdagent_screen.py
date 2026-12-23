from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from rquant.data.half_hour import HALF_HOUR_NAMES, build_half_hour_daily, half_hour_daily, half_hour_panels
from rquant.data.minutes import SYNC_INDEX, SYNC_MANIFEST
from rquant.errors import DataContractError
from rquant.factors.catalog import get_catalog
from rquant.factors.engine import FactorBuildConfig, KunQuantFactorEngine, cpp_compiler_available
from rquant.factors.libraries.rdagent_screen import (
    FLOW_FIELDS,
    MINUTE_STATISTICS,
    RDAGENT_SCREEN_NAMES,
    RDAgentScreenLibrary,
)
from rquant.factors.libraries.registry import get_library_registry
from rquant.io import sha256_file

KUNQUANT_READY = importlib.util.find_spec("KunQuant") is not None and cpp_compiler_available()


class CatalogTests(unittest.TestCase):
    def test_catalog_and_union(self) -> None:
        catalog = get_catalog()
        names = catalog.canonical_names("rdagent_screen")
        # The list was frozen before its 2022+ numbers were computed: it neither grows nor shrinks.
        self.assertEqual(66, len(names))
        self.assertEqual(("rds_001", "rds_066"), (names[0], names[-1]))
        self.assertEqual("kunquant", RDAgentScreenLibrary().backend)
        selection = get_library_registry().selection("jq240_rdagent_screen")
        self.assertEqual(catalog.canonical_names("jq240") + names, selection.canonical_names)
        self.assertEqual(299, len(selection.canonical_names))
        self.assertTrue(selection.criteria["returns_used"])


def half_hour_bars(day: str, instrument: str, volumes: list[float]) -> pd.DataFrame:
    ends = ["10:00", "10:30", "11:00", "11:30", "13:30", "14:00", "14:30", "15:00"]
    open_ = np.arange(10.0, 18.0)
    return pd.DataFrame({
        "instrument": instrument, "datetime": pd.to_datetime([f"{day} {end}" for end in ends]),
        "open": open_, "close": open_ * (1 + 0.01 * np.arange(1, 9)), "volume": volumes,
    })


class HalfHourTests(unittest.TestCase):
    def test_fields_of_a_day(self) -> None:
        bars = pd.concat([
            half_hour_bars("2024-01-02", "SH600000", [1, 2, 3, 4, 5, 6, 7, 12]).drop(index=2),
            half_hour_bars("2024-01-02", "SH600001", [0] * 8),  # suspended: prices without volume
        ])
        daily = half_hour_daily(bars).set_index("instrument")
        self.assertEqual(HALF_HOUR_NAMES, tuple(daily.columns[1:]))
        first, suspended = daily.loc["SH600000"], daily.loc["SH600001"]
        self.assertEqual((7, 8), (first["bars"], suspended["bars"]))
        self.assertAlmostEqual(0.02, first["ret_2"])
        self.assertTrue(np.isnan(first["ret_3"]) and np.isnan(first["share_3"]))
        self.assertAlmostEqual(12 / 37, first["share_8"])
        self.assertAlmostEqual(np.log(14.0 / (13.0 * 1.04)), first["lunch_gap"])
        self.assertTrue(suspended[[f"share_{bar}" for bar in range(1, 9)]].isna().all())

    # Break caught: a build that rereads unchanged months or a panel read from a file that changed.
    def test_build_and_load(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            raw, canonical = Path(temporary) / "raw", Path(temporary) / "canonical"
            (raw / "bars").mkdir(parents=True)
            with self.assertRaises(DataContractError):
                build_half_hour_daily(raw, canonical, workers=1)
            stamps = pd.date_range("2024-01-02 09:31", "2024-01-02 11:30", freq="min").append(
                pd.date_range("2024-01-02 13:01", "2024-01-02 15:00", freq="min"))
            pd.DataFrame({
                "ts_code": "600000.SH", "trade_time": stamps.strftime("%Y-%m-%d %H:%M:%S"), "open": 10.0, "high": 10.0,
                "low": 10.0, "close": 10.0, "vol": 100.0, "amount": 1000.0,
            }).to_parquet(raw / "bars" / "a.parquet", index=False)
            pd.DataFrame({"instrument": ["SH600000"], "month": ["202401"], "path": ["bars/a.parquet"], "sha256": ["x"]}
                         ).to_parquet(raw / SYNC_INDEX, index=False)
            (raw / SYNC_MANIFEST).write_text(
                json.dumps({"status": "complete", "index_sha256": sha256_file(raw / SYNC_INDEX)}), encoding="utf-8")
            self.assertEqual(1, build_half_hour_daily(raw, canonical, workers=1)["built"])
            self.assertEqual(0, build_half_hour_daily(raw, canonical, workers=1)["built"])
            dates = pd.DatetimeIndex(["2024-01-02", "2024-01-03"])
            panels, _ = half_hour_panels(canonical, dates, ["SH600000", "SH600001"], ("bars", "share_1"))
            np.testing.assert_allclose([[0.125, np.nan], [np.nan, np.nan]], panels["hh_share_1"])
            path = canonical / "half_hour_daily" / "month=202401" / "data.parquet"
            pd.read_parquet(path).head(0).to_parquet(path, index=False)
            with self.assertRaises(DataContractError):
                half_hour_panels(canonical, dates, ["SH600000"])


def synthetic_inputs(days: int = 170, stocks: int = 12, seed: int = 5) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2023-01-02", periods=days, name="datetime")
    instruments = pd.Index([f"SH{600000 + index}" for index in range(stocks)], name="instrument")

    def panel(values: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame(values, index=dates, columns=instruments)

    def noise(low: float, high: float) -> pd.DataFrame:
        return panel(rng.uniform(low, high, (days, stocks)))

    close = panel(10.0 * np.exp(rng.normal(0, 0.02, (days, stocks)).cumsum(axis=0)))
    close.iloc[40:47, 1] = np.nan  # suspended
    close.iloc[:25, 2] = np.nan  # listed late
    quoted = close.notna()
    open_ = (close.shift(1) * (1.0 + panel(rng.normal(0, 0.01, (days, stocks))))).where(quoted)
    open_.iloc[0] = close.iloc[0]
    inputs = {"open": open_, "close": close, "amount": noise(1e7, 1e8).where(quoted)}
    universe = panel(np.where(rng.random((days, stocks)) > 0.1, 1.0, 0.0))
    inputs["universe"] = universe.where(quoted, 0.0)
    minute_row = quoted & (noise(0, 1) > 0.01)  # some trading days without minute bars
    for name in MINUTE_STATISTICS:
        low = 0.05 if name in {"rv", "illiq", "vol_open30_share", "vol_close30_share"} else -1.0
        inputs[f"mf_{name}"] = noise(low, 1.0).where(minute_row)
    inputs["mf_jump_share"].iloc[70, 3] = np.nan  # a minute row whose distribution statistics are missing
    bar_row = minute_row.copy()
    bar_row.iloc[42:44, 1] = True  # bars without volume while suspended
    volume = rng.integers(1, 30, (8, days, stocks)).astype(float)
    volume[:, 42:44, 1] = np.nan
    inputs["hh_bars"] = panel(np.full((days, stocks), 8.0)).where(bar_row)
    for bar in range(8):
        inputs[f"hh_ret_{bar + 1}"] = panel(rng.normal(0, 0.01, (days, stocks))).where(bar_row)
        inputs[f"hh_share_{bar + 1}"] = panel(volume[bar] / volume.sum(axis=0)).where(bar_row)
    inputs["hh_ret_2"].iloc[90, 4] = inputs["hh_share_2"].iloc[90, 4] = np.nan  # a bar without a print
    inputs["hh_lunch_gap"] = panel(rng.normal(0, 0.002, (days, stocks))).where(bar_row)
    flow_row = quoted & (noise(0, 1) > 0.01)
    for name in FLOW_FIELDS:
        inputs[f"flow_{name}"] = noise(1.0, 900.0).where(flow_row)
    inputs["alt_lhb_entries"] = panel(np.where(rng.random((days, stocks)) < 0.08, 1.0, 0.0))
    inputs["alt_rzye"] = noise(1e8, 2e8)
    inputs["alt_rzye"].iloc[:, 5] = 0.0  # not eligible
    inputs["alt_rzmre"] = noise(1e6, 2e7).where(inputs["alt_rzye"] > 0, 0.0)
    return inputs


def on_rows(value: pd.DataFrame, rows: pd.DataFrame, function) -> pd.DataFrame:
    """Apply ``function`` to each stock's series of the rows a file would hold."""
    columns = {name: function(value.loc[rows[name], name]) for name in value}
    return pd.DataFrame(columns, index=value.index)


def zscore(series: pd.Series, window: int = 20, minimum: int | None = None) -> pd.Series:
    window_ = series.rolling(window, min_periods=minimum or window)
    return (series - window_.mean()) / window_.std()


def expected(i: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """RD-Agent's definitions in pandas for factors that together use every operator of the library."""
    close, open_, amount = i["close"], i["open"], i["amount"]
    member = i["universe"] > 0
    m = {name: i[f"mf_{name}"] for name in MINUTE_STATISTICS}
    minute, bars, flow = m["traded_share"].notna(), i["hh_bars"].notna(), i["flow_buy_elg"].notna()
    every = close.isna() | True
    night, day = open_ / close.shift(1) - 1, close / open_ - 1
    log_night, log_day = np.log1p(night), np.log1p(day)

    def mean(value: pd.DataFrame, rows: pd.DataFrame, window: int, minimum: int | None = None) -> pd.DataFrame:
        return on_rows(value, rows, lambda s: s.rolling(window, min_periods=minimum or window).mean())

    def rank(value: pd.DataFrame, from_zero: bool = False) -> pd.DataFrame:
        result = value * np.nan
        for (row, column), x in value.stack().items():
            pool = value.loc[row][member.loc[row]].dropna()
            if not member.loc[row, column]:
                pool = pd.concat([pool, pd.Series([x])])
            position = (pool < x).sum() + ((pool == x).sum() + 1) / 2
            result.loc[row, column] = (position - 1) / (len(pool) - 1) if from_zero else position / len(pool)
        return result

    ret = np.stack([i[f"hh_ret_{bar}"].to_numpy() for bar in range(1, 9)], axis=-1)
    share = np.stack([i[f"hh_share_{bar}"].to_numpy() for bar in range(1, 9)], axis=-1)

    def by_day(function) -> pd.DataFrame:
        result = close * np.nan
        for row, column in zip(*np.nonzero(np.isfinite(share).any(axis=-1)), strict=True):
            result.iloc[row, column] = function(row, column)
        return result

    def asymmetry(row: int, column: int) -> float:
        r, v = pd.Series(ret[row, column]), pd.Series(share[row, column])
        high = v.rank(method="first", ascending=False) <= 3
        low = v.rank(method="first") <= 3
        return (r * v)[high].sum() / v[high].sum() - (r * v)[low].sum() / v[low].sum()

    asym = by_day(asymmetry)
    best = by_day(lambda t, s: share[t, s][np.nanargmax(ret[t, s])])
    worst = by_day(lambda t, s: share[t, s][np.nanargmin(ret[t, s])])
    profile = by_day(lambda t, s: np.corrcoef(share[t, s], share[t - 1, s])[0, 1] if t else np.nan)
    lead = by_day(lambda t, s: np.corrcoef(share[t, s, :7], np.log1p(ret[t, s, 1:]))[0, 1])
    squares = 0.0
    for bar in range(1, 9):
        value = i[f"hh_ret_{bar}"]
        squares = squares + (value - on_rows(value, bars, lambda s: s.shift(1).rolling(20, 10).median())) ** 2

    def dispersion(series: pd.Series, sigma: pd.Series) -> pd.Series:
        result = series * np.nan
        for t in range(59, len(series)):
            x, s = series.iloc[t - 59 : t + 1], sigma.iloc[t - 59 : t + 1]
            low, high = np.nanquantile(s, [1 / 3, 2 / 3])
            top, bottom = x[s >= high].dropna(), x[s <= low].dropna()
            if min(len(top), len(bottom)) >= 10:
                result.iloc[t] = top.mean() - bottom.mean()
        return result

    sigma = day.where(member).std(axis=1)
    minute_night = np.log(open_ / on_rows(close, minute, lambda s: s.shift(1)))
    jump = on_rows(m["jump_share"], minute, lambda s: s.shift(1))

    def beta(y: pd.DataFrame, x: pd.DataFrame, window: int) -> pd.DataFrame:
        x, y = x.where(y.notna()), y.where(x.notna())
        return x.rolling(window).cov(y) / x.rolling(window).var()

    jump_beta = beta(log_night.where(minute), jump, 20)
    rank_beta = beta(minute_night.rolling(60).rank(pct=True), jump.rolling(60).rank(pct=True), 60)
    market = pd.DataFrame({name: log_day.where(member).mean(axis=1) for name in close})
    residual = mean(log_day - beta(log_day, market.where(log_day.notna()), 10) * market, every, 5)
    net = {size: i[f"flow_buy_{size}"] - i[f"flow_sell_{size}"] for size in ("sm", "md", "lg", "elg")}
    total = sum(value.abs() for value in net.values())
    gap = on_rows(night.abs(), minute, lambda s: s.shift(1)) * (m["ret_high_vol"] - m["ret_low_vol"])
    ratio = m["vol_open30_share"] / m["vol_close30_share"]
    spearman = pd.DataFrame({name: [
        np.nan if t < 19 or m["rskew"][name].iloc[t - 19 : t + 1].isna().any()
        else m["rskew"][name].iloc[t - 19 : t + 1].rank().corr(m["vol_hhi"][name].iloc[t - 19 : t + 1].rank())
        for t in range(len(close))] for name in close}, index=close.index)
    turnover = (i["alt_rzmre"] / i["alt_rzye"].where(i["alt_rzye"] != 0)).fillna(0.0)
    return {
        "efficiency_10d_change": m["efficiency"] - on_rows(m["efficiency"], minute, lambda s: s.shift(10)),
        "Efficiency_Skew10": on_rows(m["efficiency"], minute, lambda s: s.rolling(10).apply(
            lambda x: ((x - x.mean()) ** 3).mean() / ((x - x.mean()) ** 2).mean() ** 1.5, raw=True)),
        "intraday_volume_bar_return_asymmetry_rank_zscore_20d": on_rows(rank(asym), bars, zscore),
        "confirm_weighted_intraday_volbar_asym_ewma20": on_rows(
            asym * np.sign(night), (asym * night).notna(), lambda s: s.ewm(span=20, adjust=False).mean()),
        "jump_share_zscore_20d": on_rows(m["jump_share"], minute, lambda s: zscore(s, 20, 10)),
        "intraday_dispersion_conditioned_reversal_rank_60d": rank(
            day.apply(lambda column: dispersion(column, sigma)), from_zero=True),
        "20d_beta_overnight_lag1_jump_share_csorth": jump_beta.sub(jump_beta.where(member).median(axis=1), axis=0),
        "60d_rank_beta_overnight_lag1_jump_share_mktadj": rank_beta.sub(rank_beta.where(member).mean(axis=1), axis=0),
        "20d_spearman_rskew_vol_hhi": spearman,
        "5d_kurt_overnight_x_rank_illiq": rank(m["illiq"]) * on_rows(
            log_night, log_night.notna(), lambda s: s.rolling(5).apply(
                lambda x: ((x - x.mean()) ** 4).mean() / ((x - x.mean()) ** 2).mean() ** 2 - 3, raw=True)),
        "Overnight_Magnitude_ExtremeBarSpread_10d": mean(night.abs() * (best - worst), every, 10),
        "IntradayVolumePatternAutocorr_10d": mean(profile, every, 10),
        "Overnight_Asym_IntradayDeviation_10d": mean(np.sign(night) * np.sqrt(squares), every, 10),
        "Overnight_Magnitude_HighLowVolReturn_LeadLag_10d": mean(gap, minute, 10)
        / on_rows(gap, minute, lambda s: s.rolling(60, min_periods=30).std()),
        "ovn_sign_open_close_ratio_spread_10d": mean(ratio.where(night > 0), minute, 10, 1)
        - mean(ratio.where(night < 0), minute, 10, 1),
        "intraday_residual_5d_ma_zscore_20d": on_rows(residual, every, zscore),
        "elg_net_ratio_10d": 1e4 * mean(net["elg"], flow, 10) / mean(amount, flow, 10),
        "volume_lead_return_corr_10d": mean(lead, bars, 10),
        "order_size_absnet_hhi_10d": mean(sum((value / total) ** 2 for value in net.values()), flow, 10),
        "jump_share_skew_10d": on_rows(m["jump_share"], minute, lambda s: s.rolling(10).skew()),
        "margin_flow_intraday_vol_interact_10d": mean(turnover * m["bar_vol_asym"], every, 10),
    }


@unittest.skipUnless(KUNQUANT_READY, "KunQuant and a C++ compiler are required")
class CalculationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.temporary = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls.engine = KunQuantFactorEngine(cls.temporary.name, FactorBuildConfig(factor_set="rdagent_screen", workers=2))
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
            for spec in RDAgentScreenLibrary().specs
        }

    def test_outputs_match_pandas_definitions(self) -> None:
        for name, reference in expected(self.inputs).items():
            with self.subTest(name):
                self.assertTrue(np.isfinite(reference.to_numpy()).any())
                np.testing.assert_allclose(
                    self.outputs[name].to_numpy(), reference.where(self.inputs["close"].notna()).to_numpy(),
                    rtol=1e-7, atol=1e-10, equal_nan=True)

    def test_every_output_has_values_only_on_quoted_days(self) -> None:
        for name in RDAGENT_SCREEN_NAMES:
            panel = self.outputs[name]
            self.assertTrue(np.isfinite(panel.to_numpy()).any(), name)
            self.assertTrue(panel.where(self.inputs["close"].isna()).isna().all().all(), name)

    # Break caught: a window, a lag or a cross-section that reads a later row.
    def test_no_output_uses_information_after_its_row(self) -> None:
        dates = self.inputs["close"].index
        for cut in (90, 140):
            last = dates[cut]
            past = self.calculate({key: value.loc[:last] for key, value in self.inputs.items()})
            for name in RDAGENT_SCREEN_NAMES:
                np.testing.assert_allclose(past[name].to_numpy(), self.outputs[name].loc[:last].to_numpy(),
                                           rtol=1e-9, atol=1e-15, equal_nan=True, err_msg=name)


if __name__ == "__main__":
    unittest.main()
