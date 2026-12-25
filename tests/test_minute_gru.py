from __future__ import annotations

import importlib.util
import math
import unittest

import numpy as np
import pandas as pd

from rquant.workflow.minute_gru import BAR_CHANNELS, BARS, FEATURES, day_features, five_minute_bars, prior_mean


def _minutes(day: str, closes: dict[str, float], volume: float = 100.0) -> pd.DataFrame:
    """One stock-day of stk_mins rows: the 09:30 auction and the 240 minutes, all at 10.0 unless ``closes`` says."""
    stamps = [pd.Timestamp(f"{day} 09:30")]
    stamps += list(pd.date_range(f"{day} 09:31", f"{day} 11:30", freq="1min"))
    stamps += list(pd.date_range(f"{day} 13:01", f"{day} 15:00", freq="1min"))
    close = [closes.get(f"{stamp:%H:%M}", np.nan) for stamp in stamps]
    frame = pd.DataFrame({"trade_time": [f"{stamp:%Y-%m-%d %H:%M:%S}" for stamp in stamps], "close": close})
    frame["close"] = frame["close"].ffill().fillna(10.0)
    frame["open"] = frame["close"]
    frame["high"] = frame["close"] + 0.01
    frame["low"] = frame["close"] - 0.01
    frame["vol"] = volume
    frame["amount"] = frame["close"] * volume
    frame["ts_code"] = "600000.SH"
    return frame


class FiveMinuteBarTest(unittest.TestCase):
    def test_auctions_fold_into_the_first_and_last_bars_and_returns_add_up(self) -> None:
        frame = _minutes("2021-03-01", {"09:30": 10.2, "09:35": 10.5, "09:36": 10.4, "15:00": 11.0})
        keys, bars = five_minute_bars(frame, pd.Series({("SH600000", pd.Timestamp("2021-03-01")): 10.0}))
        self.assertEqual(bars.shape, (1, BARS, len(BAR_CHANNELS)))
        self.assertEqual(keys.iloc[0].tolist(), ["SH600000", pd.Timestamp("2021-03-01")])
        channel = {name: bars[0, :, i] for i, name in enumerate(BAR_CHANNELS)}
        # Bar 0 holds the auction and 09:31-09:35, bar 1 starts at 09:36, bar 47 ends with the 15:00 auction.
        self.assertAlmostEqual(channel["ret"][0], math.log(10.5 / 10.0), places=6)
        self.assertAlmostEqual(channel["ret"][1], math.log(10.4 / 10.5), places=6)
        self.assertAlmostEqual(channel["cum"][-1], math.log(11.0 / 10.0), places=6)
        self.assertAlmostEqual(channel["ret"].sum(), math.log(11.0 / 10.0), places=5)
        self.assertAlmostEqual(channel["vol_share"].sum(), 1.0, places=6)
        self.assertAlmostEqual(channel["vol_share"][0], 6 / 241, places=6)
        self.assertAlmostEqual(channel["vol_share"][-1], 5 / 241, places=6)

    def test_a_bar_without_prints_carries_the_last_close(self) -> None:
        frame = _minutes("2021-03-01", {"09:40": 10.5})
        quiet = pd.to_datetime(frame["trade_time"]).dt.strftime("%H:%M").between("09:41", "09:45")
        frame = frame[~quiet]
        _, bars = five_minute_bars(frame, pd.Series({("SH600000", pd.Timestamp("2021-03-01")): 10.0}))
        channel = {name: bars[0, :, i] for i, name in enumerate(BAR_CHANNELS)}
        self.assertEqual(channel["ret"][2], 0.0)
        self.assertEqual(channel["vol_share"][2], 0.0)
        self.assertEqual(channel["range"][2], 0.0)
        self.assertAlmostEqual(channel["cum"][2], math.log(10.5 / 10.0), places=6)

    def test_days_without_a_previous_close_are_dropped(self) -> None:
        frame = pd.concat([_minutes("2021-03-01", {}), _minutes("2021-03-02", {})])
        keys, bars = five_minute_bars(frame, pd.Series({("SH600000", pd.Timestamp("2021-03-02")): 10.0}))
        self.assertEqual(len(bars), 1)
        self.assertEqual(keys["datetime"].iloc[0], pd.Timestamp("2021-03-02"))


class FeatureTest(unittest.TestCase):
    def test_prior_mean_uses_only_earlier_days(self) -> None:
        days = pd.bdate_range("2021-01-04", periods=6)
        amount = pd.DataFrame({"datetime": days, "instrument": "a", "amount": [1.0, 2, 3, 4, 5, 6]})
        mean = prior_mean(amount, "amount", window=3).set_index("datetime")["amount"]
        self.assertTrue(np.isnan(mean.iloc[0]))
        self.assertEqual(mean.iloc[3], 2.0)  # days 0-2
        changed = amount.copy()
        changed.loc[3:, "amount"] = 100.0
        later = prior_mean(changed, "amount", window=3).set_index("datetime")["amount"]
        self.assertEqual(later.iloc[3], mean.iloc[3])

    def test_one_days_features_ignore_other_rows_of_other_days(self) -> None:
        rng = np.random.default_rng(0)
        bars = rng.normal(size=(5, BARS, len(BAR_CHANNELS))).astype(np.float32)
        bars[..., BAR_CHANNELS.index("amount")] = np.abs(bars[..., BAR_CHANNELS.index("amount")])
        features = day_features(bars, np.full(5, 2.0))
        self.assertEqual(features.shape, (5, BARS, len(FEATURES)))
        market = features[..., FEATURES.index("mkt_ret")]
        np.testing.assert_allclose(market[0], bars[:, :, BAR_CHANNELS.index("ret")].mean(axis=0), rtol=1e-5)
        self.assertTrue(np.all(features[..., FEATURES.index("time")][:, -1] == 1.0))


@unittest.skipUnless(importlib.util.find_spec("torch") is not None, "PyTorch is required")
class DailyGRUTest(unittest.TestCase):
    def test_the_gru_learns_a_signal_in_the_last_bar(self) -> None:
        from rquant.workflow.minute_gru import DailyGRU

        rng = np.random.default_rng(1)
        days, stocks = 40, 60
        x = rng.normal(size=(days * stocks, BARS, len(FEATURES))).astype(np.float32)
        y = (x[:, -1, 0] + 0.3 * rng.normal(size=len(x))).astype(np.float32)
        dates = np.repeat(np.arange(days), stocks)
        model = DailyGRU(len(FEATURES), seed=0, hidden=16, linear=(16,), device="cpu", lr=3e-3)
        model.fit(x[: 30 * stocks], y[: 30 * stocks], dates[: 30 * stocks], epochs=15)
        test = slice(30 * stocks, None)
        self.assertGreater(np.corrcoef(model.predict(x[test]), y[test])[0, 1], 0.5)
        copy = model.online_copy(1e-3)
        copy.update(x[:stocks], y[:stocks])
        self.assertFalse(np.allclose(copy.predict(x[test]), model.predict(x[test])))


if __name__ == "__main__":
    unittest.main()
