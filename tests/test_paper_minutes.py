from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from rquant.data.minutes import SYNC_INDEX, SYNC_MANIFEST
from rquant.data.paper_minutes import (
    PAPER_MINUTE_NAMES,
    PaperMinuteBuilder,
    paper_minute_panels,
    paper_minute_stats,
)
from rquant.errors import DataContractError
from rquant.io import sha256_file

nan = np.nan


def session(day: str) -> list[pd.Timestamp]:
    base = pd.Timestamp(day)
    morning = [base + pd.Timedelta(hours=9, minutes=30 + offset) for offset in range(121)]
    afternoon = [base + pd.Timedelta(hours=13, minutes=1 + offset) for offset in range(120)]
    return morning + afternoon


def minute_frame(code: str, day: str, seed: int) -> pd.DataFrame:
    """One stock-day of raw ``stk_mins`` rows, newest first like Tushare."""
    rng = np.random.default_rng(seed)
    close = 10.0 * np.exp(np.cumsum(rng.normal(0, 0.002, 241)))
    open_ = np.r_[close[0], close[:-1]]
    volume = np.round(rng.lognormal(8, 1.0, 241))
    return pd.DataFrame(
        {
            "ts_code": code,
            "trade_time": [f"{stamp:%Y-%m-%d %H:%M:%S}" for stamp in session(day)],
            "open": open_,
            "close": close,
            "high": np.maximum(open_, close) * (1 + rng.uniform(0, 0.002, 241)),
            "low": np.minimum(open_, close) * (1 - rng.uniform(0, 0.002, 241)),
            "vol": volume,
            "amount": volume * close,
        }
    ).iloc[::-1].reset_index(drop=True)


def reference(frame: pd.DataFrame) -> dict[str, float]:
    """The published definitions, one stock-day at a time with plain loops (slot 0 is the opening auction)."""
    day = frame.iloc[::-1].reset_index(drop=True)
    c, v = day["close"].to_numpy(), day["vol"].to_numpy()
    high, low = day["high"].to_numpy(), day["low"].to_numpy()
    r = np.r_[nan, np.log(c[1:] / c[:-1])]
    last = 237  # 14:57, the last continuous minute
    out: dict[str, float] = {}
    # Surge minutes: volume increments above the day's mean plus one standard deviation.
    increments = {t: v[t] - v[t - 1] for t in range(2, last + 1)}
    line = np.mean(list(increments.values())) + np.std(list(increments.values()), ddof=1)
    surges = [t for t, value in increments.items() if value > line]
    out["surge_vol"] = np.mean([np.std(r[t:t + 5], ddof=1) for t in surges if t + 4 <= last])
    out["surge_ret"] = np.mean([r[t] for t in surges])
    # Tide: nine-minute volumes, their peak and the lowest points on either side.
    hood = {t: v[t - 4:t + 5].sum() for t in range(5, 234)}
    peak = max(hood, key=lambda t: hood[t])
    m = min((t for t in hood if t < peak), key=lambda t: hood[t])
    n = min((t for t in hood if t > peak), key=lambda t: hood[t])
    out["tide_full"] = (c[n] / c[m] - 1) / (n - m)
    rise, fall = (c[peak] / c[m] - 1) / (peak - m), (c[n] / c[peak] - 1) / (n - peak)
    out["tide_strong"], out["tide_weak"] = (rise, fall) if hood[m] < hood[n] else (fall, rise)
    # Follow: the ten largest minutes after 9:45, at least six minutes apart, and the volume that follows them.
    largest = sorted(sorted(range(16, 233), key=lambda t: -v[t])[:10])
    kept: list[int] = []
    for t in largest:
        if not kept or t - kept[-1] > 5:
            kept.append(t)
    out["follow"] = np.mean([v[t + 1:t + 6].sum() / v[t] for t in kept])
    # Regression of minute returns on the current and the five previous volume increments.
    rows = range(7, last + 1)
    x = np.array([[1.0, *(v[t - j] - v[t - j - 1] for j in range(6))] for t in rows])
    x[:, 1:] /= v[1:last + 1].mean()
    y = np.array([r[t] for t in rows])
    beta = np.linalg.solve(x.T @ x, x.T @ y)
    residual = y - x @ beta
    s2 = residual @ residual / (len(y) - 7)
    tvalues = beta / np.sqrt(s2 * np.diag(np.linalg.inv(x.T @ x)))
    out["fog_std"] = np.std(tvalues[2:], ddof=1)
    out["reg_t0"] = tvalues[0]
    total = ((y - y.mean()) ** 2).sum()
    out["reg_f"] = ((total - residual @ residual) / 6) / s2
    simple = c[1:last + 1] / c[:last] - 1
    logs = np.log1p(simple)
    out["jump_degree"] = 1e6 * np.mean(2 * (simple - logs) - logs**2)
    order = np.argsort(r[1:last + 1], kind="stable") + 1
    width = math.floor(0.2 * last)
    amplitude = high / low - 1
    out["amp_cut"] = amplitude[order[-width:]].mean() - amplitude[order[:width]].mean()
    return out


class PaperMinuteStatsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.codes = ["600000.SH", "600004.SH", "000001.SZ", "000002.SZ"]
        self.days = ["2024-01-02", "2024-01-03"]
        self.frames = {
            (code, day): minute_frame(code, day, 10 * i + j)
            for i, code in enumerate(self.codes) for j, day in enumerate(self.days)
        }

    # Break caught: a statistic that uses the auctions, another day or another stock, or a wrong window edge.
    def test_statistics_match_plain_loop_definitions(self) -> None:
        stats = paper_minute_stats(pd.concat(self.frames.values(), ignore_index=True))
        stats = stats.set_index(["instrument", "datetime"])
        self.assertEqual(8, len(stats))
        for (code, day), frame in self.frames.items():
            row = stats.loc[(f"{code[-2:]}{code[:6]}", pd.Timestamp(day))]
            for name, value in reference(frame).items():
                self.assertAlmostEqual(1.0, row[name] / value, places=6, msg=f"{code} {day} {name}")

    # Break caught: correlating over all minutes instead of the quiet ones, or counting the stock itself.
    def test_lone_goose_is_the_mean_absolute_correlation_in_quiet_minutes(self) -> None:
        stats = paper_minute_stats(pd.concat(self.frames.values(), ignore_index=True))
        day = pd.Timestamp(self.days[1])
        ordered = [self.frames[(code, self.days[1])].iloc[::-1] for code in self.codes]
        returns = np.array([np.diff(np.log(frame["close"].to_numpy()))[:237] for frame in ordered])
        amounts = np.array([frame["amount"].to_numpy()[1:238] for frame in ordered])
        spread = returns.std(axis=0, ddof=1)
        quiet = spread < spread.mean()
        corr = np.corrcoef(amounts[:, quiet])
        got = stats[stats["datetime"] == day].set_index("instrument")["lone_goose"]
        for index, code in enumerate(self.codes):
            expected = np.abs(np.delete(corr[index], index)).mean()
            self.assertAlmostEqual(expected, got[f"{code[-2:]}{code[:6]}"], places=9)

    def test_thinly_traded_days_have_no_statistics_and_silent_days_no_row(self) -> None:
        thin = self.frames[("600000.SH", "2024-01-02")].copy()
        thin.loc[thin.index[30:], ["vol", "amount"]] = 0.0
        silent = self.frames[("600004.SH", "2024-01-02")].copy()
        silent[["vol", "amount"]] = 0.0
        stats = paper_minute_stats(pd.concat([thin, silent], ignore_index=True))
        self.assertEqual(["SH600000"], stats["instrument"].tolist())
        self.assertTrue(stats[list(PAPER_MINUTE_NAMES)].isna().all().all())

    # Break caught: a missing minute read as a zero price instead of the last close with no volume.
    def test_missing_minutes_carry_the_last_close(self) -> None:
        whole = self.frames[("600000.SH", "2024-01-02")].iloc[::-1].reset_index(drop=True)
        gap = whole.drop(index=[50, 51])
        filled = whole.copy()
        filled.loc[[50, 51], ["open", "high", "low", "close"]] = whole.loc[49, "close"]
        filled.loc[[50, 51], ["vol", "amount"]] = 0.0
        left = paper_minute_stats(gap)[list(PAPER_MINUTE_NAMES)]
        right = paper_minute_stats(filled)[list(PAPER_MINUTE_NAMES)]
        pd.testing.assert_frame_equal(left, right)


class PaperMinuteBuilderTests(unittest.TestCase):
    def test_build_keeps_unchanged_months_and_panels_check_hashes(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            raw, canonical = Path(temporary) / "raw", Path(temporary) / "canonical"
            rows = []
            for month, day in (("202401", "2024-01-02"), ("202402", "2024-02-01")):
                for seed, code in enumerate(("600000.SH", "000001.SZ")):
                    path = Path("stk_mins") / code / month / "data.parquet"
                    (raw / path).parent.mkdir(parents=True)
                    minute_frame(code, day, seed).to_parquet(raw / path)
                    rows.append({"instrument": f"{code[-2:]}{code[:6]}", "month": month, "path": path.as_posix(),
                                 "sha256": sha256_file(raw / path)})
            pd.DataFrame(rows).to_parquet(raw / SYNC_INDEX)
            sync = {"status": "complete", "fingerprint": "f", "index_sha256": sha256_file(raw / SYNC_INDEX)}
            (raw / SYNC_MANIFEST).write_text(json.dumps(sync), encoding="utf-8")
            builder = PaperMinuteBuilder(raw, canonical)
            first = builder.build(workers=1)
            self.assertEqual((2, 2, 4), (first["months"], first["built"], first["stock_days"]))
            again = builder.build(workers=1)
            self.assertEqual((0, first["fingerprint"]), (again["built"], again["fingerprint"]))

            dates = pd.DatetimeIndex(["2024-01-02", "2024-01-03", "2024-02-01"])
            panels, hashes = paper_minute_panels(canonical, dates, ["SH600000", "SH600001"])
            self.assertEqual({f"pm_{name}" for name in PAPER_MINUTE_NAMES}, set(panels))
            follow = panels["pm_follow"]
            self.assertTrue(np.isfinite(follow.loc["2024-01-02", "SH600000"]))
            self.assertTrue(np.isnan(follow.loc["2024-01-03", "SH600000"]))
            self.assertTrue(follow["SH600001"].isna().all())
            self.assertIn("paper_minutes", hashes)

            month_file = canonical / "paper_minutes" / "month=202401" / "data.parquet"
            pd.read_parquet(month_file).iloc[:1].to_parquet(month_file)
            with self.assertRaises(DataContractError):
                paper_minute_panels(canonical, dates, ["SH600000"])


if __name__ == "__main__":
    unittest.main()
