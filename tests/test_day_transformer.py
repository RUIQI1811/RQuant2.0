import importlib.util
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "analysis" / "day_transformer.py"


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is an optional dependency")
class DayTransformerTests(unittest.TestCase):
    def setUp(self) -> None:
        spec = importlib.util.spec_from_file_location("day_transformer", SCRIPT)
        self.script = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.script)
        self.script.DEVICE, self.script.DAYS = "cpu", 5
        self.days = pd.bdate_range("2020-01-01", periods=60)
        self.stocks = [f"SH60000{i}" for i in range(8)]
        self.keys = pd.DataFrame(
            [(day, stock) for stock in self.stocks for day in self.days[5 if stock == "SH600003" else 0 :]],
            columns=["datetime", "instrument"])

    def bars(self, values: np.ndarray):
        import torch

        market = torch.zeros(len(self.days), self.script.BARS, self.script.MARKET)
        return self.script.Bars(self.keys, torch.from_numpy(values.astype(np.float16)), market)

    def test_a_history_holds_only_the_stocks_own_past(self) -> None:
        import torch

        number = np.arange(len(self.keys), dtype=float)[:, None, None]
        data = self.bars(np.broadcast_to(number, (len(self.keys), self.script.BARS, 6)).copy())
        rows = np.flatnonzero((self.keys["instrument"] == "SH600003") & (self.keys["datetime"] == self.days[7]))
        x, missing = data.history(torch.as_tensor(rows))
        self.assertEqual((~missing[0]).sum().item(), 3)  # listed on day 5, scored on day 7
        self.assertEqual(x[0, -3:, 0, 0].tolist(), [rows[0] - 2, rows[0] - 1, rows[0]])
        self.assertEqual(x[0, :-3].abs().sum().item(), 0)

    def test_it_learns_a_signal_that_needs_an_earlier_day(self) -> None:
        import torch

        rng = np.random.default_rng(0)
        values = rng.normal(size=(len(self.keys), self.script.BARS, 6))
        signal = values[:, :, 0].mean(axis=1) * np.sqrt(self.script.BARS)
        frame = self.keys.assign(position=np.arange(len(self.keys)))
        frame["label"] = pd.Series(signal).groupby(self.keys["instrument"]).shift(1)
        rows = frame.sort_values(["datetime", "instrument"], ignore_index=True)
        data = self.bars(values)
        part = self.script.Part(rows, [str(self.days[0].date()), str(self.days[-1].date())])
        self.script.WARMUP = 20
        threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(1)  # batches of 8 stocks: more threads only wait for each other
        for cross in (False, True):
            net, _, _ = self.script.fit(data, part, {"cross": cross, "lr": 1e-3}, 0, 12)
            found = self.script.rank_ic(self.script.predict(net, data, part), part.label, part.dates)
            self.assertGreater(found, 0.5)


if __name__ == "__main__":
    unittest.main()
