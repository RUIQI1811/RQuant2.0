import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts" / "analysis"


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is an optional dependency")
class PaperModelsTests(unittest.TestCase):
    def setUp(self) -> None:
        import torch

        sys.path.insert(0, str(SCRIPTS))
        self.addCleanup(sys.path.remove, str(SCRIPTS))
        import paper_models

        self.script = paper_models
        device = paper_models.shared.DEVICE
        self.addCleanup(setattr, paper_models.shared, "DEVICE", device)
        paper_models.shared.DEVICE = "cpu"
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        rng = np.random.default_rng(0)
        days, stocks = pd.bdate_range("2020-01-01", periods=40), [f"SH6000{i:02d}" for i in range(40)]
        self.index = pd.MultiIndex.from_product([days, stocks], names=["datetime", "instrument"])
        self.index = self.index[~((self.index.get_level_values(1) == "SH600003")
                                  & (self.index.get_level_values(0) < days[5]))]
        self.x = rng.normal(size=(len(self.index), 6)).astype(np.float32)
        self.rows = self.index.to_frame(index=False).assign(position=np.arange(len(self.index)))
        self.segment = [str(days[0].date()), str(days[-1].date())]
        self.days = days

    def data(self, days: int):
        import torch

        return self.script.Factors(torch.from_numpy(self.x).half(), self.index, torch.zeros(len(self.days), 4), days)

    def test_a_history_holds_only_the_stocks_own_past(self) -> None:
        import torch

        self.x[:, 0] = np.arange(len(self.x)) % 1000
        own = np.flatnonzero(self.index.get_level_values(1) == "SH600003")
        x, _ = self.data(4).history(torch.as_tensor(own[[1]]))  # its second day: the first one fills the gap
        self.assertEqual(x[0, :, 0].tolist(), self.x[own[[0, 0, 0, 1]], 0].tolist())

    def test_the_sequence_models_learn_a_signal_from_an_earlier_day(self) -> None:
        signal = pd.Series(self.x[:, 0], index=self.index).groupby(level="instrument").shift(1)
        part = self.script.Part(self.rows.assign(label=signal.to_numpy()), self.segment)
        data = self.data(4)
        master = self.script.Master
        self.addCleanup(setattr, self.script, "Master", master)
        # The published rate is meant for tens of thousands of steps; without dropout this small case learns faster.
        self.script.Master = lambda *a, **k: master(*a, **k, width=32, dropout=0.0)
        adam = self.script.torch.optim.Adam
        self.addCleanup(setattr, self.script.torch.optim, "Adam", adam)
        self.script.torch.optim.Adam = lambda params, lr: adam(params, lr=5e-3)
        for kind in ("transalpha", "master", "master_solo"):
            net, _, _ = self.script.fit(kind, data, part, 0, 15)
            found = self.script.rank_ic(self.script.predict(net, data, part), part.label, part.dates)
            self.assertGreater(found, 0.5, kind)

    def test_every_family_of_the_ensemble_learns(self) -> None:
        import torch

        self.addCleanup(setattr, self.script.Dee, "DEPTH", self.script.Dee.DEPTH)
        self.script.Dee.DEPTH = 4
        label = self.x.sum(axis=1) / np.sqrt(self.x.shape[1])
        part = self.script.Part(self.rows.assign(label=label), self.segment)
        x = torch.from_numpy(self.x).half()
        net, steps = self.script.fit_dee(x, part, 0, 600, part, batch=256, patience=100)
        self.assertGreater(steps, 0)
        found = self.script.dee_predict(net, x, part.rows).numpy()
        self.assertEqual(found.shape, (len(self.x), 50))
        for first, last in ((0, 20), (20, 35), (35, 50)):
            family = found[:, first:last].mean(axis=1)
            self.assertGreater(self.script.rank_ic(family, part.label, part.dates), 0.7)


if __name__ == "__main__":
    unittest.main()
