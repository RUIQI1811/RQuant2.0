import importlib.util
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "analysis" / "pretrained_scores.py"
CONFIG = {"n_tokens": 4096, "n_special_tokens": 2, "pad_token_id": 0, "eos_token_id": 1, "temperature": 1.0,
          "top_k": 50, "tokenizer_kwargs": {"low_limit": -15.0, "high_limit": 15.0}}


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is an optional dependency")
class PretrainedScoresTests(unittest.TestCase):
    def setUp(self) -> None:
        spec = importlib.util.spec_from_file_location("pretrained_scores", SCRIPT)
        self.script = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.script)

    def test_a_token_reads_back_as_its_value(self) -> None:
        import torch

        context = torch.tensor([[torch.nan, 0.01, -0.02, 0.03]])
        ids, mask, scale, centers = self.script.chronos_tokens(context, CONFIG)
        self.assertEqual(mask.tolist(), [[False, True, True, True, True]])
        self.assertEqual((ids[0, 0].item(), ids[0, -1].item()), (0, 1))
        self.assertAlmostEqual(scale.item(), 0.02, places=6)
        for place in (1, 2, 3):
            logits = torch.zeros(1, 4096)
            logits[0, ids[0, place]] = 100.0
            logits[0, 1] = 200.0  # the end token is never drawn
            value = self.script.expected(logits, centers, CONFIG) * scale
            self.assertAlmostEqual(value.item(), context[0, place].item(), delta=1e-4)

    def test_places_finds_the_row_and_the_stocks_first_bar(self) -> None:
        days = pd.bdate_range("2024-01-01", periods=3)
        bars = pd.DataFrame({"instrument": ["A", "A", "B", "B", "B"], "datetime": [*days[1:], *days]})
        rows = pd.DataFrame({"datetime": [days[0], days[0], days[2]], "instrument": ["A", "B", "B"]})
        place, first = self.script.places(bars, rows)
        self.assertEqual(place.tolist(), [-1, 2, 4])
        self.assertEqual(first[place >= 0].tolist(), [2, 2])
        self.assertTrue(np.all(first[place >= 0] <= place[place >= 0]))


if __name__ == "__main__":
    unittest.main()
