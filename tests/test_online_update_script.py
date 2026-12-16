from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "analysis" / "online_update.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("online_update", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _scores() -> pd.DataFrame:
    days = pd.to_datetime(["2020-12-30", "2020-12-31", "2021-01-04"])
    frame = pd.MultiIndex.from_product([days, ["a", "b", "c"]], names=["datetime", "instrument"]).to_frame(index=False)
    frame["label"] = [1.0, 2.0, 3.0, 1.0, 2.0, 3.0, np.nan, np.nan, np.nan]
    frame["up"] = [1.0, 2.0, 3.0, 1.0, 2.0, 3.0, 1.0, 2.0, 3.0]
    frame["mixed"] = [1.0, 2.0, 3.0, 3.0, 2.0, 1.0, 1.0, 2.0, 3.0]
    return frame


class OnlineUpdateScriptTest(unittest.TestCase):
    def test_daily_rank_ic_skips_days_without_labels(self) -> None:
        daily = _load_script().daily_rank_ic(_scores(), ["up", "mixed"])
        self.assertEqual(len(daily), 2)
        np.testing.assert_allclose(daily["up"], [1.0, 1.0])
        np.testing.assert_allclose(daily["mixed"], [1.0, -1.0])

    def test_every_variant_becomes_a_run_that_report_can_read(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "base").mkdir()
            manifest = {"universe": "main", "horizon": "1d", "factor_set": "jq240", "model": "lgb", "windows": [1]}
            (root / "base" / "walk_forward.json").write_text(json.dumps(manifest), encoding="utf-8")
            names = _load_script().write_runs(_scores(), ["up", "mixed"], root / "base")
            self.assertEqual(names, ["base-online-up", "base-online-mixed"])
            saved = pd.read_parquet(root / "base-online-mixed" / "predictions.parquet")
            self.assertEqual(list(saved.columns), ["datetime", "instrument", "score"])
            self.assertEqual(len(saved), 9)  # the newest days have no label yet but are still traded
            written = json.loads((root / "base-online-mixed" / "walk_forward.json").read_text(encoding="utf-8"))
            self.assertEqual((written["universe"], written["horizon"]), ("main", "1d"))
            self.assertEqual(written["online_update"], {"base_run": "base", "variant": "mixed"})
            self.assertNotIn("windows", written)


if __name__ == "__main__":
    unittest.main()
