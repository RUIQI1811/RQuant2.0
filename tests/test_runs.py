from __future__ import annotations

import json
import tempfile
import unittest
from datetime import date
from pathlib import Path

from rquant.runs import RunContext


class RunManifestTests(unittest.TestCase):
    def test_success_and_failure_are_auditable(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            successful = RunContext(temporary, ["rquant", "doctor"], {"seed": 42})
            successful.add_input("data", "fingerprint")
            successful.add_output("rows", 3)
            successful.complete()
            with successful.manifest_path.open("r", encoding="utf-8") as handle:
                manifest = json.load(handle)
            self.assertEqual("complete", manifest["status"])
            self.assertIn("started", successful.log_path.read_text(encoding="utf-8"))
            self.assertIn("completed", successful.log_path.read_text(encoding="utf-8"))

            failed = RunContext(Path(temporary), ["rquant", "data", "sync"], {})
            failed.fail(ValueError("fixture"))
            with failed.manifest_path.open("r", encoding="utf-8") as handle:
                failed_manifest = json.load(handle)
            self.assertEqual("failed", failed_manifest["status"])
            self.assertIn("ValueError: fixture", failed_manifest["error"])

    def test_yaml_dates_are_serialized_and_fingerprinted(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            config = {"data": {"formal_start": date(2010, 1, 1)}}
            run = RunContext(temporary, ["rquant", "data", "sync"], config)
            run.complete()
            with run.manifest_path.open("r", encoding="utf-8") as handle:
                manifest = json.load(handle)
            self.assertEqual("2010-01-01", manifest["config"]["data"]["formal_start"])
            self.assertEqual(64, len(manifest["config_fingerprint"]))

    # Break caught: resuming into a run of other data, or into one that is complete, or losing its identity.
    def test_an_interrupted_run_is_continued_only_by_the_same_command_config_and_inputs(self) -> None:
        def start(command: str = "walk", config: int = 1, data: str = "a") -> RunContext:
            run = RunContext(temporary, ["rquant", command], {"seed": config})
            run.add_input("data", data)
            return run

        with tempfile.TemporaryDirectory() as temporary:
            cut = start()
            self.assertFalse(start().continue_interrupted())  # nothing finished in it yet
            (cut.directory / "year=2015").mkdir()
            (cut.directory / "year=2015" / "window.json").write_text("{}", encoding="utf-8")
            for other in (start(command="report"), start(config=2), start(data="b")):
                self.assertFalse(other.continue_interrupted())
                self.assertTrue(other.directory.is_dir())

            again = start()
            dropped = again.directory
            self.assertTrue(again.continue_interrupted())
            self.assertFalse(dropped.exists())
            self.assertEqual((cut.run_id, cut.directory), (again.run_id, again.directory))
            again.complete()
            self.assertEqual("complete", json.loads(cut.manifest_path.read_text(encoding="utf-8"))["status"])
            self.assertFalse(start().continue_interrupted())


if __name__ == "__main__":
    unittest.main()
