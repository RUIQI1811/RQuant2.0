from __future__ import annotations

import importlib.util
import json
import os
import shutil
import sys
import tempfile
import time
import unittest
import unittest.mock
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "ops" / "job_queue.py"
SPEC = importlib.util.spec_from_file_location("job_queue", SCRIPT)
job_queue = importlib.util.module_from_spec(SPEC)
sys.modules["job_queue"] = job_queue  # dataclasses look their module up
SPEC.loader.exec_module(job_queue)

ENOUGH_GB = 60.0


def attempt(*, started: float = 0.0, ended: float | None = None, code: int | None = None, peak: float = 0.0) -> dict:
    return {"pid": 0, "started": started, "ended": ended, "exit_code": code, "peak_gb": peak}


class JobQueueTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.messages: list[str] = []

    def add(self, name: str, code: str = "pass", *, mem_gb: float = 1.0, gpu: bool = False) -> str:
        return job_queue.add(self.root, name=name, mem_gb=mem_gb, gpu=gpu, argv=[sys.executable, "-c", code],
                             cwd=self.root, env={})

    def past(self, job_id: str, *attempts: dict) -> None:
        for number, value in enumerate(attempts, 1):
            (self.root / job_id / f"attempt-{number:02d}.json").write_text(json.dumps(value), encoding="utf-8")

    def job(self, job_id: str) -> job_queue.Job:
        return job_queue.read_job(self.root / job_id)

    def tick(self, available_gb: float = ENOUGH_GB) -> None:
        job_queue.tick(self.root, self.messages.append, available_gb)

    def uses_memory(self, job_id: str, peak: float = 5.0) -> None:
        """What the supervisor records on Windows; it measures nothing elsewhere."""
        attempts = self.wait(job_id, job_queue.RUNNING).attempts
        self.past(job_id, *attempts[:-1], {**attempts[-1], "peak_gb": peak})

    def wait(self, job_id: str, *states: str) -> job_queue.Job:
        deadline = time.time() + 60
        while (job := self.job(job_id)).state not in states:
            self.assertLess(time.time(), deadline, f"{job_id} stayed {job.state}")
            time.sleep(0.05)
        return job

    def starts(self, available_gb: float = ENOUGH_GB, now: float = 1e12) -> list[str]:
        jobs = job_queue.read_jobs(self.root)
        return [job.spec["name"] for job in job_queue.next_starts(jobs, available_gb, now)]

    def test_a_job_runs_in_its_folder_and_keeps_its_output(self) -> None:
        job_id = self.add("hello", "import os; print('你好', os.getcwd())")
        self.tick()
        job = self.wait(job_id, job_queue.DONE)
        self.assertEqual([0], [entry["exit_code"] for entry in job.attempts])
        log = (self.root / job_id / "log.txt").read_text(encoding="utf-8")
        self.assertIn("你好", log)
        self.assertIn(self.root.name, log)
        self.tick()
        self.assertEqual(1, len(self.job(job_id).attempts))  # a finished job is not run again

    # Break caught: a job that a reboot or crash cut short is lost, or runs twice at the same time.
    def test_a_job_that_was_cut_short_runs_again_and_never_twice_at_once(self) -> None:
        code = (
            "import pathlib, time\n"
            "if pathlib.Path('half').exists(): raise SystemExit(0)\n"
            "pathlib.Path('half').touch(); time.sleep(300)"
        )
        job_id = self.add("train", code)
        self.tick()
        while not (self.root / "half").exists():
            time.sleep(0.05)
        self.assertEqual(job_queue.RUNNING, self.job(job_id).state)
        self.tick()  # a restarted runner sees the job through its lock
        self.assertEqual(1, job_queue.supervise(self.root / job_id))  # and a second supervisor refuses
        self.assertEqual(1, len(self.job(job_id).attempts))

        job_queue.stop(self.job(job_id))
        self.assertEqual([None], [entry["exit_code"] for entry in self.wait(job_id, job_queue.QUEUED).attempts])
        self.tick()
        job = self.wait(job_id, job_queue.DONE)
        self.assertEqual([None, 0], [entry["exit_code"] for entry in job.attempts])

    def test_low_memory_stops_the_newest_job_and_queues_it_again(self) -> None:
        old, new = self.add("old", "import time; time.sleep(300)"), self.add("new", "import time; time.sleep(300)",
                                                                             gpu=True)
        self.tick()
        self.uses_memory(old)
        self.uses_memory(new)
        self.tick(available_gb=job_queue.CRITICAL_GB - 1)
        self.wait(new, job_queue.QUEUED)
        self.assertEqual(job_queue.RUNNING, self.job(old).state)
        self.tick(available_gb=job_queue.RESERVE_GB)  # not enough room to start again
        self.assertEqual(1, len(self.job(new).attempts))
        job_queue.cancel(self.root, old)
        self.tick()
        self.wait(old, job_queue.CANCELLED)
        job_queue.cancel(self.root, new)
        self.tick()
        self.wait(new, job_queue.CANCELLED)

    # Break caught: a waiting script is stopped although that frees nothing, and the job that holds the memory goes on.
    def test_low_memory_leaves_jobs_that_hold_none_alone(self) -> None:
        train = self.add("train", "import time; time.sleep(300)")
        waiter = self.add("waiter", "import time; time.sleep(300)", gpu=True)
        self.tick()
        self.wait(waiter, job_queue.RUNNING)
        self.wait(train, job_queue.RUNNING)
        self.tick(available_gb=job_queue.CRITICAL_GB - 1)
        self.assertEqual([job_queue.RUNNING] * 2, [self.job(job_id).state for job_id in (train, waiter)])
        self.uses_memory(train)
        self.tick(available_gb=job_queue.CRITICAL_GB - 1)
        self.wait(train, job_queue.QUEUED)
        self.assertEqual(job_queue.RUNNING, self.job(waiter).state)
        job_queue.cancel(self.root, waiter)
        self.tick()
        self.wait(waiter, job_queue.CANCELLED)

    # Break caught: a job starts and is stopped again every two minutes while something else holds the memory.
    def test_a_job_stopped_for_memory_waits_and_keeps_its_place(self) -> None:
        first = self.add("first", "import time; time.sleep(300)", gpu=True)
        self.add("second", gpu=True)
        self.tick()
        self.uses_memory(first)
        before = time.time()
        self.tick(available_gb=job_queue.CRITICAL_GB - 1)
        self.wait(first, job_queue.QUEUED)
        self.assertEqual([], self.starts(now=before + job_queue.MEMORY_WAIT_SECONDS - 1))
        self.assertEqual(["first"], self.starts(now=time.time() + job_queue.MEMORY_WAIT_SECONDS))

    def test_a_stop_recorded_without_a_time_does_not_wait(self) -> None:
        job_id = self.add("lgb")  # how the runner recorded stops until 2026-12-28
        self.past(job_id, attempt())
        (self.root / job_id / "stopped-01").touch()
        self.assertEqual(["lgb"], self.starts(now=0))

    def test_a_pause_stops_everything_and_resume_goes_on(self) -> None:
        cpu = self.add("cpu", "import time; time.sleep(300)")
        gpu = self.add("gpu", "import time; time.sleep(300)", gpu=True)
        self.tick()
        self.wait(cpu, job_queue.RUNNING)
        self.wait(gpu, job_queue.RUNNING)

        self.assertEqual(0, job_queue.main(["--queue", str(self.root), "pause"]))
        self.tick()
        self.wait(cpu, job_queue.QUEUED)
        self.wait(gpu, job_queue.QUEUED)
        self.tick()
        self.assertEqual([1, 1], [len(self.job(job_id).attempts) for job_id in (cpu, gpu)])
        self.assertIn("PAUSED", job_queue.status(self.root))

        self.assertEqual(0, job_queue.main(["--queue", str(self.root), "resume"]))
        self.tick()
        self.assertEqual(2, len(self.wait(cpu, job_queue.RUNNING).attempts))
        self.assertNotIn("PAUSED", job_queue.status(self.root))
        for job_id in (cpu, gpu):
            job_queue.cancel(self.root, job_id)
        self.tick()
        self.wait(cpu, job_queue.CANCELLED)
        self.wait(gpu, job_queue.CANCELLED)

    def test_stops_by_the_runner_never_use_up_a_jobs_interruptions(self) -> None:
        job_id = self.add("long", "import time; time.sleep(300)")
        self.past(job_id, *[attempt()] * (job_queue.MAX_INTERRUPTIONS - 1))
        for _ in range(2):
            self.tick()
            self.uses_memory(job_id)
            with unittest.mock.patch.object(job_queue, "MEMORY_WAIT_SECONDS", 0):
                self.tick(available_gb=job_queue.CRITICAL_GB - 1)
            self.wait(job_id, job_queue.QUEUED)

    def test_one_job_per_lane_oldest_first_and_only_when_it_fits(self) -> None:
        self.add("lgb-1", mem_gb=20)
        self.add("lgb-2", mem_gb=1)
        self.add("gru", mem_gb=20, gpu=True)
        self.assertEqual(["lgb-1", "gru"], self.starts(48))
        self.assertEqual(["lgb-1"], self.starts(47))
        self.assertEqual([], self.starts(27))  # lgb-2 would fit, but does not jump the queue

    def test_jobs_added_in_quick_succession_keep_their_order(self) -> None:
        added = [self.add(f"job-{number}") for number in range(30)]
        self.assertEqual(added, [job.id for job in job_queue.read_jobs(self.root)])

    def test_jobs_with_the_older_id_format_come_first_within_the_same_second(self) -> None:
        new = self.add("new")
        old = f"{new[:15]}-ffff-old"  # until 2026-12-27 ids had no fraction of a second
        shutil.copytree(self.root / new, self.root / old)
        self.assertEqual([old, new], [job.id for job in job_queue.read_jobs(self.root)])

    def test_a_running_job_keeps_the_memory_it_has_not_used_yet(self) -> None:
        running = self.add("lgb", mem_gb=20)
        self.add("gru", mem_gb=20, gpu=True)
        held = job_queue.lock(self.root / running / "lock")
        self.addCleanup(held.close)
        self.past(running, attempt(peak=5))
        self.assertEqual([], self.starts(42))
        self.assertEqual(["gru"], self.starts(43))
        self.past(running, attempt(peak=25))
        self.assertEqual(["gru"], self.starts(28))

    def test_what_an_earlier_attempt_used_counts_when_it_was_more_than_declared(self) -> None:
        job_id = self.add("lgb", mem_gb=5)
        self.past(job_id, attempt(peak=30))
        self.assertEqual([], self.starts(37))
        self.assertEqual(["lgb"], self.starts(38))

    def test_failures_wait_and_stop_after_three_interruptions_after_ten(self) -> None:
        job_id = self.add("lgb")
        failure = attempt(ended=1000.0, code=1)
        self.past(job_id, failure)
        self.assertEqual([], self.starts(now=1000.0 + job_queue.RETRY_SECONDS - 1))
        self.assertEqual(["lgb"], self.starts(now=1000.0 + job_queue.RETRY_SECONDS))
        self.past(job_id, failure, attempt(), failure)
        self.assertEqual(job_queue.QUEUED, self.job(job_id).state)
        self.past(job_id, failure, attempt(), failure, failure)
        self.assertEqual(job_queue.FAILED, self.job(job_id).state)

        other = self.add("gru")
        self.past(other, *[attempt()] * 9)
        self.assertEqual(job_queue.QUEUED, self.job(other).state)
        self.past(other, *[attempt()] * 10)
        self.assertEqual(job_queue.FAILED, self.job(other).state)

    def test_a_command_that_cannot_start_is_a_failure_with_a_reason(self) -> None:
        job_id = self.add("gone")
        spec = json.loads((self.root / job_id / "job.json").read_text(encoding="utf-8"))
        (self.root / job_id / "job.json").write_text(json.dumps({**spec, "cwd": str(self.root / "deleted")}),
                                                     encoding="utf-8")
        self.tick()
        deadline = time.time() + 60
        while not (attempts := self.job(job_id).attempts) or attempts[-1]["ended"] is None:
            self.assertLess(time.time(), deadline)
            time.sleep(0.05)
        self.assertEqual(-1, attempts[-1]["exit_code"])
        self.assertIn("Error", (self.root / job_id / "log.txt").read_text(encoding="utf-8"))

    # Break caught: the cleaner deletes what a running backtest still needs, or never frees the disk.
    def test_only_old_temporary_files_are_deleted(self) -> None:
        now = time.time()
        for name, days in (("old", job_queue.TEMP_DAYS + 1), ("new", job_queue.TEMP_DAYS - 1)):
            (self.root / name).mkdir()
            (self.root / name / "pred.pkl").touch()
            (self.root / f"{name}.csv").touch()
            for path in (self.root / name, self.root / f"{name}.csv"):
                os.utime(path, (now - days * 86400,) * 2)
        self.assertEqual(2, job_queue.clean_temp(self.root, now))
        self.assertEqual(["new", "new.csv"], sorted(path.name for path in self.root.iterdir()))
        self.assertEqual(0, job_queue.clean_temp(self.root / "missing", now))

    def test_only_the_environment_paths_are_saved(self) -> None:
        saved = [name for name in ("PATH", "PYTHONPATH", "CONDA_PREFIX", "TUSHARE_TOKEN", "PATHEXT", "API_KEY")
                 if job_queue.SAVED_ENV.fullmatch(name)]
        self.assertEqual(["PATH", "PYTHONPATH", "CONDA_PREFIX"], saved)

    @unittest.skipUnless(sys.platform == "win32", "Windows job objects")
    def test_windows_measures_peak_memory_and_leaves_no_orphans(self) -> None:
        job_id = self.add("big", "import time; block = b'x' * 700_000_000; time.sleep(1)")
        self.tick()
        job = self.wait(job_id, job_queue.DONE)
        self.assertGreater(job.attempts[0]["peak_gb"], 0.65)
        self.assertLess(job.attempts[0]["peak_gb"], 1.5)

        # Killing only the supervisor must end the command too, or the retry would run next to it.
        code = ("import pathlib, time\n"
                "while True: pathlib.Path('beat').write_text(str(time.time())); time.sleep(0.1)")
        job_id = self.add("orphan", code)
        self.tick()
        while not (self.root / "beat").exists():
            time.sleep(0.05)
        import signal

        os.kill(self.job(job_id).attempts[-1]["pid"], signal.SIGTERM)  # TerminateProcess on Windows
        self.wait(job_id, job_queue.QUEUED)
        time.sleep(1)
        before = (self.root / "beat").read_text()
        time.sleep(1)
        self.assertEqual(before, (self.root / "beat").read_text())


if __name__ == "__main__":
    unittest.main()
