"""Run long training jobs one after another, without the Claude app, and start them again when they are cut short.

    python scripts/ops/job_queue.py add --name jq240-seed43 --mem-gb 20 [--gpu] -- python -m rquant ... --resume
    python scripts/ops/job_queue.py status
    python scripts/ops/job_queue.py cancel <id>
    python scripts/ops/job_queue.py pause | resume

``run`` is the runner. Windows Task Scheduler keeps exactly one alive (``install_windows.ps1``), so jobs do not belong
to the Claude session that added them. See docs/job-queue.md.

One directory per job in ``runs/_queue/``, and one writer per file:

- ``job.json``        what to run, written once by ``add``;
- ``cancel``          written by ``cancel``;
- ``lock``            held by the job's supervisor process for as long as the job lives, whoever started it;
- ``attempt-NN.json`` written by the supervisor: start time and peak memory, then the exit code. An attempt that has no
  exit code while the lock is free was cut short (reboot, crash, or stopped by the runner);
- ``stopped-NN``      written by the runner before it stops attempt NN for a pause or to free memory: the time from
  which the job may start again. That is not the job's fault, so it does not count as an interruption;
- ``log.txt``         the command's output, all attempts.

While ``runs/_queue/paused`` exists nothing runs.

A job's state is always read from these files, so a runner that restarts picks up where the last one stopped.
A job must be safe to run again from the start: it should skip what it has already finished. Standard library only.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

WINDOWS = sys.platform == "win32"
GB = 1024**3

RESERVE_GB = 8.0  # left free for the desktop, Claude and PTrade when a job starts
CRITICAL_GB = 4.0  # below this the newest running job that holds memory is stopped and queued again
WORTH_STOPPING_GB = 1.0  # stopping a job that holds less than this does not help
MAX_FAILURES = 3  # attempts that ended with a non-zero exit code
MAX_INTERRUPTIONS = 10  # attempts that were cut short by something other than the runner
RETRY_SECONDS = 300  # wait after a failed attempt
MEMORY_WAIT_SECONDS = 900  # wait after a job was stopped to free memory
TICK_SECONDS = 5
APP_CHECK_SECONDS = 300
CLEAN_SECONDS = 24 * 3600  # how often the temporary folders of backtests and tests are cleared
TEMP_DAYS = 3  # what is older than this in them is deleted

# The activated environment of the shell that adds a job. Nothing else is saved: other variables may hold tokens, and
# the job gets those from the user's own environment.
SAVED_ENV = re.compile(r"PATH|PYTHONPATH|PYTHONUTF8|VIRTUAL_ENV|CONDA_(PREFIX|DEFAULT_ENV|SHLVL)", re.IGNORECASE)

LOG_ENV = {"PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"}

QUEUED, RUNNING, DONE, FAILED, CANCELLED = "queued", "running", "done", "failed", "cancelled"


def queue_root() -> Path:
    """``runs/_queue`` of the main checkout, also when this file is run from a worktree."""
    root = Path(__file__).resolve().parents[2]
    if root.parent.name == "worktrees" and root.parent.parent.name == ".claude":
        root = root.parents[2]
    return root / "runs" / "_queue"


# --------------------------------------------------------------------------------------------------------------- files
def write_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    for remaining in range(20, -1, -1):
        try:
            os.replace(temporary, path)
            return
        except PermissionError:  # Windows refuses while another process is reading the file
            if not remaining:
                raise
            time.sleep(0.05)


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def lock(path: Path) -> Any:
    """An open handle that holds ``path`` until it is closed or the process ends, or None when it is already held."""
    handle = path.open("a+b")
    try:
        if WINDOWS:
            import msvcrt

            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.close()
        return None
    return handle


def is_locked(path: Path) -> bool:
    if not path.exists():
        return False
    handle = lock(path)
    if handle is None:
        return True
    handle.close()
    return False


@dataclass(frozen=True)
class Job:
    directory: Path
    spec: dict[str, Any]
    attempts: list[dict[str, Any]]
    state: str
    ready_at: float  # a queued job may not start before this

    @property
    def id(self) -> str:
        return self.directory.name

    @property
    def lane(self) -> str:
        return "gpu" if self.spec["gpu"] else "cpu"

    @property
    def peak_gb(self) -> float:
        return max((attempt["peak_gb"] for attempt in self.attempts), default=0.0)

    @property
    def need_gb(self) -> float:
        """What to reserve: the declared memory, or what an earlier attempt really used if that was more."""
        return max(self.spec["mem_gb"], self.peak_gb)


def read_job(directory: Path) -> Job:
    # The lock is read first: a job that finishes in between is then seen as running, never as cut short.
    locked = is_locked(directory / "lock")
    attempts = [read_json(path) for path in sorted(directory.glob("attempt-*.json"))]
    codes = [attempt["exit_code"] for attempt in attempts]
    interruptions = sum(code is None and not (directory / f"stopped-{number:02d}").exists()
                        for number, code in enumerate(codes, 1))
    ready_at = 0.0
    if locked:
        state = RUNNING
    elif codes and codes[-1] == 0:
        state = DONE
    elif (directory / "cancel").exists():
        state = CANCELLED
    elif interruptions >= MAX_INTERRUPTIONS or len(codes) - codes.count(None) >= MAX_FAILURES:
        state = FAILED
    else:
        state = QUEUED
        if codes and codes[-1] is not None:
            ready_at = attempts[-1]["ended"] + RETRY_SECONDS
        elif codes and (stopped := directory / f"stopped-{len(codes):02d}").exists():
            ready_at = float(stopped.read_text(encoding="utf-8") or 0)  # empty until 2026-12-28
    return Job(directory, read_json(directory / "job.json"), attempts, state, ready_at)


def read_jobs(root: Path) -> list[Job]:
    """Every job, oldest first (ids start with the time they were added)."""
    return [read_job(path.parent) for path in sorted(root.glob("*/job.json"))]


# ----------------------------------------------------------------------------------------------------------- decisions
def next_starts(jobs: list[Job], available_gb: float, now: float) -> list[Job]:
    """The queued jobs to start now: the oldest ready one of each free lane, if it fits in memory.

    There is one lane for GPU jobs and one for the rest, so two big jobs of a kind never run together. A running job may
    still grow to what it needs; that part of ``available_gb`` is already spoken for. A job that waits after it was
    stopped to free memory keeps its lane, or the next one would take its place and run into the same shortage.
    """
    running = [job for job in jobs if job.state == RUNNING]
    free = available_gb - sum(max(0.0, job.need_gb - job.attempts[-1]["peak_gb"]) for job in running if job.attempts)
    busy = {job.lane for job in running}
    starts = []
    for job in jobs:
        if job.state != QUEUED or job.lane in busy:
            continue
        waiting = job.ready_at > now
        if waiting and job.attempts[-1]["exit_code"] is not None:
            continue
        busy.add(job.lane)
        if not waiting and job.need_gb + RESERVE_GB <= free:
            starts.append(job)
            free -= job.need_gb
    return starts


def job_to_stop(jobs: list[Job], available_gb: float) -> Job | None:
    """The newest running job that holds memory when it is nearly gone, so that Windows does not kill something else."""
    running = [job for job in jobs
               if job.state == RUNNING and job.attempts and job.attempts[-1]["peak_gb"] >= WORTH_STOPPING_GB]
    if available_gb >= CRITICAL_GB or not running:
        return None
    return max(running, key=lambda job: job.attempts[-1]["started"])


# ----------------------------------------------------------------------------------------------------- operating system
def available_memory_gb() -> float:
    """Memory a new process can still get: free RAM, or on Windows the free commit charge (RAM + page file) if less."""
    if not WINDOWS:
        return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / GB

    class MemoryStatus(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
            (name, ctypes.c_ulonglong)
            for name in ("total_ram", "free_ram", "total_commit", "free_commit", "total_virtual", "free_virtual", "ext")
        ]

    status = MemoryStatus(length=ctypes.sizeof(MemoryStatus))
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        raise ctypes.WinError()
    return min(status.free_ram, status.free_commit) / GB


class ProcessTree:
    """Puts this process and everything it starts into one Windows job object.

    All of them end when this process ends, however it ends, so a dead supervisor never leaves its command running next
    to the retry. Elsewhere (tests) the process group does the same for ``stop``.
    """

    def __init__(self) -> None:
        if not WINDOWS:
            return
        from ctypes import wintypes

        class Limits(ctypes.Structure):  # JOBOBJECT_EXTENDED_LIMIT_INFORMATION
            _fields_ = [
                ("process_time", ctypes.c_int64), ("job_time", ctypes.c_int64), ("flags", wintypes.DWORD),
                ("min_working_set", ctypes.c_size_t), ("max_working_set", ctypes.c_size_t),
                ("active_processes", wintypes.DWORD), ("affinity", ctypes.c_size_t),
                ("priority", wintypes.DWORD), ("scheduling", wintypes.DWORD), ("io", ctypes.c_ulonglong * 6),
                ("process_memory", ctypes.c_size_t), ("job_memory", ctypes.c_size_t),
                ("peak_process_memory", ctypes.c_size_t), ("peak_job_memory", ctypes.c_size_t),
            ]

        self.limits = Limits
        self.kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        self.kernel.CreateJobObjectW.restype = wintypes.HANDLE
        self.kernel.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        self.kernel.GetCurrentProcess.restype = wintypes.HANDLE
        self.kernel.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        self.kernel.SetInformationJobObject.argtypes = [
            wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD,
        ]
        self.kernel.QueryInformationJobObject.argtypes = [
            wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD, ctypes.c_void_p,
        ]
        self.handle = self.kernel.CreateJobObjectW(None, None)
        limits = Limits(flags=0x2000)  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        self._check(self.handle)
        self._check(self.kernel.SetInformationJobObject(self.handle, 9, ctypes.byref(limits), ctypes.sizeof(limits)))
        self._check(self.kernel.AssignProcessToJobObject(self.handle, self.kernel.GetCurrentProcess()))

    @staticmethod
    def _check(ok: Any) -> None:
        if not ok:
            raise ctypes.WinError(ctypes.get_last_error())

    def peak_gb(self) -> float:
        """The most memory (commit charge) all processes held at once; 0 where it is not measured."""
        if not WINDOWS:
            return 0.0
        limits = self.limits()
        self._check(
            self.kernel.QueryInformationJobObject(self.handle, 9, ctypes.byref(limits), ctypes.sizeof(limits), None)
        )
        return round(limits.peak_job_memory / GB, 2)


def start_supervisor(directory: Path) -> None:
    command = [sys.executable, str(Path(__file__).resolve()), "_supervise", str(directory)]
    quiet = {"stdin": subprocess.DEVNULL, "stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL}
    if not WINDOWS:
        subprocess.Popen(command, start_new_session=True, **quiet)
        return
    flags = subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP
    try:  # outside Task Scheduler's own job object, so that restarting the runner leaves the job alone
        subprocess.Popen(command, creationflags=flags | subprocess.CREATE_BREAKAWAY_FROM_JOB, **quiet)
    except PermissionError:
        subprocess.Popen(command, creationflags=flags, **quiet)


def requeue(job: Job, wait_seconds: float = 0) -> None:
    """Stop a job that did nothing wrong: it goes back to its place in the queue."""
    ready_at = str(time.time() + wait_seconds)
    (job.directory / f"stopped-{len(job.attempts):02d}").write_text(ready_at, encoding="utf-8")
    stop(job)


def stop(job: Job) -> None:
    pid = job.attempts[-1]["pid"]
    if WINDOWS:
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(pid)], capture_output=True, check=False,
                       creationflags=subprocess.CREATE_NO_WINDOW)
    else:
        os.killpg(pid, signal.SIGKILL)


# The desktop app, not the Claude Code CLI, whose process is also called claude. Start menu ids work for both the MSIX
# and the older per-user install.
OPEN_CLAUDE = r"""
$running = Get-Process claude -ErrorAction SilentlyContinue |
    Where-Object { $_.Path -like '*\WindowsApps\Claude_*' -or $_.Path -like '*\AnthropicClaude\*' }
if ($running) { exit 0 }
$app = Get-StartApps | Where-Object Name -eq 'Claude' | Select-Object -First 1
if (-not $app) { Write-Output 'Claude is not in the Start menu'; exit 1 }
Start-Process "shell:AppsFolder\$($app.AppID)"
Write-Output "opened $($app.AppID)"
"""


def open_claude_app() -> str:
    """Open the Claude desktop app if it is not running; what was done, empty when it was open already."""
    result = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", OPEN_CLAUDE],
                            capture_output=True, text=True, errors="replace", timeout=120, check=False,
                            creationflags=subprocess.CREATE_NO_WINDOW)
    return (result.stdout + result.stderr).strip()


def clean_temp(directory: Path, now: float) -> int:
    """Delete what has been in ``directory`` for more than TEMP_DAYS; how many entries are gone."""
    gone = 0
    for path in list(directory.iterdir()) if directory.is_dir() else []:
        if now - path.lstat().st_mtime < TEMP_DAYS * 24 * 3600:
            continue
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path, ignore_errors=True)  # a file still in use stays until the next day
        else:
            path.unlink(missing_ok=True)
        gone += not path.exists()
    return gone


# ----------------------------------------------------------------------------------------------------------- processes
def supervise(directory: Path) -> int:
    """Run the job's command once, as the only process that may (the lock), and record how it went."""
    held = lock(directory / "lock")
    if held is None:
        return 1
    spec = read_json(directory / "job.json")
    number = len(list(directory.glob("attempt-*.json"))) + 1
    path = directory / f"attempt-{number:02d}.json"
    attempt: dict[str, Any] = {
        "pid": os.getpid(), "started": time.time(), "ended": None, "exit_code": None, "peak_gb": 0.0,
    }
    write_json(path, attempt)
    with (directory / "log.txt").open("ab") as log:
        def note(text: str) -> None:
            log.write(f"\n[job_queue {time.strftime('%Y-%m-%d %H:%M:%S')}] {text}\n".encode())
            log.flush()

        note(f"attempt {number}: {subprocess.list2cmdline(spec['argv'])}")
        try:
            tree = ProcessTree()
            process = subprocess.Popen(
                spec["argv"], cwd=spec["cwd"], env={**os.environ, **LOG_ENV, **spec["env"]},
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW if WINDOWS else 0,
            )
            while True:
                try:
                    attempt["exit_code"] = process.wait(timeout=TICK_SECONDS)
                    break
                except subprocess.TimeoutExpired:
                    peak = tree.peak_gb()
                    if peak > attempt["peak_gb"] + 0.1:
                        attempt["peak_gb"] = peak
                        write_json(path, attempt)
            attempt["peak_gb"] = tree.peak_gb()
        except OSError as error:  # the command or its folder does not exist
            note(f"{type(error).__name__}: {error}")
            attempt["exit_code"] = -1
        attempt["ended"] = time.time()
        write_json(path, attempt)
        note(f"attempt {number} ended with exit code {attempt['exit_code']}, peak memory {attempt['peak_gb']} GB")
    return 0


def tick(root: Path, log: Any, available_gb: float) -> None:
    """One look at the queue: stop what must stop, else start what can start."""
    jobs = read_jobs(root)
    for job in jobs:
        if job.state == RUNNING and job.attempts and (job.directory / "cancel").exists():
            log(f"stop {job.id}: cancelled")
            stop(job)
    if (root / "paused").exists():
        for job in jobs:
            if job.state == RUNNING and job.attempts:
                log(f"stop {job.id}: the queue is paused")
                requeue(job)
        return
    if (job := job_to_stop(jobs, available_gb)) is not None:
        log(f"stop {job.id}: only {available_gb:.1f} GB left; it waits {MEMORY_WAIT_SECONDS // 60} minutes")
        requeue(job, MEMORY_WAIT_SECONDS)
        return
    for job in next_starts(jobs, available_gb, time.time()):
        log(f"start {job.id}: needs {job.need_gb:g} GB, {available_gb:.1f} GB available")
        start_supervisor(job.directory)
        deadline = time.time() + 60
        while len(list(job.directory.glob("attempt-*.json"))) == len(job.attempts) and time.time() < deadline:
            time.sleep(0.1)


def run(root: Path) -> int:
    root.mkdir(parents=True, exist_ok=True)
    held = lock(root / "runner.lock")
    if held is None:
        return 0

    def log(message: str) -> None:
        with (root / "runner.log").open("a", encoding="utf-8") as handle:
            handle.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}\n")

    log(f"runner started, pid {os.getpid()}")
    app_checked = cleaned = 0.0
    while True:
        try:
            tick(root, log, available_memory_gb())
            if time.time() - cleaned > CLEAN_SECONDS:
                cleaned = time.time()
                # What backtests (rquant.io.mlflow_copies_in_runs) and tests (tests/conftest.py) leave behind.
                for directory in (root.parent / "_tmp", Path(tempfile.gettempdir()) / "rquant-tests"):
                    if gone := clean_temp(directory, cleaned):
                        log(f"deleted {gone} old entries from {directory}")
            if WINDOWS and time.time() - app_checked > APP_CHECK_SECONDS:
                app_checked = time.time()
                if not (root / "claude-app-off").exists() and (done := open_claude_app()):
                    log(f"Claude app: {done}")
        except Exception as error:  # one unreadable job or a failed check must not end the runner
            log(f"{type(error).__name__}: {error}")
            time.sleep(60)
        time.sleep(TICK_SECONDS)


# ------------------------------------------------------------------------------------------------------------ commands
def add(root: Path, *, name: str, mem_gb: float, gpu: bool, argv: list[str], cwd: Path, env: dict[str, str]) -> str:
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", name):
        raise SystemExit("--name may only hold letters, digits, '.', '_' and '-'")
    program = shutil.which(argv[0], path=env.get("PATH"))
    if program is None:
        raise SystemExit(f"Command not found: {argv[0]}")
    added = datetime.now(UTC)
    # Older ids stop at the second ("-" sorts before "."), so they still come before new ones of the same second.
    job_id = f"{added:%Y%m%dT%H%M%S.%f}-{uuid.uuid4().hex[:4]}-{name}"
    directory = root / job_id
    directory.mkdir(parents=True)
    write_json(directory / "job.json", {
        "name": name, "mem_gb": mem_gb, "gpu": gpu, "argv": [os.path.abspath(program), *argv[1:]],
        "cwd": str(cwd.resolve()), "env": env,
    })
    while datetime.now(UTC) == added:  # the Windows clock may stand still for 16 ms: the next id has to be later
        time.sleep(0.001)
    return job_id


def cancel(root: Path, job_id: str) -> None:
    if not (root / job_id / "job.json").exists():
        raise SystemExit(f"No job {job_id}")
    (root / job_id / "cancel").touch()


def status(root: Path) -> str:
    lines = [] if is_locked(root / "runner.lock") else ["The runner is NOT running (scripts/ops/install_windows.ps1)"]
    if (root / "paused").exists():
        lines.append("PAUSED: nothing runs until 'resume'")
    lines.append(f"{available_memory_gb():.1f} GB available")
    for job in read_jobs(root):
        line = f"{job.state:<9} {job.id}  {job.lane}, needs {job.need_gb:g} GB, peak {job.peak_gb:g} GB"
        if job.attempts:
            last = job.attempts[-1]
            hours = ((last["ended"] or time.time()) - last["started"]) / 3600
            line += f", attempt {len(job.attempts)}"
            if job.state == RUNNING or last["ended"]:
                line += f", {hours:.1f} h"
            if last["exit_code"]:
                line += f", exit code {last['exit_code']}"
        lines.append(line)
    return "\n".join(lines)


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--queue", type=Path, default=queue_root(), help="Queue directory (default: %(default)s)")
    commands = parser.add_subparsers(dest="action", required=True)
    adding = commands.add_parser("add", help="Queue a command")
    adding.add_argument("--name", required=True)
    adding.add_argument("--mem-gb", type=float, required=True, help="Peak memory it needs")
    adding.add_argument("--gpu", action="store_true", help="It uses the GPU")
    adding.add_argument("--cwd", type=Path, default=Path.cwd())
    adding.add_argument("command", nargs=argparse.REMAINDER, help="-- program and its arguments")
    commands.add_parser("status", help="List the jobs")
    commands.add_parser("cancel", help="Stop a job, or drop it from the queue").add_argument("id")
    commands.add_parser("pause", help="Stop the running jobs and start none; the queue keeps its order")
    commands.add_parser("resume", help="Go on after a pause")
    commands.add_parser("run", help="The runner; Task Scheduler starts it")
    commands.add_parser("_supervise").add_argument("directory", type=Path)
    args = parser.parse_args(arguments)
    if args.action == "add":
        argv = args.command[1:] if args.command[:1] == ["--"] else args.command
        if not argv:
            parser.error("add needs a command after --")
        env = {name: value for name, value in os.environ.items() if SAVED_ENV.fullmatch(name)}
        print(add(args.queue, name=args.name, mem_gb=args.mem_gb, gpu=args.gpu, argv=argv, cwd=args.cwd, env=env))
    elif args.action == "status":
        print(status(args.queue))
    elif args.action == "cancel":
        cancel(args.queue, args.id)
    elif args.action == "pause":
        args.queue.mkdir(parents=True, exist_ok=True)
        (args.queue / "paused").touch()
    elif args.action == "resume":
        (args.queue / "paused").unlink(missing_ok=True)
    elif args.action == "run":
        return run(args.queue)
    else:
        return supervise(args.directory)
    return 0


if __name__ == "__main__":
    sys.exit(main())
