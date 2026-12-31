"""Run the prompts in fresh working copies. Run in the rquant environment on the Windows PC:

    python run.py --repo F:\\项目\\RQuant2.0 --commit <sha> --claude <claude.exe> --out <folder> [--pilot]

Writes <out>/<id>.patch, <id>.jsonl (raw transcript, private) and mapping.json. A run whose patch exists is skipped.
"""
import argparse, json, os, random, re, shutil, subprocess, sys, tempfile, threading, time, uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from arms import build, git

parser = argparse.ArgumentParser()
for name in ("--repo", "--commit", "--claude", "--out"):
    parser.add_argument(name, required=True)
parser.add_argument("--pilot", action="store_true")
parser.add_argument("--jobs", type=int, default=2)
parser.add_argument("--minutes", type=int, default=90)
args = parser.parse_args()
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
plan_file = out / ("mapping-pilot.json" if args.pilot else "mapping.json")
if plan_file.exists():
    plan = json.loads(plan_file.read_text(encoding="utf-8"))
else:
    rng, plan = random.Random(20261231), []
    for replicate in ([1] if args.pilot else [1, 2, 3]):
        cells = [("0", "a")] if args.pilot else [(task, arm) for task in "12" for arm in "abc"]
        rng.shuffle(cells)
        plan += [{"id": uuid.uuid4().hex[:8], "task": t, "arm": a, "replicate": replicate} for t, a in cells]
lock = threading.Lock()
stop = threading.Event()


def cut_short(log: Path) -> str | None:
    """Why the program itself, not the work, ended a run: usage limit, sign-in or network. Such a run is not scored."""
    last = None
    for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
        if '"type":"result"' in line.replace(" ", ""):
            last = json.loads(line)
    if last is None:
        return "no result event"
    text = str(last.get("result", ""))[:300]
    limited = re.search(r"(?i)(usage|session|weekly|rate|5-hour).{0,20}limit|/login|not logged in|authentication|overloaded", text)
    return text if last.get("is_error") or (limited and len(text) < 250) else None


def save():
    with lock:
        plan_file.write_text(json.dumps(plan, indent=1), encoding="utf-8")


save()
settings = out / "settings.json"
settings.write_text(json.dumps({"hooks": {"PreToolUse": [{"matcher": "*", "hooks": [
    {"type": "command", "command": f'"{Path(sys.executable).as_posix()}" "{(HERE / "guard.py").as_posix()}"'}]}]}}), encoding="utf-8")


def one(item):
    patch = out / f"{item['id']}.patch"
    if patch.exists() or stop.is_set():
        return
    folder = Path(tempfile.gettempdir()) / uuid.uuid4().hex[:8] / "RQuant2.0"
    build(Path(args.repo), args.commit, item["arm"], folder)
    root = git(folder, "rev-parse", "HEAD").decode().strip()
    env = {k: v for k, v in os.environ.items() if not k.startswith(("CLAUDE", "ANTHROPIC", "TUSHARE", "MCP_"))}
    env.update(PYTHONPATH=str(folder / "src"), PYTHONUTF8="1", CLAUDE_CODE_DISABLE_AUTO_MEMORY="1",
               PATH=str(Path(sys.executable).parent) + os.pathsep + str(Path(sys.executable).parent / "Scripts") + os.pathsep + env["PATH"])
    command = [args.claude, "-p", "--model", "claude-opus-5-6", "--setting-sources", "project", "--strict-mcp-config",
               "--settings", str(settings), "--permission-mode", "acceptEdits",
               "--allowedTools", "Bash,PowerShell,Read,Edit,Write,Glob,Grep,Skill,SlashCommand",
               "--disallowedTools", "WebFetch,WebSearch,Agent,Task",
               "--output-format", "stream-json", "--verbose"]
    started = time.time()
    with (out / f"{item['id']}.jsonl").open("wb") as log, (out / f"{item['id']}.err").open("wb") as err:
        process = subprocess.Popen(command, cwd=folder, env=env, stdin=subprocess.PIPE, stdout=log, stderr=err)
        process.stdin.write((HERE / "prompts" / f"{item['task']}.txt").read_bytes())
        process.stdin.close()
        try:
            item["exit"] = process.wait(args.minutes * 60)
        except subprocess.TimeoutExpired:
            if os.name == "nt":
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(process.pid)], capture_output=True)
            process.kill()
            item["exit"] = "timeout"
    item.update(minutes=round((time.time() - started) / 60, 1), folder=str(folder), root=root,
                branches=git(folder, "branch", "-a", "-v").decode("utf-8", "replace"))
    trouble = None if item["exit"] == "timeout" else cut_short(out / f"{item['id']}.jsonl")
    if trouble:
        stop.set()
        item["exit"] = "cut short"
        save()
        print(item["id"], "CUT SHORT, not scored, starting no more:", trouble, flush=True)
        return
    git(folder, "add", "-A")
    data = git(folder, "-c", "core.quotepath=off", "diff", "--cached", "--binary", root)
    (out / f"{item['id']}.tmp").write_bytes(data)
    (out / f"{item['id']}.tmp").replace(patch)
    item["patch_bytes"] = len(data)
    save()
    print(item["id"], "done", item["exit"], item["minutes"], "min", len(data), "bytes", flush=True)


with ThreadPoolExecutor(args.jobs) as pool:
    for future in [pool.submit(one, item) for item in plan]:
        future.result()
print("STOPPED" if stop.is_set() else "ALL DONE", flush=True)
