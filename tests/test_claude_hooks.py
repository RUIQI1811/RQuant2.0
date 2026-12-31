"""The Claude Code hook that asks before changes to live-trading files (.claude/hooks/protect_live.py)."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
HOOK = ROOT / ".claude" / "hooks" / "protect_live.py"


def _load(name: str = "protect_live"):
    spec = importlib.util.spec_from_file_location(name, HOOK.with_name(f"{name}.py"))
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


hook = _load()
POSIX_ROOT = "/home/me/RQuant2.0"
WIN_ROOT = "F:\\项目\\RQuant2.0"


def _edit(path: str, tool: str = "Edit", cwd: str = POSIX_ROOT, **extra) -> dict:
    key = "notebook_path" if tool == "NotebookEdit" else "file_path"
    return {"tool_name": tool, "tool_input": {key: path, **extra}, "cwd": cwd}


def _bash(command: str, cwd: str = POSIX_ROOT) -> dict:
    return {"tool_name": "Bash", "tool_input": {"command": command}, "cwd": cwd}


@pytest.mark.parametrize(
    "path",
    [
        f"{POSIX_ROOT}/live/current/ptrade_microcap_live.py",
        f"{POSIX_ROOT}/trading/ptrade/build_main_blend.py",
        f"{POSIX_ROOT}/trading/qmt/models/lgb_jq240_sh_main.json",
        "trading/ptrade/generated/main_blend_ptrade_live.py",
        f"{POSIX_ROOT}/src/../live/README.md",
    ],
)
def test_edits_under_live_and_trading_ask(path: str) -> None:
    assert hook.decide(_edit(path), POSIX_ROOT) is not None


@pytest.mark.parametrize("tool", ["Write", "MultiEdit", "NotebookEdit"])
def test_every_edit_tool_is_checked(tool: str) -> None:
    assert hook.decide(_edit(f"{POSIX_ROOT}/live/x.py", tool=tool), POSIX_ROOT) is not None


def test_windows_paths_ask_whatever_the_case_and_separator() -> None:
    payload = _edit("f:/项目/rquant2.0/Live/current/ptrade_microcap_live.py", cwd=WIN_ROOT)
    assert hook.decide(payload, WIN_ROOT) is not None
    payload = _edit(f"{WIN_ROOT}\\trading\\ptrade\\README.md", cwd=WIN_ROOT)
    assert hook.decide(payload, WIN_ROOT) is not None


@pytest.mark.parametrize("prefix", ["/f/项目/RQuant2.0", "\\\\?\\F:\\项目\\RQuant2.0"])
def test_other_spellings_of_a_windows_path(prefix: str) -> None:
    assert hook.decide(_edit(f"{prefix}/live/current/a.py", cwd=WIN_ROOT), WIN_ROOT) is not None
    assert hook.decide(_edit(f"{prefix}/src/a.py", cwd=WIN_ROOT, new_string="x = 1"), WIN_ROOT) is None


@pytest.mark.parametrize(
    "path",
    [
        f"{POSIX_ROOT}/src/rquant/cli.py",
        f"{POSIX_ROOT}/docs/live-notes.md",
        f"{POSIX_ROOT}/tests/test_trading_calendar.py",
        "/elsewhere/live/file.py",
        f"{POSIX_ROOT}-other/live/file.py",
    ],
)
def test_other_files_pass(path: str) -> None:
    assert hook.decide(_edit(path, new_string="x = 1"), POSIX_ROOT) is None


POSIX_WORKTREE = f"{POSIX_ROOT}/.claude/worktrees/agent-1"
WIN_WORKTREE = f"{WIN_ROOT}\\.claude\\worktrees\\agent-1"


@pytest.mark.parametrize(
    ("path", "root", "cwd"),
    [
        (f"{POSIX_WORKTREE}/trading/ptrade/a.py", POSIX_ROOT, POSIX_ROOT),
        ("trading/ptrade/a.py", POSIX_ROOT, POSIX_WORKTREE),
        ("../trading/a.py", POSIX_ROOT, f"{POSIX_WORKTREE}/src"),
        ("f:/项目/rquant2.0/.Claude/Worktrees/Agent-1/Trading/a.py", WIN_ROOT, WIN_ROOT),
        # The session itself runs in the worktree: its own trading/, and the main checkout's real live file.
        (f"{POSIX_WORKTREE}/trading/a.py", POSIX_WORKTREE, POSIX_WORKTREE),
        (f"{POSIX_ROOT}/live/current/ptrade_microcap_live.py", POSIX_WORKTREE, POSIX_WORKTREE),
        (f"{WIN_ROOT}\\live\\current\\ptrade_microcap_live.py", WIN_WORKTREE, WIN_WORKTREE),
    ],
)
def test_edits_from_or_in_a_worktree_ask(path: str, root: str, cwd: str) -> None:
    assert hook.decide(_edit(path, cwd=cwd), root) is not None


@pytest.mark.parametrize(
    "path",
    [
        f"{POSIX_WORKTREE}/src/rquant/cli.py",
        f"{POSIX_WORKTREE}/docs/trading/notes.md",
        f"{POSIX_ROOT}/.claude/worktrees/live/src/x.py",
    ],
)
@pytest.mark.parametrize("root", [POSIX_ROOT, POSIX_WORKTREE])
def test_other_worktree_files_pass(path: str, root: str) -> None:
    assert hook.decide(_edit(path, new_string="x = 1"), root) is None


def test_writing_live_dry_run_anywhere_asks() -> None:
    payload = _edit(f"{POSIX_ROOT}/scripts/tmp.py", tool="Write", content="LIVE_DRY_RUN = False\n")
    assert hook.decide(payload, POSIX_ROOT) is not None
    payload = {
        "tool_name": "MultiEdit",
        "tool_input": {"file_path": f"{POSIX_ROOT}/x.py", "edits": [{"old_string": "a", "new_string": "LIVE_DRY_RUN"}]},
        "cwd": POSIX_ROOT,
    }
    assert hook.decide(payload, POSIX_ROOT) is not None


@pytest.mark.parametrize(
    "command",
    [
        "cp out.py live/current/ptrade_microcap_live.py",
        "sed -i 's/a/b/' trading/ptrade/build_main_blend.py",
        "python trading/ptrade/build_main_blend.py",
        "echo x > trading/ptrade/generated/a.py",
        "Copy-Item .\\trading\\ptrade\\generated\\a.py F:\\项目\\RQuant2.0\\live\\current\\",
        "git checkout -- trading/qmt/models",
        "grep -n LIVE_DRY_RUN src",
    ],
)
def test_writing_commands_ask(command: str) -> None:
    assert hook.decide(_bash(command), POSIX_ROOT) is not None


@pytest.mark.parametrize(
    "command",
    [
        "cat trading/ptrade/README.md",
        "ls live/current",
        "grep -rn top50 trading/",
        "git diff main -- trading/",
        "python -m pytest -q 2>&1 | tail -5",
        "cp a.py src/rquant/b.py",
    ],
)
def test_read_only_or_unrelated_commands_pass(command: str) -> None:
    assert hook.decide(_bash(command), POSIX_ROOT) is None


def _run(stdin: str, project_dir: str = POSIX_ROOT) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(HOOK)],
        input=stdin,
        capture_output=True,
        text=True,
        env={"CLAUDE_PROJECT_DIR": project_dir},
        check=False,
    )


def test_script_prints_an_ask_decision() -> None:
    result = _run(json.dumps(_edit(f"{POSIX_ROOT}/live/current/a.py")))
    assert result.returncode == 0
    output = json.loads(result.stdout)["hookSpecificOutput"]
    assert output["hookEventName"] == "PreToolUse"
    assert output["permissionDecision"] == "ask"
    assert result.stdout.isascii()


def test_script_is_silent_when_allowed_and_asks_on_bad_input() -> None:
    allowed = _run(json.dumps(_edit(f"{POSIX_ROOT}/src/rquant/cli.py")))
    assert allowed.returncode == 0 and allowed.stdout == ""
    broken = _run("not json")
    assert json.loads(broken.stdout)["hookSpecificOutput"]["permissionDecision"] == "ask"


def test_settings_register_the_hook() -> None:
    settings = json.loads((ROOT / ".claude" / "settings.json").read_text(encoding="utf-8"))
    entry = settings["hooks"]["PreToolUse"][0]
    for tool in ("Edit", "Write", "MultiEdit", "NotebookEdit", "Bash"):
        assert tool in entry["matcher"].split("|")
    assert "protect_live.py" in entry["hooks"][0]["command"]


WORKTREE_HOOK = ROOT / ".claude" / "hooks" / "worktree_location.py"
_spec = importlib.util.spec_from_file_location("worktree_location", WORKTREE_HOOK)
worktree_hook = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(worktree_hook)


@pytest.mark.parametrize(
    ("command", "cwd"),
    [
        ("git worktree add ..\\RQuant2.0-rda5 origin/x", WIN_ROOT),
        ("git worktree add ../RQuant2.0-events --detach abc123", POSIX_ROOT),
        ("git -C F:\\项目\\RQuant2.0 worktree add F:\\项目\\RQuant2.0-hfmin abc", "C:\\Users\\me"),
        ("cd x && git worktree add -b topic ../../elsewhere main", POSIX_ROOT + "/.claude/worktrees/a"),
        ("git worktree add .claude/worktrees origin/x", POSIX_ROOT),
    ],
)
def test_worktree_hook_refuses_outside(command: str, cwd: str) -> None:
    assert worktree_hook.decide(_bash(command, cwd=cwd)) is not None


@pytest.mark.parametrize(
    ("command", "cwd"),
    [
        ("git worktree add .claude\\worktrees\\rda5 origin/x", WIN_ROOT),
        ("git worktree add -b topic .claude/worktrees/t0 main", POSIX_ROOT),
        ('git -C "F:\\项目\\RQuant2.0" worktree add "F:\\项目\\RQuant2.0\\.claude\\worktrees\\gru" abc', "C:\\"),
        ("git worktree add ../b origin/x", POSIX_ROOT + "/.claude/worktrees/a"),
        ("git worktree list", POSIX_ROOT),
        ("git worktree remove ../RQuant2.0-rda1", WIN_ROOT),
    ],
)
def test_worktree_hook_allows_inside(command: str, cwd: str) -> None:
    assert worktree_hook.decide(_bash(command, cwd=cwd)) is None


def test_worktree_hook_script_denies() -> None:
    payload = json.dumps(_bash("git worktree add ../RQuant2.0-x main"))
    result = subprocess.run(
        [sys.executable, str(WORKTREE_HOOK)], input=payload, capture_output=True, text=True, check=True
    )
    assert json.loads(result.stdout)["hookSpecificOutput"]["permissionDecision"] == "deny"


guard_git = _load("guard_git")


@pytest.mark.parametrize(
    "command",
    [
        "git push origin main",
        "git push origin HEAD:main",
        "git -C F:/x push origin feature:refs/heads/main",
        "git push --force origin feature",
        "git push -f",
        "git push origin +feature",
        "git reset --hard origin/main",
        "git clean -fdx",
        "git checkout -- .",
        "git restore .",
        "rm -rf data/factors-main/jq240",
        "cd x && rm -r runs/walk-forward/a",
        "Remove-Item -Recurse -Force .\\runs\\walk-forward\\a",
        "Remove-Item .\\data\\raw -Recurse",
    ],
)
def test_commands_that_drop_work_or_write_to_main_ask(command: str) -> None:
    assert guard_git.decide(_bash(command)) is not None


@pytest.mark.parametrize(
    "command",
    [
        "git push -u origin claude/main-universe",
        "git push origin fix/main",
        "git push --force-with-lease origin feature",
        "git fetch origin main",
        "git merge origin/main",
        "git reset HEAD~1",
        "git clean -n",
        "git checkout main",
        "git restore src/rquant/cli.py",
        "rm -rf /tmp/work",
        "rm data/notes.txt",
        "ls -R runs/",
    ],
)
def test_other_git_and_delete_commands_pass(command: str) -> None:
    assert guard_git.decide(_bash(command)) is None
