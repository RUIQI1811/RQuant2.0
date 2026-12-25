"""Claude Code PreToolUse hook: ask the user before any change that can reach real orders.

It asks (permissionDecision "ask") when a tool call
- edits or writes a file under ``live/`` (delivered live files, LIVE_DRY_RUN = False) or ``trading/``
  (PTrade strategy, its build scripts, the exported models and the shared QMT scoring code), in the main checkout
  or in any worktree under ``.claude/worktrees/``;
- writes text that mentions ``LIVE_DRY_RUN`` in any file;
- runs a shell command that names one of those folders and looks like it writes (redirect, cp/mv/rm, sed -i,
  PowerShell Set-Content/Copy-Item/..., git checkout/restore, a build script), or that mentions ``LIVE_DRY_RUN``.

Anything else passes silently. A malformed hook input also asks, so a broken hook never turns protection off.
Registered in ``.claude/settings.json``; tested in ``tests/test_claude_hooks.py``. Standard library only.
"""

from __future__ import annotations

import json
import os
import re
import sys

PROTECTED_DIRS = ("live", "trading")
EDIT_TOOLS = {"Edit", "Write", "MultiEdit", "NotebookEdit"}

# A protected folder named as a path segment: preceded by start, space, quote, '=', '/' or '\', followed by '/' or '\'.
_DIR_IN_COMMAND = re.compile(r"(?:^|[\s\"'=/\\])(?:live|trading)[/\\]", re.IGNORECASE)
# Worktrees are only created in .claude/worktrees/<name>/ (docs/file-layout.md, worktree_location.py).
_WORKTREE_SUFFIX = re.compile(r"/\.claude/worktrees/.*$", re.IGNORECASE)
_WORKTREE_PREFIX = re.compile(r"^\.claude/worktrees/[^/]+/", re.IGNORECASE)
_WRITE_IN_COMMAND = re.compile(
    r"(?<![0-9&])>(?!&)"  # shell redirect (not 2>&1)
    r"|\b(?:cp|mv|rm|rmdir|tee|truncate|touch|ln|install|rsync|patch|unzip|tar|del|erase|ren|rename|copy|move"
    r"|xcopy|robocopy|mkdir)\b"
    r"|\bsed\s+(?:-[a-zA-Z]*\s+)*-[a-zA-Z]*i"
    r"|\bperl\s+-[a-zA-Z]*i"
    r"|\b(?:Set-Content|Add-Content|Out-File|Clear-Content|Copy-Item|Move-Item|Remove-Item|Rename-Item|New-Item)\b"
    r"|\bgit\s+(?:checkout|restore|apply|am|stash|reset|clean|mv|rm)\b"
    r"|\bbuild_\w+\.py\b"
    r"|\bopen\([^)]*['\"][wa]",
    re.IGNORECASE,
)


def _normalise(path: str) -> str:
    return path.replace("\\", "/").rstrip("/").lower()


def _project_relative(path: str, project_dir: str, cwd: str) -> str | None:
    """The path relative to the project root, lower case with '/' separators, or None when it is outside."""
    raw = path.replace("\\", "/").removeprefix("//?/")
    if re.match(r"^[a-zA-Z]:", project_dir):  # Git Bash spells F:\x as /f/x
        raw = re.sub(r"^/([a-zA-Z])/", r"\1:/", raw)
    is_absolute = raw.startswith("/") or re.match(r"^[a-zA-Z]:/", raw) is not None
    if not is_absolute:
        raw = cwd.replace("\\", "/").rstrip("/") + "/" + raw
    parts: list[str] = []
    for part in raw.split("/"):
        if part in ("", "."):
            continue
        if part == "..":
            if parts:
                parts.pop()
            continue
        parts.append(part)
    prefix = "/" if raw.startswith("/") else ""
    full = _normalise(prefix + "/".join(parts))
    root = _normalise(project_dir)
    if full == root:
        return ""
    if full.startswith(root + "/"):
        return full[len(root) + 1 :]
    return None


def _protected_path(path: str, project_dir: str, cwd: str) -> bool:
    # A session may run inside a worktree and still write the main checkout's live/, so judge from the main checkout.
    main_checkout = _WORKTREE_SUFFIX.sub("", project_dir.replace("\\", "/"))
    relative = _project_relative(path, main_checkout, cwd)
    if relative is None:
        return False
    # Every worktree has its own live/ and trading/: drop the ".claude/worktrees/<name>/" in front.
    inside_checkout = _WORKTREE_PREFIX.sub("", relative)
    return inside_checkout.split("/", 1)[0] in PROTECTED_DIRS


def _written_text(tool: str, tool_input: dict) -> str:
    if tool == "Edit":
        return str(tool_input.get("new_string", ""))
    if tool == "Write":
        return str(tool_input.get("content", ""))
    if tool == "MultiEdit":
        return "\n".join(str(edit.get("new_string", "")) for edit in tool_input.get("edits", []) or [])
    if tool == "NotebookEdit":
        return str(tool_input.get("new_source", ""))
    return ""


def decide(payload: dict, project_dir: str | None = None) -> str | None:
    """The reason to ask the user, or None when the tool call may go ahead."""
    tool = payload.get("tool_name", "")
    tool_input = payload.get("tool_input") or {}
    cwd = payload.get("cwd") or os.getcwd()
    root = project_dir or os.environ.get("CLAUDE_PROJECT_DIR") or cwd

    if tool in EDIT_TOOLS:
        path = str(tool_input.get("file_path") or tool_input.get("notebook_path") or "")
        if path and _protected_path(path, root, cwd):
            return (
                f"要改实盘相关文件 {path}（live/ 或 trading/ 下）。这些文件会进 PTrade 真实下单，"
                "确认是你要求的改动再放行。"
            )
        if "LIVE_DRY_RUN" in _written_text(tool, tool_input):
            return f"写入的内容涉及 LIVE_DRY_RUN（{path}）。改这个开关会决定是否真实下单，确认后再放行。"
        return None

    if tool == "Bash" or tool == "PowerShell":
        command = str(tool_input.get("command", ""))
        if "LIVE_DRY_RUN" in command:
            return "命令里出现 LIVE_DRY_RUN。改这个开关会决定是否真实下单，确认后再放行。"
        if _DIR_IN_COMMAND.search(command) and _WRITE_IN_COMMAND.search(command):
            return "命令看起来会改 live/ 或 trading/ 下的实盘相关文件，确认后再放行。"
    return None


def main() -> int:
    try:
        payload = json.load(sys.stdin)
        if not isinstance(payload, dict):
            raise ValueError("hook input is not a JSON object")
        reason = decide(payload)
    except Exception as error:  # a broken input must not switch the protection off
        reason = f"实盘保护 hook 读不懂这次调用（{error}），请人工确认。"
    if reason is None:
        return 0
    output = {
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "ask",
            "permissionDecisionReason": reason,
        }
    }
    # ASCII escapes: Windows consoles may not write UTF-8 to the pipe.
    sys.stdout.write(json.dumps(output))
    return 0


if __name__ == "__main__":
    sys.exit(main())
