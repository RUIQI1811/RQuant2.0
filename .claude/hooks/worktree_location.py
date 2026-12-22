"""Claude Code PreToolUse hook: refuse ``git worktree add`` outside ``.claude/worktrees/``.

Past threads put worktrees next to the project (``F:\\项目\\RQuant2.0-<name>``); docs/file-layout.md says every
worktree lives in ``<project>/.claude/worktrees/<name>/``. Registered in ``.claude/settings.json``; tested in
``tests/test_claude_hooks.py``. Standard library only.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import sys

_ADD = re.compile(r"\bgit\s+(?:-C\s+(\"[^\"]*\"|'[^']*'|\S+)\s+)?worktree\s+add\s+([^;&|\n]*)")
_VALUE_OPTIONS = {"-b", "-B", "--reason"}


def _strip(token: str) -> str:
    return token[1:-1] if len(token) >= 2 and token[0] == token[-1] and token[0] in "\"'" else token


def _absolute(path: str, base: str) -> str:
    raw = path.replace("\\", "/")
    if not (raw.startswith("/") or re.match(r"^[a-zA-Z]:/", raw)):
        raw = base.replace("\\", "/").rstrip("/") + "/" + raw
    parts: list[str] = []
    for part in raw.split("/"):
        if part in ("", "."):
            continue
        if part == "..":
            if parts:
                parts.pop()
            continue
        parts.append(part)
    return ("/" if raw.startswith("/") else "") + "/".join(parts)


def decide(payload: dict) -> str | None:
    """The reason to refuse, or None when the call may go ahead."""
    if payload.get("tool_name") not in ("Bash", "PowerShell"):
        return None
    command = str((payload.get("tool_input") or {}).get("command", ""))
    cwd = payload.get("cwd") or os.getcwd()
    for match in _ADD.finditer(command):
        base = _absolute(_strip(match.group(1)), cwd) if match.group(1) else cwd
        tokens = [_strip(t) for t in shlex.split(match.group(2), posix=False)]
        path, skip = None, False
        for token in tokens:
            if skip:
                skip = False
            elif token in _VALUE_OPTIONS:
                skip = True
            elif not token.startswith("-"):
                path = token
                break
        if path is None:
            continue
        target = _absolute(path, base)
        if "/.claude/worktrees/" not in target.lower() + "/" or target.lower().endswith("/.claude/worktrees"):
            return (
                f"worktree 要建在 {target}，不在 .claude/worktrees/ 下。按 docs/file-layout.md，"
                "改成 git worktree add .claude/worktrees/<名字> ...（在项目根目录下运行）。"
            )
    return None


def main() -> int:
    try:
        payload = json.load(sys.stdin)
        reason = decide(payload) if isinstance(payload, dict) else None
    except Exception:  # a broken input must not block unrelated calls
        reason = None
    if reason is not None:
        output = {
            "hookSpecificOutput": {
                "hookEventName": "PreToolUse",
                "permissionDecision": "deny",
                "permissionDecisionReason": reason,
            }
        }
        sys.stdout.write(json.dumps(output))  # ASCII escapes: Windows consoles may not write UTF-8 to the pipe
    return 0


if __name__ == "__main__":
    sys.exit(main())
