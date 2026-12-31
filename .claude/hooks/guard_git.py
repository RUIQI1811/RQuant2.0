"""Claude Code PreToolUse hook: ask before a command that drops work or writes to ``main``.

It asks when a shell command pushes to ``main``, force-pushes, throws away uncommitted work (``reset --hard``,
``clean -f``, ``checkout -- .``, ``restore .``) or deletes recursively under ``data/``, ``runs/`` or ``models/``.
``live/`` and ``trading/`` are protect_live.py's. Registered in ``.claude/settings.json``; tested in
``tests/test_claude_hooks.py``. Standard library only.
"""

from __future__ import annotations

import json
import re
import sys

_GIT = r"\bgit\s+(?:-C\s+(?:\"[^\"]*\"|'[^']*'|\S+)\s+)?"
_RULES = (
    (
        rf"{_GIT}push\b[^;&|\n]*\s(?:\+?\S*:)?(?:refs/heads/)?(?:main|master)(?=\s|$)",
        "推送到 main。改动要走新分支和 PR。",
    ),
    (rf"{_GIT}push\b[^;&|\n]*\s(?:-f|--force)(?=\s|$)", "强制推送会改写远端历史。"),
    (rf"{_GIT}push\b[^;&|\n]*\s\+\S", "强制推送会改写远端历史。"),
    (rf"{_GIT}reset\b[^;&|\n]*\s--hard\b", "git reset --hard 会丢掉没提交的改动。"),
    (rf"{_GIT}clean\b[^;&|\n]*\s(?:-[a-zA-Z]*f|--force)", "git clean 会删掉没进 git 的文件。"),
    (rf"{_GIT}(?:checkout|restore)\s+(?:--\s+)?\.(?=\s|$|[;&|])", "会丢掉整个目录没提交的改动。"),
    (
        r"(?:\brm\s+(?:-\S+\s+)*-(?:[a-zA-Z]*[rR]|-recursive)|\bRemove-Item\b[^;|\n]*-Recurse|\brmdir\s+/s)[^;&|\n]*"
        r"|\bRemove-Item\b[^;|\n]*",
        None,
    ),
)
_DATA = re.compile(r"(?:^|[\s\"'=/\\])(?:data|runs|models)(?:[/\\]|[\s\"']|$)", re.IGNORECASE)
_RECURSIVE = re.compile(r"-Recurse|\brm\s+(?:-\S+\s+)*-(?:[a-zA-Z]*[rR]|-recursive)|rmdir\s+/s", re.IGNORECASE)


def decide(payload: dict) -> str | None:
    """The reason to ask the user, or None when the command may go ahead."""
    if payload.get("tool_name") not in ("Bash", "PowerShell"):
        return None
    command = str((payload.get("tool_input") or {}).get("command", ""))
    for pattern, reason in _RULES:
        match = re.search(pattern, command, re.IGNORECASE)
        if match is None:
            continue
        if reason is not None:
            return reason
        if _RECURSIVE.search(match.group(0)) and _DATA.search(match.group(0)):
            return "会递归删除 data/、runs/ 或 models/ 下的文件，先列出准确目标。"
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
                "permissionDecision": "ask",
                "permissionDecisionReason": reason + "确认是你要的再放行。",
            }
        }
        sys.stdout.write(json.dumps(output))  # ASCII escapes: Windows consoles may not write UTF-8 to the pipe
    return 0


if __name__ == "__main__":
    sys.exit(main())
