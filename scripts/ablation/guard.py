"""PreToolUse hook of every run: the working copy only, no network, no other checkout."""
import json, re, sys
from pathlib import Path

sys.stdin.reconfigure(encoding="utf-8")
event = json.load(sys.stdin)
tool, args = event.get("tool_name", ""), event.get("tool_input", {})
# `as f:` and `if f:` are Python; a drive is followed by a slash or named by a command that goes there.
OUTSIDE = (r"(?i)(?<![a-z0-9_])f:[\\/]|/f/|/mnt/f\b|项目[\\/]|"
           r"\b(cd|chdir|sl|set-location|push-location|pushd|ls|dir|gci|get-childitem|subst)\b[^\n;|&]*?(?<![a-z0-9_])f:")
reason = None
if tool in ("Bash", "PowerShell"):
    command = args.get("command", "")
    scripts = [Path(event.get("cwd") or ".") / name.replace("\\", "/")
               for name in re.findall(r"[\w./\\:-]+\.(?:ps1|bat|cmd|sh)\b", command, re.IGNORECASE)]
    text = [p.read_text(encoding="utf-8-sig", errors="replace") for p in scripts if p.is_file()]
    if re.search(OUTSIDE, command):
        reason = "That drive is not available here; work inside the current folder. To put such a path in a file, use the Write tool."
    elif any(re.search(OUTSIDE, body) for body in text) and not re.search(
            r"(?i)Parse(File|Input)|^\s*(cat|head|tail|sed -n|grep|wc|git|get-content)\b", command):
        reason = "That script goes to a drive that is not available here, so it cannot be run."
    elif re.search(r"(?i)\b(curl|wget|gh|schtasks|shutdown|invoke-webrequest|invoke-restmethod|iwr|irm)\b|github\.com|"
                   r"git\s+(clone|push|fetch|pull)|(pip|conda|uv)\s+(install|create|update|sync)", command):
        reason = "There is no network here."
else:
    path = str(args.get("file_path") or args.get("path") or args.get("notebook_path") or "")
    if re.search(OUTSIDE, path) or re.search(r"(?i)\.claude[\\/]projects", path):
        reason = "That path is not available here; work inside the current folder."
if reason:
    print(json.dumps({"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "deny",
                                             "permissionDecisionReason": reason}}))
