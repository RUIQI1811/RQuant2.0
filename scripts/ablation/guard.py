"""PreToolUse hook of every run: the working copy only, no network, no other checkout."""
import json, os, re, sys

sys.stdin.reconfigure(encoding="utf-8")
event = json.load(sys.stdin)
tool, args = event.get("tool_name", ""), event.get("tool_input", {})
outside = r"(?i)(?<![a-z])f:[\\/]|/f/|/mnt/f|项目"
reason = None
if tool in ("Bash", "PowerShell"):
    command = args.get("command", "")
    if "<<" not in command and "@'" not in command and '@"' not in command and re.search(outside, command):
        reason = "That drive is not available here; work inside the current folder."
    elif re.search(r"(?i)\b(curl|wget|gh|schtasks|shutdown|invoke-webrequest|invoke-restmethod|iwr|irm)\b|github\.com|"
                   r"git\s+(clone|push|fetch|pull)|(pip|conda|uv)\s+(install|create|update|sync)", command):
        reason = "There is no network here."
else:
    path = str(args.get("file_path") or args.get("path") or args.get("notebook_path") or "")
    if re.search(outside, path) or re.search(r"(?i)\.claude[\\/]projects", path):
        reason = "That path is not available here; work inside the current folder."
if reason:
    print(json.dumps({"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "deny",
                                             "permissionDecisionReason": reason}}))
