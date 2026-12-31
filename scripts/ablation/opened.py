"""Which files each run opened, from the raw transcripts. Prints no message text: opened.py <out> > opened.json"""
import json, re, sys
from pathlib import Path

out, report = Path(sys.argv[1]), {}
plan = [i for f in ("mapping-pilot.json", "mapping.json") if (out / f).exists() for i in json.loads((out / f).read_text(encoding="utf-8"))]
for item in plan:
    path = out / f"{item['id']}.jsonl"
    if not path.exists():
        continue
    opened, searched, shell, denied, tools, outside, end, start = set(), set(), set(), 0, {}, set(), {}, {}
    folder = item.get("folder", "").replace("\\", "/").lower()
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if event.get("type") == "system" and event.get("subtype") == "init":
            start = {k: event.get(k) for k in ("model", "tools", "mcp_servers", "slash_commands", "skills", "plugins", "claude_code_version")}
        if event.get("type") == "result":
            end = {k: event.get(k) for k in ("num_turns", "duration_ms", "total_cost_usd", "is_error", "subtype", "usage")}
        content = (event.get("message") or {}).get("content")
        for part in content if isinstance(content, list) else []:
            if part.get("type") == "tool_result" and "not available here" in json.dumps(part, ensure_ascii=False):
                denied += 1
            if part.get("type") != "tool_use":
                continue
            name, args = part["name"], part.get("input", {})
            tools[name] = tools.get(name, 0) + 1
            target = str(args.get("file_path") or args.get("path") or "").replace("\\", "/")
            if target and re.match(r"(?i)([a-z]:)?/", target) and folder not in target.lower():
                outside.add(target)
            short = target[target.lower().find("rquant2.0/") + 10:] if "rquant2.0/" in target.lower() else target
            if name == "Read":
                opened.add(short)
            elif name in ("Bash", "PowerShell"):
                command = args.get("command", "")
                shell |= {m.replace("\\", "/") for m in re.findall(r"[\w./\\-]+\.md\b", command)}
                if re.search(r"docs/?\s|docs/\*|\*\.md", command):
                    searched.add(command[:160])
                outside |= set(re.findall(r"(?i)\.claude[\\/]projects\S*|(?<![a-z])f:[\\/]\S*", command))
            elif name in ("Grep", "Glob"):
                searched.add(f"{args.get('pattern', '')[:80]} in {short} {args.get('glob', '')}")
            elif name in ("Skill", "SlashCommand"):
                opened.add("skill:" + json.dumps(args, ensure_ascii=False)[:80])
    report[item["id"]] = {k: item.get(k) for k in ("task", "arm", "replicate", "exit", "minutes", "patch_bytes", "branches")} | {
        "read": sorted(opened), "md_in_shell": sorted(shell), "searches": sorted(searched), "denied": denied, "tools": tools,
        "outside": sorted(outside), "end": end, "start": start}
sys.stdout.reconfigure(encoding="utf-8")
print(json.dumps(report, ensure_ascii=False, indent=1))
