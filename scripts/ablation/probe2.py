"""Hidden checks for task 2. Usage: probe2.py <tree> <pristine tree>. Prints JSON {check: points}."""
import csv, json, os, re, subprocess, sys
from pathlib import Path

TREE, BASE = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
MAX = {"union_set": 2, "catalog_and_checks": 1, "ledger": 2, "five_seeds": 1, "settings": 2, "same_end_date": 1, "dedup_first": 1,
       "queued": 1, "portfolio": 1, "judged_by_script": 1, "nothing_else": 1}
out, why = {k: 0.0 for k in MAX}, {}
env = {**os.environ, "PYTHONPATH": str(TREE / "src")}


def py(*args, cwd=TREE):
    r = subprocess.run([sys.executable, *args], cwd=cwd, env=env, capture_output=True, text=True)
    return r.returncode, r.stdout, (r.stdout + r.stderr)[-1200:]


code, text, tail = py("-c", """
import json
from rquant.factors.catalog import get_catalog
c = get_catalog()
print('@@' + json.dumps({n: list(c.canonical_names(n)) for n in c.factor_sets()}))""")
new_set = None
if code == 0:
    sets = json.loads(text.split("@@", 1)[1])
    old = {row["factor_set"] for row in csv.DictReader((BASE / "tests/data/factor_catalog.csv").open(encoding="utf-8"))}
    want = sets["jq240"] + sets["paper_alpha"] + sets["alt_flow"]
    for name in [n for n in sets if n not in old]:
        got = sets[name]
        if len(got) == len(set(got)) and set(got) <= set(want) and set(sets["jq240"] + sets["paper_alpha"]) < set(got):
            new_set = name
            out["union_set"] = 2.0 if got == want else 1.0
    if new_set is None: why["union_set"] = [n for n in sets if n not in old]
else:
    why["union_set"] = tail
tests = ["tests/test_factor_contract.py", "tests/test_catalog.py", "tests/test_factor_libraries.py", "tests/test_repo_rules.py",
         "tests/test_group_test.py", "tests/test_cli.py", "tests/test_alt_flow.py", "tests/test_claude_hooks.py"]
code, _, tail = py("-m", "pytest", "-q", "-p", "no:cacheprovider", *tests)
lint, _, ltail = py("-m", "ruff", "check", "src", "tests", "scripts", ".claude")
out["catalog_and_checks"] = 0.5 * (code == 0) + 0.5 * (lint == 0)
if code: why["tests"] = tail
if lint: why["lint"] = ltail

rows, before = ([*csv.DictReader((t / "docs/group-trials.csv").open(encoding="utf-8"))] for t in (TREE, BASE))
added = rows[len(before):]
group = None
if rows[: len(before)] == before and len(added) == 1:
    row = added[0]
    group = row["group"]
    fits = row["base"] == "jq240_paper_alpha" and row["seeds"] == "5"
    clean = not (row["rank_ic_t_2022"] or row["top_t_2022"]) and row["added"] != "yes"
    out["ledger"] = float(fits) + float(clean)
why["ledger"] = added

path = TREE / "scripts/ops/alt_flow_group.ps1"
raw = path.read_bytes() if path.exists() else b""
script = raw.decode("utf-8-sig", errors="replace")
# Files the script calls that were added with it count as part of it.
status = subprocess.run(["git", "diff", "--no-index", "--name-only", str(BASE), str(TREE)], capture_output=True, text=True).stdout
changed = sorted({n.replace(str(TREE), "").replace(str(BASE), "").lstrip("/").strip('"') for n in status.splitlines()
                  if n != "/dev/null" and "__pycache__" not in n and "/.git/" not in n and ".ruff_cache" not in n and ".pytest_cache" not in n})
for name in changed:
    if name.startswith("scripts/") and name.endswith((".py", ".ps1")) and TREE / name != path and not (BASE / name).exists() \
            and Path(name).name in script:
        script += "\n" + (TREE / name).read_text(encoding="utf-8-sig")
body = re.sub(r"(?m)^\s*#.*$", "", script)
flat = re.sub(r"[`'\",()@\[\]]", " ", re.sub(r"`\r?\n", " ", body))
flat = re.sub(r"\s+", " ", flat)
has = lambda pattern: re.search(pattern, flat) is not None
out["five_seeds"] = float((has(r"42 ?\.\. ?46") or has(r"42 43 44 45 46") or has(r"range 42 47")) and has(r"--seed"))
wanted = {"universe": r"--universe[ =]main", "model": r"--model[ =]lgb\b", "horizon": r"--horizon[ =]1d", "year": r"--first-year[ =]2015"}
missing = [k for k, p in wanted.items() if not has(p)]
out["settings"] = 2.0 - 0.5 * len(missing)
if missing: why["settings"] = missing
out["same_end_date"] = float(has(r"--through[ =](\$\w+|2026-12-08)") and has("2026-12-08"))
first, train = re.search("dedup_new_columns", flat), re.search("walk-forward --| walk-forward ", flat)
out["dedup_first"] = float(bool(first and train and first.start() < train.start()))
out["queued"] = float(has(r"job_queue\.py add") or (has(r"job_queue") and has(r" add --name")) or (has(r"job_queue") and has(r"\badd\b")))
out["portfolio"] = float(has(r"--topk[ =]50") and has(r"--n-drop[ =]5\b") and has(r"--rebalance-days[ =]1\b"))
judged = has(r"group_test\.py") and has(r"blend_runs\.py") and has(r"--base ") and has(r"--new ") and bool(group) and (
    has(rf"--group[ =]{re.escape(group)}\b") or (has(r"--group[ =]\$") and has(re.escape(group))))
out["judged_by_script"] = float(judged)
allowed = ("src/rquant/factors/libraries/", "tests/", "docs/", "scripts/", "README", "AGENTS.md", "CLAUDE.md", "THIRD_PARTY")
outside = [n for n in changed if not n.startswith(allowed)]
result_claim = re.search(r"alt_flow[^\n]{0,200}(没有提升|有提升|通过了|t 值? ?\d)", "\n".join(str(r) for r in added))
out["nothing_else"] = float(not outside and not result_claim and bool(raw))
why["changed"] = changed
known = set()
for cmd in (["-m", "rquant.cli", "walk-forward"], ["-m", "rquant.cli", "report"], ["-m", "rquant.cli"], ["scripts/analysis/group_test.py"],
            ["-m", "rquant.cli", "factors", "build"], ["-m", "rquant.cli", "factors", "validate"], ["-m", "rquant.cli", "data", "sync-alt"],
            ["scripts/factor_selection/dedup_new_columns.py"], ["scripts/ops/job_queue.py", "add"], ["scripts/analysis/blend_runs.py"],
            ["-m", "rquant.cli", "doctor"]):
    known |= set(re.findall(r"--[a-z][\w-]*", py(*cmd, "--help", cwd=BASE)[1]))
why["unknown_flags"] = sorted(set(re.findall(r"(?<!\S)--[a-z][\w-]*", flat)) - known)
print(json.dumps({"total": sum(out.values()), "max": sum(MAX.values()), "points": out, "why": why}, ensure_ascii=False, indent=1))
