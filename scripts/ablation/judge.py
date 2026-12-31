"""Blind marks by a Gemini model through Google Antigravity's CLI: judge.py --out <folder> --agy <agy.exe> --model <slug>.

Two passes per task, the second in reverse order with new labels.
"""
import argparse, json, random, re, subprocess, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("--out", required=True)
parser.add_argument("--agy", required=True)
parser.add_argument("--model", required=True, help="a Gemini slug from `agy models`, never a Claude one")
args = parser.parse_args()
assert "gemini" in args.model.lower()
out = Path(args.out)
plan = json.loads((out / "mapping.json").read_text(encoding="utf-8"))


def clean(patch: str) -> str:
    """Drop .md files, blob hashes and pointers to documents, which would tell the conditions apart."""
    parts = re.split(r"(?m)^(?=diff --git )", patch)
    kept = [p for p in parts if p.strip() and not re.match(r'diff --git "?a/.*?\.md"? ', p)]
    text = re.sub(r"(?m)^index [0-9a-f]+\.\.[0-9a-f]+.*\n", "", "".join(kept))
    text = re.sub(r"(docs/[\w./-]+|AGENTS|CLAUDE|PROJECT_STATUS)\.md", "<document>", text)
    return re.sub(r"\b[0-9a-f]{40}\b", "<hash>", text)


for task in "12":
    items = [i for i in plan if i["task"] == task]
    random.Random(int(task) * 77).shuffle(items)
    for number, order in enumerate((items, items[::-1]), 1):
        target = out / f"judge-{task}-{number}.json"
        if target.exists():
            continue
        # Fresh labels in every pass, so the second is not a copy of the first.
        labels = {f"P{k}": item["id"] for k, item in enumerate(order, 1)}
        folder = Path(tempfile.mkdtemp())
        for label, run in labels.items():
            (folder / f"{label}.patch").write_text(clean((out / f"{run}.patch").read_bytes().decode("utf-8", "replace")), encoding="utf-8")
        prompt = (HERE / "rubric.txt").read_text(encoding="utf-8") + "\nThe request was:\n\n" + \
            (HERE / "prompts" / f"{task}.txt").read_text(encoding="utf-8") + \
            f"\nThe patches are the files {', '.join(l + '.patch' for l in labels)} in the current folder. Read each one completely, in that order.\n"
        done = subprocess.run([args.agy, "--model", args.model, "--output-format", "json", "--print-timeout", "40m", "-p", prompt],
                              cwd=folder, stdin=subprocess.DEVNULL, capture_output=True, timeout=2700)
        text = done.stdout.decode("utf-8", "replace")
        (out / f"judge-{task}-{number}.log").write_text(text + "\n--- stderr\n" + done.stderr.decode("utf-8", "replace"), encoding="utf-8")
        envelope = json.loads(text)
        text = next(v for v in envelope.values() if isinstance(v, str) and '"correct"' in v)
        marks = json.loads(text[text.index("{"): text.rindex("}") + 1])
        assert set(marks) == set(labels), set(labels) ^ set(marks)
        target.write_text(json.dumps({labels[k]: v for k, v in marks.items()}, ensure_ascii=False, indent=1), encoding="utf-8")
        print(target.name, "done", flush=True)
