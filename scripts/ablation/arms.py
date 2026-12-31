"""Build one working copy per condition from a commit. Only instruction text differs between conditions."""
import io, shutil, subprocess, sys, tarfile
from pathlib import Path

KEEP_B = {"adding-factor-sets.md", "factor-sets.md", "group-test.md"}


def git(repo, *args):
    return subprocess.run(["git", "-c", "core.autocrlf=false", *args], cwd=repo, check=True, capture_output=True).stdout


def build(repo: Path, commit: str, arm: str, target: Path) -> None:
    target.mkdir(parents=True)
    with tarfile.open(fileobj=io.BytesIO(git(repo, "archive", commit))) as archive:
        archive.extractall(target, filter="data")
    text = target / "scripts" / "ablation" / "text" / arm
    if arm in "bc":
        for name in ("AGENTS.md", "CLAUDE.md"):
            shutil.copyfile(text / name, target / name)
        shutil.rmtree(target / ".claude" / "commands")
        shutil.rmtree(target / "docs" / "archive")
        for doc in (target / "docs").glob("*.md"):
            if arm == "c" or doc.name not in KEEP_B:
                doc.unlink()
    shutil.rmtree(target / "scripts" / "ablation")
    # The READMEs link to docs that two conditions lack, so everywhere only AGENTS.md is checked for dead pointers.
    rules = target / "tests" / "test_repo_rules.py"
    source = rules.read_text(encoding="utf-8")
    assert '["AGENTS.md", "README.md", "README.en.md"]' in source
    rules.write_text(source.replace('["AGENTS.md", "README.md", "README.en.md"]', '["AGENTS.md"]'), encoding="utf-8",
                     newline="\n")
    git(target, "init", "-q", "-b", "main")
    for key, value in {"user.name": "dev", "user.email": "dev@localhost", "core.autocrlf": "false"}.items():
        git(target, "config", key, value)
    git(target, "add", "-A")
    git(target, "commit", "-q", "-m", "Import")


if __name__ == "__main__":
    build(Path(sys.argv[1]), sys.argv[2], sys.argv[3], Path(sys.argv[4]))
