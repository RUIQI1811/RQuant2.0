"""Repository rules that used to be sentences in the agent instructions."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


def _tracked() -> list[str]:
    result = subprocess.run(["git", "-c", "core.quotepath=off", "ls-files"], cwd=ROOT, capture_output=True, check=False)
    if result.returncode:
        pytest.skip("not a git checkout")
    return [name for name in result.stdout.decode("utf-8").splitlines() if (ROOT / name).is_file()]


def _text(name: str) -> str:
    return (ROOT / name).read_text(encoding="utf-8", errors="replace")


def test_no_tracked_file_can_place_real_orders() -> None:
    armed = [name for name in _tracked() if name.endswith(".py") and not name.startswith("tests/")
             and re.search(r"^\s*LIVE_DRY_RUN\s*=\s*False\b", _text(name), re.MULTILINE)]
    assert not armed, f"files in git keep LIVE_DRY_RUN = True; the user's armed copy lives in live/current/: {armed}"


def test_local_data_and_live_files_stay_out_of_git() -> None:
    tracked = [name for name in _tracked() if re.match(r"(live|runs|reports|data)/", name) or name.endswith(".env")]
    assert not tracked, f"the GitHub repository is public; these are local only: {tracked}"


def test_no_secret_or_account_number_is_tracked() -> None:
    patterns = {
        "Tushare token": r"(?<![0-9a-f])[0-9a-f]{56}(?![0-9a-f])",
        "API key": r"\bsk-[A-Za-z0-9_-]{20,}",
        "GitHub token": r"\bgh[pousr]_[A-Za-z0-9]{30,}",
        "live account": r"^LIVE_ACCOUNT\s*=\s*[\"'][^\"']+[\"']",
    }
    found = [f"{name}: {kind}" for name in _tracked() if name.endswith((".py", ".md", ".yaml", ".yml", ".ps1", ".toml"))
             for kind, pattern in patterns.items() if re.search(pattern, _text(name), re.MULTILINE)]
    assert not found, f"the GitHub repository is public; read secrets from the environment: {found}"


def test_defaults_are_the_agreed_research_settings() -> None:
    """Every comparison in docs/ was made with these; a different default would silently make new runs incomparable."""
    config = yaml.safe_load(_text("config/default.yaml"))
    assert config["data"]["universe"] == "main"
    assert config["factors"]["factor_set"] == "jq240"
    assert (config["workflow"]["train_years"], config["workflow"]["first_prediction_year"]) == (3, 2015)
    portfolio = config["backtest"]
    assert (portfolio["topk"], portfolio["n_drop"], portfolio["rebalance_days"]) == (50, 5, 1)
    lgb = yaml.safe_load(_text("src/rquant/workflow/workflows/lgb.yaml"))
    assert lgb["task"]["model"]["kwargs"]["num_threads"] == 16, "8 and 16 threads give slightly different trees"


def test_both_readmes_have_the_same_structure() -> None:
    chinese, english = _text("README.md"), _text("README.en.md")
    for what, pattern in {"headings": r"^#+ ", "code fences": r"^```", "table rows": r"^\|"}.items():
        counts = [len(re.findall(pattern, text, re.MULTILINE)) for text in (chinese, english)]
        assert counts[0] == counts[1], f"change README.md and README.en.md together: {what} {counts}"


# Paths that only exist on the user's computer or are examples.
LOCAL = re.compile(r"(^|/)(generated|a|x)(/|\.py)|<|\*")


@pytest.mark.parametrize("name", ["AGENTS.md", "README.md", "README.en.md"])
def test_instructions_point_at_files_that_exist(name: str) -> None:
    pattern = r"\b(?:docs|scripts|config|src|tests|trading|\.claude)/[\w./-]+\.(?:md|py|yaml|csv)"
    paths = set(re.findall(pattern, _text(name)))
    missing = sorted(path for path in paths if not LOCAL.search(path) and not (ROOT / path).exists())
    assert not missing, f"{name} names files that are gone: {missing}"
