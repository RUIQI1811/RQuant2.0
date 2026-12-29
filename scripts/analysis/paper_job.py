"""One paper of docs/paper-reproductions.md as one job of the main checkout's scripts/ops/job_queue.py.

    python scripts/analysis/paper_job.py <project_root> <kind>|analyze

Trains or scores, blends and reports. A finished step leaves ``runs/paper_models/done_<step>.txt`` and is skipped when
the job runs again.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

TREE = Path(__file__).resolve().parents[2]
BASE, LGB = "20261211T224640Z-f1f25484", "blend5-jq240-seeds42-46"
GRU = f"{BASE}-gru-gru_static"
PRETRAINED = ("chronos_fin", "chronos_generic", "kronos")
KINDS = ("transalpha", "dee", "master_solo", "master", *PRETRAINED)


def note(state: Path, text: str) -> None:
    with (state / "status.txt").open("a", encoding="utf-8") as file:
        file.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {text}\n")
    print(text, flush=True)


def step(state: Path, name: str, *arguments: object, python: object = sys.executable) -> None:
    done = state / f"done_{name}.txt"
    if done.exists():
        return
    note(state, f"START {name}")
    began = time.time()
    env = os.environ | {"PYTHONUTF8": "1", "PYTHONUNBUFFERED": "1", "PYTHONDONTWRITEBYTECODE": "1",
                        "MLFLOW_DISABLE_AGENT_HINT": "1", "PYTHONPATH": str(TREE / "src")}
    code = subprocess.run([str(python), *map(str, arguments)], cwd=TREE, env=env, check=False).returncode
    if code:
        note(state, f"FAIL {name} exit={code}")
        raise SystemExit(1)
    done.write_text("ok", encoding="utf-8")
    note(state, f"DONE {name} {(time.time() - began) / 60:.1f} min")


def main() -> None:
    if len(sys.argv) != 3 or sys.argv[2] not in (*KINDS, "analyze"):
        raise SystemExit(__doc__)
    root, kind = Path(sys.argv[1]), sys.argv[2]
    state = root / "runs/paper_models"
    if kind == "analyze":
        step(state, "analyze", state / "analyze.py")
        return
    run = "paper-" + kind.replace("_", "-")
    reports = [run]
    if kind in PRETRAINED:
        step(state, kind, "scripts/analysis/pretrained_scores.py", root, BASE, run, kind,
             python=state / "env/Scripts/python.exe")
    else:
        step(state, kind, "scripts/analysis/paper_models.py", root, BASE, run, kind)
    if kind not in ("chronos_generic", "kronos"):
        blend = f"{run}-blend-gru-lgb5"
        step(state, f"blend_{kind}", "scripts/analysis/blend_runs.py", root / "runs", blend, GRU, LGB, run)
        reports.append(blend)
    for name in reports:
        step(state, f"report_{name}", "-m", "rquant", "--root", root, "--universe", "main", "report", name,
             "--topk", "50", "--n-drop", "5", "--rebalance-days", "1")


if __name__ == "__main__":
    main()
