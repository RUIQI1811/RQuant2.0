from __future__ import annotations

import functools
import hashlib
import json
import os
import shutil
import tempfile
from collections.abc import Callable
from dataclasses import asdict, is_dataclass
from datetime import date, datetime
from enum import Enum
from pathlib import Path
from typing import Any


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def stable_hash(value: Any) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=_json_default,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def mlflow_copies_in_runs(method: Callable[..., Any]) -> Callable[..., Any]:
    """Keep MLflow's copies of what a runner's ``run`` reads back in ``runs/_tmp`` instead of the system temp folder.

    Every time Qlib loads a prediction, MLflow copies it to a new temporary folder and never deletes it. The job queue
    clears ``runs/_tmp`` (docs/job-queue.md). A run directory outside a ``runs`` folder keeps the system default.
    Only these copies move: joblib and KunQuant cannot use a temp folder whose path has Chinese characters.
    """

    @functools.wraps(method)
    def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
        from mlflow.store.artifact import runs_artifact_repo

        runs = next((parent for parent in Path(self.run_directory).resolve().parents if parent.name == "runs"), None)
        if runs is None:
            return method(self, *args, **kwargs)
        (runs / "_tmp").mkdir(parents=True, exist_ok=True)
        previous = runs_artifact_repo.create_tmp_dir
        runs_artifact_repo.create_tmp_dir = lambda: tempfile.mkdtemp(dir=runs / "_tmp")
        try:
            return method(self, *args, **kwargs)
        finally:
            runs_artifact_repo.create_tmp_dir = previous

    return wrapper


def atomic_write_json(path: str | Path, value: Any) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True, default=_json_default)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def atomic_replace_file(temporary: str | Path, destination: str | Path) -> None:
    destination_path = Path(destination)
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    os.replace(Path(temporary), destination_path)


def atomic_replace_directory(staging: Path, destination: Path) -> None:
    """Publish a fully built directory while preserving the previous version on failure."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    backup: Path | None = None
    try:
        if destination.exists():
            backup = Path(tempfile.mkdtemp(prefix=f".{destination.name}.backup.", dir=destination.parent))
            backup.rmdir()
            os.replace(destination, backup)
        os.replace(staging, destination)
    except BaseException:
        if backup is not None and backup.exists() and not destination.exists():
            os.replace(backup, destination)
        raise
    else:
        if backup is not None:
            shutil.rmtree(backup, ignore_errors=True)


def _json_default(value: Any) -> Any:
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Enum):
        return value.value
    if is_dataclass(value) and not isinstance(value, type):
        return asdict(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")
