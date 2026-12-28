from __future__ import annotations

from pathlib import Path

import pytest

from rquant.io import mlflow_copies_in_runs


class Runner:
    """Saves a prediction in MLflow and reads it back, as every backtest does."""

    def __init__(self, run_directory: Path) -> None:
        self.run_directory = run_directory

    @mlflow_copies_in_runs
    def run(self, *, fail: bool = False) -> Path:
        from mlflow.tracking import MlflowClient

        if fail:
            raise ValueError
        self.run_directory.mkdir(parents=True)
        (self.run_directory / "pred.pkl").write_text("prediction")
        client = MlflowClient(tracking_uri=f"sqlite:///{self.run_directory / 'mlflow.db'}")
        experiment = client.create_experiment("test", artifact_location=str(self.run_directory / "mlruns"))
        run_id = client.create_run(experiment).info.run_id
        client.log_artifact(run_id, str(self.run_directory / "pred.pkl"))
        return Path(client.download_artifacts(run_id, "pred.pkl"))


# Break caught: backtests fill the C drive again (also when MLflow renames what is replaced here), or a finished run
# keeps sending later copies to its own folder.
def test_mlflow_copies_stay_in_runs(tmp_path: Path) -> None:
    from mlflow.store.artifact import runs_artifact_repo

    before = runs_artifact_repo.create_tmp_dir
    run_directory = tmp_path / "runs" / "walk-forward" / "some-run"
    with pytest.raises(ValueError):
        Runner(run_directory).run(fail=True)
    assert Runner(run_directory).run().parent.parent == tmp_path.resolve() / "runs" / "_tmp"
    assert runs_artifact_repo.create_tmp_dir is before
