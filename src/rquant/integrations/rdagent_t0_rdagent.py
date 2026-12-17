"""RD-Agent runner that scores factors on the T0 minute model instead of Qlib's daily backtest.

Installed by ``rdagent_t0_setup.py`` as ``rquant_t0_rdagent.py`` next to ``rquant_t0_eval.py`` and
``rquant_t0_novelty.py`` in ``<workdir>/lib``; RD-Agent picks it up through ``QLIB_FACTOR_RUNNER`` in the working
directory's ``.env`` and ``PYTHONPATH=<workdir>/lib``. Nothing inside the installed RD-Agent package is edited: the
scenario and feedback texts come from ``<workdir>/tpl`` (RD-Agent's ``APP_TPL`` override), and this module points
the feedback at the T0 metrics when RD-Agent imports it.

It only runs inside RD-Agent 1.0.0's environment and is not imported by ``rquant``.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pandas as pd
import rquant_t0_eval as t0
from rdagent.components.runner import CachedRunner
from rdagent.core.exception import FactorEmptyError
from rdagent.core.utils import cache_with_pickle
from rdagent.log import rdagent_logger as logger
from rdagent.scenarios.qlib.developer import feedback as qlib_feedback
from rdagent.scenarios.qlib.developer.factor_runner import QlibFactorRunner
from rdagent.scenarios.qlib.developer.utils import process_factor_data
from rdagent.scenarios.qlib.experiment.factor_experiment import QlibFactorExperiment
from rquant_t0_novelty import load_reference, screen_new_factors

# RD-Agent's feedback compares these metrics of the current and the best experiment.
qlib_feedback.IMPORTANT_METRICS[:] = list(t0.PROMPT_METRICS)

DEFAULT_BASE = Path("git_ignore_folder") / "rquant_t0_base.parquet"
# Names of an experiment's factors that the screen rejected in its own round.
REJECTED_ATTR = "rquant_t0_rejected"
_BASE: dict[str, pd.DataFrame] = {}


def _base() -> pd.DataFrame:
    path = str(Path(os.environ.get("RQUANT_T0_BASE", DEFAULT_BASE)).expanduser())
    if path not in _BASE:
        logger.info(f"Loading the T0 minute model rows from {path} ...")
        _BASE[path] = t0.load_base(path)
    return _BASE[path]


def _split() -> t0.Split:
    """RD-Agent's own segment settings (QLIB_FACTOR_TRAIN_START, ...) decide the minute model's segments too."""
    defaults = t0.Split()
    values = {
        field: os.environ.get(f"QLIB_FACTOR_{field.upper()}", getattr(defaults, field))
        for field in defaults.__dataclass_fields__
    }
    return t0.Split(**values)


def _on_reference(frame: pd.DataFrame, reference: pd.DataFrame) -> pd.DataFrame:
    """``frame`` joined at the reference rows (decision minutes of sampled days), indexed like ``reference``."""
    stamps = reference.index.get_level_values("datetime")
    instruments = reference.index.get_level_values("instrument")
    aligned = t0.align_to_grid(frame, stamps, instruments)
    aligned.index = reference.index
    return aligned


def _accepted_factors(sota: list[QlibFactorExperiment]) -> pd.DataFrame | None:
    """The factors of the best experiments so far, without the ones the screen rejected in their own round.

    RD-Agent keeps every implemented factor of an experiment, so a factor the screen dropped came back here once its
    round became the best result. Each experiment is processed on its own, so a later factor that reuses a rejected
    name is kept.
    """
    frames = []
    for base in sota:
        if not base.sub_tasks:  # the baseline: the minute model's own features, no factor code
            continue
        frame = process_factor_data(base)
        rejected = set(getattr(base, REJECTED_ATTR, ()))
        frames.append(frame[[column for column in frame.columns if column not in rejected]])
    if not frames:
        return None
    accepted = pd.concat(frames, axis=1)
    return accepted.loc[:, ~accepted.columns.duplicated(keep="last")]


def _assign_cached_result(
    runner: CachedRunner, exp: QlibFactorExperiment, cached_res: QlibFactorExperiment
) -> QlibFactorExperiment:
    """RD-Agent's cache hit copies only the result; the rejected names are needed once the round becomes the best."""
    exp = CachedRunner.assign_cached_result(runner, exp, cached_res)
    if hasattr(cached_res, REJECTED_ATTR):
        setattr(exp, REJECTED_ATTR, getattr(cached_res, REJECTED_ATTR))
    return exp


class T0FactorRunner(QlibFactorRunner):
    """Join the factors onto the T0 minute model's rows, screen the new ones, and score the model."""

    @cache_with_pickle(CachedRunner.get_cache_key, _assign_cached_result)
    def develop(self, exp: QlibFactorExperiment) -> QlibFactorExperiment:
        if exp.based_experiments and exp.based_experiments[-1].result is None:
            logger.info("Baseline experiment execution ...")
            exp.based_experiments[-1] = self.develop(exp.based_experiments[-1])

        factors = None
        if exp.based_experiments:
            accepted = None
            sota = [base for base in exp.based_experiments if isinstance(base, QlibFactorExperiment)]
            if len(sota) > 1:
                logger.info("SOTA factor processing ...")
                accepted = _accepted_factors(sota)
            logger.info("New factor processing ...")
            new = process_factor_data(exp)
            if new.empty:
                raise FactorEmptyError("Factors failed to run on the full sample, this round of experiment failed.")
            new = new.loc[:, ~new.columns.duplicated(keep="last")]
            reference = load_reference()
            codes = {
                task.factor_name: workspace.file_dict.get("factor.py", "")
                for task, workspace in zip(exp.sub_tasks, exp.sub_workspace_list, strict=False)
                if workspace is not None
            }
            if reference is not None:
                accepted_sample = None
                if accepted is not None and not accepted.empty:
                    accepted_sample = _on_reference(accepted, reference)
                _, rejected = screen_new_factors(_on_reference(new, reference), accepted_sample, reference, codes)
                rejected_names = {line.split(":", 1)[0] for line in rejected}
                new = new[[column for column in new.columns if column not in rejected_names]]
            else:
                new, rejected = screen_new_factors(new, accepted, None, codes)
            setattr(exp, REJECTED_ATTR, sorted({line.split(":", 1)[0] for line in rejected}))
            if rejected:
                logger.info("RQuant T0 screen rejected: " + "; ".join(rejected))
            if new.empty:
                raise FactorEmptyError(
                    "Every factor in this round was rejected by the novelty screen: "
                    + "; ".join(rejected)
                    + ". Propose intraday factors based on a different mechanism, not variants of existing features."
                )
            if accepted is not None and not accepted.empty:
                factors = pd.concat([accepted, new], axis=1)
                factors = factors.loc[:, ~factors.columns.duplicated(keep="last")]
            else:
                factors = new

        logger.info("T0 minute model evaluation ...")
        threads = int(os.environ.get("RQUANT_T0_THREADS", "16"))
        try:
            result, stdout = t0.evaluate(_base(), factors, split=_split(), threads=threads)
        except (ValueError, MemoryError) as error:  # pragma: no cover - surfaced to RD-Agent as a failed round
            raise FactorEmptyError(f"Failed to run this experiment, because {error}") from error
        logger.info(stdout)
        exp.result = result
        exp.stdout = stdout
        return exp


def describe() -> dict[str, Any]:
    """What this runner uses; printed by the setup script's self-check."""
    return {
        "base": str(Path(os.environ.get("RQUANT_T0_BASE", DEFAULT_BASE)).expanduser()),
        "split": _split().__dict__,
        "metrics": list(qlib_feedback.IMPORTANT_METRICS),
    }
