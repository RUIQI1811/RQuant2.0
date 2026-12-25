"""Prepare an RD-Agent working directory from an ``rquant rdagent export`` bundle.

Run this inside the RD-Agent conda environment on Linux/WSL, not in the rquant environment::

    python rdagent_setup.py --bundle /mnt/d/.../data/rdagent --workdir ~/rdagent-work

It (1) converts the exported Parquet files (``daily_pv`` and, when exported, ``minute_daily`` and
``intraday_bars``) into the HDF5 folders RD-Agent reads from its working directory, (2) patches RD-Agent's Qlib factor
templates to RQuant's trading conventions and the bundle's universe (and, when the bundle carries a baseline factor
set, to use it in place of RD-Agent's 20 Alpha158 features), (3) patches RD-Agent to batch embedding
requests, to screen new factors against RQuant's factor libraries (``rdagent_novelty.py``) and to keep new factors
by a fixed rule instead of the LLM's reading of the return (``patch_ic_decision``), (4) writes ``.env``
from the bundle's template when none exists, and (5) checks the Qlib provider RD-Agent backtests against. It only
needs the standard library, pandas and PyTables, all of which RD-Agent installs.

After filling in the API keys, check them with ``python rdagent_setup.py --workdir ~/rdagent-work --check-llm``;
``rdagent health_check`` only understands OpenAI and DeepSeek embedding settings and crashes on DashScope ones.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

# RD-Agent 1.0.0's label; RQuant's runs from the next open, when it trades, to the open ``label_days`` later.
ORIGINAL_LABEL = '["Ref($close, -2)/Ref($close, -1) - 1"]'
# The label RQuant's walk-forward and live model use: the next open to the open after it. Runs main_v1 and main_v2
# mined on ten-day returns, and the factors they kept did not help the one-day model.
DEFAULT_LABEL_DAYS = 1
# (RD-Agent 1.0.0 original, RQuant replacement). Costs are commission 0.03% each side plus 0.1% stamp tax on sells,
# which applied throughout the default mining period (it halved only on 2023-08-28).
TEMPLATE_REPLACEMENTS = (
    ("deal_price: close", "deal_price: open"),
    ("open_cost: 0.0005", "open_cost: 0.0003"),
    ("close_cost: 0.0015", "close_cost: 0.0013"),
)
ORIGINAL_MARKET = "market: &market csi300"
# RD-Agent 1.0.0 trains LightGBM at learning rate 0.2 without early stopping; RQuant's walk-forward (and run main_v3)
# uses 0.0421 with early stopping on the validation year and a fixed seed.
ORIGINAL_LGB = """            loss: mse
            colsample_bytree: 0.8879
            learning_rate: 0.2
"""
PATCHED_LGB = """            loss: mse
            early_stopping_rounds: 50
            num_boost_round: 1000
            seed: 42
            colsample_bytree: 0.8879
            learning_rate: 0.0421
"""
# The baseline template normalizes features (RobustZScoreNorm, fitted on the training years, then Fillna) and the
# combined-factors template does not, so the two backtests the decision compares were not the same model. The patch
# gives the combined template the baseline's processors.
COMBINED_LOADER_END = """combined_factors_df.parquet"

    learn_processors:
"""
COMBINED_WITH_PROCESSORS = """combined_factors_df.parquet"

    infer_processors:
        - class: RobustZScoreNorm
          kwargs:
              fields_group: feature
              clip_outlier: true
              fit_start_time: {{ train_start | default("2008-01-01", true) }}
              fit_end_time: {{ train_end | default("2014-12-31", true) }}
        - class: Fillna
          kwargs:
              fields_group: feature

    learn_processors:
"""
# RD-Agent 1.0.0 joins new factors onto 20 Alpha158 expressions. With ``baseline`` the expressions are replaced by a
# RQuant factor set stored as Parquet: a label-only Qlib loader (Alpha158DL without features falls back to its own
# default features) followed by a static loader for the stored set.
ALPHA158_LOADER = "- class: qlib.contrib.data.loader.Alpha158DL"
LABEL_LOADER = "- class: qlib.data.dataset.loader.QlibDataLoader"
FEATURE_LINES = ("feature:", "- {{ feature_expressions }}", "- {{ feature_names }}")
BASELINE_FILE = "git_ignore_folder/rquant_baseline_factors.parquet"
TEMPLATE_FILES = ("conf_baseline.yaml", "conf_combined_factors.yaml", "conf_combined_factors_sota_model.yaml")
DATA_FOLDERS = {
    "factor_source_data": "git_ignore_folder/factor_implementation_source_data",
    "factor_source_data_debug": "git_ignore_folder/factor_implementation_source_data_debug",
}


def label_expression(days: int) -> str:
    if days < 1:
        raise ValueError("label_days must be positive")
    return f'["Ref($open, -{days + 1})/Ref($open, -1) - 1"]'


def static_baseline(text: str, path: str) -> str:
    """Replace the template's Alpha158 baseline features with the factor set stored at ``path``.

    Fails if the template has no Alpha158 loader with its two feature lines; a template already pointing at ``path``
    is returned unchanged.
    """
    if f'config: "{path}"' in text:
        return text
    lines = text.splitlines(keepends=True)
    starts = [index for index, line in enumerate(lines) if line.strip() == ALPHA158_LOADER]
    if len(starts) != 1:
        raise ValueError(f"Template has {len(starts)} Alpha158 loaders, expected 1")
    start = starts[0]
    indent = lines[start][: len(lines[start]) - len(lines[start].lstrip())]
    newline = _newline(lines[start])
    feature = next(
        (index for index in range(start + 1, len(lines) - 2)
         if tuple(lines[index + offset].strip() for offset in range(3)) == FEATURE_LINES),
        None,
    )
    if feature is None:
        raise ValueError("Template's Alpha158 loader has no feature expressions")
    lines[start] = indent + LABEL_LOADER + newline
    lines[feature : feature + 3] = [
        indent + "- class: qlib.data.dataset.loader.StaticDataLoader" + newline,
        indent + "  kwargs:" + newline,
        indent + f'    config: "{path}"' + newline,
    ]
    return "".join(lines)


def patch_template_text(
    text: str,
    threads: int,
    label_days: int = DEFAULT_LABEL_DAYS,
    market: str = "csi300",
    baseline: str | None = None,
) -> str:
    """Apply RQuant's conventions to RD-Agent's pristine template. Fails if the template no longer matches.

    ``baseline`` is the path of a stored factor set that replaces RD-Agent's 20 Alpha158 baseline features.
    """
    replacements = (
        (ORIGINAL_LABEL, label_expression(label_days)),
        (ORIGINAL_MARKET, f"market: &market {market}"),
        *TEMPLATE_REPLACEMENTS,
    )
    for original, replacement in replacements:
        if original in text:
            text = text.replace(original, replacement)
        elif replacement not in text:
            raise ValueError(f"Template contains neither {original!r} nor {replacement!r}")
    # Only the LightGBM templates have these; the SOTA-model template trains RD-Agent's own network.
    text = text.replace(ORIGINAL_LGB, PATCHED_LGB)
    if "infer_processors:" not in text:
        text = text.replace(COMBINED_LOADER_END, COMBINED_WITH_PROCESSORS)
    lines = text.splitlines(keepends=True)
    for index, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith("num_threads:"):
            lines[index] = line[: len(line) - len(line.lstrip())] + f"num_threads: {threads}" + _newline(line)
    text = "".join(lines)
    return static_baseline(text, baseline) if baseline is not None else text


def patch_templates(
    template_root: Path,
    threads: int,
    label_days: int = DEFAULT_LABEL_DAYS,
    market: str = "csi300",
    baseline: str | None = None,
) -> list[str]:
    patched = []
    for name in TEMPLATE_FILES:
        path = template_root / name
        if not path.exists():
            raise FileNotFoundError(f"RD-Agent template is missing: {path}")
        backup = path.with_name(path.name + ".orig")
        if not backup.exists():
            shutil.copyfile(path, backup)
        # Always patch from the pristine copy so a rerun with another thread count does not compound.
        text = patch_template_text(backup.read_text(encoding="utf-8"), threads, label_days, market, baseline)
        path.write_text(text, encoding="utf-8")
        patched.append(str(path))
    return patched


# RD-Agent 1.0.0's LiteLLM backend sends every text in one embedding request and ignores embedding_max_str_num
# (only its deprecated OpenAI backend batches). DashScope rejects more than 10 texts per request, which crashes the
# loop once its knowledge base outgrows 10 entries, around the fifth loop.
EMBEDDING_ORIGINAL = """        response = embedding(
            model=model_name,
            input=input_content_list,
        )
        response_list = [data["embedding"] for data in response.data]
        return response_list
"""
EMBEDDING_BATCHED = """        # RQuant patch: batch by embedding_max_str_num, as RD-Agent's deprecated backend does.
        response_list = []
        step = LITELLM_SETTINGS.embedding_max_str_num
        for start in range(0, len(input_content_list), step):
            response = embedding(
                model=model_name,
                input=input_content_list[start : start + step],
            )
            response_list.extend(data["embedding"] for data in response.data)
        return response_list
"""


def patch_embedding_batches(backend: Path) -> None:
    """Make the LiteLLM backend batch embedding requests. Idempotent; fails if the backend no longer matches."""
    _patch_source(backend, EMBEDDING_ORIGINAL, EMBEDDING_BATCHED)


# RD-Agent 1.0.0 drops a new factor only when its correlation with an accepted one reaches 0.99, never compares with
# known libraries, and then drops every stock-day on which any factor is missing, so one sparse factor silently
# removed 82% of the rows in a run. Qlib's loader joins these factors onto Alpha158 and LightGBM handles gaps, so
# the patch keeps missing values and screens with rquant_novelty.screen_new_factors instead.
DEDUPLICATION_ORIGINAL = """            if SOTA_factor is not None and not SOTA_factor.empty:
                new_factors = self.deduplicate_new_factors(SOTA_factor, new_factors)
                if new_factors.empty:
                    raise FactorEmptyError(
                        "The factors generated in this round are highly similar to the previous factors. Please change the direction for creating new factors."
                    )
                combined_factors = pd.concat([SOTA_factor, new_factors], axis=1).dropna()
            else:
                combined_factors = new_factors
"""  # noqa: E501
DEDUPLICATION_SCREENED = """            # RQuant patch: screen against RQuant's factor libraries and the accepted factors, keep missing values.
            from rdagent.scenarios.qlib.developer.rquant_novelty import screen_new_factors

            codes = {
                task.factor_name: workspace.file_dict.get("factor.py", "")
                for task, workspace in zip(exp.sub_tasks, exp.sub_workspace_list)
                if workspace is not None
            }
            screened_columns = list(new_factors.columns)
            new_factors, rejected = screen_new_factors(new_factors, SOTA_factor, codes=codes)
            exp.rquant_rejected_columns = [name for name in screened_columns if name not in new_factors.columns]
            if rejected:
                logger.info("RQuant novelty screen rejected: " + "; ".join(rejected))
            if new_factors.empty:
                raise FactorEmptyError(
                    "Every factor in this round was rejected by the novelty screen: "
                    + "; ".join(rejected)
                    + ". Propose factors based on a different economic mechanism, not variants of existing factors."
                )
            if SOTA_factor is not None and not SOTA_factor.empty:
                combined_factors = pd.concat([SOTA_factor, new_factors], axis=1)
            else:
                combined_factors = new_factors
"""  # noqa: E501
# An accepted experiment also holds the factors the screen rejected in its round. RD-Agent recomputes all of them as
# accepted factors, so in runs up to main_v5 they entered later backtests and correlation checks.
SOTA_FACTORS_ORIGINAL = """                SOTA_factor = process_factor_data(sota_factor_experiments_list)
"""
SOTA_FACTORS_SCREENED = """                # RQuant patch: leave out what the screen rejected in each accepted round.
                accepted_factors = []
                for base_exp in sota_factor_experiments_list:
                    if base_exp.sub_tasks:
                        rejected_columns = getattr(base_exp, "rquant_rejected_columns", [])
                        accepted_factors.append(
                            process_factor_data(base_exp).drop(columns=rejected_columns, errors="ignore")
                        )
                SOTA_factor = pd.concat(accepted_factors, axis=1) if accepted_factors else None
"""
NOVELTY_MODULE_NAME = "rquant_novelty.py"

# RD-Agent 1.0.0 lets the LLM decide whether new factors replace the best result, and tells it to go by the test
# segment's annualized excess return. In run main_v2 that return ranged 18.6% to 33.2% while the IC stayed within
# 0.059 to 0.067, so the kept factors were the luckiest of 19 portfolios. The patches below record the Rank IC of each
# test year and replace the LLM's decision with a fixed rule on it (``rquant_novelty.sota_decision``).
YEARLY_IC_ORIGINAL = """    metrics = pd.Series(latest_recorder.list_metrics())
"""
YEARLY_IC_PATCHED = """    metrics = pd.Series(latest_recorder.list_metrics())
    # RQuant patch: Rank IC of every test year, which the SOTA rule compares.
    ric = latest_recorder.load_object("sig_analysis/ric.pkl")
    ric.index = pd.to_datetime(ric.index)
    for year, value in ric.groupby(ric.index.year).mean().items():
        metrics[f"Rank IC {year}"] = float(value)
"""
FEEDBACK_METRICS_ORIGINAL = """    filtered_combined_df = combined_df.loc[IMPORTANT_METRICS]
"""
FEEDBACK_METRICS_PATCHED = """    # RQuant patch: show the Rank IC and the Rank IC of each test year first; they decide the result.
    rank_ic_rows = [m for m in combined_df.index if str(m) == "Rank IC" or str(m).startswith("Rank IC 20")]
    filtered_combined_df = combined_df.loc[rank_ic_rows + IMPORTANT_METRICS]
"""  # noqa: E501
FEEDBACK_DECISION_ORIGINAL = """        decision = convert2bool(response_json.get("Replace Best Result", "no"))
"""
FEEDBACK_DECISION_PATCHED = """        decision = convert2bool(response_json.get("Replace Best Result", "no"))
        # RQuant patch: with RQUANT_RANKIC_RULE=1 (set in the working directory's .env) a fixed rule on the yearly Rank
        # IC decides, not the LLM's reading of the backtest return. Other runs sharing this environment are unchanged.
        import os

        if os.environ.get("RQUANT_STANDALONE_IC") == "1":
            from rdagent.scenarios.qlib.developer.rquant_novelty import standalone_decision

            decision, rule = standalone_decision(current_result)
            logger.info(rule)
            observations = f"{rule} {observations}"
            reason = f"{rule} {reason}"
        elif os.environ.get("RQUANT_RANKIC_RULE") == "1":
            from rdagent.scenarios.qlib.developer.rquant_novelty import sota_decision

            decision, rule = sota_decision(current_result, sota_result)
            logger.info(rule)
            observations = f"{rule} {observations}"
            reason = f"{rule} {reason}"
"""
PROMPT_JUDGING_ORIGINAL = """      1. Any small improvement should be considered for inclusion as SOTA (set `Replace Best Result` as yes).
      2. If the new factor(s) shows an improvement in the annualized return, recommend it to replace the current best result.
      3. Minor variations in other metrics are acceptable as long as the annualized return improves.
"""  # noqa: E501
PROMPT_JUDGING_PATCHED = """      1. SOTA is decided by a fixed rule, not by you: the new factors are kept only if they raise the Rank IC in every test year and by at least 0.002 on average. Set `Replace Best Result` by that rule.
      2. Judge the hypothesis by the Rank IC of each test year. A factor that raises the IC in one year and lowers it in the other has not shown anything.
      3. Factors must be fixed formulas of the data. Fitting a model inside a factor (regressions, machine learning, predicting returns) is rejected.
"""  # noqa: E501
# ``--decision standalone``: the judging prompt for runs that keep factors on their own IC (``standalone_decision``).
PROMPT_JUDGING_STANDALONE = """      1. SOTA is decided by a fixed rule, not by you: a factor is kept when, on its own, its mean daily Rank IC with the next open-to-open return over 2015-2021 is at least 0.01 in absolute value and has the same sign in all of those years but at most one; it must also correlate below 0.7 with every known factor. Set `Replace Best Result` by that rule.
      2. Judge the hypothesis by the factor's own IC and Rank IC, shown in the screen's messages. The model backtest is for information only.
      3. Factors must be fixed formulas of the data. Fitting a model inside a factor (regressions, machine learning, predicting returns) is rejected.
"""  # noqa: E501
PROMPT_RESULT_ORIGINAL = """  Backtest Result: {{ experiment.result.loc[["IC", "1day.excess_return_without_cost.annualized_return", "1day.excess_return_without_cost.max_drawdown"]] }}
"""  # noqa: E501
PROMPT_RESULT_PATCHED = """  Backtest Result: {{ experiment.result.loc[["IC", "Rank IC", "1day.excess_return_with_cost.annualized_return", "1day.excess_return_with_cost.max_drawdown"]] }}
"""  # noqa: E501


def patch_factor_runner(runner: Path, novelty_source: Path) -> None:
    """Install the novelty screen next to RD-Agent's factor runner and call it there."""
    module = runner.with_name(NOVELTY_MODULE_NAME)
    text = novelty_source.read_text(encoding="utf-8")
    if not module.exists() or module.read_text(encoding="utf-8") != text:
        module.write_text(text, encoding="utf-8")
    _patch_sources(
        runner,
        (
            (SOTA_FACTORS_ORIGINAL, SOTA_FACTORS_SCREENED),
            (DEDUPLICATION_ORIGINAL, DEDUPLICATION_SCREENED),
        ),
    )


def patch_ic_decision(experiment_root: Path, decision: str = "standalone") -> list[Path]:
    """Record the yearly Rank IC of every backtest and let a fixed rule decide which factors are kept.

    ``decision`` picks the prompt; ``RQUANT_STANDALONE_IC`` or ``RQUANT_RANKIC_RULE`` in ``.env`` picks the rule.

    ``experiment_root`` is ``rdagent/scenarios/qlib/experiment``; the novelty module must already be installed next
    to the factor runner (``patch_factor_runner``), since the feedback imports ``sota_decision`` from it.
    """
    qlib_root = experiment_root.parent
    judging = PROMPT_JUDGING_STANDALONE if decision == "standalone" else PROMPT_JUDGING_PATCHED
    reader = experiment_root / "factor_template" / "read_exp_res.py"
    feedback = qlib_root / "developer" / "feedback.py"
    prompts = qlib_root / "prompts.yaml"
    _patch_source(reader, YEARLY_IC_ORIGINAL, YEARLY_IC_PATCHED)
    _patch_sources(
        feedback,
        (
            (FEEDBACK_METRICS_ORIGINAL, FEEDBACK_METRICS_PATCHED),
            (FEEDBACK_DECISION_ORIGINAL, FEEDBACK_DECISION_PATCHED),
        ),
    )
    _patch_sources(
        prompts,
        (
            (PROMPT_JUDGING_ORIGINAL, judging),
            (PROMPT_RESULT_ORIGINAL, PROMPT_RESULT_PATCHED),
        ),
    )
    return [reader, feedback, prompts]


def _patch_source(path: Path, original: str, replacement: str) -> None:
    """Replace ``original`` in RD-Agent's pristine copy (kept as ``.orig``); writes only when the result changes."""
    _patch_sources(path, ((original, replacement),))


def _patch_sources(path: Path, replacements: tuple[tuple[str, str], ...]) -> None:
    """Apply every (original, replacement) to RD-Agent's pristine copy of ``path`` (kept as ``.orig``)."""
    backup = path.with_name(path.name + ".orig")
    if not backup.exists():
        shutil.copyfile(path, backup)
    text = backup.read_text(encoding="utf-8")
    for original, replacement in replacements:
        if original not in text:
            raise ValueError(f"RD-Agent source no longer matches the RQuant patch: {path}")
        text = text.replace(original, replacement)
    if path.read_text(encoding="utf-8") != text:
        path.write_text(text, encoding="utf-8")


# RD-Agent caches backtest results under <workdir>/pickle_cache keyed only by the factor tasks, not by the templates,
# so after a label change the Alpha158 baseline (which has no tasks) silently came back from the old label's cache.
CACHE_FOLDER = "pickle_cache"
SETUP_RECORD = ".rquant_setup.json"


def retire_stale_cache(workdir: Path, settings: dict[str, object]) -> Path | None:
    """Move RD-Agent's result cache aside when the backtest settings changed since the last setup."""
    # The first setup runs before the working directory exists.
    workdir.mkdir(parents=True, exist_ok=True)
    record = workdir / SETUP_RECORD
    previous = json.loads(record.read_text(encoding="utf-8")) if record.exists() else None
    cache = workdir / CACHE_FOLDER
    moved = None
    if previous != settings and cache.exists():
        from datetime import datetime, timezone

        # timezone.utc, not datetime.UTC: RD-Agent's env runs Python 3.10.
        moved = cache.with_name(f"{CACHE_FOLDER}.stale-{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}")  # noqa: UP017
        cache.rename(moved)
    record.write_text(json.dumps(settings, indent=2, sort_keys=True), encoding="utf-8")
    return moved


def convert_data(bundle: Path, workdir: Path, readme: Path) -> dict[str, int]:
    """Write every exported Parquet file as ``<name>.h5``; returns rows per written file.

    RD-Agent describes every file of the debug folder to the LLM and fails on file types it does not know, so each
    folder is cleared first and holds only the HDF5 files and README.md.
    """
    import pandas as pd

    rows = {}
    for source_name, target_name in DATA_FOLDERS.items():
        target = workdir / target_name
        if target.exists():
            shutil.rmtree(target)
        target.mkdir(parents=True)
        for source in sorted((bundle / source_name).glob("*.parquet")):
            frame = pd.read_parquet(source)
            frame.to_hdf(target / f"{source.stem}.h5", key="data")
            rows[f"{target_name}/{source.stem}.h5"] = len(frame)
            del frame
        shutil.copyfile(readme, target / "README.md")
    return rows


def write_env(source: Path, target: Path) -> None:
    """Copy the .env template with Unix line endings; a CR left by a Windows export would end up in the API key."""
    text = source.read_text(encoding="utf-8").replace("\r\n", "\n")
    target.write_text(text, encoding="utf-8", newline="\n")
    target.chmod(0o600)


def check_decision(env_path: Path, decision: str) -> str | None:
    """Why the rule ``.env`` turns on is not the one ``--decision`` told the LLM about, or None.

    An ``.env`` kept from an older setup may name the other rule, or none, in which case the LLM decides on returns.
    """
    lines = {line.strip() for line in env_path.read_text(encoding="utf-8").splitlines()}
    # The patched feedback looks at RQUANT_STANDALONE_IC first.
    active = "standalone" if "RQUANT_STANDALONE_IC=1" in lines else (
        "rankic-gain" if "RQUANT_RANKIC_RULE=1" in lines else None
    )
    if active == decision:
        return None
    wanted = "RQUANT_STANDALONE_IC=1" if decision == "standalone" else (
        "RQUANT_RANKIC_RULE=1 and remove RQUANT_STANDALONE_IC=1"
    )
    return f"--decision {decision} does not match {env_path} (it turns on: {active or 'no fixed rule'}); set {wanted}"


def check_qlib(qlib_dir: Path, market: str = "csi300") -> list[str]:
    required = (qlib_dir / "calendars" / "day.txt", qlib_dir / "instruments" / f"{market}.txt", qlib_dir / "features")
    problems = [f"missing {path}" for path in required if not path.exists()]
    if (qlib_dir / "features").exists() and not (qlib_dir / "features" / "sh000300").exists():
        problems.append("benchmark SH000300 is missing from features/")
    return problems


def check_llm(workdir: Path) -> int:
    """Send one JSON-mode chat and one embedding request through RD-Agent's own LLM backend, as its loop does."""
    import os

    env_path = workdir / ".env"
    if not env_path.exists():
        print(f"error: {env_path} does not exist; run the setup first", file=sys.stderr)
        return 2
    os.chdir(workdir)
    from dotenv import load_dotenv

    load_dotenv(env_path, override=True)
    # RD-Agent retries a failed call ten times by default; one is enough to tell a bad key from a good one.
    os.environ.setdefault("MAX_RETRY", "1")
    from rdagent.oai.llm_utils import APIBackend

    backend = APIBackend()
    try:
        reply = backend.build_messages_and_create_chat_completion(
            user_prompt='Reply with the JSON object {"ok": true}.',
            system_prompt="You reply with JSON only.",
            json_mode=True,
        )
        vector = backend.create_embedding("hello")
    except Exception as exc:  # noqa: BLE001 - any provider failure means the settings do not work
        print(f"error: LLM check failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(f"chat OK ({os.environ.get('CHAT_MODEL')}): {reply.strip()[:80]}")
    print(f"embedding OK ({os.environ.get('EMBEDDING_MODEL')}): {len(vector)} dimensions")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--bundle", type=Path, help="Directory written by `rquant rdagent export`")
    parser.add_argument("--workdir", required=True, type=Path, help="Directory you will run `rdagent` from")
    parser.add_argument(
        "--qlib-dir",
        type=Path,
        default=Path("~/.qlib/qlib_data/cn_data"),
        help="Copy of RQuant's data/qlib; RD-Agent's templates hard-code this location",
    )
    parser.add_argument("--threads", type=int, default=16, help="LightGBM threads per backtest (default 16)")
    parser.add_argument(
        "--label-days",
        type=int,
        default=DEFAULT_LABEL_DAYS,
        help=f"Return horizon RD-Agent's LightGBM learns, open to open (default {DEFAULT_LABEL_DAYS})",
    )
    parser.add_argument(
        "--decision",
        choices=("rankic-gain", "standalone"),
        default="standalone",
        help="What keeps a factor: its own Rank IC (default; needs RQUANT_STANDALONE_IC=1 in .env), or the model's "
        "Rank IC gain in every test year (needs RQUANT_RANKIC_RULE=1 and no RQUANT_STANDALONE_IC)",
    )
    parser.add_argument(
        "--check-llm", action="store_true", help="Only test the chat and embedding models configured in <workdir>/.env"
    )
    args = parser.parse_args(argv)

    workdir = args.workdir.expanduser().resolve()
    if args.check_llm:
        return check_llm(workdir)
    if args.bundle is None:
        parser.error("--bundle is required unless --check-llm is given")
    bundle = args.bundle.expanduser().resolve()
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("status") != "complete":
        print(f"error: export bundle is incomplete: {bundle}", file=sys.stderr)
        return 2

    try:
        from rdagent.scenarios.qlib.experiment import utils as qlib_experiment_utils
    except ImportError:
        print("error: run this inside the RD-Agent conda env (pip install rdagent)", file=sys.stderr)
        return 2
    import importlib.metadata
    import importlib.util

    installed = importlib.metadata.version("rdagent")
    if installed != manifest["rdagent_version"]:
        print(
            f"error: rdagent {installed} is installed; the bundle targets {manifest['rdagent_version']}. "
            f"Run: pip install rdagent=={manifest['rdagent_version']}",
            file=sys.stderr,
        )
        return 2

    env_source = workdir / ".env" if (workdir / ".env").exists() else bundle / "rdagent.env"
    uses_dashscope = any(
        line.strip().startswith(("CHAT_MODEL=dashscope/", "EMBEDDING_MODEL=dashscope/"))
        for line in env_source.read_text(encoding="utf-8").splitlines()
    )
    if shutil.which("g++") is None:
        # RD-Agent builds its rdagent4qlib env on the first backtest and compiles Qlib there. Without a compiler
        # that build fails, every backtest then reports "qrun: No such file or directory", and the LLM keeps
        # writing feedback on empty results.
        print("error: no C++ compiler. Run: sudo apt-get install -y build-essential", file=sys.stderr)
        return 2
    if uses_dashscope and importlib.util.find_spec("litellm.llms.dashscope.embed") is None:
        # DashScope models go through LiteLLM's native DashScope provider, which older LiteLLM lacks.
        print("error: this LiteLLM has no DashScope embedding provider. Run: pip install -U litellm", file=sys.stderr)
        return 2

    experiment_root = Path(qlib_experiment_utils.__file__).parent
    market = manifest.get("universe", "csi300")
    baseline = manifest.get("baseline")
    baseline_path = None
    if baseline is not None:
        # The backtests run in RD-Agent's workspaces, so the templates name the stored set by its absolute path.
        target = workdir / BASELINE_FILE
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(bundle / baseline["file"], target)
        baseline_path = str(target)
    patched = patch_templates(experiment_root / "factor_template", args.threads, args.label_days, market, baseline_path)
    litellm_backend = experiment_root.parents[2] / "oai" / "backend" / "litellm.py"
    patch_embedding_batches(litellm_backend)
    patched.append(str(litellm_backend))
    factor_runner = experiment_root.parent / "developer" / "factor_runner.py"
    patch_factor_runner(factor_runner, bundle / "rdagent_novelty.py")
    patched.append(str(factor_runner))
    patched.extend(str(path) for path in patch_ic_decision(experiment_root, args.decision))
    import hashlib

    settings = {
        "label": label_expression(args.label_days),
        "threads": args.threads,
        "market": market,
        "baseline": None if baseline is None else baseline.get("fingerprint"),
        "templates": [list(pair) for pair in TEMPLATE_REPLACEMENTS],
        "yearly_ic": hashlib.sha256(YEARLY_IC_PATCHED.encode("utf-8")).hexdigest(),
        "novelty": hashlib.sha256((bundle / "rdagent_novelty.py").read_bytes()).hexdigest(),
        "bundle": manifest.get("fingerprint"),
        "decision": args.decision,
    }
    retired = retire_stale_cache(workdir, settings)
    if retired is not None:
        print(f"backtest settings changed: moved RD-Agent's result cache to {retired} (delete it when done)")
    reference = bundle / "reference_factors.parquet"
    if reference.exists():
        target = workdir / "git_ignore_folder" / "rquant_reference_factors.parquet"
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(reference, target)
    # The standalone IC screen counts only the universe's members of each day.
    members = args.qlib_dir.expanduser() / "instruments" / f"{market}.txt"
    if members.exists():
        target = workdir / "git_ignore_folder" / "rquant_members.txt"
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(members, target)
    # The bundle's README describes RQuant's columns; bundles exported before it existed fall back to RD-Agent's.
    readme = bundle / "README.md"
    if not readme.exists():
        readme = experiment_root / "factor_data_template" / "README.md"
    rows = convert_data(bundle, workdir, readme)

    env_path = workdir / ".env"
    if env_path.exists():
        env_note = f"kept existing {env_path}; compare it with {bundle / 'rdagent.env'}"
    else:
        write_env(bundle / "rdagent.env", env_path)
        env_note = f"wrote {env_path}; fill in the API keys (DEEPSEEK_API_KEY and the embedding key)"

    problems = check_qlib(args.qlib_dir.expanduser(), market)
    print(f"rdagent {installed}: {experiment_root}")
    print("patched templates:\n  " + "\n  ".join(patched))
    for target, count in rows.items():
        print(f"{target}: {count} rows")
    print(env_note)
    mismatch = check_decision(env_path, args.decision)
    if mismatch:
        print(f"error: {mismatch}", file=sys.stderr)
        return 1
    if problems:
        print(f"Qlib provider at {args.qlib_dir} is not ready: " + "; ".join(problems), file=sys.stderr)
        return 1
    print(f"Qlib provider OK: {args.qlib_dir}")
    print(f"Next: fill in the API keys in {env_path}, then check them with")
    print(f"  python {Path(__file__).resolve()} --workdir {workdir} --check-llm")
    print(f"and start mining with: cd {workdir} && rdagent fin_factor --loop-n 20")
    return 0


def _newline(line: str) -> str:
    return line[len(line.rstrip("\r\n")) :]


if __name__ == "__main__":
    raise SystemExit(main())
