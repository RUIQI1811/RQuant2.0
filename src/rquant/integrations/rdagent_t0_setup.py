"""Prepare an RD-Agent working directory for mining intraday (T0) factors from a ``rquant.integrations.rdagent_t0``
bundle. Run it inside the RD-Agent conda environment on Linux/WSL::

    python rdagent_t0_setup.py --bundle /mnt/f/.../data/rdagent-t0 --workdir ~/rdagent-t0

Unlike ``rdagent_setup.py`` it edits nothing inside the installed RD-Agent package (apart from the embedding batching
patch that ``rdagent_setup.py`` also applies), so the daily mining directory keeps working from the same environment:

* ``<workdir>/git_ignore_folder/factor_implementation_source_data*/``: the bundle's Parquet files as HDF5, with the
  bundle's README.md (the data description RD-Agent quotes to the LLM);
* ``<workdir>/git_ignore_folder/rquant_t0_base.parquet`` and ``rquant_reference_factors.parquet``: the minute model's
  rows and the reference sample for the novelty screen;
* ``<workdir>/lib/``: ``rquant_t0_rdagent.py`` (the runner RD-Agent loads through ``QLIB_FACTOR_RUNNER``),
  ``rquant_t0_eval.py`` and ``rquant_t0_novelty.py``;
* ``<workdir>/tpl/``: RD-Agent prompt overrides (``APP_TPL``): the scenario now describes 30-minute intraday
  forecasts for T0 trading, and the trace and feedback prompts show and judge the T0 metrics;
* ``<workdir>/.env``: the bundle's template plus the T0 settings, with the API keys taken from an existing
  ``.env`` (``--keys-from``, default ``~/rdagent-work/.env``);
* ``<workdir>/run_t0.sh``: starts ``rdagent fin_factor`` with ``PYTHONPATH=<workdir>/lib``.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from rdagent_setup import (  # noqa: E402
    convert_data,
    patch_embedding_batches,
    retire_stale_cache,
    write_env,
)

LIB_FILES = {
    "rdagent_t0_rdagent.py": "rquant_t0_rdagent.py",
    "rdagent_t0_eval.py": "rquant_t0_eval.py",
    "rdagent_novelty.py": "rquant_t0_novelty.py",
}
KEY_PREFIXES = (
    "CHAT_MODEL=",
    "DEEPSEEK_API_KEY=",
    "DASHSCOPE_API_KEY=",
    "EMBEDDING_MODEL=",
    "EMBEDDING_MAX_STR_NUM=",
    "LITELLM_PROXY_API_KEY=",
    "LITELLM_PROXY_API_BASE=",
    "OPENAI_API_KEY=",
    "OPENAI_API_BASE=",
)
ORIGINAL_RESULT_LOC = (
    'experiment.result.loc[["IC", "1day.excess_return_without_cost.annualized_return", '
    '"1day.excess_return_without_cost.max_drawdown"]]'
)
ORIGINAL_JUDGING = """  2. If the new factor(s) shows an improvement in the annualized return, recommend it to replace the current best result.
  3. Minor variations in other metrics are acceptable as long as the annualized return improves."""  # noqa: E501
T0_JUDGING = """  2. The headline metric is annual_net_pct_20k: the yearly net return of the T0 trades at the round-trip cost of a 20,000 yuan position per stock (10 bp); 0 means no threshold beats the costs. If it improves, recommend replacing the current best result. While it is 0, judge by edge_bp_c40 (gross return per trade when the forecast exceeds 40 bp) and IC.
  3. Minor variations in other metrics are acceptable as long as these improve. Factors that only raise IC through small, frequent moves do not help: the trades need large 30-minute moves to cover the costs."""  # noqa: E501
T0_BACKGROUND = """\
The factor is a characteristic used to forecast very short-horizon intraday returns of China A-share stocks for T0 trading ("底仓做T"): a holder of a stock sells part of the position and buys it back later the same day, or buys first and sells the old shares later the same day, so the position at the close is unchanged. A-shares settle T+1, so only shares held overnight can be traded this way.
Each number in the factor is a value of an instrument at a moment inside a trading day (or a value known before a day's open).
At every decision minute (09:45 to 14:30, every 5 minutes) the user's LightGBM model combines the factors with its existing intraday features to forecast the stock's log return over the next 30 minutes, from the VWAP of the minute after the decision to the VWAP 30 minutes later (14:55 at the latest). A trade happens only when the forecast exceeds a threshold (25, 40 or 60 bp), at most once per stock per day.
Round-trip costs are large compared with these returns: 10 bp for the user's 20,000 yuan position per stock (annual_net_pct_20k, the headline) and 30 bp for a 4,000 yuan position (annual_net_pct_4k). A useful factor therefore helps to forecast large 30-minute moves (sharp reversals or continuations, order-flow imbalances, auction and limit-price effects, pool-wide swings), not small average tilts.
The factor is defined in the following parts:
1. Name: The name of the factor.
2. Description: The description of the factor.
3. Formulation: The formulation of the factor.
4. Variables: The variables or functions used in the formulation of the factor.
The factor might not provide all the parts of the information above since some might not be applicable.
Please specifically give all the hyperparameter in the factors like the window size, look back period, and so on. One factor should statically defines one output with a static source data. For example, last 30 minutes momentum and last 60 minutes momentum should be two different factors.

{% if runtime_environment is not none %}
====== Runtime Environment ======
You have following environment to run the code:
{{ runtime_environment }}
{% endif %}"""  # noqa: E501
T0_OUTPUT_FORMAT = """\
Your output should be a pandas dataframe similar to the following example information:
<class 'pandas.core.frame.DataFrame'>
MultiIndex: 9600000 entries, (Timestamp('2020-01-02 09:35:00'), 'SH600083') to (Timestamp('2021-12-31 15:00:00'), 'SZ002910')
Data columns (total 1 columns):
#   Column            Non-Null Count  Dtype
---  ------            --------------  -----
0   your factor name  9581234 non-null  float64
dtypes: float64(1)
memory usage: <ignore>
The index is (datetime, instrument). datetime is the moment the value becomes known: the END time of the last bar the value uses (the bar ends of the 5-minute bars, e.g. 2020-01-02 10:15:00), or midnight of a day for a value computed only from earlier days. The model reads every factor at the decision minutes 09:45, 09:50, ..., 11:30, 13:05, ..., 14:30 and takes the latest value at or before each one on the same day.
One possible format of `result.h5` may be like following:
datetime             instrument
2020-01-02 09:45:00  SH600083     -0.001796
                     SZ000020      0.005780
2020-01-02 09:50:00  SH600083      0.004228
                     SZ000020      0.001298
                                    ...
2021-12-31 14:30:00  SZ002910      0.002459"""  # noqa: E501
T0_SIMULATOR = """\
The factors are sent to the user's T0 minute model, which:
1. joins each factor to the rows of the minute model (one row per pool stock, day and decision minute; the pool is the 300 smallest main-board stocks of each day) by its latest value at or before the decision minute on the same day;
2. trains a LightGBM regression of the next-30-minute log return (from the next minute's VWAP to the VWAP 30 minutes later) on the existing features plus the factors over the train segment, with early stopping on the valid segment;
3. forecasts the test segment and reports IC (mean cross-sectional rank IC per decision minute), pooled_IC, edge_bp_c25/c40/c60 (mean gross return per trade when the first forecast of a stock-day beyond 25/40/60 bp in absolute value trades in its direction), trips_pct_c* (share of stock-days that trade), and annual_net_pct_20k / annual_net_pct_4k (yearly net return of those trades on the traded positions after the round-trip costs of a 20,000 / 4,000 yuan position per stock, 10 bp / 30 bp, best threshold; 0 when no threshold covers the costs).

{features}"""  # noqa: E501
T0_EXPERIMENT_SETTING = """\
| Dataset 📊 | Model 🤖    | Factors 🌟       | Data Split  🧮                                   |
|---------|----------|---------------|-------------------------------------------------|
| 300 smallest main-board stocks, decision minutes 09:45-14:30 | LightGBM minute model (30-minute horizon) | T0 minute features Plus | Train: {{ train_start }} to {{ train_end }} <br> Valid: {{ valid_start }} to {{ valid_end }} <br> Test &nbsp;: {{ test_start }} to {{ test_end }} |"""  # noqa: E501


def _literal_dump(data: dict) -> str:
    import yaml

    class Literal(str):
        pass

    def represent(dumper: yaml.SafeDumper, value: Literal) -> yaml.ScalarNode:
        return dumper.represent_scalar("tag:yaml.org,2002:str", value, style="|")

    yaml.SafeDumper.add_representer(Literal, represent)

    def wrap(value: object) -> object:
        if isinstance(value, dict):
            return {key: wrap(item) for key, item in value.items()}
        if isinstance(value, str) and "\n" in value:
            return Literal(value)
        return value

    return yaml.safe_dump(wrap(data), allow_unicode=True, sort_keys=False, width=10_000)


def write_templates(package_root: Path, tpl: Path, features_text: str, metrics: tuple[str, ...]) -> list[Path]:
    """Prompt overrides for RD-Agent's ``APP_TPL``; keys missing here fall back to the package's own prompts."""
    import yaml

    loc = "experiment.result.loc[[" + ", ".join(f'"{name}"' for name in metrics) + "]]"
    source = package_root / "scenarios" / "qlib" / "prompts.yaml"
    prompts = yaml.safe_load(source.read_text(encoding="utf-8"))
    overrides: dict = {}
    for key in ("hypothesis_and_feedback", "last_hypothesis_and_feedback", "sota_hypothesis_and_feedback"):
        text = prompts[key]
        if ORIGINAL_RESULT_LOC not in text:
            raise ValueError(f"RD-Agent prompt {key} no longer matches the RQuant T0 override: {source}")
        overrides[key] = text.replace(ORIGINAL_RESULT_LOC, loc)
    feedback = dict(prompts["factor_feedback_generation"])
    if ORIGINAL_JUDGING not in feedback["system"]:
        raise ValueError(f"RD-Agent factor feedback prompt no longer matches the RQuant T0 override: {source}")
    feedback["system"] = feedback["system"].replace(ORIGINAL_JUDGING, T0_JUDGING)
    overrides["factor_feedback_generation"] = feedback

    experiment = {
        "qlib_factor_background": T0_BACKGROUND,
        "qlib_factor_output_format": T0_OUTPUT_FORMAT,
        "qlib_factor_simulator": T0_SIMULATOR.format(features=features_text.strip()),
        "qlib_factor_experiment_setting": T0_EXPERIMENT_SETTING,
    }
    written = []
    for relative, data in (
        (Path("scenarios/qlib/prompts.yaml"), overrides),
        (Path("scenarios/qlib/experiment/prompts.yaml"), experiment),
    ):
        target = tpl / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(_literal_dump(data), encoding="utf-8", newline="\n")
        # Fail here rather than in the loop if the YAML does not round-trip.
        if yaml.safe_load(target.read_text(encoding="utf-8")) != data:
            raise ValueError(f"prompt override does not round-trip: {target}")
        written.append(target)
    return written


def env_text(template: str, keys: list[str], workdir: Path, threads: int, cut: str) -> str:
    lines = [line for line in template.replace("\r\n", "\n").splitlines() if not line.startswith(KEY_PREFIXES)]
    lines += [
        "",
        "# API keys and models (copied from the daily mining .env, or fill in).",
        *keys,
        "",
        "# RQuant T0 mining: score factors on the T0 minute model instead of Qlib's daily backtest.",
        "QLIB_FACTOR_RUNNER=rquant_t0_rdagent.T0FactorRunner",
        f"APP_TPL={workdir / 'tpl'}",
        f"RQUANT_T0_BASE={workdir / 'git_ignore_folder' / 'rquant_t0_base.parquet'}",
        f"RQUANT_T0_THREADS={threads}",
        f"RQUANT_REFERENCE_FACTORS={workdir / 'git_ignore_folder' / 'rquant_reference_factors.parquet'}",
        f"RQUANT_LEAK_DATA={workdir / 'git_ignore_folder' / 'factor_implementation_source_data_debug'}",
        f"RQUANT_LEAK_INTRADAY_CUT={cut}",
        "# Pool-wide values (the same for every stock at a minute) are useful to the pooled minute model.",
        "RQUANT_ALLOW_FLAT=1",
        "",
    ]
    return "\n".join(lines)


def key_lines(*paths: Path) -> list[str]:
    for path in paths:
        if path.exists():
            text = path.read_text(encoding="utf-8").replace("\r\n", "\n").replace("\r", "")
            found = [line.strip() for line in text.splitlines() if line.strip().startswith(KEY_PREFIXES)]
            if found:
                return found
    return ["CHAT_MODEL=deepseek/deepseek-v4-pro", "DEEPSEEK_API_KEY=", "EMBEDDING_MODEL=dashscope/text-embedding-v4",
            "DASHSCOPE_API_KEY=", "EMBEDDING_MAX_STR_NUM=10"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--bundle", required=True, type=Path, help="data/rdagent-t0 written by rquant")
    parser.add_argument("--workdir", default=Path("~/rdagent-t0"), type=Path)
    parser.add_argument("--keys-from", default=Path("~/rdagent-work/.env"), type=Path)
    parser.add_argument("--threads", type=int, default=16, help="LightGBM threads per evaluation")
    parser.add_argument("--leak-cut", default="11:00", help="intraday cut time of the leak check")
    args = parser.parse_args(argv)

    bundle = args.bundle.expanduser().resolve()
    workdir = args.workdir.expanduser().resolve()
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("status") != "complete" or manifest.get("kind") != "t0":
        print(f"error: {bundle} is not a complete T0 bundle", file=sys.stderr)
        return 2
    try:
        import rdagent
    except ImportError:
        print("error: run this inside the RD-Agent conda env (pip install rdagent)", file=sys.stderr)
        return 2
    import importlib.metadata
    import importlib.util

    installed = importlib.metadata.version("rdagent")
    if installed != manifest["rdagent_version"]:
        print(f"error: rdagent {installed} is installed; the bundle targets {manifest['rdagent_version']}",
              file=sys.stderr)
        return 2
    for module, package in (("lightgbm", "lightgbm"), ("tables", "tables"), ("pyarrow", "pyarrow")):
        if importlib.util.find_spec(module) is None:
            print(f"error: {module} is missing. Run: pip install {package}", file=sys.stderr)
            return 2

    # rdagent 1.0.0 installs without an __init__.py, so it is a namespace package and __file__ is None.
    package_root = Path(next(iter(rdagent.__path__))).resolve()
    import hashlib

    settings = {
        "bundle": manifest.get("fingerprint"),
        "threads": args.threads,
        "cut": args.leak_cut,
        "lib": {name: hashlib.sha256((bundle / name).read_bytes()).hexdigest() for name in LIB_FILES},
    }
    retired = retire_stale_cache(workdir, settings)
    if retired is not None:
        print(f"settings changed: moved RD-Agent's result cache to {retired} (delete it when done)")

    rows = convert_data(bundle, workdir, bundle / "README.md")
    data = workdir / "git_ignore_folder"
    shutil.copyfile(bundle / manifest["base"]["file"], data / "rquant_t0_base.parquet")
    shutil.copyfile(bundle / manifest["reference"]["file"], data / "rquant_reference_factors.parquet")
    lib = workdir / "lib"
    lib.mkdir(parents=True, exist_ok=True)
    for source, target in LIB_FILES.items():
        shutil.copyfile(bundle / source, lib / target)
    sys.path.insert(0, str(lib))
    import rquant_t0_eval

    templates = write_templates(
        package_root, workdir / "tpl", (bundle / "features.md").read_text(encoding="utf-8"),
        rquant_t0_eval.PROMPT_METRICS,
    )
    patch_embedding_batches(package_root / "oai" / "backend" / "litellm.py")

    keys = key_lines(workdir / ".env", args.keys_from.expanduser())
    template = (bundle / "rdagent.env").read_text(encoding="utf-8")
    env_path = workdir / ".env"
    env_source = workdir / ".env.t0-template"
    env_source.write_text(env_text(template, keys, workdir, args.threads, args.leak_cut), encoding="utf-8")
    write_env(env_source, env_path)
    env_source.unlink()
    runner = workdir / "run_t0.sh"
    runner.write_text(
        "#!/usr/bin/env bash\n"
        "# Start RD-Agent's factor loop on the T0 minute model: bash run_t0.sh [loops]\n"
        f'cd "{workdir}"\n'
        f'export PYTHONPATH="{lib}${{PYTHONPATH:+:$PYTHONPATH}}"\n'
        'rdagent fin_factor --loop-n "${1:-20}" 2>&1 | tee -a fin_factor_t0.log\n',
        encoding="utf-8",
        newline="\n",
    )
    runner.chmod(0o755)

    # Import the runner the way RD-Agent will, with the .env loaded, to catch missing pieces before a paid run.
    check = subprocess.run(
        [sys.executable, "-c",
         "from dotenv import load_dotenv; load_dotenv('.env'); import json, rquant_t0_rdagent as r; "
         "print(json.dumps(r.describe()))"],
        cwd=workdir, env={**os.environ, "PYTHONPATH": str(lib)}, capture_output=True, text=True,
    )
    for target, count in rows.items():
        print(f"{target}: {count} rows")
    print("prompt overrides:\n  " + "\n  ".join(str(path) for path in templates))
    if check.returncode != 0:
        print("error: RD-Agent cannot load the T0 runner:\n" + check.stderr[-3000:], file=sys.stderr)
        return 1
    print(f"T0 runner OK: {check.stdout.strip().splitlines()[-1]}")
    blank = [line.split("=", 1)[0] for line in keys if line.endswith("=")]
    if blank:
        print(f"Fill in {', '.join(blank)} in {env_path}")
    print(f"Start mining with: bash {runner} 20   (log: {workdir / 'fin_factor_t0.log'})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
