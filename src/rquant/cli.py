from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
from collections.abc import Callable
from dataclasses import asdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from rquant.config import ProjectPaths, factor_root_for, load_config, resolve_paths
from rquant.data.alt_daily import EVENT_ENDPOINTS
from rquant.data.canonical import CanonicalBuilder
from rquant.data.collector import TushareCollector
from rquant.data.qlib_builder import QlibProviderBuilder
from rquant.data.reference import ReferenceBuilder
from rquant.errors import DataContractError, DependencyError, RQuantError
from rquant.factors.catalog import CATALOG_VERSION, FactorSet, get_catalog
from rquant.factors.engine import (
    FactorBuildConfig,
    cpp_compiler_probe,
    create_factor_engine,
    validate_factor_frame,
)
from rquant.factors.evaluation import FactorEvaluationConfig, FactorEvaluator
from rquant.integrations.rdagent import (
    DEFAULT_REFERENCE_DATES,
    DEFAULT_REFERENCE_SETS,
    MAIN_REFERENCE_SETS,
    MiningWindow,
    RDAgentExporter,
    default_mining_window,
    minute_mining_window,
)
from rquant.io import atomic_write_json, sha256_file, stable_hash
from rquant.reporting import build_report
from rquant.runs import RunContext
from rquant.universe import SUPPORTED_UNIVERSES
from rquant.workflow.backtest import (
    ENTRIES,
    RISK_MODELS,
    STRATEGIES,
    PortfolioBacktestRunner,
    PortfolioConfig,
    SignalAnalysisRunner,
)
from rquant.workflow.runner import RollingWorkflowRunner
from rquant.workflow.tasks import BUILT_IN_WORKFLOWS

EVENT_ENDPOINT_NAMES = tuple(EVENT_ENDPOINTS)
LOCKED_DEPENDENCIES = {"pyqlib": "0.9.7", "KunQuant": "0.1.11", "tushare": "1.4.29", "TA-Lib": "0.8.2"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rquant", description="RQuant A-share daily research framework")
    parser.add_argument("--root", default=".", help="Project root (default: current directory)")
    parser.add_argument("--config", default="config/default.yaml", help="Configuration path relative to project root")
    parser.add_argument(
        "--universe",
        choices=SUPPORTED_UNIVERSES,
        help=(
            "Override data.universe: csi300, main (SH/SZ main board without ST and new listings), sh_main "
            "(Shanghai main board only, same screens), a_share (main plus ChiNext and STAR, same screens) or all"
        ),
    )
    commands = parser.add_subparsers(dest="command", required=True)

    doctor = commands.add_parser("doctor", help="Validate interpreter, dependencies, token and local datasets")
    doctor.add_argument("--skip-permission-check", action="store_true", help="Do not probe Tushare endpoint access")
    doctor.set_defaults(handler=_doctor)

    data = commands.add_parser("data", help="Collect and normalize market data")
    data_commands = data.add_subparsers(dest="data_command", required=True)
    sync = data_commands.add_parser("sync", help="Incrementally fetch Tushare data")
    sync.add_argument("--through", type=_date, help="Inclusive date, YYYY-MM-DD (default: data.through)")
    sync.add_argument("--force", action="store_true", help="Refetch validated partitions")
    sync.add_argument("--no-progress", action="store_true", help="Disable the terminal progress bar")
    sync.set_defaults(handler=_data_sync, run_category="data")
    sync_fundamentals = data_commands.add_parser(
        "sync-fundamentals", help="Fetch per-stock Tushare financial statements for the research universe"
    )
    sync_fundamentals.add_argument("--through", type=_date, help="Inclusive date, YYYY-MM-DD (default: data.through)")
    sync_fundamentals.add_argument("--force", action="store_true", help="Refetch validated partitions")
    sync_fundamentals.add_argument("--no-progress", action="store_true", help="Disable the terminal progress bar")
    sync_fundamentals.set_defaults(handler=_data_sync_fundamentals, run_category="data")
    build_qlib = data_commands.add_parser(
        "build-qlib", help="Build canonical Parquet, reference data and Qlib provider"
    )
    build_qlib.set_defaults(handler=_data_build_qlib, run_category="data")
    build_reference = data_commands.add_parser(
        "build-reference", help="Rebuild only the point-in-time reference data next to the canonical bars"
    )
    build_reference.set_defaults(handler=_data_build_reference, run_category="data")
    sync_minutes = data_commands.add_parser(
        "sync-minutes", help="Fetch Tushare one-minute bars (stk_mins) of the universe's boards, one request per month"
    )
    sync_minutes.add_argument("--start", type=_date, default=date(2016, 7, 1), help="First day (default 2016-07-01)")
    sync_minutes.add_argument("--through", type=_date, help="Inclusive date, YYYY-MM-DD (default: data.through)")
    sync_minutes.add_argument(
        "--max-requests-per-minute",
        type=int,
        help="Tushare request budget (default: data.minute_requests_per_minute, else data.max_requests_per_minute)",
    )
    sync_minutes.add_argument("--workers", type=int, help="Concurrent requests (default: data.sync_workers)")
    sync_minutes.add_argument("--limit", type=int, help="Fetch only the first N planned requests (a trial run)")
    sync_minutes.add_argument("--force", action="store_true", help="Refetch validated partitions")
    sync_minutes.add_argument("--no-progress", action="store_true", help="Disable the terminal progress bar")
    sync_minutes.set_defaults(handler=_data_sync_minutes, run_category="data")
    sync_alt = data_commands.add_parser(
        "sync-alt",
        help="Fetch Tushare money flow, margin trading and Dragon-Tiger list data, one request per trading day",
    )
    sync_alt.add_argument(
        "--endpoints",
        default="moneyflow,margin_detail,top_list",
        help="Comma-separated Tushare endpoints (default moneyflow,margin_detail,top_list)",
    )
    sync_alt.add_argument("--start", type=_date, default=date(2015, 1, 1), help="First day (default 2015-01-01)")
    sync_alt.add_argument("--through", type=_date, help="Inclusive date, YYYY-MM-DD (default: data.through)")
    sync_alt.add_argument(
        "--max-requests-per-minute", type=int, help="Tushare request budget (default: data.max_requests_per_minute)"
    )
    sync_alt.add_argument("--workers", type=int, help="Concurrent requests (default: data.sync_workers)")
    sync_alt.add_argument("--force", action="store_true", help="Refetch validated partitions")
    sync_alt.add_argument("--no-progress", action="store_true", help="Disable the terminal progress bar")
    sync_alt.set_defaults(handler=_data_sync_alt, run_category="data")
    sync_events = data_commands.add_parser(
        "sync-events",
        help="Fetch Tushare analyst forecasts, earnings previews, holder events, block trades and northbound holdings",
    )
    sync_events.add_argument(
        "--endpoints",
        default=",".join(name for name in EVENT_ENDPOINT_NAMES if name != "report_rc"),
        help=f"Comma-separated Tushare endpoints of {','.join(EVENT_ENDPOINT_NAMES)} (default all but report_rc, "
        "which this account may call only 10 times a day: 2015 onwards takes weeks)",
    )
    sync_events.add_argument("--start", type=_date, default=date(2015, 1, 1), help="First day (default 2015-01-01)")
    sync_events.add_argument("--through", type=_date, help="Inclusive date, YYYY-MM-DD (default: data.through)")
    sync_events.add_argument(
        "--max-requests-per-minute", type=int, help="Tushare request budget (default: data.max_requests_per_minute)"
    )
    sync_events.add_argument("--workers", type=int, help="Concurrent requests (default: data.sync_workers)")
    sync_events.add_argument("--force", action="store_true", help="Refetch validated partitions")
    sync_events.add_argument("--no-progress", action="store_true", help="Disable the terminal progress bar")
    sync_events.set_defaults(handler=_data_sync_events, run_category="data")
    sync_oap_extra = data_commands.add_parser(
        "sync-oap-extra",
        help="Fetch what oap_extra and oap_analyst need: prices before 2009, contract liabilities, founding dates, "
        "analyst forecasts",
    )
    sync_oap_extra.add_argument(
        "--parts",
        default="early_prices,contract_liab,founding",
        help="Comma-separated parts; forecasts must be named (default early_prices,contract_liab,founding)",
    )
    sync_oap_extra.add_argument(
        "--through",
        type=_date,
        help="Inclusive date, YYYY-MM-DD (default: data.through). Keep it the same on every forecasts run: a new date "
        "fetches the newest quarter again",
    )
    sync_oap_extra.add_argument(
        "--max-requests", type=int, default=10, help="report_rc requests in this run (default 10, the daily quota)"
    )
    sync_oap_extra.add_argument(
        "--max-requests-per-minute", type=int, help="Tushare request budget (default: data.max_requests_per_minute)"
    )
    sync_oap_extra.add_argument("--workers", type=int, help="Concurrent requests (default: data.sync_workers)")
    sync_oap_extra.set_defaults(handler=_data_sync_oap_extra, run_category="data")
    build_minute_daily = data_commands.add_parser(
        "build-minute-daily", help="Turn the synced minute bars into daily intraday statistics for hf_min"
    )
    build_minute_daily.add_argument("--workers", type=int, default=8, help="Months built in parallel (default 8)")
    build_minute_daily.set_defaults(handler=_data_build_minute_daily, run_category="data")
    build_paper_minutes = data_commands.add_parser(
        "build-paper-minutes", help="Turn the synced minute bars into the daily statistics paper_alpha reads"
    )
    build_paper_minutes.add_argument("--workers", type=int, default=8, help="Months built in parallel (default 8)")
    build_paper_minutes.set_defaults(handler=_data_build_paper_minutes, run_category="data")
    build_half_hour = data_commands.add_parser(
        "build-half-hour-daily", help="Turn the synced minute bars into daily half-hour-bar fields for rdagent_screen"
    )
    build_half_hour.add_argument("--workers", type=int, default=4, help="Months built in parallel (default 4)")
    build_half_hour.set_defaults(handler=_data_build_half_hour_daily, run_category="data")

    factors = commands.add_parser("factors", help="Inspect, build and validate factor stores")
    factor_commands = factors.add_subparsers(dest="factor_command", required=True)
    catalog = factor_commands.add_parser("catalog", help="Show the locked canonical factor catalog")
    catalog.add_argument("--factor-set", choices=_factor_sets(), default="jq240")
    catalog.add_argument("--format", choices=("table", "json", "csv"), default="table")
    catalog.add_argument("--output", help="Export JSON or CSV to this path")
    catalog.set_defaults(handler=_factor_catalog)
    factor_build = factor_commands.add_parser("build", help="Compute a registered factor library and write partitions")
    factor_build.add_argument("--factor-set", choices=_factor_sets(), required=True)
    factor_build.add_argument("--start")
    factor_build.add_argument("--end")
    factor_build.add_argument(
        "--external-input",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="Register a project-local external factor input, for example style_factors=data/reference/style.parquet",
    )
    factor_build.add_argument(
        "--replace-longer-store",
        action="store_true",
        help="Allow --start/--end to replace an existing store that covers more days (a build never appends)",
    )
    factor_build.set_defaults(handler=_factor_build, run_category="factors-build")
    factor_validate = factor_commands.add_parser("validate", help="Validate stored factor columns and ordering")
    factor_validate.add_argument("--factor-set", choices=_factor_sets(), required=True)
    factor_validate.set_defaults(handler=_factor_validate, run_category="factors-validate")
    factor_evaluate = factor_commands.add_parser(
        "evaluate", help="Compute IC and benchmark-adjusted long/short-side effectiveness"
    )
    factor_evaluate.add_argument("--factor-set", choices=_factor_sets(), required=True)
    factor_evaluate.add_argument("--horizon", choices=("1d", "5d", "20d"), required=True)
    factor_evaluate.add_argument("--start", type=_date)
    factor_evaluate.add_argument("--end", type=_date)
    factor_evaluate.add_argument("--quantile", type=float, default=0.2)
    factor_evaluate.add_argument("--min-cross-section", type=int, default=20)
    factor_evaluate.add_argument("--min-effective-days", type=int, default=20)
    factor_evaluate.set_defaults(handler=_factor_evaluate, run_category="factors-evaluate")

    walk = commands.add_parser(
        "walk-forward",
        help="Roll a qrun workflow over calendar years with Qlib's RollingGen and TrainerR (out-of-sample)",
    )
    workflow = walk.add_mutually_exclusive_group(required=True)
    workflow.add_argument(
        "--model",
        choices=tuple(BUILT_IN_WORKFLOWS),
        help="A built-in workflow (src/rquant/workflow/workflows/<model>.yaml)",
    )
    workflow.add_argument("--workflow", help="A qrun workflow file whose task is rolled")
    walk.add_argument("--horizon", choices=("1d", "5d", "20d"), help="Override the workflow's label horizon")
    walk.add_argument("--factor-set", choices=_factor_sets(), help="Override the workflow's factor set")
    walk.add_argument(
        "--size-neutral-label",
        action="store_true",
        help="Train on the return minus the mean return of the stock's market-value decile that day",
    )
    walk.add_argument(
        "--predict-every-day",
        action="store_true",
        help="Keep every day's predictions of a 5d run, not only those of every fifth trading day",
    )
    walk.add_argument("--first-year", type=int)
    walk.add_argument("--last-year", type=int)
    walk.add_argument("--through", type=_date, help="Inclusive date, YYYY-MM-DD (default: data.through)")
    walk.add_argument(
        "--seed",
        type=int,
        help="Override workflow.seed (the model's random seed); runs that differ only in seed can be averaged with "
        "scripts/analysis/blend_runs.py",
    )
    walk.add_argument(
        "--exclude-factors",
        type=lambda value: [name.strip() for name in value.split(",") if name.strip()],
        default=[],
        metavar="NAME,NAME",
        help="Train without these canonical columns of the factor set (scripts/analysis/class_test.py)",
    )
    walk.add_argument(
        "--resume",
        action="store_true",
        help="Continue the newest unfinished run of this same command, configuration, inputs and code from its last "
        "finished window; start a new run when there is none. Do not use it while that run is still going",
    )
    walk.set_defaults(handler=_walk_forward, run_category="walk-forward")

    report = commands.add_parser("report", help="Run portfolio backtest and build the report for a walk-forward run")
    report.add_argument("run_id")
    report.add_argument("--topk", type=int, help="Override backtest.topk")
    report.add_argument("--n-drop", type=int, help="Override backtest.n_drop")
    report.add_argument("--rebalance-days", type=int, help="Override backtest.rebalance_days")
    report.add_argument(
        "--strategy",
        choices=STRATEGIES,
        help="Override backtest.strategy: equal-weight top-K, Qlib enhanced indexing with a risk model, or score-line "
        "(equal weight across every stock above --min-score-z, cash when none passes)",
    )
    report.add_argument(
        "--risk-model",
        choices=RISK_MODELS,
        help="Override backtest.enhanced_indexing.risk_model: PCA factors of past returns, or Shenwan industries + "
        "CNE6 styles from the barra_cne6 store (industry and size limits)",
    )
    report.add_argument(
        "--entry",
        choices=ENTRIES,
        help="Override backtest.entry: trade each signal at the next open (default) or at the signal day's own close "
        "(an upper bound for scoring near the close and buying in the closing auction)",
    )
    report.add_argument(
        "--max-open-gap",
        type=float,
        help="Override backtest.max_open_gap: with --entry open, skip buying stocks that open more than this fraction "
        "above their previous close (e.g. 0.03); the next-ranked tradable stock is bought instead",
    )
    report.add_argument(
        "--min-score-z",
        type=float,
        help="Override backtest.min_score_z: buy only stocks whose score is at least this many standard deviations "
        "above the day's mean score (e.g. 3); a skipped buy stays in cash",
    )
    report.add_argument(
        "--exit-rank-pct",
        type=float,
        help="Override backtest.exit_rank_pct: also sell every holding that ranks outside the day's top fraction "
        "(e.g. 0.2 = top 20%%) and replace it",
    )
    report.add_argument(
        "--signal-only",
        action="store_true",
        help="Score the predictions (Qlib SigAnaRecord IC / Rank IC) and summarise feature importance, without the "
        "portfolio backtest",
    )
    target = report.add_mutually_exclusive_group()
    target.add_argument(
        "--copy-to",
        metavar="NEW_RUN_ID",
        help="Copy the run's predictions to this new run and report there, leaving RUN_ID as it is "
        "(e.g. RUN_ID-top30-drop3)",
    )
    target.add_argument(
        "--overwrite", action="store_true", help="Replace a report this run already has with other portfolio settings"
    )
    report.set_defaults(handler=_report, run_category="report")

    rdagent = commands.add_parser("rdagent", help="Exchange data with Microsoft RD-Agent factor mining")
    rdagent_commands = rdagent.add_subparsers(dest="rdagent_command", required=True)
    rdagent_export = rdagent_commands.add_parser(
        "export", help="Write daily price/volume data and settings for RD-Agent fin_factor, cut at the mining end"
    )
    rdagent_export.add_argument(
        "--mining-end",
        type=_date,
        default=date(2021, 12, 31),
        help="Last date RD-Agent may see, YYYY-MM-DD (default 2021-12-31); later data is the holdout",
    )
    rdagent_export.add_argument("--output", help="Bundle directory (default: <data_root>/rdagent)")
    rdagent_export.add_argument(
        "--debug-instruments", type=int, default=100, help="Instruments in RD-Agent's quick debug data (default 100)"
    )
    rdagent_export.add_argument(
        "--reference-sets",
        default="auto",
        help="Built factor sets RD-Agent's new factors must differ from, comma-separated ('' for none; default "
        f"{','.join(MAIN_REFERENCE_SETS)} on main/sh_main, else {','.join(DEFAULT_REFERENCE_SETS)})",
    )
    rdagent_export.add_argument(
        "--baseline-set",
        default="jq240",
        help="Built factor set RD-Agent's backtests use in place of its 20 Alpha158 features ('' keeps Alpha158; "
        "default jq240)",
    )
    rdagent_export.add_argument(
        "--minute-daily",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Export the daily statistics of one-minute bars as minute_daily.h5 (default on; needs "
        "`rquant data build-minute-daily`)",
    )
    rdagent_export.add_argument(
        "--intraday-minutes",
        type=int,
        default=30,
        help="Also export one-minute bars aggregated to bars of this length as intraday_bars.h5; 0 for none "
        "(default 30)",
    )
    rdagent_export.add_argument(
        "--alt-data",
        default="",
        help="Also export synced alternative data as <name>.h5, comma-separated from moneyflow, margin, top_list "
        "(default none; needs `rquant data sync-alt`)",
    )
    rdagent_export.add_argument(
        "--train-start",
        type=_date,
        help="First training day (default 2016-10-01 with minute data, else data.formal_start)",
    )
    rdagent_export.add_argument(
        "--valid-start",
        type=_date,
        help="First validation day (default: two years before the mining end's year with minute data, else four)",
    )
    rdagent_export.add_argument(
        "--test-start",
        type=_date,
        help="First test day; RD-Agent picks factors on the test years (default: the year before the mining end's "
        "with minute data, else two years before)",
    )
    rdagent_export.add_argument(
        "--workers", type=int, default=8, help="Processes aggregating minute bars (default 8)"
    )
    rdagent_export.add_argument(
        "--reference-dates",
        type=int,
        default=DEFAULT_REFERENCE_DATES,
        help=f"Trading days sampled for the novelty screen's correlations (default {DEFAULT_REFERENCE_DATES})",
    )
    rdagent_export.set_defaults(handler=_rdagent_export, run_category="rdagent-export")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.handler(args) or 0)
    except (RQuantError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("error: interrupted", file=sys.stderr)
        return 130


def _factor_sets() -> tuple[str, ...]:
    return get_catalog().factor_sets()


def _factor_external_inputs(args: argparse.Namespace) -> tuple[tuple[str, str], ...]:
    root = _root(args)
    parsed: dict[str, str] = {}
    for raw in args.external_input:
        name, separator, value = raw.partition("=")
        if not separator or not name or not value:
            raise ValueError(f"Invalid --external-input {raw!r}; expected NAME=PATH")
        if name in parsed:
            raise ValueError(f"Duplicate --external-input name: {name}")
        path = Path(value).expanduser()
        if not path.is_absolute():
            path = root / path
        path = path.resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"External factor input escapes the project root: {path}")
        parsed[name] = str(path)
    return tuple(parsed.items())


def _root(args: argparse.Namespace) -> Path:
    return Path(args.root).expanduser().resolve()


def _config(args: argparse.Namespace) -> tuple[dict[str, Any], ProjectPaths]:
    root = _root(args)
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = root / config_path
    config = load_config(config_path)
    if getattr(args, "universe", None):
        config.setdefault("data", {})["universe"] = args.universe
    paths = resolve_paths(config, root)
    paths.create_runtime_dirs()
    return config, paths


def _run(
    args: argparse.Namespace,
    action: Callable[[RunContext, dict[str, Any], ProjectPaths], dict[str, Any]],
) -> int:
    config, paths = _config(args)
    run_category = getattr(args, "run_category", None)
    runs_root = paths.runs / run_category if run_category else paths.runs
    run = RunContext(runs_root, list(sys.argv if sys.argv else ["rquant"]), config)
    run.add_input("dependencies", _dependency_versions())
    try:
        result = action(run, config, paths)
        run.add_output("result", result)
        run.complete()
    except BaseException as exc:
        run.fail(exc)
        raise
    print(
        json.dumps(
            {"run_id": run.run_id, "run_directory": str(run.directory), "result": result}, ensure_ascii=False, indent=2
        )
    )
    return 0


def _doctor(args: argparse.Namespace) -> int:
    root = _root(args)
    checks: list[dict[str, Any]] = []

    def record(name: str, ok: bool, detail: Any, *, required: bool = True) -> None:
        checks.append({"name": name, "ok": ok, "required": required, "detail": detail})

    record("python", sys.version_info[:2] == (3, 11), platform.python_version())
    versions = _dependency_versions()
    for package, expected in LOCKED_DEPENDENCIES.items():
        actual = versions.get(package)
        record(package, actual == expected, {"expected": expected, "actual": actual})
    for module in ("qlib", "KunQuant", "tushare", "lightgbm", "talib"):
        try:
            importlib.import_module(module)
            record(f"import:{module}", True, "ok")
        except Exception as exc:
            record(f"import:{module}", False, f"{type(exc).__name__}: {exc}")
    compiler_name, compiler_command, compiler_env = cpp_compiler_probe()
    try:
        compiler = subprocess.run(compiler_command, capture_output=True, env=compiler_env, check=False)
    except OSError as exc:
        record(compiler_name, False, f"missing: {exc}")
    else:
        # cl.exe writes its version banner to stderr in the console (OEM) code page; clang++ writes to stdout.
        streams = (compiler.stderr, compiler.stdout) if sys.platform == "win32" else (compiler.stdout, compiler.stderr)
        encoding = "oem" if sys.platform == "win32" else "utf-8"
        banner = next((stream for stream in streams if stream), b"").decode(encoding, errors="replace")
        record(
            compiler_name,
            compiler.returncode == 0,
            banner.splitlines()[0] if banner else "missing",
        )
    token = os.environ.get("TUSHARE_TOKEN")
    record("TUSHARE_TOKEN", bool(token), "set" if token else "missing")
    catalog = get_catalog()  # tests/data/factor_catalog.csv locks its content
    record(
        "factor_catalog", bool(catalog.specs), {"columns": len(catalog.specs), "fingerprint": catalog.fingerprint}
    )
    # An editable install of another checkout would run that checkout's code on this project's data.
    record("rquant_source", *_runs_this_checkout(root), required=False)
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = root / config_path
    record("config", config_path.exists(), str(config_path))
    for label, path in {
        "raw_manifest": root / "data/raw/sync_manifest.json",
        "canonical_manifest": root / "data/canonical/manifest.json",
        "qlib_manifest": root / "data/qlib/manifest.json",
    }.items():
        record(label, path.exists(), str(path), required=False)
    if token and versions.get("tushare") == LOCKED_DEPENDENCIES["tushare"] and not args.skip_permission_check:
        ok, detail = _probe_tushare_permissions(token)
        record("tushare_permissions", ok, detail)
    elif args.skip_permission_check:
        record("tushare_permissions", True, "skipped by request", required=False)
    else:
        record("tushare_permissions", False, "not checked because tushare or TUSHARE_TOKEN is missing")
    payload = {"status": "ok" if all(item["ok"] for item in checks if item["required"]) else "failed", "checks": checks}
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if payload["status"] == "ok" else 1


def _runs_this_checkout(root: Path) -> tuple[bool, str]:
    package = Path(__file__).resolve().parent
    return package == (root / "src" / "rquant").resolve(), str(package)


def _probe_tushare_permissions(token: str) -> tuple[bool, dict[str, Any]]:
    try:
        import tushare as ts
    except ImportError as exc:
        return False, {"error": str(exc)}
    today = date.today()
    recent = (today - timedelta(days=14)).strftime("%Y%m%d")
    end = today.strftime("%Y%m%d")
    probes = {
        "stock_basic": {"exchange": "", "list_status": "L", "limit": 1},
        "trade_cal": {"exchange": "SSE", "start_date": recent, "end_date": end},
        "daily": {"ts_code": "000001.SZ", "start_date": recent, "end_date": end},
        "adj_factor": {"ts_code": "000001.SZ", "start_date": recent, "end_date": end},
        "daily_basic": {"ts_code": "000001.SZ", "start_date": recent, "end_date": end},
        "stk_limit": {"ts_code": "000001.SZ", "start_date": recent, "end_date": end},
        "index_daily": {"ts_code": "399300.SZ", "start_date": recent, "end_date": end},
        "index_weight": {"index_code": "399300.SZ", "start_date": recent, "end_date": end},
        "index_member_all": {"is_new": "N", "limit": 1},
        "namechange": {"ts_code": "000001.SZ", "limit": 1},
    }
    client = ts.pro_api(token)
    failures: dict[str, str] = {}
    for endpoint, query in probes.items():
        try:
            method = getattr(client, endpoint, None)
            frame = method(**query) if method else client.query(endpoint, **query)
            if frame is None:
                failures[endpoint] = "returned None"
        except Exception as exc:
            failures[endpoint] = f"{type(exc).__name__}: {exc}"
    return not failures, {"endpoints": sorted(probes), "failures": failures}


def _data_sync(args: argparse.Namespace) -> int:
    def action(run: RunContext, config: dict[str, Any], paths: ProjectPaths) -> dict[str, Any]:
        data = config.get("data", {})
        max_requests_per_minute = data.get("max_requests_per_minute", 190)
        sync_workers = data.get("sync_workers", 8)
        through = _through(args, config)
        collector = TushareCollector(paths.raw, max_requests_per_minute=max_requests_per_minute)
        run.add_input("through", through.isoformat())
        run.add_input("max_requests_per_minute", max_requests_per_minute)
        run.add_input("sync_workers", sync_workers)
        result = collector.sync(
            formal_start=_date_value(data.get("formal_start", "2010-01-01")),
            through=through,
            warmup_trading_days=int(data.get("warmup_trading_days", 300)),
            index_code=str(data.get("tushare_index_code", "399300.SZ")),
            force=args.force,
            show_progress=not args.no_progress,
            workers=sync_workers,
        )
        return result

    return _run(args, action)


def _data_sync_fundamentals(args: argparse.Namespace) -> int:
    def action(run: RunContext, config: dict[str, Any], paths: ProjectPaths) -> dict[str, Any]:
        data = config.get("data", {})
        max_requests_per_minute = data.get("max_requests_per_minute", 190)
        sync_workers = data.get("sync_workers", 8)
        start_year = int(data.get("fundamentals_start_year", 2004))
        window_years = int(data.get("fundamentals_window_years", 6))
        through = _through(args, config)
        collector = TushareCollector(paths.raw, max_requests_per_minute=max_requests_per_minute)
        run.add_input("through", through.isoformat())
        run.add_input("universe", _universe(config))
        run.add_input("fundamentals_start_year", start_year)
        run.add_input("fundamentals_window_years", window_years)
        run.add_input("max_requests_per_minute", max_requests_per_minute)
        run.add_input("sync_workers", sync_workers)
        result = collector.sync_fundamentals(
            through=through,
            start_year=start_year,
            universe=_universe(config),
            window_years=window_years,
            force=args.force,
            show_progress=not args.no_progress,
            workers=sync_workers,
        )
        # The full artifact list stays in data/raw/fundamentals_manifest.json; the run manifest keeps the summary.
        return {key: value for key, value in result.items() if key != "files"}

    return _run(args, action)


def _data_build_qlib(args: argparse.Namespace) -> int:
    def action(run: RunContext, config: dict[str, Any], paths: ProjectPaths) -> dict[str, Any]:
        canonical = CanonicalBuilder(paths.raw, paths.canonical).build()
        run.add_input("raw_fingerprint", canonical.get("raw_fingerprint"))
        reference = ReferenceBuilder(paths.raw, paths.canonical).build()
        provider = QlibProviderBuilder(paths.canonical, paths.qlib).build()
        return {"canonical": canonical, "reference": reference, "qlib": provider}

    return _run(args, action)


def _data_build_reference(args: argparse.Namespace) -> int:
    def action(run: RunContext, config: dict[str, Any], paths: ProjectPaths) -> dict[str, Any]:
        canonical_manifest = paths.canonical / "manifest.json"
        run.add_input("canonical_manifest", _fingerprint(canonical_manifest))
        with canonical_manifest.open("r", encoding="utf-8") as handle:
            canonical_raw = json.load(handle).get("raw_fingerprint")
        if canonical_raw != _fingerprint(paths.raw / "sync_manifest.json"):
            raise DataContractError("Raw sync changed after the canonical build; run `rquant data build-qlib` instead")
        return ReferenceBuilder(paths.raw, paths.canonical).build()

    return _run(args, action)


def _data_sync_minutes(args: argparse.Namespace) -> int:
    from rquant.data.minutes import plan_minute_months, sync_minutes
    from rquant.universe import BOARD_PREFIXES

    def action(run: RunContext, config: dict[str, Any], paths: ProjectPaths) -> dict[str, Any]:
        data = config.get("data", {})
        universe = _universe(config)
        if universe == "csi300":
            raise DataContractError("Minute bars are synced by board; pass --universe main (or sh_main / all)")
        prefixes = BOARD_PREFIXES.get(universe)
        through = _through(args, config)
        rate = args.max_requests_per_minute or int(
            data.get("minute_requests_per_minute", data.get("max_requests_per_minute", 190))
        )
        workers = args.workers or int(data.get("sync_workers", 8))
        requests = plan_minute_months(paths.canonical, prefixes, args.start, through)
        planned = len(requests)
        if args.limit is not None:
            requests = requests.head(args.limit)
        run.add_input("universe", universe)
        run.add_input("start", args.start.isoformat())
        run.add_input("through", through.isoformat())
        run.add_input("max_requests_per_minute", rate)
        run.add_input("sync_workers", workers)
        run.add_input("planned_requests", planned)
        collector = TushareCollector(paths.raw, max_requests_per_minute=rate)
        manifest = sync_minutes(
            collector,
            requests,
            workers=workers,
            force=args.force,
            show_progress=not args.no_progress,
            describe={
                "universe": universe,
                "start": args.start.isoformat(),
                "through": through.isoformat(),
                "planned_requests": planned,
                "limited": args.limit is not None,
            },
        )
        return manifest

    return _run(args, action)


def _data_sync_alt(args: argparse.Namespace) -> int:
    from rquant.data.alt_daily import sync_alt_daily, trading_days

    def action(run: RunContext, config: dict[str, Any], paths: ProjectPaths) -> dict[str, Any]:
        data = config.get("data", {})
        through = _through(args, config)
        endpoints = [name.strip() for name in args.endpoints.split(",") if name.strip()]
        rate = args.max_requests_per_minute or int(data.get("max_requests_per_minute", 190))
        workers = args.workers or int(data.get("sync_workers", 8))
        days = trading_days(paths.qlib, args.start, through)
        run.add_input("endpoints", endpoints)
        run.add_input("start", args.start.isoformat())
        run.add_input("through", through.isoformat())
        run.add_input("trading_days", len(days))
        collector = TushareCollector(paths.raw, max_requests_per_minute=rate)
        return sync_alt_daily(
            collector, endpoints, days, workers=workers, force=args.force, show_progress=not args.no_progress
        )

    return _run(args, action)


def _data_sync_events(args: argparse.Namespace) -> int:
    from rquant.data.alt_daily import month_starts, sync_alt_daily, trading_days

    def action(run: RunContext, config: dict[str, Any], paths: ProjectPaths) -> dict[str, Any]:
        data = config.get("data", {})
        through = _through(args, config)
        endpoints = [name.strip() for name in args.endpoints.split(",") if name.strip()]
        unknown = sorted(set(endpoints) - set(EVENT_ENDPOINTS))
        if unknown:
            raise ValueError(f"Unknown event endpoints: {', '.join(unknown)}")
        rate = args.max_requests_per_minute or int(data.get("max_requests_per_minute", 190))
        workers = args.workers or int(data.get("sync_workers", 8))
        traded = trading_days(paths.qlib, args.start, through)
        every_day = [args.start + timedelta(days=offset) for offset in range((through - args.start).days + 1)]
        run.add_input("endpoints", endpoints)
        run.add_input("start", args.start.isoformat())
        run.add_input("through", through.isoformat())
        collector = TushareCollector(paths.raw, max_requests_per_minute=rate)
        result: dict[str, Any] = {}
        for endpoint in endpoints:
            spec = EVENT_ENDPOINTS[endpoint]
            days = month_starts(args.start, through) if spec.monthly else every_day if spec.calendar_days else traded
            result = sync_alt_daily(
                collector,
                [endpoint],
                days,
                workers=1 if spec.min_interval else workers,
                force=args.force,
                show_progress=not args.no_progress,
            )
        return result

    return _run(args, action)


def _data_sync_oap_extra(args: argparse.Namespace) -> int:
    from rquant.data.oap_extra import sync_oap_extra

    def action(run: RunContext, config: dict[str, Any], paths: ProjectPaths) -> dict[str, Any]:
        data = config.get("data", {})
        through = _through(args, config)
        parts = [name.strip() for name in args.parts.split(",") if name.strip()]
        run.add_input("parts", parts)
        run.add_input("through", through.isoformat())
        return sync_oap_extra(
            paths.raw,
            parts,
            through=through,
            universe=_universe(config),
            max_requests=args.max_requests,
            max_requests_per_minute=args.max_requests_per_minute or int(data.get("max_requests_per_minute", 190)),
            workers=args.workers or int(data.get("sync_workers", 8)),
        )

    return _run(args, action)


def _data_build_minute_daily(args: argparse.Namespace) -> int:
    from rquant.data.minutes import MinuteDailyBuilder

    def action(run: RunContext, config: dict[str, Any], paths: ProjectPaths) -> dict[str, Any]:
        run.add_input("minute_sync", _fingerprint(paths.raw / "stk_mins_manifest.json"))
        return MinuteDailyBuilder(paths.raw, paths.canonical).build(workers=args.workers, log=run.log)

    return _run(args, action)


def _data_build_paper_minutes(args: argparse.Namespace) -> int:
    from rquant.data.paper_minutes import PaperMinuteBuilder

    def action(run: RunContext, config: dict[str, Any], paths: ProjectPaths) -> dict[str, Any]:
        run.add_input("minute_sync", _fingerprint(paths.raw / "stk_mins_manifest.json"))
        return PaperMinuteBuilder(paths.raw, paths.canonical).build(workers=args.workers, log=run.log)

    return _run(args, action)


def _data_build_half_hour_daily(args: argparse.Namespace) -> int:
    from rquant.data.half_hour import build_half_hour_daily

    def action(run: RunContext, config: dict[str, Any], paths: ProjectPaths) -> dict[str, Any]:
        run.add_input("minute_sync", _fingerprint(paths.raw / "stk_mins_manifest.json"))
        return build_half_hour_daily(paths.raw, paths.canonical, workers=args.workers, log=run.log)

    return _run(args, action)


def _factor_catalog(args: argparse.Namespace) -> int:
    catalog = get_catalog()
    rows = catalog.rows(args.factor_set)
    if args.output:
        if args.format == "table":
            raise ValueError("--output requires --format json or csv")
        destination = Path(args.output).expanduser().resolve()
        catalog.export(destination, factor_set=args.factor_set, format=args.format)
        print(
            json.dumps(
                {
                    "output": str(destination),
                    "rows": len(rows),
                    "fingerprint": catalog.fingerprint_for(args.factor_set),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0
    if args.format == "json":
        print(
            json.dumps(
                {
                    "catalog_version": CATALOG_VERSION,
                    "fingerprint": catalog.fingerprint_for(args.factor_set),
                    "factors": rows,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0
    if args.format == "csv":
        raise ValueError("CSV output requires --output")
    headings = ("canonical_name", "source_name", "family", "ordinal", "max_lookback", "implementation", "formula")
    print("\t".join(headings))
    for row in rows:
        print("\t".join(str(row[key]) for key in headings))
    return 0


def _require_no_shorter_store(manifest_path: Path, start: str | None, end: str | None) -> None:
    """A dated build replaces the whole store, so it would drop the days outside its range."""
    if not (start or end) or not manifest_path.exists():
        return
    stored = json.loads(manifest_path.read_text(encoding="utf-8"))
    first, last = str(stored.get("start", ""))[:10], str(stored.get("end", ""))[:10]
    if (start and first and start[:10] > first) or (end and last and end[:10] < last):
        raise DataContractError(
            f"{manifest_path.parent} covers {first} to {last}; a build of {start or first} to {end or last} would "
            "replace all of it. Build without --start/--end, or pass --replace-longer-store"
        )


def _factor_build(args: argparse.Namespace) -> int:
    def action(run: RunContext, config: dict[str, Any], paths: ProjectPaths) -> dict[str, Any]:
        if not args.replace_longer_store:
            _require_no_shorter_store(paths.factors / args.factor_set / "manifest.json", args.start, args.end)
        factor_config = config.get("factors", {})
        external_inputs = _factor_external_inputs(args)
        engine = create_factor_engine(
            paths.cache,
            FactorBuildConfig(
                factor_set=args.factor_set,
                dtype=str(factor_config.get("dtype", "double")),
                input_layout=str(factor_config.get("input_layout", "TS")),
                output_layout=str(factor_config.get("output_layout", "TS")),
                workers=int(factor_config.get("workers", 4)),
                graph_outputs=int(factor_config.get("graph_outputs", 20)),
                universe=_universe(config),
                external_inputs=external_inputs,
            ),
        )
        run.add_input("catalog_fingerprint", get_catalog().fingerprint_for(args.factor_set))
        run.add_input("external_inputs", dict(external_inputs))
        return engine.build_from_canonical(paths.canonical, paths.factors, start=args.start, end=args.end)

    return _run(args, action)


def _factor_validate(args: argparse.Namespace) -> int:
    def action(run: RunContext, config: dict[str, Any], paths: ProjectPaths) -> dict[str, Any]:
        try:
            import pandas as pd
        except ImportError as exc:
            raise DependencyError("pandas and pyarrow are required to validate factor Parquet") from exc
        factor_set: FactorSet = args.factor_set
        factor_root = paths.factors / factor_set
        manifest_path = factor_root / "manifest.json"
        if not manifest_path.exists():
            raise DataContractError(f"Factor manifest does not exist: {manifest_path}")
        with manifest_path.open("r", encoding="utf-8") as handle:
            manifest = json.load(handle)
        if manifest.get("status") != "complete" or manifest.get("factor_set") != factor_set:
            raise DataContractError(f"Factor manifest is not complete for {factor_set}")
        fingerprint = manifest.get("fingerprint")
        fingerprint_payload = dict(manifest)
        fingerprint_payload.pop("fingerprint", None)
        if fingerprint != stable_hash(fingerprint_payload):
            raise DataContractError("Factor manifest fingerprint is invalid")
        if manifest.get("catalog_fingerprint") != get_catalog().fingerprint_for(factor_set):
            raise DataContractError("Factor manifest catalog fingerprint is stale")
        canonical_manifest_path = paths.canonical / "manifest.json"
        with canonical_manifest_path.open("r", encoding="utf-8") as handle:
            canonical_manifest = json.load(handle)
        if manifest.get("canonical_fingerprint") != canonical_manifest.get("fingerprint"):
            raise DataContractError("Factor store was not built from the current canonical dataset")

        partitions = sorted(factor_root.glob("year=*/factors.parquet"))
        if not partitions:
            raise DataContractError(f"No factor partitions found for {factor_set}")
        actual_years = {partition.parent.name.removeprefix("year=") for partition in partitions}
        recorded_partitions = manifest.get("partitions", {})
        if actual_years != set(recorded_partitions):
            raise DataContractError("Factor partitions differ from the manifest")

        expected_columns: list[str] | None = None
        rows = 0
        first_datetime = None
        last_datetime = None
        instruments: set[str] = set()
        result: dict[str, Any] | None = None
        for partition in partitions:
            year = partition.parent.name.removeprefix("year=")
            if sha256_file(partition) != recorded_partitions[year]:
                raise DataContractError(f"Factor partition hash differs from the manifest: {partition}")
            frame = pd.read_parquet(partition)
            current = validate_factor_frame(frame, factor_set)
            if result is None:
                result = current
                expected_columns = list(frame.columns)
            elif list(frame.columns) != expected_columns:
                raise DataContractError(f"Factor column order drifted in {partition}")
            rows += len(frame)
            partition_start = frame["datetime"].min()
            partition_end = frame["datetime"].max()
            first_datetime = partition_start if first_datetime is None else min(first_datetime, partition_start)
            last_datetime = partition_end if last_datetime is None else max(last_datetime, partition_end)
            instruments.update(frame["instrument"].unique())

        if rows != manifest.get("rows"):
            raise DataContractError("Factor row count differs from the manifest")
        if len(instruments) != manifest.get("instruments"):
            raise DataContractError("Factor instrument count differs from the manifest")
        if str(first_datetime) != manifest.get("start") or str(last_datetime) != manifest.get("end"):
            raise DataContractError("Factor date coverage differs from the manifest")
        if result is None or result["columns"] != manifest.get("columns"):
            raise DataContractError("Factor column count differs from the manifest")
        result.update({"partitions": len(partitions), "rows": rows, "fingerprint": fingerprint})
        return result

    return _run(args, action)


def _factor_evaluate(args: argparse.Namespace) -> int:
    def action(run: RunContext, config: dict[str, Any], paths: ProjectPaths) -> dict[str, Any]:
        data_config = config.get("data", {})
        start = args.start or _date_value(data_config.get("formal_start", "2010-01-01"))
        factor_manifest_path = paths.factors / args.factor_set / "manifest.json"
        run.add_input("factor_manifest", _fingerprint(factor_manifest_path))
        with factor_manifest_path.open("r", encoding="utf-8") as handle:
            factor_manifest = json.load(handle)
        end = args.end or _date_value(str(factor_manifest.get("end", "")).split()[0])
        run.add_input("qlib_manifest", _fingerprint(paths.qlib / "manifest.json"))
        evaluation_config = FactorEvaluationConfig(
            factor_set=args.factor_set,
            horizon=args.horizon,
            benchmark=str(data_config.get("benchmark", "SH000300")),
            quantile=args.quantile,
            min_cross_section=args.min_cross_section,
            min_effective_days=args.min_effective_days,
        )
        run.add_input("factor_evaluation", asdict(evaluation_config) | {"start": start, "end": end})
        evaluator = FactorEvaluator(
            qlib_root=paths.qlib,
            factor_root=paths.factors,
            output_directory=run.directory,
            config=evaluation_config,
        )
        return evaluator.run(start=start, end=end)

    return _run(args, action)


def _walk_forward(args: argparse.Namespace) -> int:
    def action(run: RunContext, config: dict[str, Any], paths: ProjectPaths) -> dict[str, Any]:
        workflow = config.get("workflow", {})
        through = _through(args, config)
        first_year = args.first_year or int(workflow.get("first_prediction_year", 2013))
        last_year = args.last_year or through.year
        runner = RollingWorkflowRunner(
            qlib_root=paths.qlib,
            factor_root=paths.factors,
            run_directory=run.directory,
            workflow=args.model or Path(args.workflow).expanduser(),
            horizon=args.horizon,
            factor_set=args.factor_set,
            seed=(
                args.seed
                if args.seed is not None
                else int(workflow.get("seed", config.get("project", {}).get("seed", 42)))
            ),
            train_years=int(workflow.get("train_years", 3)),
            validation_months=int(workflow.get("validation_months", 6)),
            formal_start_year=_date_value(config.get("data", {}).get("formal_start", "2010-01-01")).year,
            universe=_universe(config),
            canonical_root=paths.canonical,
            size_neutral_label=args.size_neutral_label,
            predict_every_day=args.predict_every_day,
            exclude_factors=args.exclude_factors,
        )
        run.add_input("qlib_manifest", _fingerprint(paths.qlib / "manifest.json"))
        if args.size_neutral_label:
            run.add_input("reference_manifest", _fingerprint(paths.canonical / "reference" / "manifest.json"))
        run.add_input("factor_manifest", _fingerprint(paths.factors / runner.factor_set / "manifest.json"))
        _require_factor_universe(paths.factors / runner.factor_set / "manifest.json", _universe(config))
        run.add_input("workflow", str(runner.workflow_path))
        run.add_input("workflow_sha256", sha256_file(runner.workflow_path))
        run.add_input("through", through.isoformat())
        run.add_input("code_fingerprint", _code_fingerprint())
        if args.resume and run.continue_interrupted():
            runner.run_directory = run.directory
        return runner.run(first_year=first_year, last_year=last_year, through=through)

    return _run(args, action)


def _rdagent_export(args: argparse.Namespace) -> int:
    def action(run: RunContext, config: dict[str, Any], paths: ProjectPaths) -> dict[str, Any]:
        formal_start = _date_value(config.get("data", {}).get("formal_start", "2010-01-01"))
        minutes = bool(args.minute_daily or args.intraday_minutes)
        if minutes:
            window = minute_mining_window(args.mining_end)
        else:
            window = default_mining_window(formal_start, args.mining_end)
        window = _override_window(window, args.train_start, args.valid_start, args.test_start)
        universe = _universe(config)
        output = Path(args.output).expanduser() if args.output else paths.data / "rdagent"
        if not output.is_absolute():
            output = paths.root / output
        run.add_input("qlib_manifest", _fingerprint(paths.qlib / "manifest.json"))
        if args.reference_sets == "auto":
            reference_sets = MAIN_REFERENCE_SETS if universe in ("main", "sh_main") else DEFAULT_REFERENCE_SETS
        else:
            reference_sets = tuple(name.strip() for name in args.reference_sets.split(",") if name.strip())
        unknown = sorted(set(reference_sets) - set(_factor_sets()))
        if unknown:
            raise ValueError(f"Unknown factor sets: {', '.join(unknown)}")
        baseline_set = args.baseline_set.strip() or None
        if baseline_set is not None and baseline_set not in _factor_sets():
            raise ValueError(f"Unknown factor set: {baseline_set}")
        for name in sorted({*reference_sets, *([baseline_set] if baseline_set else [])}):
            run.add_input(f"factors_{name}", _fingerprint(paths.factors / name / "manifest.json"))
        if args.minute_daily:
            run.add_input("minute_daily", _fingerprint(paths.canonical / "minute_daily" / "manifest.json"))
        if args.intraday_minutes:
            run.add_input("stk_mins", _fingerprint(paths.raw / "stk_mins_manifest.json"))
        alt_data = tuple(name.strip() for name in args.alt_data.split(",") if name.strip())
        if alt_data:
            run.add_input("alt_daily", _fingerprint(paths.raw / "alt_daily_manifest.json"))
        exporter = RDAgentExporter(
            paths.qlib,
            output,
            universe=universe,
            factor_root=paths.factors,
            reference_sets=reference_sets,
            canonical_root=paths.canonical if args.minute_daily else None,
            raw_root=paths.raw if args.intraday_minutes else None,
            intraday_minutes=args.intraday_minutes,
            workers=args.workers,
            baseline_set=baseline_set,
            alt_root=paths.raw if alt_data else None,
            alt_data=alt_data,
        )
        manifest = exporter.export(
            window, debug_instruments=args.debug_instruments, reference_dates=args.reference_dates
        )
        return {"output": str(output), **manifest}

    return _run(args, action)


def _override_window(
    window: MiningWindow, train_start: date | None, valid_start: date | None, test_start: date | None
) -> MiningWindow:
    """Move the starts of the mining segments; each segment then ends the day before the next one starts."""
    from datetime import timedelta

    train_start = train_start or window.train_start
    valid_start = valid_start or window.valid_start
    test_start = test_start or window.test_start
    return MiningWindow(
        train_start=train_start,
        train_end=valid_start - timedelta(days=1),
        valid_start=valid_start,
        valid_end=test_start - timedelta(days=1),
        test_start=test_start,
        test_end=window.test_end,
    )


def _resolve_report_run_directory(runs_root: str | Path, run_id: str) -> Path:
    root = Path(runs_root)
    categorized = root / "walk-forward" / run_id
    if categorized.is_dir():
        return categorized
    legacy = root / run_id
    if legacy.is_dir():
        return legacy
    raise DataContractError(f"Run does not exist: {categorized}")


# What a walk-forward leaves; everything else in its directory comes from a report.
_WALK_FORWARD_FILES = ("predictions.parquet", "walk_forward.json", "feature_importance.parquet")


def _copy_walk_forward(source: Path, name: str) -> Path:
    """A new run directory next to ``source`` with its predictions and none of its reports."""
    if Path(name).name != name or name in ("", ".", ".."):
        raise DataContractError(f"--copy-to takes a run id, not a path: {name!r}")
    target = source.parent / name
    if target.exists():
        raise DataContractError(f"Run already exists: {target}")
    target.mkdir()
    for file in _WALK_FORWARD_FILES:
        if (source / file).exists():
            shutil.copy2(source / file, target / file)
    return target


def _require_same_portfolio(run_directory: Path, portfolio: dict[str, Any], run_id: str) -> None:
    """A second report with other settings would silently replace the first one's numbers."""
    path = run_directory / "backtest.json"
    if not path.exists():
        return
    before = json.loads(path.read_text(encoding="utf-8")).get("config") or {}
    now = json.loads(json.dumps(portfolio, default=str))
    changed = {key: (before[key], now[key]) for key in now if key in before and before[key] != now[key]}
    if changed:
        settings = ", ".join(f"{key} {old} -> {new}" for key, (old, new) in sorted(changed.items()))
        raise DataContractError(
            f"{run_id} already has a report with other settings ({settings}). Keep it and report into a copy with "
            f"--copy-to {run_id}-<settings>, or replace it with --overwrite"
        )


def _report(args: argparse.Namespace) -> int:
    def action(run: RunContext, config: dict[str, Any], paths: ProjectPaths) -> dict[str, Any]:
        run_directory = _resolve_report_run_directory(paths.runs, args.run_id)
        predictions_path = run_directory / "predictions.parquet"
        if not predictions_path.exists():
            raise DataContractError(f"Predictions do not exist: {predictions_path}")
        if args.signal_only:
            portfolio_options = (
                args.topk, args.n_drop, args.rebalance_days, args.strategy, args.risk_model, args.entry,
                args.max_open_gap, args.min_score_z, args.exit_rank_pct,
            )
            if any(value is not None for value in portfolio_options):
                raise DataContractError("--signal-only runs no backtest; drop the portfolio options")
            return _signal_report(run, paths, args.run_id, run_directory, predictions_path)
        backtest = config.get("backtest", {})
        portfolio_config = PortfolioConfig(
            initial_capital=float(backtest.get("initial_capital", 1_000_000)),
            topk=args.topk or int(backtest.get("topk", 50)),
            n_drop=args.n_drop or int(backtest.get("n_drop", 5)),
            benchmark=str(config.get("data", {}).get("benchmark", "SH000300")),
            trade_unit=int(backtest.get("trade_unit", 100)),
            commission_rate=float(backtest.get("commission_rate", 0.0003)),
            minimum_commission=float(backtest.get("minimum_commission", 5.0)),
            stamp_tax_before=float(backtest.get("stamp_tax_before_2023_08_28", 0.001)),
            stamp_tax_after=float(backtest.get("stamp_tax_from_2023_08_28", 0.0005)),
            impact_cost=float(backtest.get("impact_cost", 0.0)),
            impact_coefficient=float(backtest.get("impact_coefficient", 0.0)),
            universe=_walk_forward_universe(run_directory, config),
            rebalance_days=args.rebalance_days or int(backtest.get("rebalance_days", 1)),
            strategy=args.strategy or str(backtest.get("strategy", "topk-dropout")),
            entry=args.entry or str(backtest.get("entry", "open")),
            max_open_gap=args.max_open_gap if args.max_open_gap is not None else backtest.get("max_open_gap"),
            min_score_z=args.min_score_z if args.min_score_z is not None else backtest.get("min_score_z"),
            exit_rank_pct=args.exit_rank_pct if args.exit_rank_pct is not None else backtest.get("exit_rank_pct"),
            **{
                **_enhanced_indexing_options(backtest.get("enhanced_indexing") or {}),
                **({"risk_model": args.risk_model} if args.risk_model else {}),
            },
        )
        if args.copy_to:
            run_directory = _copy_walk_forward(run_directory, args.copy_to)
        elif not args.overwrite:
            _require_same_portfolio(run_directory, asdict(portfolio_config), args.run_id)
        run.add_input("walk_forward_run_id", args.run_id)
        run.add_input("walk_forward_run_directory", str(run_directory))
        run.add_input("predictions_sha256", sha256_file(predictions_path))
        run.add_input("qlib_manifest", _fingerprint(paths.qlib / "manifest.json"))
        run.add_input("portfolio", asdict(portfolio_config))
        portfolio = PortfolioBacktestRunner(
            qlib_root=paths.qlib,
            run_directory=run_directory,
            config=portfolio_config,
            reference_root=paths.canonical / "reference",
            horizon=_walk_forward_manifest(run_directory).get("horizon"),
            factor_root=factor_root_for(paths.data, portfolio_config.universe),
        ).run()
        signal = portfolio.get("signal")
        report = build_report(run_directory)
        manifest_path = run_directory / "run.json"
        if manifest_path.exists():
            with manifest_path.open("r", encoding="utf-8") as handle:
                run_manifest = json.load(handle)
            run_manifest.setdefault("outputs", {})["backtest"] = portfolio
            run_manifest["outputs"]["report"] = report
            run_manifest["report_run_id"] = run.run_id
            run_manifest["report_completed_at"] = datetime.now(timezone.utc).isoformat()
            atomic_write_json(manifest_path, run_manifest)
            with (run_directory / "run.log").open("a", encoding="utf-8") as handle:
                handle.write(f"{run_manifest['report_completed_at']} report completed run_id={run.run_id}\n")
        return {"walk_forward_run_id": args.run_id, "backtest": portfolio, "signal": signal, "report": report}

    return _run(args, action)


def _signal_report(
    run: RunContext, paths: ProjectPaths, run_id: str, run_directory: Path, predictions_path: Path
) -> dict[str, Any]:
    """``report --signal-only``: IC and feature importance of a walk-forward run, no backtest."""
    horizon = _walk_forward_manifest(run_directory).get("horizon")
    if not horizon:
        raise DataContractError(f"{run_directory / 'walk_forward.json'} does not name the run's horizon")
    run.add_input("walk_forward_run_id", run_id)
    run.add_input("walk_forward_run_directory", str(run_directory))
    run.add_input("predictions_sha256", sha256_file(predictions_path))
    run.add_input("qlib_manifest", _fingerprint(paths.qlib / "manifest.json"))
    signal = SignalAnalysisRunner(qlib_root=paths.qlib, run_directory=run_directory, horizon=str(horizon)).run()
    report = build_report(run_directory)
    manifest_path = run_directory / "run.json"
    if manifest_path.exists():
        with manifest_path.open("r", encoding="utf-8") as handle:
            run_manifest = json.load(handle)
        run_manifest.setdefault("outputs", {})["signal"] = signal
        run_manifest["outputs"]["report"] = report
        atomic_write_json(manifest_path, run_manifest)
    return {"walk_forward_run_id": run_id, "signal": signal, "report": report}


def _dependency_versions() -> dict[str, str | None]:
    packages = [*LOCKED_DEPENDENCIES, "numpy", "pandas", "pyarrow", "lightgbm", "PyYAML"]
    versions: dict[str, str | None] = {}
    for package in packages:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def _fingerprint(path: Path) -> Any:
    if not path.exists():
        raise DataContractError(f"Required manifest does not exist: {path}")
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if payload.get("status") != "complete":
        raise DataContractError(f"Manifest is not complete: {path}")
    return payload.get("fingerprint") or payload.get("catalog_fingerprint")


def _code_fingerprint() -> str:
    package = Path(__file__).resolve().parent
    files = sorted(path for path in package.rglob("*") if path.suffix in {".py", ".yaml"})
    return stable_hash({path.relative_to(package).as_posix(): sha256_file(path) for path in files})


def _through(args: argparse.Namespace, config: dict[str, Any]) -> date:
    """Resolve the inclusive end date from the command line or config; never default to the wall clock."""
    if args.through is not None:
        return args.through
    configured = config.get("data", {}).get("through")
    if configured is None:
        raise ValueError("--through is required unless data.through is set in the configuration")
    return _date_value(configured)


def _require_factor_universe(manifest_path: Path, universe: str) -> None:
    with manifest_path.open("r", encoding="utf-8") as handle:
        built = json.load(handle).get("universe", "csi300")
    if built != universe:
        raise DataContractError(
            f"Factor store {manifest_path.parent} was built for universe {built!r}, not {universe!r}; "
            "rebuild it with `rquant factors build` for this universe"
        )


ENHANCED_INDEXING_OPTIONS = {
    "risk_model": str,
    "risk_lookback_days": int,
    "risk_factors": int,
    "risk_half_life": float,
    "industry_deviation": float,
    "size_deviation": float,
    "style_deviation": float,
    "risk_aversion": float,
    "turnover_limit": float,
    "benchmark_deviation": float,
    "risk_degree": float,
}


def _enhanced_indexing_options(section: dict[str, Any]) -> dict[str, Any]:
    """PortfolioConfig fields from the ``backtest.enhanced_indexing`` config section; a null benchmark_deviation
    removes the per-stock limit."""
    unknown = sorted(set(section).difference(ENHANCED_INDEXING_OPTIONS))
    if unknown:
        raise DataContractError(f"Unknown backtest.enhanced_indexing keys: {unknown}")
    return {key: None if value is None else ENHANCED_INDEXING_OPTIONS[key](value) for key, value in section.items()}


def _walk_forward_manifest(run_directory: Path) -> dict[str, Any]:
    manifest_path = run_directory / "walk_forward.json"
    if not manifest_path.exists():
        return {}
    with manifest_path.open("r", encoding="utf-8") as handle:
        return dict(json.load(handle))


def _walk_forward_universe(run_directory: Path, config: dict[str, Any]) -> str:
    """The universe a walk-forward run trained on, so its report backtests the same universe."""
    universe = _walk_forward_manifest(run_directory).get("universe")
    return str(universe) if universe else _universe(config)


def _universe(config: dict[str, Any]) -> str:
    universe = str(config.get("data", {}).get("universe", "csi300"))
    if universe not in SUPPORTED_UNIVERSES:
        raise ValueError(f"data.universe must be one of {SUPPORTED_UNIVERSES}, got {universe!r}")
    return universe


def _date(value: str) -> date:
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected YYYY-MM-DD") from exc


def _date_value(value: Any) -> date:
    return value if isinstance(value, date) else date.fromisoformat(str(value))


if __name__ == "__main__":
    raise SystemExit(main())
