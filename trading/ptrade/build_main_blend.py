"""Bundle the main-board blend (jq240 + size_value_china on RQuant's ``main`` universe) into pasteable PTrade files.

The blend scores Shanghai 60xxxx and Shenzhen 00xxxx stocks with two exported LightGBM windows,
``trading/qmt/models/lgb_jq240_main.json`` and ``trading/qmt/models/lgb_size_value_china_main.json`` (``trading/qmt/export_model.py``), and
averages their daily z-scores as ``scripts/analysis/blend_runs.py`` does. The bundles reuse the jq240 port
(``trading/qmt/build_jq240.py``: the jq240 pandas reference, the PTrade data adapter, ``lgb_numpy`` and the live strategy) and
add, rewritten the same way:

* the size_value_china constants (``rquant.factors.libraries.size_value_china``) and its pandas reference
  (``tests/panel_reference/size_value_china.py``, kept equal to the KunQuant library by the test suite);
* ``rquant.data.ch4_factors.CH4FactorBuilder``, which turns PTrade's all-A data into the CH-3/CH-4 factor returns;
* ``trading/ptrade/runtime/svc_inputs.py`` (the size_value_china inputs, scoring and the blend).

Outputs:

* ``trading/ptrade/generated/main_blend_research_parity.py``: for one PTrade research notebook cell; scores AS_OF and compares
  with RQuant's backtest scores of that day (``tests/data/main_blend_parity_202610.parquet``);
* ``trading/ptrade/generated/microcap_blend_ptrade_live.py``: the live strategy (``trading/ptrade/runtime/ptrade_live.py``
  with LIVE_UNIVERSE "main", top 50, drop 5, no rank exit, planned the afternoon before from the closing snapshots, and
  ``trading/ptrade/runtime/main_live.py``'s scoring), dry run, with the blend's scores kept only inside the day's 300
  smallest tradable stocks (``trading/ptrade/runtime/microcap_live.py``; PR #36's
  ``microcap_model``), the start-up self-check that holds back every order until PTrade reproduces RQuant's scores of
  PARITY_DAY (``runtime/self_check.py``) and the daily report (``runtime/live_report.py``).

Usage: ``python trading/ptrade/build_main_blend.py``.
"""

from __future__ import annotations

import ast
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "trading" / "qmt"))

import build_jq240 as jq  # noqa: E402

JQ240_MODEL = ROOT / "trading" / "qmt" / "models" / "lgb_jq240_main.json"
SVC_MODEL = ROOT / "trading" / "qmt" / "models" / "lgb_size_value_china_main.json"
SVC_LIBRARY = ROOT / "src" / "rquant" / "factors" / "libraries" / "size_value_china.py"
SVC_CONSTANTS = ("MONTH", "HALF_YEAR", "YEAR", "TURNOVER_DAYS", "CH3", "CH4", "FITS", "SIZE_VALUE_CHINA",
                 "SIZE_VALUE_CHINA_NAMES")
SVC_REFERENCE = ROOT / "tests" / "panel_reference" / "size_value_china.py"
CH4_SOURCE = ROOT / "src" / "rquant" / "data" / "ch4_factors.py"
PARITY_SCORES = ROOT / "tests" / "data" / "main_blend_parity_202610.parquet"
PARITY_DAY = "2026-10-21"
PARITY_POOL = ROOT / "tests" / "data" / "microcap_pool_20261021.txt"
MICROCAP_POOL_NAMES = ("MICROCAP_POOL", "MICROCAP_MIN_AMOUNT", "MICROCAP_AMOUNT_DAYS", "MICROCAP_AMOUNT_MIN_DAYS",
                       "MICROCAP_MIN_PRICE", "microcap_pool")
RUNTIME = ROOT / "trading" / "ptrade" / "runtime"
PARITY_OUTPUT = ROOT / "trading" / "ptrade" / "generated" / "main_blend_research_parity.py"
MICROCAP_OUTPUT = ROOT / "trading" / "ptrade" / "generated" / "microcap_blend_ptrade_live.py"
# The live strategy's settings for the blend, as backtested (top 50, at most 5 swaps a day, no rank exit), and the
# afternoon plan from the closing snapshots: once the bars are in (09:10), the morning plan of 3,200 stocks and two
# models takes about 16 minutes, too late for the 09:21 auction (2026-11-25 and 11-26: done 09:26).
LIVE_SETTINGS = (
    ('LIVE_UNIVERSE = "sh_main"', 'LIVE_UNIVERSE = "main"'),
    ("LIVE_TOPK = 30", "LIVE_TOPK = 50"),
    ("LIVE_N_DROP = 3", "LIVE_N_DROP = 5"),
    ("LIVE_EXIT_RANK_PCT = 0.7", "LIVE_EXIT_RANK_PCT = None"),
    ("LIVE_SNAPSHOT_AT = ()", 'LIVE_SNAPSHOT_AT = ("15:10", "15:40", "16:10")'),
)


def svc_constants() -> str:
    """The size_value_china catalog constants, as plain assignments, in file order."""
    tree = ast.parse(SVC_LIBRARY.read_text(encoding="utf-8"))
    kept = []
    for node in tree.body:
        target = None
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = getattr(node.targets[0], "id", None)
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            target = getattr(node.target, "id", None)
            node = ast.Assign(targets=[node.target], value=node.value)
        if target in SVC_CONSTANTS:
            kept.append(node)
    found = {node.targets[0].id for node in kept}
    if found != set(SVC_CONSTANTS):
        raise ValueError(f"{SVC_LIBRARY.name} lacks {sorted(set(SVC_CONSTANTS) - found)}")
    module = ast.fix_missing_locations(ast.Module(body=kept, type_ignores=[]))
    return f"# From {SVC_LIBRARY.relative_to(ROOT).as_posix()}\n" + ast.unparse(module)


def svc_core() -> str:
    """size_value_china (constants and pandas reference) and the CH-4 factor builder, for Python 3.11."""
    parts = [svc_constants(), jq._module_source(SVC_REFERENCE), jq._module_source(CH4_SOURCE)]
    return "\n\n".join(parts)


def expected_scores(path: Path = PARITY_SCORES, day: str = PARITY_DAY) -> str:
    """EXPECTED = {model: {instrument: score}} for ``day`` from RQuant's backtest scores, as compact literals."""
    import pandas as pd

    frame = pd.read_parquet(path)
    frame = frame[pd.to_datetime(frame["datetime"]) == pd.Timestamp(day)].sort_values("instrument")
    if frame.empty:
        raise ValueError(f"No scores for {day} in {path}")
    lines = [
        "def _scores(text):",
        "    return dict((item.split(':')[0], float(item.split(':')[1])) for item in text.split(','))",
        "",
        f"# RQuant's walk-forward scores of {day} (jq240 and size_value_china on main, and their blend).",
        "EXPECTED = {",
    ]
    for name in ("jq240", "svc", "blend"):
        text = ",".join(f"{code}:{value:.7g}" for code, value in zip(frame["instrument"], frame[name], strict=True))
        lines.append(f"    {name!r}: _scores({text!r}),")
    lines.append("}")
    return "\n".join(lines)


def expected_pool(path: Path = PARITY_POOL) -> str:
    """EXPECTED_POOL: RQuant's micro-cap pool of PARITY_DAY (the codes the rules-r1-microcap_model run scored)."""
    codes = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    text = ",".join(codes)
    return f"# RQuant's micro-cap pool of {PARITY_DAY} ({len(codes)} stocks).\nEXPECTED_POOL = {text!r}.split(',')"


def self_check_parts(scores, pool: Path, day: str, models_text: str) -> list[str]:
    """SELF_CHECK (RQuant's ``scores`` of ``day``, a Series by instrument, inside the pool listed in ``pool``), the
    start-up self-check that compares against it and the daily report. The id changes with the models or the reference,
    so every new file is checked again."""
    codes = [line.strip() for line in pool.read_text(encoding="utf-8").splitlines() if line.strip()]
    kept = scores.reindex(codes).dropna()
    if len(kept) < 0.99 * len(codes):
        raise ValueError(f"{pool.name}: only {len(kept)} of {len(codes)} pool stocks have a score on {day}")
    text = ",".join(f"{code[2:]}.{code[:2]}:{value:.7g}" for code, value in kept.items())
    digest = hashlib.sha256(f"{models_text}\n{day}\n{text}".encode()).hexdigest()[:12]
    reference = "\n".join([
        f"# RQuant's scores of {day} inside its micro-cap pool ({len(kept)} stocks).",
        f"SELF_CHECK = {{'id': {digest!r}, 'day': {day.replace('-', '')!r}, 'scores': dict(",
        f"    (item.split(':')[0], float(item.split(':')[1])) for item in {text!r}.split(','))}}",
    ])
    return [reference, *((RUNTIME / name).read_text(encoding="utf-8") for name in ("self_check.py", "live_report.py"))]


def blend_reference():
    """RQuant's blend scores of PARITY_DAY, by instrument."""
    import pandas as pd

    frame = pd.read_parquet(PARITY_SCORES)
    return frame[pd.to_datetime(frame["datetime"]) == pd.Timestamp(PARITY_DAY)].set_index("instrument")["blend"]


def models() -> str:
    return f"MODEL = {jq.model_literal(JQ240_MODEL)!r}\n\nSVC_MODEL = {jq.model_literal(SVC_MODEL)!r}"


def build_parity() -> str:
    parts = [
        "# Generated by trading/ptrade/build_main_blend.py; paste the whole file into one PTrade research notebook cell.",
        jq.build(),
        svc_core(),
        models(),
        (RUNTIME / "ptrade_inputs.py").read_text(encoding="utf-8"),
        (ROOT / "trading" / "qmt" / "runtime" / "lgb_numpy.py").read_text(encoding="utf-8"),
        jq.pick(ROOT / "trading" / "qmt" / "runtime" / "paper.py", ("ranked",)),
        jq.pick(ROOT / "trading" / "qmt" / "runtime" / "paper_shell.py", ("daily_scores",)),
        (RUNTIME / "svc_inputs.py").read_text(encoding="utf-8"),
        expected_scores(),
        jq.pick(RUNTIME / "microcap_live.py", MICROCAP_POOL_NAMES),
        expected_pool(),
        (RUNTIME / "main_parity.py").read_text(encoding="utf-8"),
    ]
    source = jq._ascii("\n\n".join(parts)) + "\n"
    ast.parse(source)
    jq._check_ptrade(source, jq.PTRADE_BANNED)
    return source


def live_shell() -> str:
    source = (RUNTIME / "ptrade_live.py").read_text(encoding="utf-8")
    for old, new in LIVE_SETTINGS:
        if source.count(old) != 1:
            raise ValueError(f"ptrade_live.py must set {old!r} exactly once")
        source = source.replace(old, new)
    return source


def build_live(microcap: bool = False) -> str:
    parts = [
        "# Generated by trading/ptrade/build_main_blend.py; paste the whole file into a PTrade strategy (daily frequency).",
        jq.build(),
        svc_core(),
        models(),
        (RUNTIME / "ptrade_inputs.py").read_text(encoding="utf-8"),
        (ROOT / "trading" / "qmt" / "runtime" / "lgb_numpy.py").read_text(encoding="utf-8"),
        (ROOT / "trading" / "qmt" / "runtime" / "paper.py").read_text(encoding="utf-8"),
    ]
    parts.extend(jq.pick(path, names) for path, names in jq.PTRADE_LIVE_PICKS)
    parts.extend([
        (RUNTIME / "svc_inputs.py").read_text(encoding="utf-8"),
        live_shell(),
        (RUNTIME / "main_live.py").read_text(encoding="utf-8"),
    ])
    if microcap:
        parts.append((RUNTIME / "microcap_live.py").read_text(encoding="utf-8"))
        parts.extend(self_check_parts(blend_reference(), PARITY_POOL, PARITY_DAY, models()))
    source = jq._ascii("\n\n".join(parts)) + "\n"
    ast.parse(source)
    jq._check_ptrade(source, jq.PTRADE_LIVE_BANNED)
    if "\ndef log(" in source or "\nlog = " in source:
        raise ValueError("the live strategy must not replace PTrade's log object")
    return source


def main() -> None:
    # build_live() without microcap is the whole-main-board blend (live 2026-11-23 to 12-09); only tests build it now.
    outputs = ((PARITY_OUTPUT, build_parity()), (MICROCAP_OUTPUT, build_live(microcap=True)))
    for path, source in outputs:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding="ascii", newline="\n")
        print(f"wrote {path.relative_to(ROOT)} ({path.stat().st_size} bytes)")
    for path in (JQ240_MODEL, SVC_MODEL):
        model = json.loads(path.read_text(encoding="utf-8"))
        print(f"{path.name}: run {model['run']} year {model['prediction_year']} trees {len(model['trees'])}")


if __name__ == "__main__":
    main()
