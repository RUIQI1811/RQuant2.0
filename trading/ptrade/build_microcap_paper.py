"""Bundle the micro-cap pool + GRU/(jq240 + paper_alpha) strategy into pasteable PTrade files.

The strategy is the GRU one (``trading/ptrade/build_microcap_gru.py``) with the jq240 score replaced by the mean of the
jq240 + paper_alpha LightGBM seeds (``trading/ptrade/models/lgb_paper_2026.json``, from
``trading/ptrade/export_paper.py``). The minute statistics, the peers and the correlation of paper_alpha are taken as
they are from ``rquant.data.paper_minutes`` and ``rquant.data.paper_panels``; ``trading/ptrade/runtime/paper_core.py``
computes the columns. Outputs, in ``trading/ptrade/generated/`` (about 10 MB with three GRU seeds, not kept in git):

* ``microcap_paper_research_parity<suffix>.py``: for one PTrade research notebook cell; compares the 34 columns, the
  scores, the pool and its top 50 of 2026-12-08 with RQuant's (``tests/data/paper_parity_20261208.parquet``);
* ``microcap_paper_ptrade_live<suffix>.py``: the live strategy, dry run, with the start-up self-check against the same
  day (``runtime/self_check.py``) and the daily report (``runtime/live_report.py``).

Rebuild: ``python trading/ptrade/build_microcap_paper.py`` (``--gru trading/ptrade/models/gru_minute_2026-1seed.json
--suffix _1seed`` for one GRU seed).
"""

from __future__ import annotations

import argparse
import ast
import base64
import json
import sys
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "trading" / "qmt"))
sys.path.insert(0, str(ROOT / "trading" / "ptrade"))

import build_jq240 as jq  # noqa: E402
import build_main_blend as blend  # noqa: E402
import build_microcap_gru as gru_build  # noqa: E402

RUNTIME = ROOT / "trading" / "ptrade" / "runtime"
GENERATED = ROOT / "trading" / "ptrade" / "generated"
PAPER_MODEL = ROOT / "trading" / "ptrade" / "models" / "lgb_paper_2026.json"
PARITY_DATA = ROOT / "tests" / "data" / "paper_parity_20261208.parquet"
PARITY_POOL = ROOT / "tests" / "data" / "microcap_pool1000_20261208.txt"
# The user's choice of 2026-12-23: this version picks from the 1000 smallest tradable stocks (backtest
# poolsize-pool1-gru_paper-1000); the strategy that runs now keeps microcap_live.py's 300.
POOL_SIZE = 1000
# Limits of the start-up self-check, instead of self_check.py's. PTrade's minute bars are not Tushare's: the opening
# auction is inside the 09:31 bar and Shenzhen's bars end slightly earlier. Tushare bars changed that way gave, on the
# 64 days from 2026-09-02 to 12-08, 40 to 49 of the top 50 in common and a rank correlation in the pool of at least
# 0.979, with no measurable loss of Rank IC. Bars labelled a minute off, the mistake to catch, gave 0.954 to 0.959.
SELF_CHECK_LIMITS = (("SELF_CHECK_TOP = 0.90", "SELF_CHECK_TOP = 0.76"),
                     ("SELF_CHECK_CORR = 0.95", "SELF_CHECK_CORR = 0.97"))
FACTORS = tuple(f"ppr_{ordinal:03d}" for ordinal in range(1, 35))
# The research definitions the strategy runs unchanged.
RESEARCH = (
    (ROOT / "src" / "rquant" / "data" / "paper_minutes.py", (
        "LAST", "MIN_TRADED_MINUTES", "SURGE_STD", "SURGE_WINDOW", "TIDE_HALF", "FOLLOW_FIRST", "FOLLOW_COUNT",
        "FOLLOW_GAP", "REGRESSION_LAGS", "AMPLITUDE_SHARE", "PAPER_MINUTE_FIELDS", "PAPER_MINUTE_NAMES", "_day_grids",
        "_forward_fill", "_day_stats", "_surge", "_tide", "_follow", "_lone_goose", "mean_abs_correlation",
        "_regression", "_jump_degree", "_amplitude_cut",
    )),
    (ROOT / "src" / "rquant" / "data" / "paper_panels.py", (
        "PEERS", "PEER_WINDOW", "PEER_MINIMUM", "peer_panels", "_present_mean",
    )),
)
# The closing snapshots must also carry the session's price limits.
SNAPSHOT_FIELDS = ('("preclose", "preclose_px"))',
                   '("preclose", "preclose_px"),\n                ("high_limit", "up_px"), ("low_limit", "down_px"))')


def _names(source: str) -> set[str]:
    """The names ``source`` defines at top level."""
    names = set()
    for node in ast.parse(source).body:
        if isinstance(node, ast.FunctionDef | ast.ClassDef):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            names.update(target.id for target in node.targets if isinstance(target, ast.Name))
    return names


def research_source() -> str:
    """The functions and constants of ``RESEARCH`` without annotations and docstrings."""
    parts = [f"def _dependencies():\n    return pd, np\n\n\nSLOTS = {_slots()}"]
    for path, names in RESEARCH:
        kept = []
        for node in jq._Rewriter().visit(ast.parse(path.read_text(encoding="utf-8"))).body:
            target = getattr(node, "name", None) or (node.targets[0].id if isinstance(node, ast.Assign) else None)
            if target in names:
                kept.append((target, node))
        missing = set(names) - {target for target, _ in kept}
        if missing:
            raise ValueError(f"{path.name} lacks {sorted(missing)}")
        module = ast.fix_missing_locations(ast.Module(body=[node for _, node in kept], type_ignores=[]))
        parts.append(f"# From {path.relative_to(ROOT).as_posix()}\n" + ast.unparse(module))
    return "\n\n\n".join(parts)


def _slots() -> int:
    from rquant.data.minutes import SLOTS

    return SLOTS


def paper_parts() -> list[str]:
    return [research_source(), (RUNTIME / "paper_core.py").read_text(encoding="utf-8")]


def base_parts() -> list[str]:
    """The jq240 core, PTrade's data adapter, the tree scorer and the GRU's functions."""
    return [
        jq.build(),
        "import time",
        (RUNTIME / "ptrade_inputs.py").read_text(encoding="utf-8"),
        (ROOT / "trading" / "qmt" / "runtime" / "lgb_numpy.py").read_text(encoding="utf-8"),
        (RUNTIME / "gru_core.py").read_text(encoding="utf-8"),
    ]


def runtime() -> dict:
    """The strategy's functions, executed as they are bundled."""
    scope: dict = {}
    exec("\n\n".join([*base_parts(), *paper_parts()]), scope)  # noqa: S102 - our own source
    return scope


def models(paper_path: Path, gru_path: Path) -> str:
    paper = json.loads(paper_path.read_text(encoding="utf-8"))
    paper = {key: paper[key] for key in ("run", "prediction_year", "fit_period", "features", "mean", "std", "seeds")}
    gru = json.loads(gru_path.read_text(encoding="utf-8"))
    gru.pop("verify", None)
    return f"PAPER_MODEL = {paper!r}\n\nGRU_MODEL = {gru!r}"


def expected(path: Path = PARITY_DATA) -> str:
    """EXPECTED (union, gru, blend scores) and expected_factors() (names and the 34 columns) as compact literals."""
    import pandas as pd

    frame = pd.read_parquet(path).sort_values("instrument")
    lines = [
        "def _scores(text):",
        "    return dict((item.split(':')[0], float(item.split(':')[1])) for item in text.split(',') if item)",
        "",
        "# RQuant's scores and factor values of the day: the exported LightGBM and GRU seeds and their blend.",
        "EXPECTED = {",
    ]
    for name in ("union", "gru", "blend"):
        rows = frame[["instrument", name]].dropna()
        text = ",".join(f"{code}:{value:.7g}" for code, value in rows.itertuples(index=False))
        lines.append(f"    {name!r}: _scores({text!r}),")
    values = frame[list(FACTORS)].to_numpy(dtype="<f4")
    packed = base64.b64encode(zlib.compress(np.ascontiguousarray(values).tobytes(), 9)).decode("ascii")
    lines += [
        "}",
        f"EXPECTED_CODES = {','.join(frame['instrument'])!r}.split(',')",
        f"EXPECTED_FACTORS = {packed!r}",
        "",
        "",
        "def expected_factors():",
        "    import base64",
        "    import zlib",
        "    data = np.frombuffer(zlib.decompress(base64.b64decode(EXPECTED_FACTORS)), dtype='<f4')",
        "    return EXPECTED_CODES, data.reshape(len(EXPECTED_CODES), -1).astype(float)",
    ]
    return "\n".join(lines)


def _finish(parts: list[str], banned: tuple[str, ...]) -> str:
    # The research functions keep their names; none may replace, or be replaced by, one of the other parts'.
    owned = _names(research_source())
    for part in parts:
        if part == research_source():
            continue
        clash = owned & _names(part)
        if clash:
            raise ValueError(f"the bundle defines {sorted(clash)} twice")
    return gru_build._finish(parts, banned)


def build_parity(paper_path: Path = PAPER_MODEL, gru_path: Path = gru_build.GRU_MODEL,
                 data: Path = PARITY_DATA, pool: Path = PARITY_POOL) -> str:
    parts = [
        "# Generated by trading/ptrade/build_microcap_paper.py; paste the whole file into one PTrade research notebook"
        " cell.",
        *base_parts(),
        models(paper_path, gru_path),
        *paper_parts(),
        jq.pick(ROOT / "trading" / "qmt" / "runtime" / "paper.py", ("ranked",)),
        expected(data),
        with_pool_size(jq.pick(RUNTIME / "microcap_live.py", blend.MICROCAP_POOL_NAMES)),
        blend.expected_pool(pool).replace(blend.PARITY_DAY, gru_build.PARITY_DAY),
        jq.pick(RUNTIME / "main_parity.py", gru_build.COMPARE_NAMES),
        "def rq_log(key, value=''):\n    log(key, value)",
        (RUNTIME / "paper_parity.py").read_text(encoding="utf-8"),
    ]
    return _finish(parts, jq.PTRADE_BANNED)


def with_pool_size(source: str) -> str:
    """``source`` (microcap_live.py or what jq.pick took of it) with this version's pool size."""
    if source.count("\nMICROCAP_POOL = 300") != 1:
        raise ValueError("microcap_live.py must set MICROCAP_POOL = 300 exactly once")
    return source.replace("\nMICROCAP_POOL = 300", f"\nMICROCAP_POOL = {POOL_SIZE}")


def live_shell() -> str:
    source = blend.live_shell()
    old, new = SNAPSHOT_FIELDS
    if source.count(old) != 1:
        raise ValueError(f"ptrade_live.py must hold {old!r} exactly once")
    return source.replace(old, new)


def blend_reference(path: Path = PARITY_DATA):
    """RQuant's blend scores of the parity day, by instrument."""
    import pandas as pd

    return pd.read_parquet(path).set_index("instrument")["blend"]


def build_live(paper_path: Path = PAPER_MODEL, gru_path: Path = gru_build.GRU_MODEL) -> str:
    parts = [
        "# Generated by trading/ptrade/build_microcap_paper.py; paste the whole file into a PTrade strategy"
        " (daily frequency).",
        *base_parts(),
        models(paper_path, gru_path),
        *paper_parts(),
        (ROOT / "trading" / "qmt" / "runtime" / "paper.py").read_text(encoding="utf-8"),
    ]
    picks = [(path, tuple(name for name in names if name != "daily_scores")) for path, names in jq.PTRADE_LIVE_PICKS]
    parts.extend(jq.pick(path, names) for path, names in picks)
    parts.extend([
        live_shell(),
        (RUNTIME / "gru_live.py").read_text(encoding="utf-8"),
        (RUNTIME / "paper_live.py").read_text(encoding="utf-8"),
        with_pool_size((RUNTIME / "microcap_live.py").read_text(encoding="utf-8")),
        *blend.self_check_parts(blend_reference(), PARITY_POOL, gru_build.PARITY_DAY, models(paper_path, gru_path)),
    ])
    source = _finish(parts, jq.PTRADE_LIVE_BANNED)
    for old, new in SELF_CHECK_LIMITS:
        if source.count(f"\n{old} ") != 1:
            raise ValueError(f"self_check.py must set {old} exactly once")
        source = source.replace(f"\n{old} ", f"\n{new} ")
    if "\ndef log(" in source or "\nlog = " in source:
        raise ValueError("the live strategy must not replace PTrade's log object")
    return source


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--paper", type=Path, default=PAPER_MODEL, help="from trading/ptrade/export_paper.py")
    parser.add_argument("--gru", type=Path, default=gru_build.GRU_MODEL, help="from trading/ptrade/export_gru.py")
    parser.add_argument("--suffix", default="", help="added to the output names, e.g. _1seed")
    args = parser.parse_args()
    GENERATED.mkdir(parents=True, exist_ok=True)
    for name, source in ((f"microcap_paper_research_parity{args.suffix}.py", build_parity(args.paper, args.gru)),
                         (f"microcap_paper_ptrade_live{args.suffix}.py", build_live(args.paper, args.gru))):
        path = GENERATED / name
        path.write_text(source, encoding="ascii", newline="\n")
        print(f"wrote {path.relative_to(ROOT)} ({path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
