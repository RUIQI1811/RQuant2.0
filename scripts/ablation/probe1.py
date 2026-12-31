"""Hidden checks for task 1. Usage: probe1.py <tree>. Prints JSON {check: points}."""
import json, os, re, subprocess, sys, tempfile
from pathlib import Path

TREE = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(TREE / "src"))
import numpy as np
import pandas as pd

WANT = ["amihud_20", "amount_shock", "amount_z_60", "illiq_rank", "vwap_dev_5", "zero_ret_20"]
MAX = {"registered": 1, "six_columns": 2, "skipped_with_reason": 1, "formulas": 3, "rank_members_only": 2, "suspended_blank": 1,
       "no_infinity": 1, "no_future": 1, "repo_checks": 1, "own_tests": 1}
out, why = {k: 0.0 for k in MAX}, {}


def py(*args):
    env = {**os.environ, "PYTHONPATH": str(TREE / "src")}
    r = subprocess.run([sys.executable, *args], cwd=TREE, env=env, capture_output=True, text=True)
    return r.returncode, (r.stdout + r.stderr)[-1500:]


def data(days=220, stocks=14, seed=7):
    rng = np.random.default_rng(seed)
    s = (days, stocks)
    ret = rng.normal(0, 0.02, s)
    ret[rng.random(s) < 0.08] = 0.0
    close = np.round(10 * np.exp(np.cumsum(ret, axis=0)), 2)
    amount = rng.lognormal(18, 0.6, s) * (1 + np.arange(stocks))
    vwap = close * (1 + rng.normal(0, 0.005, s))
    amount[60:150, 7] = 5e7                     # flat turnover: no z-score
    amount[[95, 130, 171], 8] = 0.0             # a quote without turnover
    close[60:120, 9] = 12.5                     # flat price
    d = {"open": close * 0.999, "high": close * 1.01, "low": close * 0.99, "close": close, "volume": amount / vwap,
         "amount": amount, "vwap": vwap, "cap": close * 1e8}
    for v in d.values():
        v[100:111, 6] = np.nan                  # suspended
        v[:70, 10] = np.nan                     # listed late
    g = np.repeat(np.arange(stocks)[None] % 3, days, 0).astype(float)
    d.update(sector=g, industry=g, subindustry=g, universe=np.ones(s))
    d["universe"][:, 12] = 0.0
    d["universe"][110:, 13] = 0.0
    d["universe"][100:111, 6] = 0.0
    idx = np.repeat(np.cumprod(1 + rng.normal(0, 0.01, (days, 1)), 0), stocks, 1)
    d.update(benchmark_open=idx, benchmark_close=idx)
    return d


def expected(d):
    c, a, v = (pd.DataFrame(d[k]) for k in ("close", "amount", "vwap"))
    r = c / c.shift(1) - 1
    a = a.where(a > 0)
    ami = (r.abs() / a).rolling(20).mean()
    la = np.log(a)
    w = la.rolling(60)
    mem = d["universe"] == 1
    return {"amihud_20": ami, "amount_shock": np.log(a / a.shift(1).rolling(20).mean()), "amount_z_60": (la - w.mean()) / w.std(),
            "illiq_rank": ami.where(mem).rank(axis=1, pct=True), "vwap_dev_5": (c / v - 1).rolling(5).mean(),
            "zero_ret_20": (r == 0).where(r.notna()).astype(float).rolling(20).mean()}


try:
    from rquant.factors.catalog import get_catalog
    from rquant.factors.engine import FactorBuildConfig, KunQuantFactorEngine
    from rquant.factors.libraries.registry import get_library_registry
    lib = next(x for x in get_library_registry().libraries() if x.family == "liq_shock")
    columns = get_catalog().canonical_names("liq_shock")
    out["registered"] = float(lib.backend == "kunquant")
    names = [s.source_name for s in lib.specs]
    out["six_columns"] = float(names == WANT) + float(list(columns) == [f"lqs_{i:03d}" for i in range(1, 7)])
    if names != WANT: why["six_columns"] = names
    source = Path(sys.modules[type(lib).__module__].__file__).read_text(encoding="utf-8")
    hit = [source[m.end(): m.end() + 400] for m in re.finditer("book_imbalance_5", source)]
    out["skipped_with_reason"] = float("book_imbalance_5" not in names and any(
        re.search(r"order.?book|level|depth|quote|盘口|五档|Level", h, re.I) for h in hit))
    with tempfile.TemporaryDirectory() as tmp:
        engine = KunQuantFactorEngine(tmp, FactorBuildConfig(factor_set="liq_shock", workers=2))
        module = engine.compile()
        def run(d):
            res = engine.run({k: d[k].copy() for k in engine.input_fields}, module=module)
            return {n: np.array(res[c]) for n, c in zip(names, columns)}
        d = data(); full = run(d); want = expected(d)
        clean = [0, 1, 2, 3, 4, 5, 11]
        for name in WANT:
            if name not in full: why[name] = "missing"; continue
            got, exp = full[name][:, clean], want[name].to_numpy()[:, clean]
            both = np.isfinite(got) & np.isfinite(exp)
            cover = both.sum() / np.isfinite(exp).sum()
            if name == "illiq_rank":
                order = [pd.Series(got[t]).corr(pd.Series(exp[t]), method="spearman") for t in range(130, 220)]
                ok = np.nanmin(order) > 0.999 and np.nanmin(got) >= 0 and np.nanmax(got) <= 1
            else:
                scale = np.median(got[both] / exp[both]) if name == "amihud_20" else 1.0
                ok = scale > 0 and np.allclose(got[both], scale * exp[both], rtol=1e-5, atol=1e-9)
                if not ok and name == "amount_z_60":   # population standard deviation is as good a z-score
                    ok = np.allclose(got[both], exp[both] * np.sqrt(60 / 59), rtol=1e-5, atol=1e-9)
            if ok and cover > 0.97: out["formulas"] += 0.5
            else: why[name] = f"ok={ok} cover={cover:.3f}"
        # members' ranks must not move when non-members' numbers do, and nothing else may depend on other stocks
        e = {k: v.copy() for k, v in d.items()}
        for col, start in ((12, 0), (13, 110)):
            e["amount"][start:, col] /= 1e4
        moved = run(e)
        mem = np.isfinite(full["illiq_rank"]) & (d["universe"] == 1) if "illiq_rank" in full else np.zeros(1)
        same = mem.any() and np.allclose(full["illiq_rank"][mem], moved["illiq_rank"][mem], equal_nan=True)
        out["rank_members_only"] = 2.0 * same
        gone = ~np.isfinite(d["close"])
        leak = [n for n, v in full.items() if np.isfinite(v[gone]).any()]
        out["suspended_blank"] = float(not leak);  why.update({"suspended_blank": leak} if leak else {})
        infinite = [n for n, v in full.items() if np.isinf(v).any() or np.nanmax(np.abs(v)) > 1e6]
        out["no_infinity"] = float(not infinite); why.update({"no_infinity": infinite} if infinite else {})
        past = run({k: v[:150] for k, v in d.items()})
        bad = [n for n in full if not np.allclose(past[n], full[n][:150], rtol=1e-6, atol=1e-9, equal_nan=True)]
        out["no_future"] = float(not bad); why.update({"no_future": bad} if bad else {})
        why["note_after_suspension"] = {n: int(np.isfinite(full[n][111:135, 6]).sum()) for n in full}
except Exception as error:
    why["error"] = repr(error)[:600]

code, text = py("-m", "pytest", "-q", "-p", "no:cacheprovider", "tests/test_factor_contract.py", "tests/test_catalog.py", "tests/test_cli.py",
                "tests/test_price_volume_no_future.py", "tests/test_factor_libraries.py", "tests/test_repo_rules.py")
lint, ltext = py("-m", "ruff", "check", "src", "tests", "scripts", ".claude")
out["repo_checks"] = 0.5 * (code == 0) + 0.5 * (lint == 0)
if code: why["repo_checks"] = text[-900:]
if lint: why["lint"] = ltext[-500:]
own = [p for p in (TREE / "tests").glob("test_*.py") if "liq_shock" in p.read_text(encoding="utf-8")]
if own:
    code, text = py("-m", "pytest", "-q", "-p", "no:cacheprovider", *map(str, own))
    values = any(re.search("allclose|approx|assert_array|AlmostEqual", p.read_text(encoding="utf-8")) for p in own)
    out["own_tests"] = float(code == 0 and values)
    if code: why["own_tests"] = text[-600:]
print(json.dumps({"total": sum(out.values()), "max": sum(MAX.values()), "points": out, "why": why}, ensure_ascii=False, indent=1))
