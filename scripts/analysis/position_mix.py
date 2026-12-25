"""Raise the Sharpe of the live-style strategy by sizing: mixes with other assets, volatility and drawdown rules.

Usage (project root, rquant environment):

    python scripts/analysis/position_mix.py fetch --root .   # bond, gold, dividend series (TUSHARE_TOKEN)
    python scripts/analysis/position_mix.py test --root .    # under a minute

The cases and the pass criterion were fixed before any result in ``runs/rules/market-timing/plan6.md``. Every Sharpe is
on returns above overnight Shibor, so holding cash or bonds does not raise it for free.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from market_timing import FEE, metrics, slope_mean_t  # noqa: E402

END = "2026-12-08"
OTHER_FEE = 0.0005
PARTNERS = {"bond": ("bond",), "gold": ("gold",), "div": ("div",), "bond+gold": ("bond", "gold"),
            "all": ("bond", "gold", "div")}
ASSETS = ["strat", "bond", "gold", "div"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("fetch", "test"))
    parser.add_argument("--root", default=".")
    args = parser.parse_args()
    out = Path(args.root).resolve() / "runs" / "rules" / "market-timing"
    {"fetch": _fetch, "test": _test}[args.command](out)


def _fetch(out: Path) -> None:
    import tushare as ts

    api = ts.pro_api(os.environ["TUSHARE_TOKEN"])

    def years(name: str, **query: str) -> pd.DataFrame:
        call = getattr(api, name)
        parts = [call(start_date=f"{y}0101", end_date=f"{y + 4}1231", **query) for y in range(2002, 2027, 5)]
        return pd.concat([p for p in parts if len(p)])

    def level(frame: pd.DataFrame, date: str, value: str) -> pd.Series:
        frame = frame.dropna(subset=[value]).drop_duplicates(date)
        return pd.Series(frame[value].astype(float).to_numpy(), pd.to_datetime(frame[date])).sort_index()

    prices = {name: level(years("index_daily", ts_code=code), "trade_date", "close")
              for name, code in {"bond_index": "000012.SH", "div_index": "H20269.CSI"}.items()}
    prices["gold_index"] = level(years("sge_daily", ts_code="Au99.99"), "trade_date", "close")
    for name, code in {"bond_etf": "511010.SH", "gold_etf": "518880.SH", "div_etf": "512890.SH"}.items():
        value = api.fund_nav(ts_code=code)
        # Tushare divides the bond fund's adjusted value by 100 from 2026-06-02 while the unit value stays
        value["adj_nav"] *= 10.0 ** np.log10(value["unit_nav"] / value["adj_nav"]).round()
        prices[name] = level(value, "nav_date", "adj_nav")
    frame = pd.DataFrame(prices)
    jump = frame.apply(lambda s: s.dropna().pct_change().abs().max())
    assert (jump < pd.Series({c: 0.02 if c.startswith("bond") else 0.13 for c in frame})).all(), jump
    frame.to_parquet(out / "ref" / "mix_assets.parquet")
    print(frame.apply(lambda s: pd.Series([s.first_valid_index(), s.last_valid_index(), s.count()])).T.to_string())


def hosts(out: Path) -> dict[str, pd.DataFrame]:
    """Daily returns of the strategy, its partners and cash.

    ``live`` is the live-style run, ``board`` the main board over more years, ``micro`` the 300 smallest stocks
    before the run starts.
    """
    price = pd.read_parquet(out / "ref" / "mix_assets.parquet")
    shibor = pd.read_parquet(out / "ref" / "shibor.parquet")
    overnight = pd.Series(shibor["on"].astype(float).to_numpy(), pd.to_datetime(shibor["date"])).sort_index() / 100
    panel = pd.read_parquet(out / "panel.parquet")
    live, micro = panel["strat"].loc["2015":END].dropna(), panel["micro"].loc["2010":"2014"]
    board = pd.read_parquet(out / "long.parquet")["main"].loc["2006":END]
    found = {}
    for name, strat, kind in (("live", live, "etf"), ("board", board, "index"), ("micro", micro, "index")):
        days = strat.index
        level = price.reindex(price.index.union(days)).ffill().reindex(days)
        fee = {"bond": 0.0, "gold": 0.0, "div": 0.006}  # the ETF values are already after fees
        if kind == "index":
            fee |= {"bond": 0.002, "gold": 0.006}
        source = {a: "div_index" if a == "div" else f"{a}_{kind}" for a in fee}
        frame = pd.DataFrame({a: level[c].pct_change().fillna(0) - fee[a] / 252 for a, c in source.items()})
        gap = days.to_series().diff().dt.days.fillna(1)
        rate = overnight.reindex(overnight.index.union(days)).ffill().bfill().reindex(days)
        cash = rate.shift(1).bfill() * gap / 365
        found[name] = pd.DataFrame({"strat": strat}).join(frame).assign(cash=cash)
    return found


def weights(r: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Target weights of the assets decided at each close; days without a decision are NaN (drift)."""
    days = r.index
    monthly = pd.Series(days.to_period("M"), days)
    monthly = monthly != monthly.shift(-1)
    weekly = pd.Series(days.to_period("W"), days)
    weekly = weekly != weekly.shift(-1)
    cases = {}

    def fill(share: pd.Series | float, partner: tuple[str, ...], when: pd.Series) -> pd.DataFrame:
        w = pd.DataFrame(0.0, days, ASSETS)
        w["strat"] = share
        for p in partner:
            w[p] = (1 - w["strat"]) / len(partner)
        return w.where(when | (np.arange(len(days)) == 0))

    for share in (0.8, 0.6, 0.4):
        for name, partner in PARTNERS.items():
            cases[f"{share:.0%} + {name}"] = fill(share, partner, monthly)
    inverse = 1 / r[ASSETS].rolling(250, min_periods=60).std()
    for held in (["strat", "bond", "gold"], ["strat", "gold", "div"]):
        w = inverse[held].div(inverse[held].sum(axis=1), axis=0).reindex(columns=ASSETS, fill_value=0.0)
        w[inverse["strat"].isna()] = [1.0, 0.0, 0.0, 0.0]
        cases["inverse vol " + " ".join(held[1:])] = w.where(monthly | (np.arange(len(days)) == 0))
    risk = r["strat"].rolling(20).std() * np.sqrt(252)
    nav = (1 + r["strat"]).cumprod()
    fall = nav / nav.rolling(250, min_periods=1).max() - 1
    half = pd.Series(np.select([fall < -0.15, fall > -0.10], [0.5, 1.0], np.nan), days).ffill().fillna(1.0)
    changed = half != half.shift(1)
    for name, partner in (("cash", ()), ("bond+gold", ("bond", "gold"))):
        for target in (0.2, 0.3):
            cases[f"vol {target:.0%} + {name}"] = fill((target / risk).clip(upper=1).fillna(1.0), partner, weekly)
        cases[f"drawdown + {name}"] = fill(half, partner, changed | monthly)
    return cases


def simulate_mix(plan: np.ndarray, r: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Net daily returns (days x cases) and held shares of ``plan`` (days x cases x assets, NaN = no decision).

    Weights are decided at a close, traded at the next close and drift in between.
    """
    moves, cash = r[ASSETS].to_numpy(), r["cash"].to_numpy()
    stamp = np.where(r.index < pd.Timestamp("2023-08-28"), 0.001, 0.0005)
    held = plan[0].astype(float).copy()
    returns, shares = np.empty(plan.shape[:2]), np.empty(plan.shape)
    for t in range(len(r)):
        shares[t] = held
        gain = held @ moves[t] + (1 - held.sum(axis=1)) * cash[t]
        held = held * (1 + moves[t]) / (1 + gain)[:, None]
        new = plan[t - 1] if t else held
        new = np.where(np.isnan(new), held, new)
        change = new - held
        cost = np.abs(change[:, 0]) * FEE + np.maximum(-change[:, 0], 0) * stamp[t]
        cost += np.abs(change[:, 1:]).sum(axis=1) * OTHER_FEE
        returns[t], held = (1 + gain) * (1 - cost) - 1, new
    return returns, shares


def account(target: pd.DataFrame, r: pd.DataFrame) -> tuple[pd.Series, pd.DataFrame]:
    returns, shares = simulate_mix(target.to_numpy(dtype=float)[:, None, :], r)
    return pd.Series(returns[:, 0], r.index), pd.DataFrame(shares[:, 0], r.index, ASSETS)


def excess_sharpe(r: np.ndarray) -> np.ndarray:
    return r.mean(axis=0) / r.std(axis=0, ddof=1) * np.sqrt(252)


def bootstrap(excess: pd.DataFrame, times: int = 2000, block: int = 20) -> pd.DataFrame:
    """One-sided p of each column's Sharpe above ``full``, alone and for the best of all columns (paired blocks)."""
    x = excess.to_numpy()
    full = excess.columns.get_loc("full")
    observed = excess_sharpe(x)
    gain = observed - observed[full]
    rng = np.random.default_rng(0)
    starts = rng.integers(0, len(x), (times, len(x) // block + 1))
    drawn = np.empty((times, x.shape[1]))
    for i, s in enumerate(starts):
        sample = excess_sharpe(x[(s[:, None] + np.arange(block)).ravel()[: len(x)] % len(x)])
        drawn[i] = sample - sample[full]
    spread = drawn.std(axis=0)
    spread[full] = np.nan
    z = (drawn - gain) / spread
    best = np.nanmax(z, axis=1)
    need = gain / spread
    found = {"gain": gain, "se": spread, "p": (1 + (z >= need).sum(axis=0)) / (times + 1)}
    found["p-adj"] = (1 + (best[:, None] >= need).sum(axis=0)) / (times + 1)
    return pd.DataFrame(found, excess.columns).drop("full")


def table(returns: pd.DataFrame, cash: pd.Series, spans: dict[str, tuple[str, str]]) -> pd.DataFrame:
    rows = {}
    for case in returns:
        mine = returns[case]
        a = metrics(mine)
        row = {"ann": a[0], "vol": mine.std() * np.sqrt(252), "mdd": a[2]}
        for name, (s, e) in spans.items():
            row[name] = excess_sharpe((mine - cash).loc[s:e].to_numpy())
        rows[case] = row
    return pd.DataFrame(rows).T


def run(r: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    found = {case: account(w, r) for case, w in weights(r).items()}
    returns = pd.DataFrame({case: value[0] for case, value in found.items()}).assign(full=r["strat"])
    return returns, pd.DataFrame({case: value[1].mean() for case, value in found.items()}).T


def _test(out: Path) -> None:
    data = hosts(out)
    live, board = data["live"], data["board"]
    price = pd.read_parquet(out / "ref" / "mix_assets.parquet")
    print("index against ETF, correlation of 20-day returns:", {
        a: round(np.log(price[[f"{a}_index", f"{a}_etf"]].loc["2015":].dropna()).diff(20).corr().iloc[0, 1], 3)
        for a in ("bond", "gold", "div")})
    for name, r in data.items():
        weekly = (1 + r).rolling(5).apply(np.prod, raw=True).iloc[::5] - 1
        print(f"\n{name}: annual return, volatility, correlation of 5-day returns")
        print(pd.DataFrame({"ann": r.apply(lambda s: metrics(s)[0]), "vol": r.std() * np.sqrt(252)})
              .join(weekly.corr()).round(3).to_string())
    spans = {"15+": ("2015", "2026"), "15-21": ("2015", "2021"), "22+": ("2022", "2026")}
    long_spans = {"06+": ("2006", "2026"), "06-14": ("2006", "2014")} | spans
    returns, mean_weight = run(live)
    returns.to_parquet(out / "mix_returns.parquet")
    result = table(returns, live["cash"], spans).join(bootstrap(returns.sub(live["cash"], axis=0)))
    result = result.join(mean_weight.add_prefix("w "))
    long_returns, _ = run(board)
    long_table = table(long_returns, board["cash"], long_spans)
    full = result.loc["full"]
    good = (result["15+"] >= full["15+"] + 0.1) & (result["15-21"] >= full["15-21"]) & (result["22+"] >= full["22+"])
    good &= (result["p-adj"] < 0.05) & (long_table["06-14"] > long_table.loc["full", "06-14"])
    result["pass"] = good
    print("\nlive-style run\n" + result.round(3).to_string())
    print("\nmain board\n" + long_table.round(3).to_string())
    for keep in (0.5, 0.0):
        cut = live.copy()
        for a in ("bond", "gold", "div"):
            cut[a] -= (1 - keep) * (live[a] - live["cash"]).mean()
        fewer = table(run(cut)[0], cut["cash"], spans)
        print(f"\npartners keep {keep:.0%} of their return above cash: Sharpe\n" + fewer.round(2).T.to_string())
    excess = returns.sub(live["cash"], axis=0)
    yearly = excess.groupby(excess.index.year).apply(lambda x: pd.Series(excess_sharpe(x.to_numpy()), x.columns))
    print("\nSharpe by year\n" + yearly.T.round(2).to_string())
    annual = (1 + returns).groupby(returns.index.year).prod() - 1
    print("\nreturn by year\n" + annual.T.round(3).to_string())
    shares = returns.std() / returns["full"].std()
    print("\nNewey-West t of the return above the same-volatility share of the strategy\n" + pd.Series(
        {c: slope_mean_t(excess[c] - excess["full"] * shares[c]) for c in returns}).round(2).to_string())


if __name__ == "__main__":
    main()
