"""Does moving money between the live-style strategy, bonds and gold over time beat staying full, and beat not moving?

Usage (project root, rquant environment; needs ``market_timing.py panel``, ``market_timing_long.py test`` and
``position_mix.py fetch`` first):

    python scripts/analysis/dynamic_position.py test --root .    # a few seconds, 8 processes
    python scripts/analysis/dynamic_position.py check --root .   # is the one case that passed (S4) luck?

The 25 cases and the pass criterion were fixed before any result in ``runs/rules/market-timing/plan7.md``. Weights are
decided at a close and traded at the next close; every Sharpe is on returns above overnight Shibor.
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parent))

from market_timing import HORIZON, features, metrics, slope_mean_t, walk_forward  # noqa: E402
from market_timing_long import next_return  # noqa: E402
from position_mix import ASSETS, END, bootstrap, excess_sharpe, hosts, simulate_mix  # noqa: E402

SPANS = {"live": {"15+": ("2015", "2026"), "15-21": ("2015", "2021"), "22+": ("2022", "2026")},
         "micro": {"10-14": ("2010", "2014")}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("test", "check"))
    parser.add_argument("--root", default=".")
    args = parser.parse_args()
    out = Path(args.root).resolve() / "runs" / "rules" / "market-timing"
    {"test": _test, "check": _check}[args.command](out)


def _test(out: Path) -> None:
    share, data = strategy_shares(out), hosts(out)
    print("strategy share on the latest day\n" + share.iloc[-1].to_string())
    tables = {}
    for host in ("live", "micro"):
        r = data[host]
        plans = cases(share, r)
        tables[host], returns = judge(plans, r, SPANS[host], shifts=host == "live")
        if host == "live":
            returns.to_parquet(out / "dynamic_returns.parquet")
            yearly = (1 + returns).groupby(returns.index.year).prod() - 1
            print("\nreturn by year\n" + yearly.T.round(2).to_string())
    live, micro = tables["live"], tables["micro"]
    full = live.loc["full"]
    checks = pd.DataFrame({
        "1 beats full": (live["15+"] >= full["15+"] + 0.1) & (live["15-21"] >= full["15-21"])
        & (live["22+"] >= full["22+"]),
        "2 beats not moving": (live["still 15-21"] < live["15-21"]) & (live["still 22+"] < live["22+"]),
        "3 right days": live["p-adj"] < 0.05,
        "4 2010-14": micro["still 10-14"] < micro["10-14"],
    }).drop("full")
    print("\nlive-style run\n" + live.round(3).to_string())
    print("\n300 smallest stocks before it\n" + micro.round(3).to_string())
    print("\n" + checks.assign(passed=checks.all(axis=1)).to_string())


def ends(days: pd.DatetimeIndex, period: str) -> np.ndarray:
    """True on the last day of each week or month, and on the first day so that every case starts invested."""
    key = pd.Series(days.to_period(period), days)
    last = (key != key.shift(-1)).to_numpy()
    last[0] = True
    return last


def states(daily: pd.DataFrame) -> pd.DataFrame:
    """Heat of the micro-cap pool; a higher value asks for a larger strategy share."""
    micro = (1 + daily["micro"]).cumprod()
    board = (1 + daily["main"]).cumprod()

    def smooth(name: str) -> pd.Series:
        return daily[name].rolling(20).mean()

    return pd.DataFrame({
        "S1 fallen": 1 - micro / micro.rolling(250).max(), "S2 below MA20": micro.rolling(20).mean() / micro,
        "S3 volatility": daily["micro"].rolling(20).std(), "S4 crowded leaders": smooth("crowd5"),
        "S5 cheap": -daily["micro_pb"], "S6 dispersion": smooth("csad"),
        "S7 momentum": np.log(micro / micro.shift(60)) - np.log(board / board.shift(60)),
        "S8 micro not crowded": -smooth("micro_share"), "S9 cold": -daily["micro_breadth"],
    })


def strategy_shares(out: Path) -> pd.DataFrame:
    """Strategy share wanted at each close by the state, trend and model cases; full before a signal has data."""
    daily = pd.read_parquet(out / "panel.parquet")
    heat, x = states(daily), features(daily, out)
    share = heat.expanding(250).rank(pct=True)
    share["SA all states"] = share.mean(axis=1, skipna=False).expanding(250).rank(pct=True)
    on = (x > 0).astype(float).where(x.notna())
    share["D1 19 signals"] = on.mean(axis=1)
    share["D2 micro MA20"] = on["M1"]
    # saved as traded exposure, one day after the decision
    published = pd.read_parquet(out / "long_target.parquet").shift(-1).ffill().reindex(daily.index)
    share["D3 LLT"], share["D4 long signals"] = published["LL-B"], published["W-D"]
    ahead = np.log1p(daily["micro"]).rolling(HORIZON).sum().shift(-HORIZON)
    variance = daily["micro"].rolling(250).var() * HORIZON
    for name, model in (("E1 ridge", "ridge"), ("E2 trees", "lgbm")):
        forecast = walk_forward(x.join(heat), ahead, model, first=2011)
        share[name] = (forecast / (5 * variance)).clip(0, 1)
    return ((share * 10).round() / 10).fillna(1.0)


def rest_in_bond_and_gold(share: pd.Series) -> pd.DataFrame:
    other = (1 - share) / 2
    return pd.DataFrame({"strat": share, "bond": other, "gold": other, "div": 0.0})


def best_mix(past: pd.DataFrame, aversion: float) -> np.ndarray:
    """Long-only weights summing to at most one that maximise mean excess return minus aversion / 2 times variance."""
    excess = past[ASSETS].sub(past["cash"], axis=0)
    mean, cov = excess.mean().to_numpy() * 252, excess.cov().to_numpy() * 252
    found = minimize(lambda w: aversion / 2 * w @ cov @ w - w @ mean, np.full(4, 0.25), method="SLSQP",
                     jac=lambda w: aversion * cov @ w - mean, bounds=[(0, 1)] * 4,
                     constraints={"type": "ineq", "fun": lambda w: 1 - w.sum(), "jac": lambda w: -np.ones(4)})
    assert found.success, found.message
    w = found.x.clip(0, 1)
    return w / max(w.sum(), 1.0)


def cases(share: pd.DataFrame, r: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Target weights of the assets decided at each close; days without a decision are NaN (drift)."""
    days = r.index
    weekly, monthly = ends(days, "W"), ends(days, "M")
    full = np.array([1.0, 0.0, 0.0, 0.0])

    def keep(w: np.ndarray, when: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame(np.where(when[:, None], w, np.nan), days, ASSETS)

    level = np.log1p(r).cumsum()
    level = level[ASSETS].sub(level["cash"], axis=0)
    score = sum(level - level.shift(n) for n in (20, 60, 120)) / 3
    known = score.notna().all(axis=1).to_numpy()[:, None]
    place = score.rank(axis=1, ascending=False, method="first").to_numpy()
    good = (score > 0).to_numpy()
    top1 = np.where(known, (place == 1) & good, full)
    top2 = np.where(known, ((place <= 2) & good) / 2, full)
    ahead = pd.Series(np.where(known[:, 0], good[:, 0], 1.0), days)
    plans = {"R1 best one": keep(top1, monthly), "R2 best two": keep(top2, monthly),
             "R3 best one weekly": keep(top1, weekly),
             "R4 own momentum": keep(rest_in_bond_and_gold(ahead).to_numpy(), weekly)}
    for name, window, aversion in (("O1 250 days", 250, 5), ("O2 all past", None, 5), ("O3 careful", 250, 10)):
        w = np.tile(full, (len(days), 1))
        for t in np.flatnonzero(monthly):
            if t >= 249:
                w[t] = best_mix(r.iloc[0 if window is None else t + 1 - window : t + 1], aversion)
        plans[name] = keep(w, monthly)
    experts = {}
    for name in share:
        w = rest_in_bond_and_gold(share[name].reindex(days)).to_numpy()
        experts[name] = w
        plans[name] = keep(w, weekly)

    stacked = np.stack([plans[name].to_numpy() for name in experts], axis=1)
    earned = pd.DataFrame(simulate_mix(stacked, r)[0], days, list(experts)).sub(r["cash"], axis=0)
    trailing = earned.rolling(250).mean() / earned.rolling(250).std() * np.sqrt(252)
    belief = np.exp(trailing).fillna(1.0)
    belief = belief.div(belief.sum(axis=1), axis=0).to_numpy()
    leader = np.where(trailing.notna().all(axis=1).to_numpy()[:, None],
                      trailing.rank(axis=1, ascending=False, method="first") == 1, 1 / len(experts))
    wanted = np.stack([w for w in experts.values()], axis=1)
    for name, trust in (("H1 trust by Sharpe", belief), ("H2 follow the best", leader)):
        chosen = pd.DataFrame(np.where(monthly[:, None], trust, np.nan), days).ffill().to_numpy()
        plans[name] = keep((wanted * chosen[:, :, None]).sum(axis=1), weekly)
    return plans


def shifted(job: tuple[np.ndarray, np.ndarray, pd.DataFrame]) -> np.ndarray:
    """Sharpe of every case (columns) with its trades moved round the calendar by each number of days (rows)."""
    plan, offsets, r = job
    whole = pd.DataFrame(plan.reshape(len(plan), -1)).ffill().to_numpy().reshape(plan.shape)
    moved = []
    for k in offsets:
        late = np.roll(plan, k, axis=0)
        late[0] = np.roll(whole, k, axis=0)[0]
        moved.append(late)
    returns = simulate_mix(np.concatenate(moved, axis=1), r)[0]
    return excess_sharpe(returns - r["cash"].to_numpy()[:, None]).reshape(len(offsets), -1)


def judge(plans: dict[str, pd.DataFrame], r: pd.DataFrame, spans: dict[str, tuple[str, str]],
          shifts: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sharpe of each case next to always full and to a mix with the same average weights that never changes."""
    names, days = list(plans), r.index
    plan = np.stack([p.to_numpy(dtype=float) for p in plans.values()], axis=1)
    net, held = simulate_mix(plan, r)
    average = held.mean(axis=0)
    still = np.where(ends(days, "M")[:, None, None], np.broadcast_to(average, plan.shape), np.nan)
    unmoved = pd.DataFrame(simulate_mix(still, r)[0], days, names)
    returns = pd.DataFrame(net, days, names).assign(full=r["strat"])
    rows = {}
    for case in returns:
        mine = returns[case]
        ann, _, mdd = metrics(mine)
        row = {"ann": ann, "vol": mine.std() * np.sqrt(252), "mdd": mdd}
        for name, (a, b) in spans.items():
            row[name] = excess_sharpe((mine - r["cash"]).loc[a:b].to_numpy())
            if case != "full":
                row[f"still {name}"] = excess_sharpe((unmoved[case] - r["cash"]).loc[a:b].to_numpy())
        if case != "full":
            row["still ann"] = metrics(unmoved[case])[0]
            scale = mine.std() / unmoved[case].std()
            row["t vs still"] = slope_mean_t((mine - r["cash"]) - scale * (unmoved[case] - r["cash"]))
            row |= dict(zip([f"w {a}" for a in ASSETS], average[names.index(case)], strict=True))
            row["moved/yr"] = np.abs(np.diff(held[:, names.index(case)], axis=0)).sum() / 2 / len(days) * 252
        rows[case] = row
    table = pd.DataFrame(rows).T
    if shifts:
        offsets = np.arange(int(0.03 * len(r)), int(0.97 * len(r)), 2)
        with ProcessPoolExecutor(8) as pool:
            chunks = np.array_split(offsets, len(offsets) // 16)
            null = np.concatenate(list(pool.map(shifted, [(plan, c, r) for c in chunks])))
        observed = table.loc[names, "15+"].to_numpy(dtype=float)
        ranks = (len(null) + 1 - pd.DataFrame(null).rank(method="min").to_numpy()) / (1 + len(null))
        smallest = ranks.min(axis=1)
        p = (1 + (null >= observed).sum(axis=0)) / (1 + len(null))
        table.loc[names, "p"] = p
        table.loc[names, "p-adj"] = [(1 + (smallest <= v).sum()) / (1 + len(null)) for v in p]
    return table, returns


def crowd_share(crowd: pd.Series, smooth: int = 20, window: int | None = None) -> pd.Series:
    """Strategy share of S4: percentile of the smoothed turnover share of the most traded stocks."""
    mean = crowd.rolling(smooth).mean()
    rank = (mean.rolling(window, min_periods=250) if window else mean.expanding(250)).rank(pct=True)
    return ((rank * 10).round() / 10).fillna(1.0)


def _check(out: Path) -> None:
    panel, board = pd.read_parquet(out / "panel.parquet"), pd.read_parquet(out / "long.parquet")
    data = hosts(out)
    live, days = data["live"], data["live"].index
    share = crowd_share(panel["crowd5"])

    def plan(wanted: pd.Series, when: np.ndarray, cash: bool = False) -> pd.DataFrame:
        w = rest_in_bond_and_gold(wanted.reindex(days))
        if cash:
            w[["bond", "gold"]] = 0.0
        return w.where(pd.Series(when, days), np.nan)

    weekly = ends(days, "W")
    plans = {"S4": plan(share, weekly)}
    for n in (1, 3, 5, 10, 20):
        for smooth in (5, 20, 60):
            plans[f"top {n}% over {smooth} days"] = plan(crowd_share(panel[f"crowd{n}"], smooth), weekly)
    near = list(plans)[1:]
    plans["percentile of 750 days"] = plan(crowd_share(panel["crowd5"], window=750), weekly)
    timing = []
    for day in ("MON", "TUE", "WED", "THU", "FRI"):
        timing.append(f"decide {day}")
        plans[timing[-1]] = plan(share, ends(days, f"W-{day}"))
    timing.append("one day later")
    plans[timing[-1]] = plan(share.shift(1).fillna(1.0), np.r_[True, weekly[:-1]])
    plans["rest in cash"] = plan(share, weekly, cash=True)
    plans["yearly mean only"] = plan(share.reindex(days).groupby(days.year).transform("mean"), weekly)
    plans["S8"] = plan(strategy_shares(out)["S8 micro not crowded"], weekly)
    table, returns = judge(plans, live, SPANS["live"], shifts=False)
    print("live-style run\n" + table.round(3).to_string())
    wins = table[["15+", "15-21", "22+"]].to_numpy() > table[["still 15+", "still 15-21", "still 22+"]].to_numpy()
    wins = pd.DataFrame(wins, table.index, ["15+", "15-21", "22+"])
    both = wins["15-21"] & wins["22+"]

    cash = live["cash"]
    held = pd.DataFrame(simulate_mix(plans["S4"].to_numpy()[:, None, :], live)[1][:, 0], days, ASSETS)
    fixed = pd.DataFrame(np.where(ends(days, "M")[:, None], held.mean(), np.nan), days, ASSETS)
    still = pd.Series(simulate_mix(fixed.to_numpy()[:, None, :], live)[0][:, 0], days)
    trio = pd.DataFrame({"S4": returns["S4"], "still": still, "full": returns["full"]}).sub(cash, axis=0)
    print("\npaired bootstrap, Sharpe of S4 above full\n" + bootstrap(trio[["S4", "full"]]).round(3).to_string())
    print("above the mix that does not move\n" + bootstrap(
        trio[["S4", "still"]].rename(columns={"still": "full"})).round(3).to_string())
    dropped = {y: excess_sharpe(trio[days.year != y].to_numpy()) for y in range(2015, 2027)}
    dropped = pd.DataFrame(dropped, trio.columns).T
    print("\nSharpe without one year\n" + dropped.round(2).T.to_string())
    print("\nmean strategy share by year\n" + held["strat"].groupby(days.year).mean().round(2).to_frame().T.to_string())

    older = {}
    zero = pd.DataFrame(0.0, board.index, [*ASSETS, "cash"]).assign(strat=board["main"]).loc["2000":END]
    for title, r, spans in (("rest earns nothing", zero, {"00-07": ("2000", "2007"), "08-14": ("2008", "2014")}),
                            ("rest in bond and gold", data["board"], {"06-14": ("2006", "2014")}),
                            ("300 smallest stocks", data["micro"], {"10-14": ("2010", "2014")})):
        signal = crowd_share(panel["crowd5"] if "smallest" in title else board["crowd5"])
        w = rest_in_bond_and_gold(signal.reindex(r.index)).where(pd.Series(ends(r.index, "W"), r.index), np.nan)
        spans = spans | ({} if "smallest" in title else {"15-21": ("2015", "2021"), "22+": ("2022", "2026")})
        older[title] = judge({"S4": w}, r, spans, shifts=False)[0]
        print(f"\nS4 on {title}\n" + older[title].round(3).to_string())

    smooth, rows = panel["crowd5"].rolling(20).mean().expanding(250).rank(pct=True), {}
    long_smooth = board["crowd5"].rolling(20).mean().expanding(250).rank(pct=True)
    for name, r, rank in (("micro", panel["micro"], smooth), ("strategy", panel["strat"], smooth),
                          ("micro - main", panel["micro"] - panel["main"], smooth),
                          ("main board", board["main"], long_smooth)):
        ahead = next_return(r)
        for a, b in (("2000", "2007"), ("2010", "2014"), ("2015", "2021"), ("2022", "2026")):
            z = pd.concat([rank, ahead], axis=1).loc[a:b].dropna().rank()
            if len(z) > 250:
                product = (z - z.mean()).div(z.std()).prod(axis=1)
                rows[name, f"{a}-{b}"] = f"{product.mean():+.2f} (t {slope_mean_t(product, 40):.1f})"
    print("\nrank IC of the signal with the next 20 days\n" + pd.Series(rows).unstack().to_string())

    nothing = older["rest earns nothing"].loc["S4"]
    believed = {f"neighbours ahead in both periods ({int(both[near].sum())} of 15, need 12)": both[near].sum() >= 12,
                "every decision day and a day later": wins.loc[timing, "15+"].all(),
                "without any one year": (dropped["S4"] > dropped["still"]).all(),
                "main board 2000-07 and 2008-14": all(nothing[s] > nothing[f"still {s}"] for s in ("00-07", "08-14"))}
    print("\n" + pd.Series(believed).to_string())


if __name__ == "__main__":
    main()
