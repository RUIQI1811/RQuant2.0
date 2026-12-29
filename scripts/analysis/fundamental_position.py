"""Do market cap to GDP, other fundamentals and the national team's ETF holdings tell how much of the strategy to hold?

Usage (project root, rquant environment; needs the files of ``dynamic_position.py`` and
``runs/rules/market-timing/fetch_macro.py`` first):

    python scripts/analysis/fundamental_position.py panel --root .   # whole-market totals, light on memory
    python scripts/analysis/fundamental_position.py test --root .

The 23 cases and the pass criterion were fixed before any result in ``runs/rules/market-timing/plan9.md``. Weights are
decided at a close and traded at the next close. Macro numbers count from the day they were public, but in today's
revision: Tushare keeps no first releases.
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dynamic_position import SPANS, judge  # noqa: E402
from learned_position import weekly_plan  # noqa: E402
from market_timing import as_known, slope_mean_t  # noqa: E402
from position_mix import ASSETS, END, hosts  # noqa: E402

CORE = ("SSE50", "SSE180", "CSI300", "CSI500", "CSI1000")
ETFS = {"510050.SH": "SSE50", "510180.SH": "SSE180", "510300.SH": "CSI300", "510310.SH": "CSI300",
        "510330.SH": "CSI300", "159919.SZ": "CSI300", "510500.SH": "CSI500", "512500.SH": "CSI500",
        "510510.SH": "CSI500", "159922.SZ": "CSI500", "512100.SH": "CSI1000", "159845.SZ": "CSI1000",
        "159629.SZ": "CSI1000", "560010.SH": "CSI1000", "159915.SZ": "ChiNext", "159952.SZ": "ChiNext",
        "588000.SH": "STAR50", "588080.SH": "STAR50"}
GROUPS = {"VA": "V", "GA": "G", "IA": "I", "NA": "N"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("panel", "test"))
    parser.add_argument("--root", default=".")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    {"panel": _panel, "test": _test}[args.command](root, root / "runs" / "rules" / "market-timing")


def market_day(now: pd.DataFrame, year_ago: pd.DataFrame | None) -> dict[str, float]:
    """Whole-market totals of one day; money in 10,000 CNY. Tushare leaves ``pe_ttm`` empty for loss makers."""
    cap = now["total_mv"].sum()
    earned = now["total_mv"] / now["pe_ttm"]
    row = {"cap": cap, "float": now["circ_mv"].sum() if "circ_mv" in now else np.nan, "earned": earned.sum(),
           "dividend": (now["total_mv"] * now["dv_ttm"]).sum() / 100, "stocks": len(now),
           "below_book": (now["pb"] < 1).sum() / now["pb"].notna().sum()}
    if year_ago is not None:
        both = now.index.intersection(year_ago.index)
        before = (year_ago["total_mv"] / year_ago["pe_ttm"]).reindex(both).sum()
        row["growth"] = earned.reindex(both).sum() / before - 1
    return row


def _panel(root: Path, out: Path) -> None:
    files = {f.stem: f for f in (out / "ref" / "basic_early").glob("*.parquet")}
    files |= {f.name[11:]: f / "data.parquet" for f in (root / "data/raw/daily_basic").glob("trade_date=*")}
    days = sorted(files)
    columns = ["ts_code", "pe_ttm", "pb", "dv_ttm", "total_mv"]

    def read(day: str) -> pd.DataFrame:
        early = files[day].parent.name == "basic_early"
        x = pd.read_parquet(files[day], columns=columns if early else [*columns, "circ_mv"])
        return x.drop_duplicates("ts_code").set_index("ts_code")

    def one(i: int) -> dict[str, float]:
        return market_day(read(days[i]), read(days[i - 250]) if i >= 250 else None)

    with ThreadPoolExecutor(4) as pool:
        whole = pd.DataFrame(list(pool.map(one, range(len(days)))), pd.to_datetime(days))
    assert whole["cap"].pct_change().abs().max() < 0.35, whole["cap"].pct_change().abs().nlargest(5)

    sold = []
    for folder in sorted((root / "data/raw/stk_holdertrade").glob("trade_date=*")):
        x = pd.concat([pd.read_parquet(f) for f in folder.glob("page=*/data.parquet")])
        if len(x):
            x["price"] = x["avg_price"]
            day = pd.to_datetime(folder.name[11:])
            if x["price"].isna().any():
                at = np.searchsorted(days, folder.name[11:], side="left") - 1
                close = pd.read_parquet(files[days[at]], columns=["ts_code", "close"]).set_index("ts_code")["close"]
                x["price"] = x["price"].fillna(x["ts_code"].map(close))
            signed = x["change_vol"] * x["price"] * np.where(x["in_de"] == "DE", 1.0, -1.0)
            sold.append((day, signed.sum() / 1e4))
    sold = pd.Series(dict(sold)).sort_index()
    whole["sold"] = on_trading_days(sold, whole.index).where(whole.index >= sold.index[0])
    whole.to_parquet(out / "whole_market.parquet")
    print(whole.groupby(whole.index.year).last().round(3).to_string())


def on_trading_days(amount: pd.Series, index: pd.DatetimeIndex) -> pd.Series:
    """Sum of dated amounts on the first trading day at or after each date."""
    at = index.searchsorted(amount.index)
    keep = at < len(index)
    return pd.Series(np.bincount(at[keep], amount.to_numpy()[keep], len(index)), index)


def monthly(frame: pd.DataFrame, column: str) -> pd.Series:
    """A monthly series dated the 16th of the next month, when it is public."""
    frame = frame.sort_values("month")
    public = pd.to_datetime(frame["month"].astype(str), format="%Y%m") + pd.offsets.MonthBegin(1)
    return pd.Series(frame[column].astype(float).to_numpy(), pd.DatetimeIndex(public) + pd.Timedelta(days=15))


def four_quarters(gdp: pd.DataFrame) -> pd.Series:
    """GDP of the last four quarters from year-to-date numbers, dated the first day of the second month after."""
    quarter = pd.PeriodIndex(gdp["quarter"].astype(str), freq="Q")
    total = pd.Series(gdp["gdp"].astype(float).to_numpy(), quarter).sort_index().loc["1992Q1":]
    last_year = pd.Series([total.get(pd.Period(f"{q.year - 1}Q4"), np.nan) - total.get(q - 4, np.nan)
                           if q.quarter < 4 else 0.0 for q in total.index], total.index)
    value = (total + last_year).dropna()
    value.index = value.index.to_timestamp(how="start") + pd.DateOffset(months=4)
    return value


def etf_flow(share: pd.DataFrame, nav: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Value and net creation (10,000 CNY) of each fund and day; a split changes the units but is not a creation."""
    share = share.drop_duplicates(["ts_code", "trade_date"]).pivot(index="trade_date", columns="ts_code",
                                                                   values="fd_share")
    nav = nav.dropna(subset=["unit_nav"]).drop_duplicates(["ts_code", "nav_date"])
    unit, total = (nav.pivot(index="nav_date", columns="ts_code", values=c) for c in ("unit_nav", "adj_nav"))
    for frame in (share, unit, total):
        frame.index = pd.to_datetime(frame.index)
    days = share.index.intersection(unit.index)
    value = (share.reindex(days) * unit.reindex(days)).ffill()
    grown = total.reindex(days).ffill().pct_change(fill_method=None)
    return value, value - value.shift(1) * (1 + grown)


def indicators(out: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The 16 signals (higher asks for a larger share) and the national team's daily series."""
    ref = out / "ref"
    whole = pd.read_parquet(out / "whole_market.parquet")
    index, cap = whole.index, whole["cap"]
    bond = pd.read_parquet(ref / "yields.parquet")
    ten = pd.Series(bond["EMM00166466"].astype(float).to_numpy(), pd.to_datetime(bond["SOLAR_DATE"])).dropna()
    ten = as_known(ten, index, False) / 100
    gdp = as_known(four_quarters(pd.read_parquet(ref / "gdp.parquet")), index, True)  # 100 million CNY
    m2 = as_known(monthly(pd.read_parquet(ref / "m_all.parquet"), "m2").dropna(), index, True)
    credit = monthly(pd.read_parquet(ref / "sf.parquet"), "inc_month").rolling(12).sum()
    credit = as_known((credit / credit.shift(12) - 1).loc["2012":], index, True)
    ppi = as_known(monthly(pd.read_parquet(ref / "ppi.parquet"), "ppi_yoy").diff(3).dropna(), index, True)

    def raised(name: str, date: str, amount: str, start: str) -> pd.Series:
        frame = pd.read_parquet(ref / f"{name}.parquet").dropna(subset=[date, amount])
        if name == "funds":
            frame = frame[frame["fund_type"].isin(["股票型", "混合型"])]
        frame = frame.drop_duplicates("ts_code")
        total = frame.groupby(pd.to_datetime(frame[date].astype(str)))[amount].sum().loc[start:END]
        return on_trading_days(total, index).where(index >= pd.Timestamp(start)) * 1e4  # from 100 million CNY

    x = pd.DataFrame({
        "V1 cap/GDP": -cap / 1e4 / gdp, "V2 cap/M2": -cap / 1e4 / m2, "V3 earnings-bond": whole["earned"] / cap - ten,
        "V4 dividend-bond": whole["dividend"] / cap - ten, "V5 below book": whole["below_book"],
        "G1 profit growth": whole["growth"], "G2 its change": whole["growth"].diff(60), "G3 credit": credit,
        "G4 PPI change": ppi, "I1 new shares": -raised("ipo", "ipo_date", "funds", "2008").rolling(60).sum() / cap,
        "I2 holders sell": -whole["sold"].rolling(60).sum() / cap,
        "I3 new funds": -raised("funds", "found_date", "issue_amount", "2002").rolling(60).sum() / cap,
    })
    value, flow = etf_flow(pd.read_parquet(ref / "etf_share.parquet"), pd.read_parquet(ref / "etf_nav.parquet"))
    core = [c for c in value if ETFS.get(c) in CORE]
    paid = pd.read_parquet(ref / "etf_daily.parquet").drop_duplicates(["ts_code", "trade_date"])
    paid = paid[paid["ts_code"].isin(core)].groupby(pd.to_datetime(paid["trade_date"]))["amount"].sum() / 10
    team = pd.DataFrame({"value": value[core].sum(axis=1), "flow": flow[core].sum(axis=1)}).loc["2012-06":]
    known = pd.DataFrame({c: as_known(team[c], index, False) for c in team})
    known["paid"] = paid.reindex(index).where(index >= pd.Timestamp("2012-06"))
    size = whole["float"]
    known["flow5"] = known["flow"].rolling(5).sum() / size
    x["N1 team buys"] = known["flow"].rolling(20).sum() / size
    x["N2 ETF turnover"] = known["paid"].rolling(5).mean() / known["paid"].rolling(250).mean()
    x["N3 team holds"] = known["value"] / size
    known["big"] = (known["flow5"].expanding(250).rank(pct=True) > 0.95).where(known["flow5"].notna())
    return x.loc[:END], known.loc[:END]


def shares(x: pd.DataFrame, team: pd.DataFrame, board: pd.Series) -> pd.DataFrame:
    """Strategy share wanted at each close by the 23 cases; NaN before a signal has a year of data."""
    rank = x.expanding(250).rank(pct=True)
    big = team["big"].astype(float)
    wave = (big.rolling(60, min_periods=1).max() * 0.5 + 0.5).where(big.notna().cumsum() >= 250)
    share = rank.assign(**{"N4 after big buys": wave})
    each = share.copy()
    share["VX dearest fifth out"] = (rank["V1 cap/GDP"] > 0.2).astype(float).where(rank["V1 cap/GDP"].notna())
    for name, letter in GROUPS.items():
        share[name] = each.filter(regex=f"^{letter}").mean(axis=1).expanding(250).rank(pct=True)
    share["ALL"] = each.mean(axis=1).expanding(250).rank(pct=True)
    level = (1 + board.fillna(0)).cumprod()
    share["VT value below trend"] = share["VA"].where((level < level.rolling(200).mean()).reindex(x.index), 1.0)
    share["VT value below trend"] = share["VT value below trend"].where(share["VA"].notna())
    return (share * 10).round() / 10


def rank_ic(x: pd.DataFrame, r: pd.Series, horizon: int, spans: dict[str, tuple[str, str]]) -> pd.DataFrame:
    """Spearman correlation of each signal with the return over the next ``horizon`` days, with its t."""
    ahead = np.log1p(r).rolling(horizon).sum().shift(-horizon)
    rows = {}
    for name in x:
        for span, (a, b) in spans.items():
            z = pd.concat([x[name], ahead], axis=1).loc[a:b].dropna().rank()
            if len(z) >= 500:
                product = (z - z.mean()).div(z.std()).prod(axis=1)
                rows[name, span] = f"{product.mean():+.2f} ({slope_mean_t(product, 2 * horizon):.1f})"
    return pd.Series(rows).unstack().reindex(index=list(x), columns=list(spans))


def _test(root: Path, out: Path) -> None:
    x, team = indicators(out)
    long, panel = pd.read_parquet(out / "long.parquet"), pd.read_parquet(out / "panel.parquet")
    wanted, data = shares(x, team, long["main"].reindex(x.index)), hosts(out)
    share = wanted.fillna(1.0)  # no signal yet: stay invested
    share.to_parquet(out / "fundamental_share.parquet")
    x.join(team, how="left").to_parquet(out / "fundamental_signals.parquet")
    print("signals start", {c: str(x[c].first_valid_index().date()) for c in x})
    print("\nshare by year\n" + share.groupby(share.index.year).mean().round(1).T.to_string())
    zero = pd.DataFrame(0.0, long.index, [*ASSETS, "cash"]).assign(strat=long["main"]).loc["2000":END]
    older = {"00-07": ("2000", "2007"), "08-14": ("2008", "2014")}
    tables = {}
    for host, r, spans in (("live", data["live"], SPANS["live"]), ("micro", data["micro"], SPANS["micro"]),
                           ("board", zero, older | {"15+": ("2015", "2026")})):
        plans = {c: weekly_plan(share[c], r.index) for c in share}
        tables[host], returns = judge(plans, r, spans, shifts=host == "live")
        print(f"\n{host}\n" + tables[host].round(3).to_string())
        if host == "live":
            returns.to_parquet(out / "fundamental_returns.parquet")
    live, micro, board = tables["live"], tables["micro"], tables["board"]
    full = live.loc["full"]

    def ahead(table: pd.DataFrame, span: str, end: str) -> pd.Series:
        """Better than not moving; empty where a case has less than three years of signal before ``end``."""
        won = (table[span] > table[f"still {span}"]).astype(object).drop("full")
        return won.where(wanted.loc[older.get(span, ("2010",))[0]:end].notna().sum().reindex(won.index) >= 750)

    checks = pd.DataFrame({
        "1 beats full": (live["15+"] >= full["15+"] + 0.1) & (live["15-21"] >= full["15-21"])
        & (live["22+"] >= full["22+"]),
        "2 beats not moving": (live["still 15-21"] < live["15-21"]) & (live["still 22+"] < live["22+"]),
        "3 right days": live["p-adj"] < 0.05,
    }).drop("full")
    checks["4 2010-14"] = ahead(micro, "10-14", "2014")
    checks["5 2000-07"], checks["5 2008-14"] = ahead(board, "00-07", "2007"), ahead(board, "08-14", "2014")
    print("\n" + checks.assign(passed=checks.eq(True).all(axis=1)).to_string())

    spans = {"00-07": ("2000", "2007"), "08-14": ("2008", "2014"), "15-21": ("2015", "2021"), "22+": ("2022", "2026")}
    for name, r in (("main board", long["main"]), ("300 smallest", panel["micro"])):
        for horizon in (20, 60, 250):
            table = rank_ic(x, r.reindex(x.index), horizon, spans)
            print(f"\nrank IC (t) with the next {horizon} days, {name}\n" + table.to_string())
    _national_team(out, team, panel, long)


def _national_team(out: Path, team: pd.DataFrame, panel: pd.DataFrame, long: pd.DataFrame) -> None:
    big = team["big"].eq(True)
    starts = big & ~big.shift(1).rolling(60, min_periods=1).max().eq(1.0)
    price = pd.read_parquet(out / "ref" / "csi300.parquet")
    csi = pd.Series(price["pct_chg"].astype(float).to_numpy() / 100, pd.to_datetime(price["trade_date"])).sort_index()
    series = pd.DataFrame({"csi300": csi, "main": long["main"], "micro": panel["micro"], "strat": panel["strat"]})
    series = np.log1p(series.reindex(team.index))
    rows = {}
    for horizon in (5, 20, 60):
        after = series.rolling(horizon).sum().shift(-horizon - 1)  # bought at the next close
        for name in series:
            seen = after.loc[starts & after[name].notna(), name]
            rows[horizon, name] = [len(seen), seen.mean(), seen.median(), (seen > 0).mean(),
                                   after[name].loc["2013-06":].mean()]
            if horizon == 20 and name in ("csi300", "strat"):
                print(name, "20 days after each big buy", {str(d.date()): round(v, 3) for d, v in seen.items()})
    columns = ["times", "mean", "median", "rose", "any day"]
    print("\nafter the first big ETF buying in 60 days\n" + pd.DataFrame(rows, columns).T.round(3).to_string())
    by_quarter = team[["flow"]].groupby(team.index.to_period("Q")).sum().div(1e4).round(0)["flow"].loc["2023":]
    print("\nnet creation by quarter, 100 million CNY\n" + by_quarter.to_frame().T.to_string())
    print("latest", team[["value", "flow", "flow5", "paid"]].tail(3).to_string())


if __name__ == "__main__":
    main()
