"""Market timing of the equal-weight main board from 2000: own signals, published rules, full/zero and dynamic exposure.

Usage (project root, rquant environment):

    python scripts/analysis/market_timing_long.py panel --root .   # 1996-12 onwards, about a minute
    python scripts/analysis/market_timing_long.py test --root .    # 8 processes, a minute or two
    python scripts/analysis/market_timing_long.py robust --root .
    python scripts/analysis/market_timing_long.py screen --root .  # pick useful signals yearly, combine
    python scripts/analysis/market_timing_long.py whole --root .   # pick once on 2000 to now (in-sample), combine

Rules, parameters and the pass criterion were fixed before any result in ``runs/rules/market-timing/plan2.md`` and
``plan3.md`` (``plan4.md`` and ``plan5.md`` for the screens). ``fetch_early.py`` in the same folder downloaded the bars
before 2008-05-12. Published rules follow the broker reports replicated in github.com/hugo2046/QuantsPlaybook and the
papers named in the plan.
"""

from __future__ import annotations

import argparse
import math
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from market_timing import (  # noqa: E402
    HORIZON,
    as_known,
    hold_between,
    leaders_share,
    metrics,
    simulate,
    slope_mean_t,
    walk_forward,
)

START, END, EARLY_END = "2000-01-04", "2026-12-08", pd.Timestamp("2008-05-12")
PERIODS = {"00-07": ("2000", "2007"), "08-14": ("2008", "2014"), "15-21": ("2015", "2021"), "22+": ("2022", "2026")}
DAILY_RULES = ("RS", "LL", "AL", "BB", "DI", "CK", "UD", "M5", "VE", "PV", "HM")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("panel", "test", "robust", "screen", "whole"))
    parser.add_argument("--root", default=".")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    commands = {"panel": _panel, "test": _test, "robust": _robust, "screen": _screen, "whole": _whole}
    commands[args.command](root, root / "runs" / "rules" / "market-timing")


def _panel(root: Path, out: Path) -> None:
    from rule_strategies import _pivot

    from rquant.data.canonical import CanonicalBuilder, ts_code_to_qlib
    from rquant.universe import MAIN_NEW_LISTING_EXCLUDED_DAYS, on_board, universe_mask

    prices = ["raw_open", "raw_high", "raw_low", "raw_close", "raw_pre_close"]
    keep = ["datetime", "instrument", *prices, "raw_amount", "sector", "member"]
    reference = root / "data" / "canonical" / "reference"
    industry = pd.read_parquet(reference / "industry_membership.parquet")
    early = pd.concat([pd.read_parquet(f) for f in sorted((out / "ref" / "daily_early").glob("*.parquet"))])
    early = early[early["ts_code"].str[-2:].isin(["SH", "SZ"])].reset_index(drop=True)
    early["datetime"] = pd.to_datetime(early["trade_date"])
    early["instrument"] = early["ts_code"].map({c: ts_code_to_qlib(c) for c in early["ts_code"].unique()})
    calendar = pd.DatetimeIndex(sorted(early["datetime"].unique()))
    overlap = early[early["datetime"] >= EARLY_END]
    early = early[on_board(early["instrument"], "main")].reset_index(drop=True)
    early = CanonicalBuilder._attach_st(early, pd.read_parquet(reference / "namechange.parquet"))
    basics = pd.concat([pd.read_parquet(f) for f in (root / "data/raw/stock_basic").glob("**/*.parquet")])
    listed = pd.to_datetime(basics.drop_duplicates("ts_code").set_index("ts_code")["list_date"].astype(str))
    first = calendar.searchsorted(early["ts_code"].map(listed).fillna(calendar[0]))
    age = calendar.searchsorted(early["datetime"]) - first + 1
    old = early["ts_code"].map(listed).lt(calendar[0]) | early["ts_code"].map(listed).isna()
    early["member"] = ~early["is_st"].astype(bool) & (old | (age > MAIN_NEW_LISTING_EXCLUDED_DAYS))
    early = early.rename(columns={c[4:]: c for c in prices} | {"amount": "raw_amount"})
    early["raw_amount"] *= 1000.0
    codes = {c: i for i, c in enumerate(sorted(industry["l1_code"].dropna().unique()))}
    spells = industry.assign(
        start=pd.to_datetime(industry["in_date"].astype(str)), sector=industry["l1_code"].map(codes)
    )
    spells = spells.dropna(subset=["start", "sector"]).sort_values("start")[["ts_code", "start", "sector"]]
    early = pd.merge_asof(early.sort_values("datetime"), spells, left_on="datetime", right_on="start", by="ts_code")

    def read(year: int) -> pd.DataFrame:
        columns = [*keep[:-1], "is_st", "listed_days"]
        bars = pd.read_parquet(root / f"data/canonical/bars/year={year}/bars.parquet", columns=columns)
        bars = bars[on_board(bars["instrument"], "main")]
        bars["member"] = universe_mask(bars, "main").to_numpy(dtype=bool)
        bars["datetime"] = pd.to_datetime(bars["datetime"])
        return bars[keep]

    with ThreadPoolExecutor(6) as pool:
        late = pd.concat(pool.map(read, range(2008, 2027)), ignore_index=True)

    def summarise(bars: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        index = pd.DatetimeIndex(sorted(bars["datetime"].unique()))
        names = pd.Index(sorted(bars["instrument"].unique()))

        def panel(column: str, fill: object = np.nan) -> pd.DataFrame:
            return _pivot(bars, column, index, names, fill=fill)

        before, member = panel("raw_pre_close"), panel("member", False)
        change = panel("raw_close") / before - 1
        # yesterday's members; Tushare's previous close is already adjusted for dividends and splits
        held = member.shift(1, fill_value=False) & change.abs().le(0.25)
        gap = (panel("raw_open") / before - 1).where(held)
        returns = change.where(held)
        price = (1 + change.fillna(0.0)).cumprod()
        amount, count = panel("raw_amount"), member.sum(axis=1)
        daily = pd.DataFrame({
            "main": returns.mean(axis=1), "night": gap.mean(axis=1),
            "high": (panel("raw_high") / before - 1).where(held).mean(axis=1),
            "low": (panel("raw_low") / before - 1).where(held).mean(axis=1),
            "stuck": (gap <= -0.097).sum(axis=1) / held.sum(axis=1),
            "breadth": ((price > price.rolling(60).mean()) & member).sum(axis=1) / count,
            "limits": (((change >= 0.097).astype(int) - (change <= -0.097).astype(int)) * member).sum(axis=1) / count,
            "trend": ((price > price.rolling(160).mean()) & member).sum(axis=1) / count,
            "csad": returns.sub(returns.mean(axis=1), axis=0).abs().mean(axis=1),
            "amount": amount.sum(axis=1), "count": count,
        }).join(leaders_share(amount.where(member)))
        sector = panel("sector").ffill()
        return daily, pd.DataFrame({f"s{c}": returns.where(sector == c).mean(axis=1) for c in range(31)})

    late["sector"] -= late["sector"].min()
    known = late[late["datetime"] <= overlap["datetime"].max()].merge(early, on=["datetime", "instrument"])
    print("sector codes agree in the overlap:", (known["sector_x"] == known["sector_y"]).mean())
    bars = pd.concat([early.loc[early["datetime"] < EARLY_END, keep], late], ignore_index=True)
    daily, sector = summarise(bars)
    daily.to_parquet(out / "long.parquet")
    sector.to_parquet(out / "long_sector.parquet")
    check, _ = summarise(early[keep])
    both = pd.concat([check["main"], daily["main"]], axis=1).loc[overlap["datetime"].min():].dropna().iloc[1:]
    print("overlap days", len(both), "largest gap", (both.iloc[:, 0] - both.iloc[:, 1]).abs().max())
    canonical = pd.read_parquet(out / "panel.parquet")["main"]
    gap = (daily["main"] - canonical).loc["2009":].dropna()
    print("vs adjusted-price index from 2009: correlation", daily["main"].loc["2009":].corr(canonical),
          "largest gap", gap.abs().max(), "annual", gap.mean() * 252)
    print(daily.describe().T.to_string())
    print((1 + daily["main"]).groupby(daily.index.year).prod().sub(1).round(2).to_dict())
    print(daily["count"].groupby(daily.index.year).mean().round(0).to_dict())


def low_lag_trend(price: pd.Series, d: int) -> pd.Series:
    a, p = 2 / (d + 1), price.to_numpy()
    out = p.copy()
    for t in range(2, len(p)):
        out[t] = ((a - a * a / 4) * p[t] + a * a / 2 * p[t - 1] - (a - 0.75 * a * a) * p[t - 2]
                  + 2 * (1 - a) * out[t - 1] - (1 - a) ** 2 * out[t - 2])
    return pd.Series(out, price.index)


def hysteresis(value: pd.Series, up: float, down: float) -> pd.Series:
    """1 from the day ``value`` rises above ``up`` until it falls below ``down``; NaN before the first crossing."""
    return pd.Series(np.select([value > up, value < down], [1.0, 0.0], np.nan), value.index).ffill()


def hmm_filter(x: np.ndarray, mean: list, std: list, stay: list) -> tuple[np.ndarray, np.ndarray]:
    """P(state 0) after seeing each day and just before it."""
    density = [np.exp(-0.5 * ((x - mean[k]) / std[k]) ** 2) / std[k] + 1e-300 for k in (0, 1)]
    a, b, filtered, ahead = density[0].tolist(), density[1].tolist(), [], []
    p = 0.5
    for i in range(len(a)):
        prior = p * stay[0] + (1 - p) * (1 - stay[1])
        u = prior * a[i]
        p = u / (u + (1 - prior) * b[i])
        ahead.append(prior)
        filtered.append(p)
    return np.array(filtered), np.array(ahead)


def hmm_probability(returns: pd.Series, first_year: int) -> pd.Series:
    """Filtered probability of the higher-mean state of a two-state Gaussian HMM refitted before each year."""
    out = pd.Series(np.nan, returns.index)
    years = returns.index.year
    for year in range(first_year, years[-1] + 1):
        past = returns[years < year].to_numpy()
        mean, std, stay = [past.mean()] * 2, [past.std() * 0.7, past.std() * 1.5], [0.98, 0.98]

        for _ in range(40):
            f, prior = hmm_filter(past, mean, std, stay)
            smooth = f.copy()
            s = smooth[-1]
            moves = np.empty((len(f) - 1, 2))  # P(stay in 0), P(stay in 1) of each step
            fl, pl = f.tolist(), prior.tolist()
            for i in range(len(fl) - 2, -1, -1):
                r0, r1 = s / max(pl[i + 1], 1e-12), (1 - s) / max(1 - pl[i + 1], 1e-12)
                m0, m1 = fl[i] * stay[0] * r0, (1 - fl[i]) * stay[1] * r1
                s = m0 + fl[i] * (1 - stay[0]) * r1
                moves[i] = m0, m1
                smooth[i] = s
            for k, w in enumerate((smooth, 1 - smooth)):
                mean[k] = float(w @ past / w.sum())
                std[k] = max(float(np.sqrt(w @ (past - mean[k]) ** 2 / w.sum())), 1e-4)
                stay[k] = float(np.clip(moves[:, k].sum() / w[:-1].sum(), 0.5, 0.999))
        now = years == year
        state, _ = hmm_filter(np.r_[past[-250:], returns[now].to_numpy()], mean, std, stay)
        state = state[-now.sum():]
        out[now] = state if mean[0] > mean[1] else 1 - state
    return out


def signals(daily: pd.DataFrame, sector: pd.DataFrame, out: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Continuous signals (positive = bullish), published on/off states, and exposures dynamic by design."""
    index = daily.index
    nav = (1 + daily["main"].fillna(0)).cumprod()
    before = nav.shift(1)
    high, low, amount = before * (1 + daily["high"]), before * (1 + daily["low"]), daily["amount"]

    def ref(name: str, column: str, date: str = "trade_date") -> pd.Series:
        frame = pd.read_parquet(out / "ref" / f"{name}.parquet")
        return frame.assign(d=pd.to_datetime(frame[date].astype(str))).set_index("d")[column].astype(float).sort_index()

    def monthly(name: str, make: object, day: int) -> pd.Series:
        frame = pd.read_parquet(out / "ref" / f"{name}.parquet").sort_values("month")
        values = make(frame).astype(float)
        known = pd.to_datetime(frame["month"].astype(str), format="%Y%m") + pd.offsets.MonthBegin(1)
        values.index = pd.DatetimeIndex(known) + pd.Timedelta(days=day - 1)
        return as_known(values, index, True)

    def gap(series: pd.Series, window: int) -> pd.Series:
        return np.log(series / series.rolling(window).mean())

    sse = ref("sse", "close")
    margin = ref("margin", "rzye").add(ref("margin_sz", "rzye")).dropna()
    shibor3, shibor1y, pe = ref("shibor", "3m", "date"), ref("shibor", "1y", "date"), ref("csi300_basic", "pe_ttm")
    erp = (100 / pe - as_known(shibor1y, pe.index, True)).dropna()
    vol = daily["main"].rolling(20).std()
    flow = pd.read_parquet(out / "flow.parquet")["flow"].reindex(index).rolling(20).mean()
    limits = daily["limits"].rolling(20).mean()
    x = pd.DataFrame({
        "T1": gap(nav, 200), "T2": gap(nav, 60), "T3": np.log(nav / nav.shift(250)), "M1": gap(nav, 20),
        "M3": np.log(nav / nav.shift(20)) - as_known(np.log(sse / sse.shift(20)), index, True),
        "B1": (daily["breadth"] - 0.5).where(np.arange(len(index)) >= 60),
        "B2": limits - limits.rolling(250).median(),
        "F1": np.log(amount.rolling(20).mean() / amount.rolling(250).mean().shift(20)),
        "F2": as_known(np.log(margin / margin.shift(20)), index, False),
        "F3": flow - flow.rolling(250).median(),
        "V1": 1 - vol / vol.rolling(250).median(),
        "E1": as_known(erp - erp.rolling(1250, min_periods=750).median(), index, True),
        "P1": monthly("pmi", lambda f: f["pmi010000"] - 50 + 1e-9, 1),
        "P2": monthly("m_long", lambda f: (f["m1_yoy"] - f["m2_yoy"]).diff(3), 16),
        "P3": -as_known(shibor3 - shibor3.shift(60), index, True),
        "U1": as_known(gap(ref("spx_long", "close"), 200), index, False),
    }, index=index)
    on = (x > 0).astype(float).where(x.notna())
    on["K1"] = np.where(index.month.isin([1, 4]), 0.0, 1.0)

    # published rules
    beta = high.rolling(18).cov(low) / low.rolling(18).var()
    r2 = high.rolling(18).corr(low) ** 2
    x["RS"] = (beta - beta.rolling(600).mean()) / beta.rolling(600).std() * r2
    on["RS"] = hysteresis(x["RS"], 0.7, -0.7)
    x["LL"] = low_lag_trend(nav, 60).pct_change().where(np.arange(len(nav)) > 120)
    middle = (high + low) / 2
    jaw, teeth, lips = (middle.rolling(n).mean().shift(k) for n, k in ((13, 8), (8, 5), (5, 3)))
    x["AL"] = np.log(lips / jaw)
    order = np.select([(lips > teeth) & (teeth > jaw), (lips < teeth) & (teeth < jaw)], [1.0, 0.0], np.nan)
    on["AL"] = pd.Series(order, index).ffill()
    ratio = sse.pct_change().rolling(250).std() / ref("sse_basic", "turnover_rate_f").rolling(250).mean()
    ratio = ratio.dropna()
    x["BB"] = as_known(ratio.rolling(60).mean() / ratio.rolling(20).mean() - 1, index, True)
    fast = daily["trend"].where(np.arange(len(index)) >= 160).rolling(150).mean()
    x["DI"] = fast - fast.rolling(25).mean()
    up = (1 + daily["high"]) / (1 + daily["night"]) - 1
    down = 1 - (1 + daily["low"]) / (1 + daily["night"])
    x["UD"] = (up - down).rolling(60).mean()
    moment = (daily["main"] ** 5).rolling(20).mean()
    x["M5"] = moment.dropna().ewm(span=90, adjust=False).mean().diff().reindex(index)
    for name in ("LL", "BB", "DI", "UD", "M5"):
        on[name] = (x[name] > 0).astype(float).where(x[name].notna())
    herd = np.full(len(index), np.nan)
    market, spread = daily["main"].to_numpy(), daily["csad"].to_numpy()
    for t in range(23, len(index)):
        m = np.abs(market[t - 21 : t + 1])
        design = np.c_[np.ones(22), m, m**2]
        if np.isnan(design).any():
            continue
        coef, *_ = np.linalg.lstsq(design, spread[t - 21 : t + 1], rcond=None)
        rest = spread[t - 21 : t + 1] - design @ coef
        error = math.sqrt(rest @ rest / 19 * np.linalg.pinv(design.T @ design)[2, 2])
        herd[t] = float(coef[2] < -1.96 * error and market[t - 21 : t + 1].mean() > 0)
    on["CK"] = pd.Series(herd, index).rolling(22, min_periods=1).max()
    busy = amount.rolling(5).mean() / amount.rolling(100).mean()
    on["VE"] = ((busy > 1.15) | (busy < 1.15**-2.3)).astype(float).where(busy.notna())
    average = nav.rolling(50).mean()
    bull = nav.rolling(5).mean() > nav.rolling(90).mean()
    x["PV"] = (average / average.shift(3) * busy - np.where(bull, 1.125, 1.275)).where(nav.rolling(90).mean().notna())
    on["PV"] = (x["PV"] > 0).astype(float).where(x["PV"].notna())

    # weekly rules, read on the last trading day of each week
    week = nav.pct_change(5)
    level = (1 + sector.fillna(0)).cumprod()
    sectors = level.pct_change(5).where(sector.notna())
    betas = sectors.rolling(50, min_periods=40).cov(week).div(week.rolling(50).var(), axis=0)
    x["GS"] = sectors.rank(axis=1).corrwith(betas.where(sectors.notna()).rank(axis=1), axis=1)
    last = pd.Series(index.to_period("W"), index)
    weekly = x["GS"][last != last.shift(-1)]
    lowest, highest = weekly.rolling(2).min(), weekly.rolling(2).max()
    twice = np.select([lowest > 0.3, highest < -0.3], [1.0, 0.0], np.nan)
    on["GS"] = pd.Series(twice, weekly.index).ffill().reindex(index).ffill()
    closes, turnover = nav[weekly.index], amount.groupby(last.to_numpy()).sum().to_numpy()
    volume = (np.sign(closes.diff()).fillna(0) * turnover).cumsum()
    votes = [(s.rolling(i).mean() >= s.rolling(j).mean()).where(s.rolling(j).mean().notna() & (np.arange(len(s)) >= j))
             for s in (closes, volume) for i in (1, 2, 3) for j in (9, 12)]
    votes += [(closes >= closes.shift(j)).where(closes.shift(j).notna()) for j in (9, 12)]
    share = pd.concat(votes, axis=1).astype(float).mean(axis=1, skipna=False)
    on["NE"] = (share >= 0.5).astype(float).where(share.notna()).reindex(index).ffill()

    dynamic = pd.DataFrame({"NE": share.reindex(index).ffill()})
    month, slow = daily["main"].rolling(22).std(), daily["main"].rolling(126).std()
    variance = month**2
    dynamic["MM"] = (variance.expanding(250).median() / variance).clip(upper=1)
    dynamic["BA"] = (slow.expanding(250).median() / slow).clip(upper=1)
    dynamic["CH"] = (month / month.expanding(250).median()).clip(upper=1)
    dynamic["HM"] = hmm_probability(daily["main"].fillna(0), 2000)
    on["HM"] = (dynamic["HM"] > 0.5).astype(float).where(dynamic["HM"].notna())
    return x, on, dynamic


def build(daily: pd.DataFrame, sector: pd.DataFrame, out: Path) -> pd.DataFrame:
    """Exposure decided at each close (NaN before a case has data), held until its next decision day."""
    x, on, dynamic = signals(daily, sector, out)
    rank = x.expanding(250).rank(pct=True)
    dynamic = pd.concat([rank, dynamic], axis=1)
    cases = {f"{c}-B": on[c] if c in DAILY_RULES else hold_between(on[[c]], "W")[c] for c in on}
    cases |= {f"{c}-D": hold_between((dynamic[[c]] * 10).round() / 10, "W")[c] for c in dynamic}
    vote, mean = on.mean(axis=1), dynamic.mean(axis=1)
    ready = index_from(on["T1"])
    ahead = np.log1p(daily["main"]).rolling(HORIZON).sum().shift(-HORIZON)
    variance = daily["main"].rolling(250).var() * HORIZON
    mixed = pd.DataFrame({
        "V-B": (vote >= 0.5).astype(float), "W-D": (vote * 10).round() / 10, "A-D": (mean * 10).round() / 10,
    }).where(daily.index.to_series() >= ready)
    for code, model in (("R", "ridge"), ("G", "lgbm")):
        forecast = walk_forward(x, ahead, model, first=2003, since=1998)
        mixed[f"{code}-B"] = (forecast > 0).astype(float).where(forecast.notna())
        mixed[f"{code}-D"] = ((forecast / (3 * variance)).clip(0, 1) * 10).round() / 10
        z = pd.concat([forecast, ahead, ahead.shift(HORIZON).expanding().mean()], axis=1).dropna()
        for name, (a, b) in ({"03-26": ("2003", "2026")} | PERIODS).items():
            if z.loc[a:b].empty:
                continue
            f, y, m = z.loc[a:b].to_numpy().T
            r2 = 1 - ((y - f) ** 2).sum() / ((y - m) ** 2).sum()
            print(f"{model} next-20-day forecast {name}: R2 vs past mean {r2:+.3f}",
                  f"hit {np.mean((f > 0) == (y > 0)):.0%} always-up {np.mean(y > 0):.0%}",
                  f"corr {np.corrcoef(f, y)[0, 1]:+.2f}")
    return pd.concat([pd.DataFrame(cases), hold_between(mixed, "W")], axis=1)


def index_from(series: pd.Series) -> pd.Timestamp:
    return series.first_valid_index()


def masked_sharpe(r: np.ndarray, m: np.ndarray) -> np.ndarray:
    n = m.sum(axis=0)
    mean = (r * m).sum(axis=0) / n
    return mean / np.sqrt(((r - mean) ** 2 * m).sum(axis=0) / (n - 1)) * np.sqrt(252)


def shifted_sharpe(job: tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]) -> np.ndarray:
    """Sharpe of every case (columns) when its exposure path is moved round its own history by each fraction (rows)."""
    target, first, fractions, d = job
    moved = np.concatenate([
        np.column_stack([np.r_[np.ones(s), np.roll(target[s:, i], int(f * (len(d) - s)))] for i, s in enumerate(first)])
        for f in fractions
    ], axis=1)
    mask = np.arange(len(d))[:, None] >= np.tile(first, len(fractions))[None, :]
    return masked_sharpe(simulate(moved, d)[0], mask).reshape(len(fractions), -1)


def _test(root: Path, out: Path) -> None:
    daily = pd.read_parquet(out / "long.parquet")
    target = build(daily, pd.read_parquet(out / "long_sector.parquet"), out).shift(1).loc[START:END]
    judge(target, daily, out, "long")


def judge(target: pd.DataFrame, daily: pd.DataFrame, out: Path, name_of_run: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare each traded exposure path with always full over the same days; returns the table and daily returns."""
    d = daily.loc[START:END].rename(columns={"main": "strat", "night": "strat_night"})
    begins = target.apply(index_from)
    first = d.index.get_indexer(begins)
    filled = target.ffill().fillna(1.0)
    mask = np.arange(len(d))[:, None] >= first[None, :]
    full = d["strat"].to_numpy()

    r, w = simulate(filled.to_numpy(), d)
    returns, weights = pd.DataFrame(r, d.index, target.columns), pd.DataFrame(w, d.index, target.columns)
    observed, base = masked_sharpe(r, mask), masked_sharpe(np.repeat(full[:, None], len(first), 1), mask)
    fractions = np.arange(int(0.03 * len(d)), int(0.97 * len(d))) / len(d)
    jobs = [(filled.to_numpy(), first, chunk, d) for chunk in np.array_split(fractions, len(fractions) // 20)]
    with ProcessPoolExecutor(8) as pool:
        null = np.concatenate(list(pool.map(shifted_sharpe, jobs)))
    p = (1 + (null >= observed).sum(axis=0)) / (1 + len(null))
    ranks = (len(null) + 1 - pd.DataFrame(null).rank(method="min").to_numpy()) / (1 + len(null))
    smallest = ranks.min(axis=1)

    rows = {}
    for i, case in enumerate(target):
        mine, hold = returns[case].iloc[first[i]:], d["strat"].iloc[first[i]:]
        a, b = metrics(mine), metrics(hold)
        row = {"from": begins[case].strftime("%Y-%m"), "ann": a[0], "full ann": b[0], "sh": a[1], "full sh": b[1],
               "mdd": a[2], "full mdd": b[2], "invested": weights[case].iloc[first[i]:].mean(),
               "turn/yr": weights[case].diff().abs().iloc[first[i]:].mean() * 252}
        worse = 0
        for name, (s, e) in PERIODS.items():
            part = mine.loc[s:e]
            if len(part) >= 250:
                row[f"d{name}"] = metrics(part)[1] - metrics(hold.loc[s:e])[1]
                worse += row[f"d{name}"] < 0
        row |= {"worse": worse, "p": p[i], "p-adj": (1 + (smallest <= p[i]).sum()) / (1 + len(null))}
        row["pass"] = bool(a[1] >= b[1] + 0.1 and worse <= 1 and a[2] > b[2] and row["p-adj"] < 0.05)
        rows[case] = row
    assert np.allclose(simulate(np.ones((len(d), 1)), d)[0][:, 0], full), "full exposure must reproduce the index"
    table = pd.DataFrame(rows).T
    table.to_csv(out / f"{name_of_run}_timing.csv")
    for name, (s, e) in ({"2000+": ("2000", "2026")} | PERIODS).items():
        print("full", name, [round(v, 3) for v in metrics(d["strat"].loc[s:e])])
    shown = table.sort_values("sh", key=lambda v: (table["sh"] - table["full sh"]).astype(float), ascending=False)
    print(shown.map(lambda v: round(v, 3) if isinstance(v, float) else v).to_string())
    print("sharpe above full:", int((observed > base).sum()), "of", len(base))
    print("pass:", table.index[table["pass"]].tolist())
    returns.where(mask).assign(full=d["strat"]).to_parquet(out / f"{name_of_run}_returns.parquet")
    weights.where(mask).to_parquet(out / f"{name_of_run}_weights.parquet")
    target.to_parquet(out / f"{name_of_run}_target.parquet")
    return table, returns


def _robust(root: Path, out: Path) -> None:
    """Neighbouring parameters, one day later and double cost for the trend rules; for stability, not for selection."""
    daily = pd.read_parquet(out / "long.parquet")
    nav = (1 + daily["main"].fillna(0)).cumprod()
    cases = {f"LLT d={n}": low_lag_trend(nav, n).diff() > 0 for n in range(20, 100, 10)}
    cases |= {f"above MA{n}": nav > nav.rolling(n).mean() for n in (5, 10, 20, 30, 60, 90, 120, 200, 250)}
    target = pd.DataFrame(cases).astype(float)
    weekly = hold_between(target, "W").add_suffix(" weekly")
    target = pd.concat([target, weekly], axis=1)
    d = daily.loc[START:END].rename(columns={"main": "strat", "night": "strat_night"})
    rows = {}
    for delay, slip in ((1, 0.0), (2, 0.0), (1, 0.00125)):
        traded = target.shift(delay).loc[START:END].to_numpy()
        returns = pd.DataFrame(simulate(traded, d, slip)[0], d.index, target.columns)
        for name, (a, b) in ({"2000+": ("2000", "2026")} | PERIODS).items():
            tag = f"{'late ' if delay == 2 else ''}{'2x cost ' if slip else ''}{name}"
            rows[tag] = returns.loc[a:b].apply(lambda v: metrics(v)[1]) - metrics(d["strat"].loc[a:b])[1]
    print("Sharpe minus always full\n" + pd.DataFrame(rows).round(2).to_string())


def useful(rank: pd.DataFrame, ahead: pd.Series, either_sign: bool) -> pd.DataFrame:
    """Rank IC of each signal with the next 20 days; ``kept`` marks the reliable ones without near-copies."""
    rows = {}
    for name in rank:
        z = pd.concat([rank[name], ahead], axis=1).dropna().rank()
        if len(z) < 750 or z.iloc[:, 0].nunique() < 2:
            continue
        product = (z - z.mean()).div(z.std()).prod(axis=1)
        same = (np.sign(product.groupby(product.index.year).mean()) == np.sign(product.mean())).mean()
        rows[name] = (product.mean(), slope_mean_t(product, 40), same)
    table = pd.DataFrame(rows, index=["ic", "t", "same"]).T
    good = table[(table["t"].abs() >= 1.65) & (table["same"] >= 0.6)]
    if not either_sign:
        good = good[good["ic"] > 0]
    kept: list[str] = []
    alike = rank.corr().abs()
    for name in good["t"].abs().sort_values(ascending=False).index:
        if all(not alike.loc[name, k] > 0.7 for k in kept):
            kept.append(name)
    return table.assign(kept=table.index.isin(kept))


def exposure(rank: pd.DataFrame, weight: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Dynamic and on/off exposure from signed weights; a negative weight uses the signal upside down."""
    part = rank[weight.index]
    aligned = part * np.sign(weight) + (weight < 0)
    size = part.notna().mul(weight.abs(), axis=1)
    score = (aligned.fillna(0) * size).sum(axis=1) / size.sum(axis=1).replace(0, np.nan)
    return (score.expanding(250).rank(pct=True) * 10).round() / 10, (score > 0.5).astype(float)


def percentiles(daily: pd.DataFrame, out: Path) -> tuple[pd.DataFrame, pd.Series]:
    """Every signal as a percentile of its own past, and the market return over the next 20 days."""
    x, on, dynamic = signals(daily, pd.read_parquet(out / "long_sector.parquet"), out)
    raw = pd.concat([x, dynamic, on[[c for c in on if c not in x and c not in dynamic]]], axis=1)
    rank = raw.loc["1997":].expanding(250).rank(pct=True)
    return rank, next_return(daily["main"]).reindex(rank.index)


def next_return(daily: pd.Series) -> pd.Series:
    return np.log1p(daily).rolling(HORIZON).sum().shift(-HORIZON)


def _screen(root: Path, out: Path) -> None:
    daily = pd.read_parquet(out / "long.parquet")
    rank, ahead = percentiles(daily, out)
    spans = {"98-04": ("1998", "2004"), "05-14": ("2005", "2014"), "15-21": ("2015", "2021"), "22+": ("2022", "2026")}
    ics = {}
    for name, (a, b) in ({"all": ("1998", "2026")} | spans).items():
        found = useful(rank.loc[a:b], ahead.loc[a:b], True)
        ics[f"IC {name}"], ics[f"t {name}"] = found["ic"], found["t"]
    print(f"{rank.shape[1]} signals: rank IC with the next {HORIZON} days\n"
          + pd.DataFrame(ics).sort_values("t all", ascending=False).round(2).to_string())

    pieces: dict[str, list[pd.Series]] = {}
    picks, checks = {}, []
    for year in range(2005, 2027):
        for window, start in (("E", "1998"), ("L", str(year - 8))):
            past = slice(start, str(year - 1))
            known = ahead.loc[past].iloc[:-HORIZON]
            for sign in "PS":
                table = useful(rank.loc[past].iloc[:-HORIZON], known, sign == "S")
                chosen = table[table["kept"]]
                picks[year, window + sign] = " ".join(f"{'-' if v < 0 else ''}{c}" for c, v in chosen["ic"].items())
                if sign == "S":
                    now = rank.loc[str(year)].corrwith(ahead.loc[str(year)], method="spearman")
                    checks.append(pd.DataFrame({"window": window, "year": year, "past": table["ic"], "now": now,
                                                "kept": table["kept"]}).dropna())
                for how, weight in (("e", np.sign(chosen["ic"])), ("i", chosen["ic"])):
                    if len(chosen):
                        pair = exposure(rank.loc[start : str(year)], weight)
                    else:
                        pair = (pd.Series(1.0, rank.loc[str(year)].index),) * 2
                    for kind, values in zip("DB", pair, strict=True):
                        pieces.setdefault(f"{window}{sign}{how}-{kind}", []).append(values.loc[str(year)])
    cases = {name: pd.concat(parts) for name, parts in pieces.items()}
    for kind, values in zip("DB", exposure(rank, pd.Series(1.0, rank.columns)), strict=True):
        cases[f"ALL-{kind}"] = values.loc["2005":]
    print("\npicked each year\n" + pd.Series(picks).unstack().to_string())
    check = pd.concat(checks)
    for window, part in check.groupby("window"):
        signed = np.sign(part["past"]) * part["now"]
        yearly = part["past"].corr(part["now"], "spearman")
        print(f"{window}: correlation of past IC with the IC of the year {yearly:+.2f};",
              f"IC of the year in the past direction: picked {signed[part['kept']].mean():+.3f}, other",
              f"{signed[~part['kept'].astype(bool)].mean():+.3f};",
              "picked by period", {n: round(signed[part["kept"] & part["year"].between(int(a), int(b))].mean(), 3)
                                   for n, (a, b) in spans.items() if n != "98-04"})

    target = hold_between(pd.DataFrame(cases), "W").shift(1).loc["2005":END].reindex(daily.loc[START:END].index)
    print()
    table, returns = judge(target, daily, out, "screen")
    hindsight = useful(rank, ahead, True).query("kept")["ic"]
    cheat = pd.DataFrame(dict(zip(("cheat-D", "cheat-B"), exposure(rank, np.sign(hindsight)), strict=True)))
    everything = target.join(hold_between(cheat, "W").shift(1)).loc["2005-02":]
    print("\npicked with hindsight:", hindsight.round(2).to_dict())
    strict = against_constant_share(everything, daily, out, ("2005", "2015", "2022"))
    print("pass with the 2015+ condition:", [c for c in table.index[table["pass"]] if strict[c]])


def against_constant_share(target: pd.DataFrame, daily: pd.DataFrame, out: Path, years: tuple[str, ...]) -> pd.Series:
    """Print every case next to a constant share of the same volatility, on the main board and on the live-style run.

    Returns whether a case beats full by 0.1 Sharpe, and the constant share by return, on the main board since 2015.
    """
    live = pd.read_parquet(out / "panel.parquet").loc["2015":END].dropna(subset=["strat", "strat_night"])
    main_board = daily.loc[target.index[0]:END].rename(columns={"main": "strat", "night": "strat_night"})
    tables = []
    for title, d, starts in (("main board", main_board, years), ("live micro-cap", live, ("2015", "2022"))):
        w = target.reindex(d.index)
        r = pd.DataFrame(simulate(w.to_numpy(), d)[0], d.index, w.columns)
        rows = {}
        for year in starts:
            hold = d["strat"].loc[year:]
            rows["full", year] = [*metrics(hold), 1.0, np.nan, np.nan]
            for case in w:
                mine = r[case].loc[year:]
                share = mine.std() / hold.std()
                rows[case, year] = [*metrics(mine), share, metrics(hold * share)[0], slope_mean_t(mine - hold * share)]
        columns = ["ann", "sharpe", "mdd", "same-vol share", "its ann", "t of difference"]
        tables.append(pd.DataFrame(rows, index=columns).T.unstack())
        print(f"\n{title}\n" + tables[-1].round(2).to_string())
    since = tables[0].xs("2015", axis=1, level=1)
    return (since["sharpe"] >= since["sharpe"]["full"] + 0.1) & (since["ann"] > since["its ann"])


def whole_cases(rank: pd.DataFrame, market: pd.Series) -> tuple[pd.DataFrame, dict[str, pd.Series]]:
    """Pick once on every day of ``market`` and hold that pick over the same days: in-sample on purpose."""
    cases, picks = {}, {}
    ahead = next_return(market)
    for sign in "PS":
        chosen = useful(rank.loc[market.index], ahead, sign == "S").query("kept")["ic"].astype(float)
        picks[sign] = chosen
        for how, weight in (("e", np.sign(chosen)), ("i", chosen)):
            pair = exposure(rank, weight) if len(chosen) else (pd.Series(1.0, rank.index),) * 2
            cases |= {f"{sign}{how}-{kind}": values for kind, values in zip("DB", pair, strict=True)}
    return hold_between(pd.DataFrame(cases), "W").shift(1).loc[market.index], picks


def whole_shifted(job: tuple[pd.DataFrame, pd.DataFrame, np.ndarray]) -> list[tuple]:
    """Pick, combine and backtest again with the market moved round its own history by each number of days."""
    rank, d, offsets = job
    found = []
    for k in offsets:
        moved = d.copy()
        columns = ["strat", "strat_night", "stuck"]
        moved[columns] = np.roll(d[columns].to_numpy(), int(k), axis=0)
        target, picks = whole_cases(rank, moved["strat"])
        r = simulate(target.fillna(1.0).to_numpy(), moved)[0]
        found.append((len(picks["P"]), len(picks["S"]), *masked_sharpe(r, np.ones_like(r, dtype=bool))))
    return found


def _whole(root: Path, out: Path) -> None:
    daily = pd.read_parquet(out / "long.parquet")
    rank, _ = percentiles(daily, out)
    d = daily.loc[START:END].rename(columns={"main": "strat", "night": "strat_night"})
    now, ahead = rank.loc[d.index], next_return(d["strat"])
    table = useful(now, ahead, True).rename(columns={"kept": "kept S"}).astype({"kept S": bool})
    table["kept P"] = useful(now, ahead, False)["kept"].astype(bool)
    table["high"] = [ahead[now[c] > 2 / 3].mean() for c in table.index]
    table["low"] = [ahead[now[c] <= 1 / 3].mean() for c in table.index]
    table["from"] = [now[c].first_valid_index().strftime("%Y-%m") for c in table.index]
    print(table.sort_values("t", key=lambda t: -t.astype(float).abs()).map(
        lambda v: round(v, 3) if isinstance(v, float) else v).to_string())
    print("mean 20-day return", round(ahead.mean(), 4))
    target, picks = whole_cases(rank, d["strat"])
    print({k: v.round(2).to_dict() for k, v in picks.items()}, "\n")
    judged, returns = judge(target, daily, out, "whole")
    strict = against_constant_share(target, daily, out, ("2000", "2015", "2022"))

    offsets = np.linspace(0.03 * len(d), 0.97 * len(d), 1000).astype(int)
    with ProcessPoolExecutor(8) as pool:
        jobs = [(rank, d, chunk) for chunk in np.array_split(offsets, 40)]
        null = pd.DataFrame([row for part in pool.map(whole_shifted, jobs) for row in part],
                            columns=["picked P", "picked S", *target])
    null.to_csv(out / "whole_null.csv", index=False)
    ours = judged["sh"].astype(float)
    best = null[list(target)].max(axis=1)
    print("\npicking again on a market moved round its history, 1000 times")
    print(null.describe(percentiles=[0.05, 0.5, 0.95]).round(3).to_string())
    print("best of 8 by luck:", best.quantile([0.05, 0.5, 0.95]).round(3).to_dict())
    p = pd.DataFrame({"own p": [(1 + (null[c] >= ours[c]).sum()) / 1001 for c in target],
                      "p of 8": [(1 + (best >= ours[c]).sum()) / 1001 for c in target]}, list(target))
    print(p.round(3).to_string())
    base = judged["sh"] >= judged["full sh"] + 0.1
    base &= (judged["worse"] <= 1) & (judged["mdd"] > judged["full mdd"])
    print("pass:", [c for c in target if base[c] and strict[c] and p.loc[c, "p of 8"] < 0.05])


if __name__ == "__main__":
    main()
