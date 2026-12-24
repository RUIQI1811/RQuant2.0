"""Does a market forecast improve the live micro-cap strategy when it decides between full and zero exposure?

Usage (project root, rquant environment):

    python scripts/analysis/market_timing.py panel --root .   # daily pool, breadth and strategy series
    python scripts/analysis/market_timing.py flow --root .    # daily large-order net inflow (can run beside ``panel``)
    python scripts/analysis/market_timing.py test --root .    # predictive table, timing table, shift test

The 19 signals, 4 combinations and the pass rule were written down before any result:
``runs/rules/market-timing/plan.md``.
Index, margin, Shibor, PMI, money-supply and S&P 500 series are read from ``runs/rules/market-timing/ref`` (Tushare).
A signal uses data known at the close of day ``t``; exposure changes at the open of ``t + 1``.
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

RUN = "poolsize-pool1-2015-live-300"
START, END = "2015-01-06", "2026-12-08"
FEE = 0.00125  # 5 CNY minimum on one of 50 orders of 4,000 CNY, per unit of exposure traded
WINDOWS = {"2015-21": ("2015", "2021"), "2020+": ("2020", "2026"), "2022+": ("2022", "2026"), "2015+": ("2015", "2026")}
HORIZON = 20


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("panel", "flow", "test"))
    parser.add_argument("--root", default=".")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    {"panel": _panel, "flow": _flow, "test": _test}[args.command](root, root / "runs" / "rules" / "market-timing")


def _panel(root: Path, out: Path) -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from rule_strategies import _pivot

    from rquant.universe import on_board, universe_mask
    from rquant.workflow.rule_strategies import RuleParams, microcap_score, top_n, tradable_base

    columns = ["datetime", "instrument", "open", "high", "low", "close", "raw_close", "raw_pre_close", "raw_amount",
               "limit_sell", "sector", "is_st", "listed_days"]

    def read(year: int) -> pd.DataFrame:
        bars = pd.read_parquet(root / f"data/canonical/bars/year={year}/bars.parquet", columns=columns)
        bars = bars[on_board(bars["instrument"], "main")]
        bars["member"] = universe_mask(bars, "main").to_numpy(dtype=bool)
        value = pd.read_parquet(root / f"data/canonical/reference/daily_basic/year={year}/data.parquet",
                                columns=["datetime", "instrument", "total_mv", "pb"])
        value = value.drop_duplicates(["datetime", "instrument"], keep="last")
        for frame in (bars, value):
            frame["datetime"] = pd.to_datetime(frame["datetime"])
        return bars.merge(value, on=["datetime", "instrument"], how="left")

    with ThreadPoolExecutor(6) as pool:
        bars = pd.concat(pool.map(read, range(2008, 2027)), ignore_index=True)
    index = pd.DatetimeIndex(sorted(bars["datetime"].unique()))
    names = pd.Index(sorted(bars["instrument"].unique()))

    def panel(column: str, fill: object = np.nan) -> pd.DataFrame:
        return _pivot(bars, column, index, names, fill=fill)

    member, limit_down = panel("member", False), panel("limit_sell", False)
    close, open_, amount = panel("close"), panel("open"), panel("raw_amount")
    change = panel("raw_close") / panel("raw_pre_close") - 1
    base = tradable_base(member, panel("raw_close"), amount, RuleParams())
    micro = top_n(microcap_score(base, panel("total_mv")), 300)

    def equal_weight(pool: pd.DataFrame, price: pd.DataFrame) -> pd.Series:
        returns = price / close.shift(1) - 1
        return returns.where(pool.shift(1, fill_value=False) & returns.abs().le(0.25)).mean(axis=1).fillna(0.0)

    filled = close.ffill()
    above = (filled > filled.rolling(60).mean()) & member
    count = member.sum(axis=1)
    returns = close / close.shift(1) - 1
    held = member.shift(1, fill_value=False) & returns.abs().le(0.25)
    returns = returns.where(held)
    long_trend = filled > filled.rolling(160).mean()
    traded, book = amount.where(member), panel("pb")
    daily = pd.DataFrame({
        "main": equal_weight(member, close), "micro": equal_weight(micro, close),
        "micro_night": equal_weight(micro, open_.where(close.notna())),
        "breadth": above.sum(axis=1) / count,
        # 9.7%: members exclude ST stocks, so the daily limit is 10%
        "limits": ((change >= 0.097) & member).sum(axis=1) / count - ((change <= -0.097) & member).sum(axis=1) / count,
        "micro_high": equal_weight(micro, panel("high")), "micro_low": equal_weight(micro, panel("low")),
        "csad": returns.sub(returns.mean(axis=1), axis=0).abs().mean(axis=1),
        "trend_main": (long_trend & member).sum(axis=1) / count,
        "trend_micro": (long_trend & micro).sum(axis=1) / micro.sum(axis=1).clip(lower=1),
        "micro_amount": amount.where(micro).sum(axis=1),
        "micro_share": amount.where(micro).sum(axis=1) / traded.sum(axis=1),
        "micro_pb": book.where(micro).median(axis=1) / book.where(member).median(axis=1),
        "micro_breadth": ((filled > filled.rolling(20).mean()) & micro).sum(axis=1) / micro.sum(axis=1).clip(lower=1),
    }).join(leaders_share(traded))
    run = root / "runs" / "walk-forward" / RUN
    portfolio = pd.read_parquet(run / "portfolio.parquet").set_index("datetime")
    portfolio.index = pd.to_datetime(portfolio.index)
    positions = pd.read_parquet(run / "positions.parquet")
    positions["datetime"] = pd.to_datetime(positions["datetime"])
    held = _pivot(positions, "adjusted_amount", index, names, fill=0.0).shift(1, fill_value=0.0)
    account = portfolio["account"].shift(1).reindex(index)
    value = held * filled.shift(1).fillna(0.0)
    night = (held * (open_ - filled.shift(1)).fillna(0.0)).sum(axis=1) / account
    net = portfolio["return"] - portfolio["cost"]
    # the run sells everything at the last open; value the book at that day's close instead
    net.iloc[-1] = (held * (close - filled.shift(1)).fillna(0.0)).loc[net.index[-1]].sum() / account[net.index[-1]]
    daily["strat"] = net.reindex(index)
    daily["strat_night"] = night
    daily["stuck"] = value.where(limit_down | open_.isna()).sum(axis=1) / value.sum(axis=1)
    daily.to_parquet(out / "panel.parquet")
    sector = panel("sector").ffill()
    codes = sorted(set(np.unique(sector.to_numpy()[~np.isnan(sector.to_numpy())])))
    sectors = pd.DataFrame({str(int(c)): returns.where(sector == c).mean(axis=1) for c in codes})
    sectors.to_parquet(out / "sector.parquet")
    print(daily.describe().T.to_string())


def leaders_share(amount: pd.DataFrame) -> pd.DataFrame:
    """Share of each day's turnover in its 1, 3, 5, 10 and 20 percent most traded stocks."""
    place, total = amount.rank(axis=1, pct=True), amount.sum(axis=1)
    return pd.DataFrame({f"crowd{n}": amount.where(place > 1 - n / 100).sum(axis=1) / total for n in (1, 3, 5, 10, 20)})


def _flow(root: Path, out: Path) -> None:
    def one(folder: Path) -> tuple[str, float]:
        pages = [pd.read_parquet(f) for f in sorted(folder.glob("page=*/data.parquet"))]
        x = pd.concat([page for page in pages if len(page)]).drop_duplicates("ts_code")
        big = x["buy_lg_amount"] + x["buy_elg_amount"] - x["sell_lg_amount"] - x["sell_elg_amount"]
        total = x[[c for c in x if c.startswith("buy_") and c.endswith("_amount")]].sum().sum()
        return folder.name[11:], float(big.sum() / total)

    with ThreadPoolExecutor(12) as pool:
        flow = pd.Series(dict(pool.map(one, sorted((root / "data/raw/moneyflow").glob("trade_date=*")))), name="flow")
    flow.index = pd.to_datetime(flow.index)
    flow.to_frame().to_parquet(out / "flow.parquet")
    print(flow.describe())


def as_known(series: pd.Series, index: pd.DatetimeIndex, same_day: bool) -> pd.Series:
    """Latest value on each trading day; ``same_day=False`` only sees values dated strictly earlier."""
    position = series.index.searchsorted(index, side="right" if same_day else "left") - 1
    return pd.Series(np.where(position >= 0, series.to_numpy()[position.clip(0)], np.nan), index=index)


def features(daily: pd.DataFrame, out: Path) -> pd.DataFrame:
    """Continuous signals; a positive value is the bullish side fixed in the plan."""
    index = daily.index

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

    def versus_median(series: pd.Series, window: int, minimum: int | None = None) -> pd.Series:
        return series - series.rolling(window, min_periods=minimum or window).median()

    # long-window index signals are computed on the index's own full history, then aligned
    big = ref("csi300", "close")
    turnover = pd.read_csv(out.parent / "turnover-corr" / "turnover_2012.csv", index_col=0).iloc[:, 0]
    turnover.index = pd.to_datetime(turnover.index)
    margin = ref("margin", "rzye").add(ref("margin_sz", "rzye")).dropna()
    shibor3, shibor1y = ref("shibor", "3m", "date"), ref("shibor", "1y", "date")
    pe = ref("csi300_basic", "pe_ttm")
    erp = 100 / pe - as_known(shibor1y, pe.index, True)
    spx = ref("spx", "close")
    main_nav, micro_nav = (1 + daily["main"]).cumprod(), (1 + daily["micro"]).cumprod()
    flow = pd.read_parquet(out / "flow.parquet")["flow"].reindex(index)
    vol = daily["micro"].rolling(20).std()
    share = daily["micro_share"].rolling(20).mean()
    x = {
        "T1": as_known(gap(big, 200), index, True),
        "T2": gap(main_nav, 60),
        "T3": as_known(np.log(big / big.shift(250)), index, True),
        "M1": gap(micro_nav, 20),
        "M2": gap(micro_nav, 60),
        "M3": np.log(micro_nav / micro_nav.shift(20)) - as_known(np.log(big / big.shift(20)), index, True),
        "B1": daily["breadth"] - 0.5,
        "B2": versus_median(daily["limits"].rolling(20).mean(), 250),
        "F1": as_known(np.log(turnover.rolling(20).mean() / turnover.rolling(250).mean().shift(20)), index, True),
        "F2": as_known(np.log(margin / margin.shift(20)), index, False),
        "F3": versus_median(flow.rolling(20).mean(), 250),
        "V1": -versus_median(vol, 250) / vol.rolling(250).median(),
        "C1": share.rolling(750).quantile(0.8) - share,
        "E1": as_known(versus_median(erp, 1250, 750), index, True),
        "P1": monthly("pmi", lambda f: f["pmi010000"] - 50 + 1e-9, 1),
        "P2": monthly("m", lambda f: (f["m1_yoy"] - f["m2_yoy"]).diff(3), 16),
        "P3": -as_known(shibor3 - shibor3.shift(60), index, True),
        "U1": as_known(gap(spx, 200), index, False),
    }
    x["K1"] = pd.Series(np.where(index.month.isin([1, 4]), -1.0, 1.0), index)
    return pd.DataFrame(x)


def walk_forward(
    x: pd.DataFrame, target: pd.Series, model: str, first: int = 2015, since: int = 2009
) -> pd.Series:
    """Yearly refit on everything before the year, minus the last HORIZON days whose target is not known yet."""
    from lightgbm import LGBMRegressor
    from sklearn.linear_model import Ridge

    prediction = pd.Series(np.nan, x.index)
    for year in range(first, 2027):
        test = x.index.year == year
        train = np.flatnonzero(x.index.year < year)[:-HORIZON]
        train = train[target.iloc[train].notna() & (x.index[train].year >= since)]
        a, y = x.iloc[train], target.iloc[train]
        if model == "ridge":
            mean, std = a.mean(), a.std().replace(0, 1)
            fit = Ridge(alpha=len(a)).fit(((a - mean) / std).fillna(0.0), y)
            prediction[test] = fit.predict(((x[test] - mean) / std).fillna(0.0))
        else:
            fit = LGBMRegressor(num_leaves=4, n_estimators=100, learning_rate=0.03, min_child_samples=200,
                                random_state=42, n_jobs=4, verbose=-1).fit(a, y)
            prediction[test] = fit.predict(x[test])
    return prediction


def hold_between(target: pd.DataFrame, period: str) -> pd.DataFrame:
    """Keep the exposure decided at the last close of each week (``W``) or month (``M``); ``D`` decides daily."""
    if period == "D":
        return target
    key = pd.Series(target.index.to_period(period), target.index)
    return target.where(key != key.shift(-1)).ffill()


def simulate(
    target: np.ndarray, d: pd.DataFrame, slip: float = 0.0, cash: float = 0.0
) -> tuple[np.ndarray, np.ndarray]:
    """Account returns and exposures (days x cases) of ``target`` exposures applied at each day's open.

    ``d`` holds the strategy's net return, its overnight part and the share of its book that cannot be sold at the open.
    """
    night, stuck = d["strat_night"].fillna(0).to_numpy(), d["stuck"].fillna(0).to_numpy()
    day = (1 + d["strat"].to_numpy()) / (1 + night) - 1
    stamp = np.where(d.index < pd.Timestamp("2023-08-28"), 0.001, 0.0005)
    weight = target[0].astype(float).copy()
    returns, weights = np.empty(target.shape), np.empty(target.shape)
    for t in range(len(target)):
        new = np.maximum(target[t], weight * stuck[t])
        change = new - weight
        cost = np.abs(change) * (FEE + slip) + np.maximum(-change, 0) * stamp[t]
        returns[t] = (1 + weight * night[t]) * (1 + new * day[t]) * (1 - cost) - 1 + (1 - new) * cash / 252
        weight = weights[t] = new
    return returns, weights


def sharpe(r: np.ndarray) -> np.ndarray:
    return r.mean(axis=0) / r.std(axis=0, ddof=1) * np.sqrt(252)


def metrics(r: pd.Series) -> tuple[float, float, float]:
    nav = np.r_[1.0, (1 + r).cumprod()]
    drawdown = nav / np.maximum.accumulate(nav) - 1
    return nav[-1] ** (252 / len(r)) - 1, float(sharpe(r.to_numpy())), float(drawdown.min())


def slope_t(x: pd.Series, y: pd.Series, lags: int) -> tuple[float, float]:
    """OLS slope of ``y`` on ``x`` and its Newey-West t."""
    z = pd.concat([x, y], axis=1).dropna().to_numpy()
    if len(z) < 250 or z[:, 0].std() == 0:
        return np.nan, np.nan
    u = z[:, 0] - z[:, 0].mean()
    slope = u @ z[:, 1] / (u @ u)
    h = u * (z[:, 1] - z[:, 1].mean() - slope * u)
    variance = h @ h + 2 * sum((1 - k / (lags + 1)) * (h[k:] @ h[:-k]) for k in range(1, lags + 1))
    return slope, slope * (u @ u) / np.sqrt(variance)


def load(out: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, pd.Series]]:
    """Daily series, continuous signals, exposures of the 23 first-round cases, and the model forecasts."""
    daily = pd.read_parquet(out / "panel.parquet")
    x = features(daily, out)
    big = pd.read_parquet(out / "ref" / "csi300.parquet").assign(d=lambda f: pd.to_datetime(f["trade_date"]))
    daily["csi300"] = big.set_index("d")["pct_chg"].reindex(daily.index) / 100
    ahead = forward(daily)[HORIZON]
    on = (x > 0).astype(float).where(x.notna())
    cases = on.copy()
    vote = on.mean(axis=1)
    cases["V"], cases["W"] = (vote >= 0.5).astype(float), (vote * 10).round() / 10
    forecast = {}
    for code, model in (("R", "ridge"), ("G", "lgbm")):
        forecast[code] = walk_forward(x, ahead["micro"], model)
        forecast[code + "300"] = walk_forward(x, ahead["csi300"], model)
        cases[code] = (forecast[code] > 0).astype(float).where(forecast[code].notna())
    return daily, x, cases.fillna(1.0), forecast  # no signal yet: stay invested


def forward(daily: pd.DataFrame) -> dict[int, pd.DataFrame]:
    log = np.log1p(daily[["csi300", "main", "micro", "strat"]])
    return {h: log.rolling(h).sum().shift(-h) for h in (5, 20, 60)}


def _test(root: Path, out: Path) -> None:
    daily, x, cases, forecast = load(out)
    ahead = forward(daily)
    on = (x > 0).astype(float).where(x.notna())
    vote = on.mean(axis=1)
    print("latest signals", x.index[-1].date(), on.iloc[-1].astype(int).to_dict(), "vote", round(vote.iloc[-1], 2))
    print("coverage starts", {c: str(x[c].first_valid_index().date()) for c in x})
    rows = []
    spans = {"2010-14": ("2010", "2014"), **WINDOWS}
    for case in [*on.columns, "vote"]:
        signal = vote if case == "vote" else on[case]
        for horizon in (5, 20, 60):
            for name in ("csi300", "main", "micro", "strat") if horizon == HORIZON else ("csi300", "micro"):
                for span, (a, b) in spans.items():
                    slope, t = slope_t(signal.loc[a:b], ahead[horizon][name].loc[a:b], 2 * horizon)
                    rows.append((case, horizon, name, span, slope * 100, t))
    table = pd.DataFrame(rows, columns=["case", "h", "target", "span", "diff_pct", "t"])
    table.to_csv(out / "predictive.csv", index=False)
    wide = table[table.h == 20].assign(v=lambda f: f.diff_pct.round(1).astype(str) + "/" + f.t.round(1).astype(str))
    print("\nnext-20-day return, bullish minus bearish days (% / NW t)")
    print(wide.pivot(index="case", columns=["target", "span"], values="v").reindex([*on.columns, "vote"])
          .loc[:, [(n, s) for n in ("csi300", "micro", "strat") for s in ("2010-14", "2015-21", "2022+")]].to_string())
    print("\n|t|>2 count of 19:", table[(table.t.abs() > 2) & (table.case != "vote")].groupby(["h", "target", "span"])
          .size().to_dict())

    print("\ndirection forecast of the next 20 days, out of sample: hit rate vs always-up, R2 vs past mean")
    for code, name in (("R300", "csi300"), ("G300", "csi300"), ("R", "micro"), ("G", "micro")):
        y = ahead[HORIZON][name]
        past = y.shift(HORIZON).expanding().mean()
        for span, (a, b) in WINDOWS.items():
            z = pd.concat([forecast[code], y, past], axis=1).loc[a:b].dropna().to_numpy()
            r2 = 1 - ((z[:, 1] - z[:, 0]) ** 2).sum() / ((z[:, 1] - z[:, 2]) ** 2).sum()
            hit = np.mean((z[:, 0] > 0) == (z[:, 1] > 0))
            print(code, name, span, f"hit {hit:.0%} always-up {np.mean(z[:, 1] > 0):.0%}",
                  f"R2 {r2:+.3f} corr {np.corrcoef(z[:, 0], z[:, 1])[0, 1]:+.2f}")

    d = daily.loc[START:END]
    baseline, _ = simulate(np.ones((len(d), 1)), d)
    assert np.allclose(baseline[:, 0], d["strat"], atol=1e-12), "full exposure must reproduce the run"

    def run(period: str = "W", delay: int = 1, **options: float) -> tuple[pd.DataFrame, pd.DataFrame]:
        target = hold_between(cases, period).shift(delay).fillna(1.0).loc[START:END]
        r, w = simulate(target.to_numpy(), d, **options)
        return pd.DataFrame(r, d.index, cases.columns), pd.DataFrame(w, d.index, cases.columns)

    target = hold_between(cases, "W").shift(1).fillna(1.0).loc[START:END]
    report, returns, weights = evaluate(target, d)
    report.to_csv(out / "timing.csv")
    print("\ntiming, weekly decision, next open, after cost")
    print(report.round(3).to_string())
    print("\nyearly returns")
    yearly = pd.concat([d["strat"].rename("full"), returns], axis=1)
    print(((1 + yearly).groupby(yearly.index.year).prod() - 1).mul(100).round(0).astype(int).T.to_string())
    print("\nsensitivity: Sharpe 2020+ / 2022+ (annual 2022+)")
    options = {"weekly": {}, "daily": {"period": "D"}, "monthly": {"period": "M"}, "one day later": {"delay": 2},
               "slip 0.2%": {"slip": 0.002}, "cash 2%": {"cash": 0.02}}
    sensitivity = {}
    for name, option in options.items():
        r = run(**option)[0]
        sensitivity[name] = {
            c: "{:.2f}/{:.2f} ({:.0%})".format(metrics(r[c].loc["2020":])[1], *metrics(r[c].loc["2022":])[1::-1])
            for c in r
        }
    print(pd.DataFrame(sensitivity).to_string())
    _robust(daily, cases, d)
    returns.assign(full=d["strat"]).to_parquet(out / "returns.parquet")
    weights.to_parquet(out / "weights.parquet")


def evaluate(target: pd.DataFrame, d: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Metrics of every exposure path, with shift-test p-values adjusted for the number of columns of ``target``."""
    simulated = simulate(target.to_numpy(), d)
    returns, weights = (pd.DataFrame(v, d.index, target.columns) for v in simulated)
    offsets = np.arange(60, len(d) - 60, 5)
    n_cases = target.shape[1]
    shifted = np.concatenate([np.roll(target.to_numpy(), k, axis=0) for k in offsets], axis=1)
    null_returns, _ = simulate(shifted, d)
    report = pd.DataFrame(index=["full", *target.columns])
    for span, (a, b) in WINDOWS.items():
        for case in report.index:
            r = d["strat"] if case == "full" else returns[case]
            report.loc[case, [f"{span} ann", f"{span} sh", f"{span} mdd"]] = metrics(r.loc[a:b])
    for case in target:
        w = weights[case]
        report.loc[case, "invested"] = w.mean()
        report.loc[case, "switches"] = float((w.diff().abs() > 0.05).sum())
        report.loc[case, "const mdd 2020+"] = metrics((d["strat"] * w.loc["2020":].mean()).loc["2020":])[2]
        report.loc[case, "diff t 2020+"] = slope_mean_t((returns[case] - d["strat"]).loc["2020":])
        report.loc[case, "diff t 2022+"] = slope_mean_t((returns[case] - d["strat"]).loc["2022":])
    for span in ("2015+", "2020+", "2022+"):
        rows_in = (d.index >= WINDOWS[span][0])
        observed = sharpe(returns.to_numpy()[rows_in])
        null = sharpe(null_returns[rows_in]).reshape(len(offsets), n_cases)
        p = (1 + (null >= observed).sum(axis=0)) / (1 + len(offsets))
        ranks = (len(offsets) + 1 - pd.DataFrame(null).rank(method="min").to_numpy()) / (1 + len(offsets))
        smallest = ranks.min(axis=1)
        report.loc[target.columns, f"p {span}"] = p
        report.loc[target.columns, f"p-adj {span}"] = [(1 + (smallest <= v).sum()) / (1 + len(offsets)) for v in p]
    return report, returns, weights


def _robust(daily: pd.DataFrame, cases: pd.DataFrame, d: pd.DataFrame) -> None:
    """Checks added after seeing the main table: years before the strategy, and the choices behind M1."""
    early = daily.loc["2010":"2014"]
    pool = pd.DataFrame({"strat": early["micro"], "strat_night": early["micro_night"], "stuck": 0.0})
    usable = cases.drop(columns=["R", "G", "F3", "F1"])
    r, _ = simulate(hold_between(usable, "W").shift(1).loc[pool.index].to_numpy(), pool)
    r = pd.DataFrame(r, pool.index, usable.columns).assign(full=early["micro"])
    print("\n2010-14 on the equal-weight micro-cap pool (annual, Sharpe, max drawdown)")
    print(r.apply(lambda c: pd.Series(metrics(c), ["ann", "sharpe", "mdd"])).T.round(2).to_string())

    nav = (1 + daily["micro"]).cumprod()
    windows = (5, 10, 15, 20, 25, 30, 40, 60)
    average = pd.DataFrame({n: (nav > nav.rolling(n).mean()).astype(float) for n in windows})
    print("\nM1 with other averages (rows) and decision weekdays: Sharpe 2015-21 / 2022+")
    grid = {}
    for day in ("MON", "TUE", "WED", "THU", "FRI"):
        r, _ = simulate(hold_between(average, f"W-{day}").shift(1).loc[d.index].to_numpy(), d)
        r = pd.DataFrame(r, d.index, windows)
        grid[day] = {n: f"{metrics(r[n].loc[:'2021'])[1]:.2f}/{metrics(r[n].loc['2022':])[1]:.2f}" for n in windows}
    print(pd.DataFrame(grid).to_string())
    r, _ = simulate(pd.concat({day: hold_between(average[[20]], f"W-{day}") for day in grid}, axis=1)
                    .shift(1).loc[d.index].to_numpy(), d)
    for a, b in (("2015", "2021"), ("2020", "2026"), ("2022", "2026")):
        part = pd.DataFrame(r, d.index, list(grid)).loc[a:b].apply(lambda c: pd.Series(metrics(c)))
        print(f"MA20 {a}-{b}, mean of the five weekdays: ann, Sharpe, mdd", part.mean(axis=1).round(3).tolist(),
              "worst mdd", round(part.iloc[2].min(), 3), "full", np.round(metrics(d["strat"].loc[a:b]), 3).tolist())
    print("full", [round(metrics(d["strat"].loc[a:b])[1], 2) for a, b in (("2015", "2021"), ("2022", "2026"))])


def slope_mean_t(x: pd.Series, lags: int = 20) -> float:
    """Newey-West t of a mean."""
    h = (x - x.mean()).to_numpy()
    variance = h @ h + 2 * sum((1 - k / (lags + 1)) * (h[k:] @ h[:-k]) for k in range(1, lags + 1))
    return float(x.sum() / np.sqrt(variance)) if variance > 0 else np.nan


if __name__ == "__main__":
    main()
