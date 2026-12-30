"""Can a model learn how much of the live-style strategy to hold? Networks and three others.

Usage (project root, rquant environment with torch; needs the files of ``dynamic_position.py`` and
``runs/rules/market-timing/fetch_world.py`` first):

    python scripts/analysis/learned_position.py selfcheck          # do the networks learn planted patterns, 2 minutes
    python scripts/analysis/learned_position.py train --root .     # CPU, resumable, 2 processes of 8 threads, 3 GB each
    python scripts/analysis/learned_position.py test --root .

The 12 cases and the pass criterion were fixed before any result in ``runs/rules/market-timing/plan8.md``. The networks
follow the deep momentum papers (arXiv 1904.04912, 2112.08534, 2603.01820): they read many markets, output a share
between 0 and 1 and are trained on the Sharpe ratio after cost. Every model saw only years before the ones it
decides.
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dynamic_position import SPANS, ends, judge, rest_in_bond_and_gold  # noqa: E402
from market_timing import HORIZON  # noqa: E402
from market_timing_long import signals  # noqa: E402
from position_mix import ASSETS, excess_sharpe, hosts  # noqa: E402

YEARS, SEEDS = range(2010, 2027), 5
REFITS = YEARS[::2]  # the networks decide two years before the next refit
LENGTH, WARMUP, LAG, COST = 126, 20, 2, 0.0015
OWN = 10  # inputs from the market itself, in front of the market-state inputs
NETS = {"1": "linear", "2": "vlstm", "3": "momentum", "4": "transformer"}
PENALTIES = (0, 5, 15, 35, 50, 70, 100, 150)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("selfcheck", "train", "test"))
    parser.add_argument("--root", default=".")
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    out = Path(args.root).resolve() / "runs" / "rules" / "market-timing"
    if args.command == "selfcheck":
        _selfcheck()
    elif args.command == "train":
        _train(out, args.jobs)
    else:
        _test(out)


def own_features(r: pd.Series) -> pd.DataFrame:
    """The papers' momentum inputs of one market, from its daily returns up to each day."""
    log = np.log1p(r.clip(lower=-0.5))
    level = np.exp(log.cumsum())
    vol = r.ewm(span=60, min_periods=60).std()
    x = {f"r{n}": log.rolling(n).sum() / (vol * np.sqrt(n)) for n in (1, 21, 63, 126, 252)}
    for short, long in ((8, 24), (16, 48), (32, 96)):
        gap = level.ewm(alpha=1 / short).mean() - level.ewm(alpha=1 / long).mean()
        scaled = gap / level.rolling(63).std()
        x[f"macd{short}"] = scaled / scaled.rolling(252).std()
    x["vol"] = np.log(vol / vol.expanding(250).median())
    x["fall"] = np.log(level / level.rolling(250).max()) / (vol * np.sqrt(250))
    return pd.DataFrame(x).replace([np.inf, -np.inf], np.nan).clip(-5, 5)


def markets(out: Path) -> dict[str, tuple[pd.DataFrame, pd.DataFrame]]:
    """Inputs and next-step results (``own`` and ``rest`` above cash) of each market; ``cn_`` marks Chinese stocks."""
    board, sector = pd.read_parquet(out / "long.parquet"), pd.read_parquet(out / "long_sector.parquet")
    panel = pd.read_parquet(out / "panel.parquet")
    days = board.index
    context = signals(board, sector, out)[0].drop(columns="F3")
    context["crowd"] = board["crowd5"].rolling(20).mean()
    context["micro_share"] = panel["micro_share"].rolling(20).mean().reindex(days)
    context[["micro_pb", "micro_breadth"]] = panel[["micro_pb", "micro_breadth"]].reindex(days)
    price = pd.read_parquet(out / "ref" / "mix_assets.parquet")
    level = price.reindex(price.index.union(days)).ffill().reindex(days)
    shibor = pd.read_parquet(out / "ref" / "shibor.parquet")
    overnight = pd.Series(shibor["on"].astype(float).to_numpy(), pd.to_datetime(shibor["date"])).sort_index() / 100
    rate = overnight.reindex(overnight.index.union(days)).ffill().bfill().reindex(days).shift(1).bfill()
    cash = rate * days.to_series().diff().dt.days.fillna(1) / 365
    both = level[["bond_index", "gold_index"]].pct_change()
    rest = both.mean(axis=1).sub(cash).where(both.notna().all(axis=1), 0.0)
    series = {"cn_main": board["main"], "cn_micro": panel["micro"].reindex(days).fillna(board["main"])}
    series |= {f"cn_{c}": sector[c] for c in sector}
    found = {}
    for name, r in series.items():
        r = r.fillna(0.0)
        found[name] = (own_features(r).join(context), pd.DataFrame({"own": r - cash, "rest": rest}))
    world = pd.read_parquet(out / "ref" / "world.parquet")
    world["day"] = pd.to_datetime(world["trade_date"])
    abroad = {c: g.set_index("day").sort_index() for c, g in world.groupby("code")}
    abroad = {c: (g["close"] / g["pre_close"] - 1).replace([np.inf, -np.inf], np.nan) for c, g in abroad.items()}
    abroad |= {"bond": price["bond_index"].dropna().pct_change(), "gold": price["gold_index"].dropna().pct_change()}
    for name, r in abroad.items():
        if (r.isna() | (r == 0)).mean() > 0.1:  # hardly traded
            continue
        r = r.dropna()
        r = r.where(r.abs() < 0.15, 0.0)  # beyond the price limits: a change of contract
        found[name] = (own_features(r), pd.DataFrame({"own": r, "rest": 0.0}))
    # the long momentum inputs need a year
    return {c: (x.iloc[252:], y.iloc[252:]) for c, (x, y) in found.items() if len(x) > 1000}


def windows(x: np.ndarray, y: np.ndarray, first: int, last: int) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Overlapping sequences whose counted days lie in [first, last); a day's result comes LAG days later."""
    later = np.full_like(y, np.nan)
    later[:-LAG] = y[LAG:]
    found = []
    for start in range(max(0, first - WARMUP), last - WARMUP, LENGTH // 2):
        stop = min(start + LENGTH, last)
        counted = np.zeros(LENGTH, dtype=bool)
        counted[WARMUP if start else 0 : stop - start] = True
        counted[: max(0, first - start)] = False
        a, b = np.zeros((LENGTH, x.shape[1]), np.float32), np.zeros((LENGTH, y.shape[1]), np.float32)
        a[: stop - start], b[: stop - start] = x[start:stop], later[start:stop]
        counted &= np.isfinite(b).all(axis=1)
        if counted.sum() > WARMUP:
            found.append((a, np.nan_to_num(b), counted))
    return found


def network(kind: str, inputs: int, width: int = 16, dropout: float = 0.3):  # noqa: ANN201 - torch is optional
    import torch
    from torch import nn

    class Gate(nn.Module):
        """Gated residual step of the temporal fusion transformer."""

        def __init__(self, size: int, target: int) -> None:
            super().__init__()
            self.body = nn.Sequential(nn.Linear(size, width), nn.ELU(), nn.Linear(width, width), nn.Dropout(dropout),
                                      nn.Linear(width, 2 * target), nn.GLU())
            self.skip = nn.Linear(size, target) if size != target else nn.Identity()
            self.norm = nn.LayerNorm(target)

        def forward(self, x):  # noqa: ANN001, ANN202
            return self.norm(self.skip(x) + self.body(x))

    class Select(nn.Module):
        """Weights of the inputs, decided anew each day."""

        def __init__(self) -> None:
            super().__init__()
            self.scale = nn.Parameter(torch.randn(inputs, width) * 0.3)
            self.shift = nn.Parameter(torch.zeros(inputs, width))
            self.choose = Gate(inputs, inputs)

        def forward(self, x):  # noqa: ANN001, ANN202
            weight = self.choose(x).softmax(-1)
            return (weight[..., None] * (x[..., None] * self.scale + self.shift)).sum(-2) * inputs**0.5

    class Net(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            if kind == "linear":
                self.head = nn.Linear(inputs, 1)
                return
            self.head = nn.Linear(width, 1)
            if kind == "transformer":
                self.enter = nn.Linear(inputs, width)
                self.place = nn.Parameter(torch.randn(LENGTH, width) * 0.02)
                layer = nn.TransformerEncoderLayer(width, 4, 2 * width, dropout, batch_first=True, norm_first=True)
                layer.self_attn.dropout = 0.0  # dropping attention weights takes most of the time on a CPU
                self.body = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
                return
            self.enter, self.memory, self.drop = Select(), nn.LSTM(width, width, batch_first=True), nn.Dropout(dropout)
            self.norm = nn.LayerNorm(width)
            if kind == "momentum":
                self.look, self.after = nn.MultiheadAttention(width, 4, batch_first=True), Gate(width, width)
                self.norm2 = nn.LayerNorm(width)

        def forward(self, x):  # noqa: ANN001, ANN202
            if kind != "linear":
                future = torch.ones(x.shape[1], x.shape[1], dtype=torch.bool).triu(1)
                if kind == "transformer":
                    x = self.body(self.enter(x) + self.place[: x.shape[1]], mask=future)
                else:
                    chosen = self.enter(x)
                    x = self.norm(chosen + self.drop(self.memory(chosen)[0]))
                    if kind == "momentum":
                        x = self.after(self.norm2(x + self.look(x, x, x, attn_mask=future, need_weights=False)[0]))
            return torch.sigmoid(self.head(x))[..., 0]

    return Net()


def fit(kind: str, data: dict[str, tuple[np.ndarray, np.ndarray]], cuts: dict[str, tuple[int, int]], seed: int,
        epochs: int = 60, patience: int = 8):  # noqa: ANN201
    """Train on days before the first cut of each market, stop on the Sharpe between its two cuts."""
    import torch

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    parts = {"learn": [], "check": []}
    for name, (x, y) in data.items():
        middle, last = cuts[name]
        scale = y[:last, 0].std()
        parts["learn"] += [(a, b / scale, m, COST / scale) for a, b, m in windows(x, y, 0, middle - LAG)]
        parts["check"] += [(a, b / scale, m, COST / scale) for a, b, m in windows(x, y, middle, last - LAG)]
    packed = {k: [torch.tensor(np.array(part), dtype=torch.bool if i == 2 else torch.float32)
                  for i, part in enumerate(zip(*rows, strict=True))] for k, rows in parts.items()}

    def loss(share, b, counted, cost):  # noqa: ANN001, ANN202
        change = torch.diff(share, dim=1, prepend=share[:, :1]).abs()
        earned = (share * b[..., 0] + (1 - share) * b[..., 1] - cost[:, None] * change)[counted]
        return -earned.mean() / (earned.std() + 1e-6) * 252**0.5

    net = network(kind, next(iter(data.values()))[0].shape[1])
    step = torch.optim.Adam(net.parameters(), 1e-3)
    best, kept, waited, count = np.inf, None, 0, len(packed["learn"][0])
    for _ in range(epochs):
        net.train()
        for rows in np.array_split(rng.permutation(count), max(1, count // 64)):
            step.zero_grad()
            a, *paid = (t[rows] for t in packed["learn"])
            value = loss(net(a), *paid)
            value.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            step.step()
        net.eval()
        with torch.no_grad():
            a, *paid = packed["check"]
            value = float(loss(torch.cat([net(part) for part in a.split(64)]), *paid))
        if value < best:
            best, waited, kept = value, 0, {k: v.clone() for k, v in net.state_dict().items()}
        elif (waited := waited + 1) >= patience:
            break
    net.load_state_dict(kept)
    return net.eval()


def decide(net, x: np.ndarray, days: np.ndarray) -> np.ndarray:  # noqa: ANN001
    """Share wanted at the close of each day in ``days`` from the LENGTH days ending there."""
    import torch

    padded = np.r_[np.repeat(x[:1], LENGTH, axis=0), x]
    batch = np.stack([padded[t + 1 : t + 1 + LENGTH] for t in days])
    with torch.no_grad():
        return net(torch.tensor(batch, dtype=torch.float32))[:, -1].numpy()


def before_year(data: dict[str, tuple[pd.DataFrame, pd.DataFrame]], year: int, chinese: bool) -> tuple[dict, dict]:
    """Standardised inputs and results of the markets a year's models may use, and where learning and checking end."""
    names = [c for c in data if c.startswith("cn_") or not chinese]
    columns = list(data["cn_main"][0].columns)[: None if chinese else OWN]
    start = pd.Timestamp(year, 1, 1)
    past = pd.concat([data[c][0].loc[: start - pd.Timedelta(days=1), columns] for c in names])
    mean, std = past.mean(), past.std().replace(0, 1).fillna(1)
    dates = np.unique(past.index)
    middle = dates[int(len(dates) * 0.9)]
    arrays, cuts = {}, {}
    for c in names:
        x, y = data[c]
        cut = (int(x.index.searchsorted(middle)), int(x.index.searchsorted(start)))
        if cut[1] >= 500:
            scaled = ((x[columns] - mean) / std).clip(-3, 3).fillna(0.0)
            arrays[c], cuts[c] = (scaled.to_numpy(dtype=np.float32), y.to_numpy(dtype=np.float32)), cut
    return arrays, cuts


_DATA: dict = {}


def _save_markets(out: Path) -> str:
    data = markets(out)
    pd.to_pickle(data, out / "learned" / "markets.pkl")
    return f"{len(data)} markets, {sum(c.startswith('cn_') for c in data)} Chinese"


def _start(out: str) -> None:
    import torch

    torch.set_num_threads(8)
    _DATA.update(pd.read_pickle(Path(out) / "learned" / "markets.pkl"))


def _job(job: tuple[str, str, int, str]) -> str:
    group, kind, year, target = job
    arrays, cuts = before_year(_DATA, year, group == "C")
    index = _DATA["cn_micro"][0].index
    days = np.flatnonzero((index.year == year) | (index.year == year + 1))
    shares = {}
    for seed in range(SEEDS):
        net = fit(kind, arrays, cuts, seed)
        for name in ("cn_micro", "cn_main"):
            shares[f"{name}-{seed}"] = decide(net, arrays[name][0], days)
    pd.DataFrame(shares, index[days]).to_parquet(target)
    return Path(target).stem


def _train(out: Path, jobs: int) -> None:
    folder = out / "learned"
    folder.mkdir(exist_ok=True)
    with ProcessPoolExecutor(1) as pool:  # its memory is free again before the training starts
        print(pool.submit(_save_markets, out).result(), flush=True)
    todo = [(g, kind, year, str(folder / f"{g}{n}-{year}.parquet"))
            for year in reversed(REFITS) for g in "WC" for n, kind in NETS.items()]
    todo = [job for job in todo if not Path(job[3]).exists()]
    with ProcessPoolExecutor(jobs, initializer=_start, initargs=(str(out),)) as pool:
        waiting = [pool.submit(_job, job) for job in todo]
        for i, done in enumerate(as_completed(waiting), 1):
            print(i, "/", len(todo), done.result(), flush=True)


def similar_days(data: dict, year: int) -> pd.Series:
    """Mean over variance of what followed the 5% most similar earlier days of all Chinese markets, 20 days ahead."""
    arrays, cuts = before_year(data, year, chinese=True)
    seen, after = [], []
    for name, (x, y) in arrays.items():
        last = cuts[name][1]
        ahead = pd.Series(y[:, 0]).rolling(HORIZON).sum().shift(-HORIZON - 1).to_numpy() / y[:last, 0].std()
        rows = np.arange(0, last - HORIZON - 1, 5)
        seen.append(x[rows])
        after.append(ahead[rows])
    seen, after = np.concatenate(seen), np.concatenate(after)
    index = data["cn_micro"][0].index
    days = np.flatnonzero(index.year == year)
    x, y = arrays["cn_micro"]
    scale, near = y[: cuts["cn_micro"][1], 0].std(), len(seen) // 20
    share = []
    for t in days:
        nearest = np.argpartition(((seen - x[t]) ** 2).sum(axis=1), near)[:near]
        share.append(after[nearest].mean() / (5 * after[nearest].var() * scale))
    return pd.Series(share, index[days]).clip(0, 1)


def crash_chance(data: dict, year: int) -> pd.Series:
    """Chance that the 20 days ahead fall below today by 1.5 long-run standard deviations of a 20-day move."""
    from lightgbm import LGBMClassifier

    arrays, cuts = before_year(data, year, chinese=True)
    inputs, labels = [], []
    for name, (x, y) in arrays.items():
        last = cuts[name][1]
        level = pd.Series(y[:, 0]).cumsum()
        worst = level[::-1].rolling(HORIZON).min()[::-1].shift(-1 - 1) - level.shift(-1)
        rows = np.arange(0, last - HORIZON - 2)
        inputs.append(x[rows])
        labels.append(worst.to_numpy()[rows] < -1.5 * y[:last, 0].std() * np.sqrt(HORIZON))
    model = LGBMClassifier(num_leaves=4, n_estimators=100, learning_rate=0.03, min_child_samples=2000, random_state=42,
                           n_jobs=4, verbose=-1).fit(np.concatenate(inputs), np.concatenate(labels))
    index = data["cn_micro"][0].index
    days = np.flatnonzero(index.year == year)
    return pd.Series(model.predict_proba(arrays["cn_micro"][0][days])[:, 1], index[days])


def jump_features(excess: pd.Series) -> pd.DataFrame:
    """Downside deviation (10-day half-life) and Sortino ratios (20 and 60) of arXiv 2402.05272."""
    def fall(n: int) -> pd.Series:
        return np.sqrt((excess.clip(upper=0) ** 2).ewm(halflife=n, min_periods=60).mean())

    return pd.DataFrame({"down": np.log(fall(10) + 1e-4)} | {
        f"sortino{n}": excess.ewm(halflife=n, min_periods=60).mean() / (fall(n) + 1e-4) for n in (20, 60)})


def jump_paths(loss: np.ndarray, penalty: float) -> tuple[np.ndarray, np.ndarray]:
    """States that minimise loss plus ``penalty`` per switch: the best whole path, and the last state known each day."""
    value, back = loss[0].copy(), np.zeros(loss.shape, dtype=int)
    online = np.empty(len(loss), dtype=int)
    online[0] = value.argmin()
    for t in range(1, len(loss)):
        switch = value[::-1] + penalty
        back[t] = np.where(switch < value, [1, 0], [0, 1])
        value = np.minimum(value, switch) + loss[t]
        online[t] = value.argmin()
    path = np.empty(len(loss), dtype=int)
    path[-1] = value.argmin()
    for t in range(len(loss) - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    return path, online


def fit_jump(x: np.ndarray, penalty: float, starts: int = 10) -> np.ndarray:
    """Centres of the two states (states x features) by alternating between states and centres."""
    rng, best, found = np.random.default_rng(0), np.inf, None
    for _ in range(starts):
        centre = x[rng.choice(len(x), 2, replace=False)]
        last = None
        for _ in range(30):
            loss = 0.5 * ((x[:, None] - centre) ** 2).sum(axis=2)
            path = jump_paths(loss, penalty)[0]
            if (last is not None and (path == last).all()) or len(np.unique(path)) < 2:
                break
            last, centre = path, np.stack([x[path == k].mean(axis=0) for k in (0, 1)])
        total = loss[np.arange(len(x)), path].sum() + penalty * (np.diff(path) != 0).sum()
        if total < best and len(np.unique(path)) == 2:
            best, found = total, centre
    return centre if found is None else found


def good_state(excess: pd.Series, penalty: float, first: int = 2002) -> pd.Series:
    """1 on days in the state that paid more in the past; states refitted each January."""
    x = jump_features(excess).dropna()
    r, parts = excess.reindex(x.index), []
    for year in range(first, 2027):
        past, now = x.index.year < year, x.index.year == year
        z = ((x - x[past].mean()) / x[past].std()).to_numpy()
        centre = fit_jump(z[past], penalty)
        online = jump_paths(0.5 * ((z[:, None] - centre) ** 2).sum(axis=2), penalty)[1]
        pays = [r[past & (online == k)].mean() if (past & (online == k)).any() else -np.inf for k in (0, 1)]
        parts.append(pd.Series((online[now] == int(np.argmax(pays))).astype(float), x.index[now]))
    return pd.concat(parts)


def jump_share(excess: pd.Series) -> pd.Series:
    """The good state, with each year's penalty per switch chosen by the Sharpe of the 8 years before."""
    with ProcessPoolExecutor(4) as pool:
        good = pd.DataFrame(dict(zip(PENALTIES, pool.map(good_state, [excess] * 8, PENALTIES), strict=True)))
    earned = good.shift(LAG).mul(excess.reindex(good.index), axis=0) - COST * good.diff().abs().shift(LAG - 1)
    chosen = []
    for year in YEARS:
        past = earned[(earned.index.year < year) & (earned.index.year >= year - 8)].dropna()
        pick = PENALTIES[int(np.nan_to_num(excess_sharpe(past.to_numpy()), nan=-9).argmax())]
        chosen.append(good.loc[good.index.year == year, pick])
    return pd.concat(chosen)


def _shares(out: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Share wanted at each close by the 12 cases, and by each seed of the networks."""
    folder = out / "learned"
    data = pd.read_pickle(folder / "markets.pkl")
    seeds, share = {}, {}
    for group in "WC":
        for n in NETS:
            each = pd.concat([pd.read_parquet(folder / f"{group}{n}-{year}.parquet") for year in REFITS])
            each = each.filter(like="cn_micro")
            seeds |= {f"{group}{n}-{i}": each.iloc[:, i] for i in range(SEEDS)}
            share[f"{group}{n} {NETS[n]}"] = each.mean(axis=1)
    share["N all networks"] = sum(share[f"{g}{n} {NETS[n]}"] for g in "WC" for n in "234") / 6
    share["X similar days"] = pd.concat([similar_days(data, year) for year in YEARS])
    chance = pd.concat([crash_chance(data, year) for year in YEARS])
    share["K crash"] = 1 - chance.expanding(250).rank(pct=True)
    share["J jump"] = jump_share(data["cn_micro"][1]["own"])
    return ((pd.DataFrame(share) * 10).round() / 10).fillna(1.0), (pd.DataFrame(seeds) * 10).round() / 10


def weekly_plan(share: pd.Series, days: pd.DatetimeIndex) -> pd.DataFrame:
    w = rest_in_bond_and_gold(share.reindex(days)).to_numpy()
    return pd.DataFrame(np.where(ends(days, "W")[:, None], w, np.nan), days, ASSETS)


def _test(out: Path) -> None:
    share, seeds = _shares(out)
    share.to_parquet(out / "learned_share.parquet")
    data, tables = hosts(out), {}
    print("share by year\n" + share.groupby(share.index.year).mean().round(2).T.to_string())
    for host in ("live", "micro"):
        r = data[host]
        plans = {c: weekly_plan(share[c], r.index) for c in share}
        tables[host], returns = judge(plans, r, SPANS[host], shifts=host == "live")
        if host == "live":
            returns.to_parquet(out / "learned_returns.parquet")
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
    alone, _ = judge({c: weekly_plan(seeds[c], data["live"].index) for c in seeds}, data["live"], SPANS["live"], False)
    alone["gain"] = alone["15+"] - alone["still 15+"]
    alone = alone.drop("full").assign(case=lambda f: f.index.str[:2]).groupby("case")
    print("\nsingle seeds\n" + alone[["15+", "gain", "w strat"]].agg(["min", "mean", "max"]).round(2).to_string())


def planted(kind: str, seed: int = 0, markets_: int = 40, days: int = 2500) -> dict[str, tuple]:
    """Made-up markets: calm good spells and wild bad ones (``spells``), or nothing to learn (``noise``)."""
    rng, found = np.random.default_rng(seed), {}
    index = pd.bdate_range("2010-01-01", periods=days)
    for i in range(markets_):
        bad = np.zeros(days, dtype=int)
        if kind == "spells":
            for t in range(1, days):
                bad[t] = bad[t - 1] ^ (rng.random() < (0.04 if bad[t - 1] else 0.01))
        r = pd.Series(np.where(bad, -0.004, 0.0012) + rng.normal(size=days) * np.where(bad, 0.02, 0.01), index)
        if kind == "noise":
            r = pd.Series(rng.normal(0.0004, 0.012, days), index)
        found[f"cn_{i}"] = (own_features(r).iloc[252:], pd.DataFrame({"own": r, "rest": 0.0}).iloc[252:])
    return found


def _selfcheck() -> None:
    import torch

    torch.set_num_threads(4)
    for pattern in ("spells", "noise"):
        data = planted(pattern)
        for kind in NETS.values():
            arrays = {c: (x.fillna(0).to_numpy(np.float32), y.to_numpy(np.float32)) for c, (x, y) in data.items()}
            net = fit(kind, arrays, dict.fromkeys(arrays, (1500, 1700)), seed=0)
            held, full = [], []
            for x, y in arrays.values():
                days = np.arange(1700, len(x) - LAG)
                held.append(decide(net, x, days) * y[days + LAG, 0])
                full.append(y[days + LAG, 0])
            held, full = (excess_sharpe(np.concatenate(v)) for v in (held, full))
            print(f"{pattern:7s} {kind:12s} Sharpe {held:.2f}, always full {full:.2f}")


if __name__ == "__main__":
    main()
