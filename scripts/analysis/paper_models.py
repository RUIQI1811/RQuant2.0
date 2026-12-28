"""Score the main board with the models of published papers, rebuilt on our factors (docs/paper-reproductions.md).

Usage: python scripts/analysis/paper_models.py <project_root> <base_run> <name> master|master_solo|transalpha|dee

Every model reads the factor store, label, rows and yearly windows of ``<base_run>``. ``master`` (AAAI 2024) and
``transalpha`` (IJCAI 2026) read each stock's last days of factors, one day of stocks per batch; ``master_solo`` is
``master`` without the attention between stocks. ``dee`` (ICAIF 2026) averages 50 small linear, neural and tree
models on the day's factors. As in ``day_transformer.py`` the inner validation segment picks the training length and
the model is retrained on the whole train segment. ``runs/walk-forward/<name>`` gets ``predictions.parquet`` and
``walk_forward.json``; finished years are kept and skipped when it is started again.
"""

from __future__ import annotations

import copy
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import day_transformer as shared
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from day_transformer import FIRST_YEAR, KEYS, Part, predict, rank_ic
from torch import nn

CLIP = 3.0
SEEDS = range(3)
MAX_EPOCHS, PATIENCE = 40, 5
DAYS = {"master": 8, "master_solo": 8, "transalpha": 16, "dee": 1}
SPANS = (5, 10, 20, 30, 60)


class Factors:
    """The factor panel on the device, in (day, stock) order, read back as each stock's last ``days`` rows."""

    def __init__(self, x: torch.Tensor, index: pd.MultiIndex, market: torch.Tensor, days: int) -> None:
        stock = index.get_level_values("instrument").to_numpy()
        order = np.lexsort((index.get_level_values("datetime").to_numpy(), stock))
        stock = stock[order]
        first = np.maximum.accumulate(np.where(np.r_[True, stock[1:] != stock[:-1]], np.arange(len(order)), 0))
        place = np.empty_like(order)
        place[order] = np.arange(len(order))
        self.order, self.place, self.first = (torch.as_tensor(a, device=shared.DEVICE) for a in (order, place, first))
        day = np.unique(index.get_level_values("datetime").to_numpy(), return_inverse=True)[1]
        self.day = torch.as_tensor(day, device=shared.DEVICE)
        self.x, self.market = x, market
        self.back = torch.arange(days - 1, -1, -1, device=shared.DEVICE)

    def history(self, rows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``(stocks, days, factors)``, a stock's first row repeated where it has no earlier one, and the market."""
        place = self.place[rows]
        index = self.order[torch.maximum(place[:, None] - self.back, self.first[place][:, None])]
        return self.x[index].float(), self.market[self.day[rows[0]]]


class Attention(nn.Module):
    """MASTER's attention block: normalise, attend with dropout on the weights, then a feed-forward layer."""

    def __init__(self, width: int, heads: int, dropout: float, scale: float | None) -> None:
        super().__init__()
        self.heads, self.dropout, self.scale = heads, dropout, scale
        self.qkv = nn.ModuleList(nn.Linear(width, width, bias=False) for _ in range(3))
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.ffn = nn.Sequential(nn.Linear(width, width), nn.ReLU(), nn.Dropout(dropout), nn.Linear(width, width),
                                 nn.Dropout(dropout))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm1(x)
        q, k, v = (layer(x).unflatten(-1, (self.heads, -1)).transpose(1, 2) for layer in self.qkv)
        found = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout if self.training else 0.0,
                                               scale=self.scale)
        x = self.norm2(x + found.transpose(1, 2).flatten(2))
        return x + self.ffn(x)


class Master(nn.Module):
    """The network of github.com/SJTU-DMTai/MASTER with its published settings; ``cross`` keeps its stock attention."""

    def __init__(self, factors: int, market: int, *, cross: bool, width: int = 256, dropout: float = 0.5,
                 beta: float = 2.0) -> None:
        super().__init__()
        self.beta, self.gate = beta, nn.Linear(market, factors)
        self.embed = nn.Linear(factors, width)
        position = torch.arange(100.0)[:, None] * torch.exp(torch.arange(0, width, 2) * (-math.log(10000.0) / width))
        self.register_buffer("position", torch.stack([position.sin(), position.cos()], -1).flatten(1))
        self.time = Attention(width, 4, dropout, 1.0)  # the published code does not scale this one
        self.stocks = Attention(width, 2, dropout, None) if cross else None
        self.query = nn.Linear(width, width, bias=False)
        self.head = nn.Linear(width, 1)

    def forward(self, x: torch.Tensor, market: torch.Tensor) -> torch.Tensor:
        x = x * x.shape[-1] * torch.softmax(self.gate(market) / self.beta, dim=-1)
        x = self.time(self.embed(x) + self.position[: x.shape[1]])
        if self.stocks is not None:
            x = self.stocks(x.transpose(0, 1)).transpose(0, 1)
        h = self.query(x)
        weight = torch.softmax((h @ h[:, -1, :, None]).squeeze(-1), dim=1)
        return self.head((weight[..., None] * x).sum(dim=1)).squeeze(-1)


class TransAlpha(nn.Module):
    """Algorithm 1 of the paper; the dropout rate and the head's hidden width are not given there."""

    def __init__(self, factors: int, width: int = 64, dropout: float = 0.1, noise: float = 1e-3) -> None:
        super().__init__()
        self.noise = noise
        self.own, self.common = nn.Parameter(torch.ones(factors)), nn.Parameter(torch.ones(factors))
        self.project = nn.Sequential(nn.Linear(factors, width), nn.LayerNorm(width), nn.ReLU(), nn.Dropout(dropout))
        self.gate = nn.Linear(width, 1)
        self.head = nn.Sequential(nn.Linear(2 * width, width), nn.ReLU(), nn.Linear(width, 1))

    def forward(self, x: torch.Tensor, market: torch.Tensor) -> torch.Tensor:
        common = x.mean(dim=0, keepdim=True)
        own = x - common
        z = self.project(torch.where(own.abs() > self.noise, own * self.own, own) + common * self.common)
        z = z * torch.softmax(self.gate(z), dim=1)
        return self.head(torch.cat([z[:, -1], z.amax(dim=1)], dim=-1)).squeeze(-1)


def correlation(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    a, b = a - a.mean(), b - b.mean()
    return (a * b).sum() / (a.norm() * b.norm()).clamp_min(1e-8)


def transalpha_loss(score: torch.Tensor, y: torch.Tensor, net: nn.Module) -> torch.Tensor:
    order = y.argsort()
    fifth = len(y) // 5
    gap = (0.1 - (score[order[-fifth:]] - score[order[:fifth]])).clamp_min(0).mean()
    pearson = correlation(score, y)
    # Ranks have no gradient, so the rank correlation only weighs the Pearson term.
    spearman = correlation(score.detach().argsort().argsort().float(), order.argsort().float())
    size = 1e-5 * sum((p**2).sum() for p in net.parameters())
    return (0.4 * gap + 0.05 * F.huber_loss(score, y) + 0.4 * (1 - pearson) + 0.1 * (1 - pearson * spearman)
            + 0.05 * size)


def master_batch(y: torch.Tensor) -> torch.Tensor:
    """The rows MASTER trains on: without the 2.5% highest and lowest labels of the day."""
    cut = int(0.025 * len(y))
    return y.argsort()[cut : len(y) - cut].sort().values


def fit(kind: str, data: Factors, part: Part, seed: int, epochs: int,
        valid: Part | None = None) -> tuple[nn.Module, int, float]:
    """The trained network, the epochs kept and, with ``valid``, its best mean daily Rank IC there."""
    torch.manual_seed(seed)
    if kind == "transalpha":
        net = TransAlpha(data.x.shape[1]).to(shared.DEVICE)
        optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)
    else:
        net = Master(data.x.shape[1], data.market.shape[1], cross=kind == "master").to(shared.DEVICE)
        optimizer = torch.optim.Adam(net.parameters(), lr=1e-5)
    order = np.random.default_rng(seed)
    best, best_ic, state = epochs, float("nan"), None
    for epoch in range(1, epochs + 1):
        net.train()
        if kind == "transalpha":  # the paper's 1/sqrt(k) decay
            optimizer.param_groups[0]["lr"] = 1e-3 / math.sqrt(epoch)
        for day in order.permutation(len(part.days)):
            rows, y = part.rows[part.days[day]], part.y[part.days[day]]
            if kind != "transalpha":
                kept = master_batch(y)
                rows, y = rows[kept], y[kept]
                y = (y - y.mean()) / y.std()
            with torch.autocast(shared.DEVICE, torch.bfloat16):
                score = net(*data.history(rows))
            score = score.float()
            loss = transalpha_loss(score, y, net) if kind == "transalpha" else ((score - y) ** 2).mean()
            optimizer.zero_grad()
            loss.backward()
            if kind != "transalpha":
                nn.utils.clip_grad_value_(net.parameters(), 3.0)
            optimizer.step()
        if valid is None:
            continue
        current = rank_ic(predict(net, data, valid), valid.label, valid.dates)
        if state is None or current > best_ic:
            best, best_ic, state = epoch, current, copy.deepcopy(net.state_dict())
        elif epoch - best >= PATIENCE:
            break
    if state is not None:
        net.load_state_dict(state)
    return net, best, best_ic


class Dee(nn.Module):
    """50 predictors side by side: 10 plain, 2 ridge, 5 lasso and 3 elastic-net lines, 15 MLPs, 15 soft trees."""

    LINES, MLPS, TREES, HIDDEN, DEPTH = 20, 15, 15, 32, 12
    PENALTY = 1e-3

    def __init__(self, factors: int, generator: torch.Generator) -> None:
        super().__init__()
        members, half = self.LINES + self.MLPS + self.TREES, factors // 2
        while True:
            chosen = torch.stack([torch.randperm(factors, generator=generator)[:half] for _ in range(members)])
            if len(chosen.unique()) == factors:
                break
        self.register_buffer("chosen", chosen)
        self.register_buffer("l2", torch.tensor([0.0] * 10 + [1.0] * 2 + [0.0] * 5 + [1.0] * 3))
        self.register_buffer("l1", torch.tensor([0.0] * 10 + [0.0] * 2 + [1.0] * 5 + [1.0] * 3))

        def normal(*shape: int, scale: float) -> nn.Parameter:
            return nn.Parameter(torch.randn(*shape, generator=generator) * scale)

        self.plain, self.penalised = normal(10, half, scale=0.01), normal(10, half, scale=0.01)
        self.line_bias = nn.Parameter(torch.zeros(self.LINES))
        self.mlp_in = normal(self.MLPS, half, self.HIDDEN, scale=half**-0.5)
        self.norm = nn.BatchNorm1d(self.MLPS * self.HIDDEN)
        self.mlp_out = normal(self.MLPS, self.HIDDEN, scale=self.HIDDEN**-0.5)
        self.mlp_bias = nn.Parameter(torch.zeros(self.MLPS))
        self.split = normal(self.TREES, half, 2**self.DEPTH - 1, scale=half**-0.5)
        self.split_bias = nn.Parameter(torch.zeros(self.TREES, 1, 2**self.DEPTH - 1))
        self.leaf = normal(self.TREES, 2**self.DEPTH, scale=0.01)

    def lines(self, x: torch.Tensor) -> torch.Tensor:
        weight = torch.cat([self.plain, self.penalised])
        return torch.bmm(x, weight[..., None]).squeeze(-1) + self.line_bias[:, None]

    def mlps(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.bmm(x, self.mlp_in).transpose(0, 1)
        h = torch.relu(self.norm(h.flatten(1))).view_as(h)
        return (h * self.mlp_out).sum(-1).T + self.mlp_bias[:, None]

    def trees(self, x: torch.Tensor, which: slice) -> torch.Tensor:
        right = torch.sigmoid(torch.bmm(x, self.split[which]) + self.split_bias[which])
        path = torch.ones_like(right[..., :1])
        for depth in range(self.DEPTH):
            gate = right[..., 2**depth - 1 : 2 ** (depth + 1) - 1]
            path = torch.stack([path * (1 - gate), path * gate], dim=-1).flatten(-2)
        return torch.bmm(path, self.leaf[which][..., None]).squeeze(-1)

    def groups(self) -> list[tuple[slice, Any]]:
        """Member ranges and their function; the trees in threes, which bounds the memory of a backward pass."""
        first = self.LINES + self.MLPS
        found = [(slice(0, self.LINES), self.lines), (slice(self.LINES, first), self.mlps)]
        for start in range(0, self.TREES, 3):
            part = slice(start, min(start + 3, self.TREES))
            found.append((slice(first + part.start, first + part.stop), lambda x, part=part: self.trees(x, part)))
        return found

    def penalty(self) -> torch.Tensor:
        weight = self.penalised
        return self.PENALTY * (self.l1[10:, None] * weight.abs() + self.l2[10:, None] * weight**2).sum()


def dee_predict(net: Dee, x: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """``(rows, members)`` scores."""
    net.eval()
    found = []
    with torch.no_grad(), torch.autocast(shared.DEVICE, torch.bfloat16):
        for part in rows.split(8192):
            block = x[part].float()
            found.append(torch.cat([call(block[:, net.chosen[members]].permute(1, 0, 2)).float()
                                    for members, call in net.groups()]).T)
    return torch.cat(found)


def fit_dee(x: torch.Tensor, part: Part, seed: int, steps: int, valid: Part | None = None, *, batch: int = 8192,
            every: int = 20, patience: int = 50, watched: int = 32768) -> tuple[Dee, int]:
    generator = torch.Generator().manual_seed(seed)
    net = Dee(x.shape[1], generator).to(shared.DEVICE)
    decayed = [p for name, p in net.named_parameters() if name != "penalised"]
    optimizer = torch.optim.Adam([{"params": decayed, "weight_decay": 1e-4}, {"params": [net.penalised]}], lr=1e-3)
    draw = torch.Generator(shared.DEVICE).manual_seed(seed)
    members, count = len(net.chosen), len(part.rows)
    pool = torch.randint(count, (members, int(0.8789 * count)), generator=draw, device=shared.DEVICE,
                         dtype=torch.int32)
    if valid is not None:  # shortcut: the stopping loss is read on a fixed sample, all rows would triple the time
        sample = torch.randperm(len(valid.rows), generator=draw, device=shared.DEVICE)[:watched]
    best, best_loss, state = steps, float("inf"), None
    for step in range(1, steps + 1):
        if step % 500 == 0:
            print(f"  {time.strftime('%H:%M:%S')} step {step} of at most {steps}", flush=True)
        net.train()
        optimizer.zero_grad()
        for group, call in net.groups():
            size = group.stop - group.start
            pick = torch.randint(pool.shape[1], (size, batch), generator=draw, device=shared.DEVICE)
            pick = pool[group].gather(1, pick).long()
            block = x[part.rows[pick][..., None], net.chosen[group][:, None]].float()
            with torch.autocast(shared.DEVICE, torch.bfloat16):
                score = call(block)
            ((score.float() - part.y[pick]) ** 2).mean(dim=1).sum().backward()
        net.penalty().backward()
        optimizer.step()
        if valid is None or step % every:
            continue
        found = dee_predict(net, x, valid.rows[sample]).mean(dim=1)
        loss = ((found - valid.y[sample]) ** 2).mean().item()
        if loss < best_loss:
            best, best_loss, state = step, loss, copy.deepcopy(net.state_dict())
        elif step - best >= patience * every:
            break
    if state is not None:
        net.load_state_dict(state)
    return net, best


def market_state(root: Path, days: pd.DatetimeIndex, train_end: str) -> np.ndarray:
    """MASTER's market features for the CSI 300 and the equal-weighted main board, scaled on the days to train_end.

    Each has the day's return and, over 5 to 60 days, the mean and deviation of the return and of the amount
    relative to the day's amount.
    """
    from rquant.universe import on_board

    index = pd.read_parquet(root / "data/canonical/reference/index_daily.parquet")
    index = index[index["ts_code"] == "399300.SZ"].assign(datetime=lambda f: pd.to_datetime(f["datetime"]))
    index = index.set_index("datetime").sort_index()
    frames = []
    for year in range(days[0].year - 1, days[-1].year + 1):
        bars = pd.read_parquet(root / f"data/canonical/bars/year={year}/bars.parquet",
                               columns=[*KEYS, "change", "raw_amount"])
        frames.append(bars[on_board(bars["instrument"], "main") & (bars["raw_amount"] > 0)])
    board = pd.concat(frames).groupby("datetime").agg(change=("change", "mean"), amount=("raw_amount", "sum"))
    board.index = pd.to_datetime(board.index)
    columns = []
    for change, amount in ((index["pct_chg"] / 100, index["amount"]), (board["change"], board["amount"])):
        change, amount = change.sort_index(), amount.sort_index()
        columns.append(change)
        for span in SPANS:
            columns += [change.rolling(span).mean(), change.rolling(span).std(), amount.rolling(span).mean() / amount,
                        amount.rolling(span).std() / amount]
    found = pd.concat(columns, axis=1).reindex(days)
    if found.isna().any(axis=None):
        raise SystemExit("a day has no market features")
    known = found[:train_end]
    return ((found - known.mean()) / known.std()).clip(-5, 5).to_numpy(np.float32)


def load_window(root: Path, manifest: dict[str, Any], window: dict[str, Any],
                days: int) -> tuple[pd.DataFrame, Factors]:
    """The base run's rows with their z-scored label (missing where there is none), and the processed factors."""
    from rquant.config import factor_root_for
    from rquant.qlib_ext.loader import KunQuantDataLoader
    from rquant.workflow.lgb_window import process_panel

    train, test = window["segments"]["train"], window["segments"]["test"]
    data = root / "data"
    loader = KunQuantDataLoader(str(factor_root_for(data, manifest["universe"])), manifest["factor_set"],
                                manifest["horizon"])
    panel = loader.load(manifest["universe"], train[0], test[1])
    label, _ = process_panel(panel, fit_start=train[0], fit_end=train[1])
    index, values = panel.index, panel.to_numpy()
    if not index.is_monotonic_increasing:
        raise SystemExit("the panel is not sorted by day and stock")
    x = torch.empty((len(index), values.shape[1] - 1), dtype=torch.float16, device=shared.DEVICE)
    for start in range(0, len(index), 200_000):
        block = np.clip(values[start : start + 200_000, :-1], -CLIP, CLIP)
        x[start : start + 200_000] = torch.from_numpy(np.ascontiguousarray(block)).to(shared.DEVICE)
    rows = index.to_frame(index=False)[KEYS].assign(label=label.to_numpy(), position=np.arange(len(index)))
    dates = pd.DatetimeIndex(index.get_level_values("datetime").unique())
    market = torch.as_tensor(market_state(root, dates, train[1]), device=shared.DEVICE)
    return rows, Factors(x, index, market, days)


def score_year(root: Path, manifest: dict[str, Any], window: dict[str, Any],
               kind: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    segments, inner = window["segments"], window["inner_segments"]
    rows, data = load_window(root, manifest, window, DAYS[kind])
    train, test = Part(rows, segments["train"]), Part(rows, segments["test"], labelled=False)
    fitting, valid = Part(rows, inner["train"]), Part(rows, inner["valid"])
    frame = rows.loc[rows["datetime"].between(*segments["test"]), KEYS].reset_index(drop=True)
    note: dict[str, Any] = {"window": window["window"], "segments": segments}
    if kind == "dee":
        net, steps = fit_dee(data.x, fitting, 0, 8000, valid)
        found = dee_predict(net, data.x, valid.rows).cpu().numpy()
        ics = np.array([rank_ic(found[:, k], valid.label, valid.dates) for k in range(found.shape[1])])
        kept = ics >= ics.mean() - 1.5 * ics.std()
        scores = dee_predict(fit_dee(data.x, train, 0, steps)[0], data.x, test.rows).cpu().numpy()
        frame["score"] = scores[:, kept].mean(axis=1)
        for name, first, last in (("linear", 0, 20), ("mlp", 20, 35), ("tree", 35, 50)):
            frame[name] = scores[:, first:last][:, kept[first:last]].mean(axis=1)
        return frame, note | {"steps": steps, "valid_rank_ic": ics.tolist(), "kept": int(kept.sum())}
    epochs, valid_ics = [], []
    for seed in SEEDS:
        _, best, valid_ic = fit(kind, data, fitting, seed, MAX_EPOCHS, valid)
        frame[f"seed{seed}"] = predict(fit(kind, data, train, seed, best)[0], data, test)
        epochs.append(best)
        valid_ics.append(valid_ic)
        print(f"  {time.strftime('%H:%M:%S')} seed {seed}: {best} epochs, valid {valid_ic:.4f}", flush=True)
    frame["score"] = frame[[f"seed{seed}" for seed in SEEDS]].mean(axis=1)
    return frame, note | {"epochs": epochs, "valid_rank_ic": valid_ics}


def main() -> None:
    if len(sys.argv) != 5 or sys.argv[4] not in DAYS:
        raise SystemExit(__doc__)
    import qlib
    from qlib.constant import REG_CN

    root, kind = Path(sys.argv[1]), sys.argv[4]
    base, output = (root / "runs/walk-forward" / name for name in sys.argv[2:4])
    manifest = json.loads((base / "walk_forward.json").read_text(encoding="utf-8"))
    output.mkdir(exist_ok=True)
    # One process: when memory is short a pool worker dies while starting, and Qlib then waits for it forever.
    qlib.init(provider_uri=str(root / "data" / "qlib"), region=REG_CN, kernels=1)
    frames, notes = [], []
    for window in manifest["windows"]:
        if int(window["window"]) < FIRST_YEAR:
            continue
        scores, note = output / f"year={window['window']}.parquet", output / f"year={window['window']}.json"
        if not note.exists():
            frame, entry = score_year(root, manifest, window, kind)
            known = pd.read_parquet(base / f"year={window['window']}" / "predictions.parquet", columns=KEYS)
            if len(frame) != len(known) or not all(np.array_equal(frame[k], known[k]) for k in KEYS):
                raise SystemExit(f"{window['window']}: the scored rows are not those of {base.name}")
            if not np.isfinite(frame["score"]).all():
                raise SystemExit(f"{window['window']}: a score is not finite")
            frame.to_parquet(scores, index=False)
            note.write_text(json.dumps(entry, indent=2), encoding="utf-8")
            torch.cuda.empty_cache()
        frames.append(pd.read_parquet(scores))
        notes.append(json.loads(note.read_text(encoding="utf-8")))
        print(time.strftime("%H:%M:%S"), {k: v for k, v in notes[-1].items() if k != "segments"}, flush=True)
    predictions = pd.concat(frames, ignore_index=True)
    predictions[[*KEYS, "score"]].to_parquet(output / "predictions.parquet", index=False)
    kept = {key: value for key, value in manifest.items() if key not in ("mlflow_tracking_uri", "model_config", "seed")}
    kept |= {"model": kind, "prediction_rows": len(predictions), "windows": notes}
    kept["paper_model"] = {"base_run": base.name}
    (output / "walk_forward.json").write_text(json.dumps(kept, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
