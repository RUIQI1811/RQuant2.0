"""Score the main board with a Transformer over each stock's last 20 days of five-minute bars (docs/day-transformer.md).

Usage: python scripts/analysis/day_transformer.py <project_root> <base_run> <name> [choose|train]

One token is one trading day of one stock: its 48 five-minute bars, flattened and projected, as a vision Transformer
does with image patches. Self-attention runs over the stock's last ``DAYS`` tokens; the last token (day t) gives the
score. With ``cross`` one more attention layer runs over all stocks of day t. Labels, rows and windows are those of
``<base_run>``, and training follows the minute GRU: one day is one batch, each seed finds its epoch count on the inner
validation segment and is retrained on the whole train segment.

``choose`` compares ``CHOICES`` on the first window's inner segments only and writes ``choice.json``; ``train`` then
walks forward with that choice. ``runs/walk-forward/<name>`` gets ``predictions.parquet`` and ``walk_forward.json``.
Finished years are kept and skipped when it is started again. It needs ``data/minute_bars_5min`` (built by the minute
GRU's script) and ``runs/online_update/scores`` (the base run's label rows).
"""

from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn

KEYS = ["datetime", "instrument"]
FIRST_YEAR = 2020  # the bars start in 2016-07 and a window needs three years
SEEDS = range(3)
DAYS, BARS, MARKET = 20, 48, 2
MAX_EPOCHS, PATIENCE, WARMUP = 30, 3, 500
CHOICES = [{"cross": cross, "lr": lr} for cross in (False, True) for lr in (1e-4, 3e-4)]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class DayTransformer(nn.Module):
    def __init__(self, channels: int, *, cross: bool, width: int = 128, layers: int = 3, heads: int = 8,
                 dropout: float = 0.2) -> None:
        super().__init__()

        def block() -> nn.Module:
            return nn.TransformerEncoderLayer(width, heads, 4 * width, dropout, "gelu", batch_first=True,
                                              norm_first=True)

        self.embed = nn.Sequential(nn.Linear(BARS * channels, width), nn.GELU(), nn.Linear(width, width))
        self.position = nn.Parameter(torch.randn(DAYS, width) * 0.02)
        self.time = nn.ModuleList([block() for _ in range(layers)])
        self.stocks = block() if cross else None
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Dropout(dropout), nn.Linear(width, 1))

    def forward(self, x: torch.Tensor, missing: torch.Tensor) -> torch.Tensor:
        """Scores of one day's stocks: ``x`` is ``(stocks, DAYS, BARS, channels)``, ``missing`` marks absent days."""
        x = self.embed(x.flatten(2)) + self.position
        for layer in self.time:
            x = layer(x, src_key_padding_mask=missing)
        x = x[:, -1]
        if self.stocks is not None:
            x = self.stocks(x[None])[0]
        return self.head(x).squeeze(-1)


class Bars:
    """Every stock-day's bars on the device, sorted by stock and day, read back as ``DAYS``-long histories."""

    def __init__(self, keys: pd.DataFrame, bars: torch.Tensor, market: torch.Tensor) -> None:
        stock = keys["instrument"].to_numpy()
        first = np.r_[True, stock[1:] != stock[:-1]]
        self.first = torch.as_tensor(np.maximum.accumulate(np.where(first, np.arange(len(keys)), 0)), device=DEVICE)
        self.day = torch.as_tensor(np.unique(keys["datetime"].to_numpy(), return_inverse=True)[1], device=DEVICE)
        self.bars, self.market = bars, market
        self.back = torch.arange(DAYS - 1, -1, -1, device=DEVICE)

    def scale(self, rows: torch.Tensor) -> None:
        """Standardise every channel by its mean and deviation over ``rows`` (the train rows)."""
        for values, index in ((self.bars, rows), (self.market, self.day[rows].unique())):
            for channel in range(values.shape[-1]):
                part = values[index, :, channel].float()
                mean, std = part.mean(), part.std().clamp_min(1e-8)
                for block in values[..., channel].split(200_000):
                    block.copy_(((block.float() - mean) / std).clamp(-5, 5))

    def history(self, rows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        index = rows[:, None] - self.back
        missing = index < self.first[rows][:, None]
        index = torch.where(missing, rows[:, None], index)
        x = torch.cat([self.bars[index].float(), self.market[self.day[index]]], dim=-1)
        return x.masked_fill(missing[..., None, None], 0.0), missing


def load_bars(root: Path, start: pd.Timestamp, end: pd.Timestamp) -> tuple[pd.DataFrame, Bars]:
    """The main board's bars from two months before ``start``; only days up to ``end``."""
    from rquant.universe import on_board

    frames = []
    for year in range(start.year - 1, end.year + 1):
        frame = pd.read_parquet(root / f"data/canonical/bars/year={year}/bars.parquet", columns=[*KEYS, "raw_amount"])
        frames.append(frame[on_board(frame["instrument"], "main") & (frame["raw_amount"] > 0)])
    amount = pd.concat(frames).sort_values(["instrument", "datetime"])
    amount["datetime"] = pd.to_datetime(amount["datetime"])
    # The mean daily amount of the 20 days before, so a day's own amount is measured against the past only.
    amount["mean"] = amount.groupby("instrument")["raw_amount"].transform(
        lambda values: values.shift(1).rolling(20, min_periods=10).mean())
    amount = amount.set_index(KEYS)["mean"]
    keys, blocks = [], []
    for month in pd.period_range(start - pd.DateOffset(months=2), end, freq="M"):
        path = root / "data/minute_bars_5min" / f"month={month.strftime('%Y%m')}.npz"
        if not path.exists():
            raise SystemExit(f"{path} is missing")
        with np.load(path, allow_pickle=False) as data:
            frame = pd.DataFrame({"datetime": pd.to_datetime(data["datetime"]), "instrument": data["instrument"]})
            keep = (frame["datetime"] <= end).to_numpy()
            frame, bars = frame[keep], data["bars"][keep]
        # Channel 5 is the bar's amount in yuan; the others are ratios already.
        mean = amount.reindex(pd.MultiIndex.from_frame(frame)).to_numpy()[:, None]
        with np.errstate(invalid="ignore"):
            bars[..., 5] = np.nan_to_num(np.log1p(bars[..., 5] * BARS / mean))
        keys.append(frame)
        blocks.append(bars.astype(np.float16))
    frame = pd.concat(keys, ignore_index=True)
    order = frame.sort_values(["instrument", "datetime"]).index.to_numpy()
    bars = np.concatenate(blocks)[order]
    frame = frame.iloc[order].reset_index(drop=True)
    # The market's mean return and volume share of each bar, over the stocks that traded that day.
    day = np.unique(frame["datetime"].to_numpy(), return_inverse=True)[1]
    market = np.zeros((day.max() + 1, BARS, MARKET))
    for column, channel in enumerate((0, 4)):
        for bar in range(BARS):
            market[:, bar, column] = np.bincount(day, bars[:, bar, channel]) / np.bincount(day)
    return frame, Bars(frame, torch.from_numpy(bars).to(DEVICE), torch.from_numpy(market).float().to(DEVICE))


def rank_ic(score: np.ndarray, label: np.ndarray, dates: np.ndarray) -> float:
    ranks = pd.DataFrame({"score": score, "label": label}).groupby(dates).rank()
    ranks -= ranks.groupby(dates).transform("mean")
    sums = pd.DataFrame({"xy": ranks["score"] * ranks["label"], "xx": ranks["score"] ** 2,
                         "yy": ranks["label"] ** 2}).groupby(dates).sum()
    return float((sums["xy"] / np.sqrt(sums["xx"] * sums["yy"])).mean())


class Part:
    """The rows of one segment: their place in ``Bars``, label and day bounds."""

    def __init__(self, rows: pd.DataFrame, segment: list[str], *, labelled: bool = True) -> None:
        rows = rows[rows["datetime"].between(*segment)]
        rows = rows.dropna(subset=["label"]) if labelled else rows
        self.dates = rows["datetime"].to_numpy()
        self.label = rows["label"].to_numpy(np.float32)
        self.rows = torch.as_tensor(rows["position"].to_numpy(), device=DEVICE)
        self.y = torch.as_tensor(self.label, device=DEVICE)
        starts = np.unique(self.dates, return_index=True)[1]
        self.days = [slice(a, b) for a, b in zip(starts, np.r_[starts[1:], len(rows)], strict=True)]


def predict(net: DayTransformer, data: Bars, part: Part) -> np.ndarray:
    net.eval()
    with torch.no_grad(), torch.autocast(DEVICE, torch.bfloat16):
        return torch.cat([net(*data.history(part.rows[day])).float() for day in part.days]).cpu().numpy()


def fit(data: Bars, part: Part, choice: dict[str, Any], seed: int, epochs: int,
        valid: Part | None = None) -> tuple[DayTransformer, int, float]:
    """The trained network, the epochs kept and, with ``valid``, its best mean daily Rank IC there."""
    torch.manual_seed(seed)
    net = DayTransformer(data.bars.shape[-1] + MARKET, cross=choice["cross"]).to(DEVICE)
    optimizer = torch.optim.AdamW(net.parameters(), lr=choice["lr"], weight_decay=0.01, fused=DEVICE == "cuda")
    warmup = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min(1.0, (step + 1) / WARMUP))
    order = np.random.default_rng(seed)
    best, best_ic, state = epochs, float("nan"), None
    for epoch in range(1, epochs + 1):
        net.train()
        for day in order.permutation(len(part.days)):
            rows = part.days[day]
            y = part.y[rows]
            with torch.autocast(DEVICE, torch.bfloat16):
                score = net(*data.history(part.rows[rows]))
            loss = ((score.float() - y + y.mean()) ** 2).mean()
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
            warmup.step()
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


def window_rows(root: Path, window: dict[str, Any], last: str) -> tuple[pd.DataFrame, Bars]:
    """The base run's label rows that have bars, up to ``last``, and the bars scaled on the train segment."""
    start, end = pd.Timestamp(window["segments"]["train"][0]), pd.Timestamp(last)
    keys, data = load_bars(root, start, end)
    labels = pd.concat([pd.read_parquet(root / f"runs/online_update/scores/year={year}.parquet",
                                        columns=[*KEYS, "label"]) for year in range(start.year, end.year + 1)])
    labels["datetime"] = pd.to_datetime(labels["datetime"])
    keys["position"] = np.arange(len(keys))
    rows = labels[labels["datetime"].between(start, end)].merge(keys, on=KEYS).sort_values(KEYS, ignore_index=True)
    return rows, data


def choose(root: Path, window: dict[str, Any]) -> dict[str, Any]:
    inner = window["inner_segments"]
    rows, data = window_rows(root, window, inner["valid"][1])  # nothing after the validation segment is loaded
    train, valid = Part(rows, inner["train"]), Part(rows, inner["valid"])
    data.scale(train.rows)
    tried = []
    for choice in CHOICES:
        began = time.time()
        results = [fit(data, train, choice, seed, MAX_EPOCHS, valid)[1:] for seed in SEEDS]
        tried.append({**choice, "epochs": [r[0] for r in results], "valid_rank_ic": [r[1] for r in results],
                      "mean": float(np.mean([r[1] for r in results]))})
        print(time.strftime("%H:%M:%S"), tried[-1], f"{time.time() - began:.0f}s", flush=True)
    best = max(tried, key=lambda entry: entry["mean"])
    return {"cross": best["cross"], "lr": best["lr"], "window": window["window"], "valid": inner["valid"],
            "tried": tried}


def score_year(root: Path, window: dict[str, Any], choice: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    segments, inner = window["segments"], window["inner_segments"]
    rows, data = window_rows(root, window, segments["test"][1])
    train, test = Part(rows, segments["train"]), Part(rows, segments["test"], labelled=False)
    data.scale(train.rows)
    fitting, valid = Part(rows, inner["train"]), Part(rows, inner["valid"])
    frame = rows.loc[rows["datetime"].between(*segments["test"]), KEYS].reset_index(drop=True)
    epochs, found = [], []
    for seed in SEEDS:
        _, best, valid_ic = fit(data, fitting, choice, seed, MAX_EPOCHS, valid)
        frame[f"seed{seed}"] = predict(fit(data, train, choice, seed, best)[0], data, test)
        epochs.append(best)
        found.append(valid_ic)
        print(f"  {time.strftime('%H:%M:%S')} seed {seed}: {best} epochs, valid {valid_ic:.4f}", flush=True)
    frame["score"] = frame[[f"seed{seed}" for seed in SEEDS]].mean(axis=1)
    return frame, {"window": window["window"], "epochs": epochs, "valid_rank_ic": found, "segments": segments}


def main() -> None:
    if len(sys.argv) != 5 or sys.argv[4] not in ("choose", "train"):
        raise SystemExit(__doc__)
    root = Path(sys.argv[1])
    base, output = (root / "runs/walk-forward" / name for name in sys.argv[2:4])
    manifest = json.loads((base / "walk_forward.json").read_text(encoding="utf-8"))
    windows = [window for window in manifest["windows"] if int(window["window"]) >= FIRST_YEAR]
    output.mkdir(exist_ok=True)
    chosen = output / "choice.json"
    if sys.argv[4] == "choose":
        chosen.write_text(json.dumps(choose(root, windows[0]), indent=2), encoding="utf-8")
        return
    choice = json.loads(chosen.read_text(encoding="utf-8"))
    frames, notes = [], []
    for window in windows:
        scores, note = output / f"year={window['window']}.parquet", output / f"year={window['window']}.json"
        if not note.exists():
            frame, entry = score_year(root, window, choice)
            frame.to_parquet(scores, index=False)
            note.write_text(json.dumps(entry, indent=2), encoding="utf-8")
            torch.cuda.empty_cache()
        frames.append(pd.read_parquet(scores))
        notes.append(json.loads(note.read_text(encoding="utf-8")))
        print(time.strftime("%H:%M:%S"), notes[-1], flush=True)
    predictions = pd.concat(frames, ignore_index=True)
    predictions[[*KEYS, "score"]].to_parquet(output / "predictions.parquet", index=False)
    kept = {key: value for key, value in manifest.items() if key not in ("mlflow_tracking_uri", "model_config", "seed")}
    kept |= {"model": "day_transformer", "prediction_rows": len(predictions), "windows": notes}
    kept["day_transformer"] = {"base_run": base.name, "choice": choice, "seeds": list(SEEDS), "days": DAYS}
    (output / "walk_forward.json").write_text(json.dumps(kept, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
