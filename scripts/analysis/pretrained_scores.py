"""Score the main board with published pretrained time-series models, without training (docs/paper-reproductions.md).

Usage: python scripts/analysis/pretrained_scores.py <project_root> <base_run> <name> chronos_fin|chronos_generic|kronos

``chronos_fin`` is Chronos small trained only on world stock returns (Rahimikia et al.), one model per cut-off year, so
year Y is scored with the model trained to the end of Y - 1 (2023 at the latest). ``chronos_generic`` is Amazon's
original. Both read a stock's last ``CONTEXT`` daily returns; the score is the mean of the forecast distribution of
the next return. ``kronos`` reads the last 90 daily bars and scores the mean close of the next 10 days over today's;
it was pretrained on data to June 2024, so only later days are scored.

It runs in ``runs/paper_models/env`` with the files of ``runs/paper_models/{hf,kronos_code}``. The rows are those of
``<base_run>``. Finished years are kept and skipped when it is started again.
"""

from __future__ import annotations

import json
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.nn.functional import scaled_dot_product_attention as attend

KEYS = ["datetime", "instrument"]
CONTEXT = 512
KRONOS_DAYS, KRONOS_AHEAD, KRONOS_SAMPLES, KRONOS_START = 90, 10, 10, "2024-07-01"
PRICES = ["open", "high", "low", "close", "volume", "amount"]


def load_bars(root: Path, first: int, last: int, columns: list[str]) -> pd.DataFrame:
    """The main board's traded days in (stock, day) order."""
    from rquant.universe import on_board

    frames = []
    for year in range(first, last + 1):
        frame = pd.read_parquet(root / f"data/canonical/bars/year={year}/bars.parquet",
                                columns=list(dict.fromkeys([*KEYS, "raw_amount", *columns])))
        frames.append(frame[on_board(frame["instrument"], "main") & (frame["raw_amount"] > 0)])
    bars = pd.concat(frames)
    bars["datetime"] = pd.to_datetime(bars["datetime"])
    return bars.sort_values(["instrument", "datetime"], ignore_index=True)


def places(bars: pd.DataFrame, rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Each row's place in ``bars`` and the place of its stock's first bar; -1 where the stock did not trade."""
    stock = bars["instrument"].to_numpy()
    first = np.maximum.accumulate(np.where(np.r_[True, stock[1:] != stock[:-1]], np.arange(len(bars)), 0))
    found = pd.MultiIndex.from_frame(bars[KEYS]).get_indexer(pd.MultiIndex.from_frame(rows[KEYS]))
    return found, first[found]


def chronos_tokens(context: torch.Tensor, config: dict[str, Any]) -> tuple[torch.Tensor, ...]:
    """Chronos's own tokens for ``context`` (missing values are NaN): ids, mask, scale and the bins' centres."""
    special = config["n_special_tokens"]
    limits = config["tokenizer_kwargs"]
    centers = torch.linspace(limits["low_limit"], limits["high_limit"], config["n_tokens"] - special - 1,
                             device=context.device)
    edge = torch.tensor([1e20], device=context.device)
    boundaries = torch.cat([-edge, (centers[1:] + centers[:-1]) / 2, edge])
    known = ~context.isnan()
    scale = context.abs().nansum(-1) / known.sum(-1)
    scale = torch.where(scale > 0, scale, 1.0)
    ids = torch.bucketize((context / scale[:, None]).contiguous(), boundaries, right=True) + special
    ids = ids.clamp(0, config["n_tokens"] - 1).masked_fill(~known, config["pad_token_id"])
    end = torch.full((len(ids), 1), config["eos_token_id"], device=ids.device)
    return torch.cat([ids, end], 1), torch.cat([known, torch.ones_like(end, dtype=torch.bool)], 1), scale, centers


def expected(logits: torch.Tensor, centers: torch.Tensor, config: dict[str, Any]) -> torch.Tensor:
    """The mean of Chronos's sampling distribution: its top-k value tokens, never padding or the end token."""
    special = config["n_special_tokens"]
    logits = logits.float() / config["temperature"]
    logits[:, [config["pad_token_id"], config["eos_token_id"]]] = -torch.inf
    top = logits.topk(config["top_k"], dim=-1)
    values = centers[(top.indices - special - 1).clamp(0, len(centers) - 1)]
    return (torch.softmax(top.values, -1) * values).sum(-1)


def chronos(folder: Path, returns: torch.Tensor, device: str) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    from transformers import T5ForConditionalGeneration

    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))["chronos_config"]
    model = T5ForConditionalGeneration.from_pretrained(folder, local_files_only=True).to(device).eval()
    back = torch.arange(CONTEXT - 1, -1, -1, device=device)

    def score(place: np.ndarray, first: np.ndarray) -> np.ndarray:
        found = []
        for start in range(0, len(place), 128):
            at = torch.as_tensor(place[start : start + 128], device=device)[:, None] - back
            missing = at < torch.as_tensor(first[start : start + 128], device=device)[:, None]
            context = returns[at.clamp_min(0)].masked_fill(missing, torch.nan)
            ids, mask, scale, centers = chronos_tokens(context, config)
            with torch.no_grad(), torch.autocast(device, torch.bfloat16):
                begin = torch.zeros((len(ids), 1), dtype=torch.long, device=device)
                logits = model(input_ids=ids, attention_mask=mask, decoder_input_ids=begin).logits[:, 0]
            found.append((expected(logits, centers, config) * scale).cpu())
        return torch.cat(found).numpy()

    return score


class KronosDecoder:
    """Kronos's own sampling loop with the attention keys kept, so a step reads one new token, not the whole past."""

    def __init__(self, model: Any, total: int) -> None:
        self.model, self.total = model, total
        self.kept: list[tuple[torch.Tensor, torch.Tensor]] = []  # one pair a layer, then the dependency layer's
        self.length = 0

    def keep(self, number: int, pair: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
        """Write the new keys and values behind the earlier ones and return all of them."""
        end = self.length + pair[0].shape[2]
        if number == len(self.kept):
            self.kept.append(tuple(part.new_empty((*part.shape[:2], self.total, part.shape[3])) for part in pair))
        for room, part in zip(self.kept[number], pair, strict=True):
            room[:, :, self.length : end] = part
        return tuple(room[:, :, :end] for room in self.kept[number])

    def advance(self, first: torch.Tensor, second: torch.Tensor, stamp: torch.Tensor) -> torch.Tensor:
        """Read new tokens and return the coarse token's logits after the last of them."""
        model, new = self.model, first.shape[1]
        x = model.embedding([first, second]) + model.time_emb(stamp)
        position = torch.arange(self.length, self.length + new, device=x.device).float()
        angle = torch.outer(position, model.transformer[0].self_attn.rotary.inv_freq).repeat(1, 2)
        for number, layer in enumerate(model.transformer):
            attention, h = layer.self_attn, layer.norm1(x)
            q, k, v = (project(h).unflatten(-1, (attention.n_heads, -1)).transpose(1, 2)
                       for project in (attention.q_proj, attention.k_proj, attention.v_proj))
            q, k = ((part * angle.cos() + attention.rotary._rotate_half(part) * angle.sin()).to(v) for part in (q, k))
            found = attend(q, *self.keep(number, (k, v)), is_causal=new > 1)
            x = x + attention.out_proj(found.transpose(1, 2).flatten(2))
            x = x + layer.ffn(layer.norm2(x))
        x = model.norm(x)
        cross = model.dep_layer.cross_attn
        self.keep(len(model.transformer), tuple(project(x).unflatten(-1, (cross.n_heads, -1)).transpose(1, 2)
                                                for project in (cross.k_proj, cross.v_proj)))
        self.last, self.length = x[:, -1:], self.length + new
        return model.head(self.last)[:, -1]

    def second(self, first: torch.Tensor) -> torch.Tensor:
        """The fine token's logits given the drawn coarse token; one query, so the published code rotates nothing."""
        layer = self.model.dep_layer
        cross = layer.cross_attn
        q = cross.q_proj(self.model.embedding.emb_s1(first)).unflatten(-1, (cross.n_heads, -1)).transpose(1, 2)
        found = attend(q, *(room[:, :, : self.length] for room in self.kept[-1]))
        found = cross.out_proj(found.transpose(1, 2).flatten(2))
        return self.model.head.cond_forward(layer.norm(self.last + found))[:, -1]

    def repeat(self, count: int) -> None:
        self.kept = [tuple(room.repeat_interleave(count, 0) for room in pair) for pair in self.kept]
        self.last = self.last.repeat_interleave(count, 0)


def kronos_paths(tokenizer: Any, model: Any, x: torch.Tensor, stamp: torch.Tensor, ahead: torch.Tensor,
                 sample: Callable[..., torch.Tensor], samples: int = KRONOS_SAMPLES) -> tuple[torch.Tensor, ...]:
    """``samples`` futures of every row of ``x``: ``(rows, samples, days, channels)``, and the tokens drawn."""
    with torch.no_grad():
        first, second = tokenizer.encode(x.clip(-5, 5), half=True)
        decoder = KronosDecoder(model, x.shape[1] + ahead.shape[1])
        logits = decoder.advance(first, second, stamp).repeat_interleave(samples, 0)
        decoder.repeat(samples)
        first, second, ahead = (part.repeat_interleave(samples, 0) for part in (first, second, ahead))
        for step in range(ahead.shape[1]):
            coarse = sample(logits, temperature=0.6, top_k=0, top_p=0.9)
            fine = sample(decoder.second(coarse), temperature=0.6, top_k=0, top_p=0.9)
            first, second = torch.cat([first, coarse], 1), torch.cat([second, fine], 1)
            if step + 1 < ahead.shape[1]:
                logits = decoder.advance(coarse, fine, ahead[:, step : step + 1])
        path = tokenizer.decode([first, second], half=True).float()
    return path.view(len(x), samples, *path.shape[1:])[:, :, -ahead.shape[1] :], first, second


def kronos(files: Path, bars: pd.DataFrame, device: str) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    sys.path.insert(0, str(files / "kronos_code"))
    from model.kronos import Kronos, KronosTokenizer, sample_from_logits

    tokenizer = KronosTokenizer.from_pretrained(files / "hf/Kronos-Tokenizer-base").to(device).eval()
    model = Kronos.from_pretrained(files / "hf/Kronos-small").to(device).eval()
    values = torch.as_tensor(bars[PRICES].to_numpy(np.float32), device=device)
    # The model's time features; the calendar of coming trading days is published in advance.
    calendar = pd.DatetimeIndex(np.sort(bars["datetime"].unique()))
    calendar = calendar.append(pd.bdate_range(calendar[-1] + pd.Timedelta(days=1), periods=KRONOS_AHEAD))
    stamps = torch.as_tensor(np.stack([np.zeros(len(calendar)), np.zeros(len(calendar)), calendar.weekday, calendar.day,
                                       calendar.month], 1), dtype=torch.float32, device=device)
    day = torch.as_tensor(calendar.get_indexer(bars["datetime"]), device=device)
    back, ahead = torch.arange(KRONOS_DAYS - 1, -1, -1, device=device), torch.arange(1, KRONOS_AHEAD + 1, device=device)

    def score(place: np.ndarray, first: np.ndarray) -> np.ndarray:
        torch.manual_seed(0)
        found = np.full(len(place), np.nan, dtype=np.float32)
        full = np.flatnonzero(place - first >= KRONOS_DAYS - 1)  # the model needs one length for a whole batch
        for start in range(0, len(full), 128):
            some = full[start : start + 128]
            at = torch.as_tensor(place[some], device=device)
            x = values[at[:, None] - back]
            mean, std = x.mean(1, keepdim=True), x.std(1, keepdim=True, correction=0) + 1e-5
            with torch.autocast(device, torch.bfloat16):
                path, _, _ = kronos_paths(tokenizer, model, (x - mean) / std, stamps[day[at[:, None] - back]],
                                          stamps[day[at][:, None] + ahead], sample_from_logits)
            close = (path[..., 3].mean(dim=(1, 2)) * std[:, 0, 3] + mean[:, 0, 3]).cpu().numpy()
            found[some] = close / x[:, -1, 3].cpu().numpy() - 1
        return found

    return score


def main() -> None:
    if len(sys.argv) != 5 or sys.argv[4] not in ("chronos_fin", "chronos_generic", "kronos"):
        raise SystemExit(__doc__)
    root, kind = Path(sys.argv[1]), sys.argv[4]
    base, output = (root / "runs/walk-forward" / name for name in sys.argv[2:4])
    files, device = root / "runs/paper_models", "cuda" if torch.cuda.is_available() else "cpu"
    manifest = json.loads((base / "walk_forward.json").read_text(encoding="utf-8"))
    start = 2024 if kind == "kronos" else 2020
    windows = [window for window in manifest["windows"] if int(window["window"]) >= start]
    output.mkdir(exist_ok=True)
    last = int(windows[-1]["window"])
    if kind == "kronos":
        bars = load_bars(root, start - 1, last, PRICES)
        score = kronos(files, bars, device)
    else:
        bars = load_bars(root, start - 4, last, ["change"])
        returns = torch.as_tensor(bars["change"].to_numpy(np.float32), device=device)
    frames, notes = [], []
    for window in windows:
        year = int(window["window"])
        scores, note = output / f"year={year}.parquet", output / f"year={year}.json"
        if not note.exists():
            rows = pd.read_parquet(base / f"year={year}" / "predictions.parquet", columns=KEYS)
            rows["datetime"] = pd.to_datetime(rows["datetime"])
            if kind == "kronos":
                rows = rows[rows["datetime"] >= KRONOS_START].reset_index(drop=True)
            else:
                name = f"Chronos_Small_{min(year - 1, 2023)}_Global" if kind == "chronos_fin" else "chronos-t5-small"
                score = chronos(files / "hf" / name, returns, device)
            place, first = places(bars, rows)
            traded = place >= 0
            rows["score"] = np.nan
            rows.loc[traded, "score"] = score(place[traded], first[traded])
            kept = rows.dropna(subset=["score"])
            kept.to_parquet(scores, index=False)
            entry = {"window": window["window"], "segments": window["segments"], "rows": len(rows), "scored": len(kept)}
            note.write_text(json.dumps(entry, indent=2), encoding="utf-8")
        frames.append(pd.read_parquet(scores))
        notes.append(json.loads(note.read_text(encoding="utf-8")))
        print(time.strftime("%H:%M:%S"), year, notes[-1]["rows"], notes[-1]["scored"], flush=True)
    predictions = pd.concat(frames, ignore_index=True)
    predictions.to_parquet(output / "predictions.parquet", index=False)
    kept = {key: value for key, value in manifest.items() if key not in ("mlflow_tracking_uri", "model_config", "seed")}
    kept |= {"model": kind, "prediction_rows": len(predictions), "windows": notes}
    revisions = json.loads((files / "hf/revisions.json").read_text(encoding="utf-8"))
    kept["pretrained"] = {"base_run": base.name, "revisions": revisions}
    (output / "walk_forward.json").write_text(json.dumps(kept, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
