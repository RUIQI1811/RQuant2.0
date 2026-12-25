"""A GRU that reads each stock's day as 48 five-minute bars and scores it for the next day (``docs/minute-gru.md``).

The model follows the second network of the 8th-place solution of Kaggle's Jane Street 2024 competition: one GRU
layer, then two linear layers, trained on whole days as batches. Its input is one stock's trading day t, so a score
is known at t's close, like the daily factors; the label is the walk-forward one (open t+1 to open t+2, z-scored
across the day's stocks).

Bars: Tushare's one-minute bars (``rquant.data.minutes``) end at 09:30 (opening auction), 09:31-11:30 and 13:01-15:00
(the 15:00 bar holds the closing auction). Bar 0 takes the auction and 09:31-09:35, bar k minutes 5k+1 to 5k+5, and bar
47 ends with the closing auction. Prices are raw; every channel is a ratio within the day or to the exchange's previous
close (``raw_pre_close``, which allows for dividends and splits), so no adjustment factor is needed.
"""

from __future__ import annotations

from typing import Any

from rquant.workflow.online import DailyMLP

BARS = 48
MINUTES_PER_BAR = 5
# Stored for each bar: log return from the previous bar's close (bar 0: from the previous day's close), log close over
# the previous close, log high over low, log close over the bar's VWAP, the bar's share of the day's volume and its
# amount in yuan.
BAR_CHANNELS = ("ret", "cum", "range", "vwap_gap", "vol_share", "amount")
# Model input: the bar channels, the bar's amount against the stock's mean bar amount of the 20 days before
# (log1p(amount * 48 / mean daily amount)), the time of day, and the day's mean return and volume share of the bar.
FEATURES = ("ret", "cum", "range", "vwap_gap", "vol_share", "activity", "time", "mkt_ret", "mkt_vol_share")
ACTIVITY_DAYS = 20


def five_minute_bars(frame: Any, pre_close: Any) -> tuple[Any, Any]:
    """``(keys, bars)`` for every stock-day of the ``stk_mins`` rows in ``frame``.

    ``pre_close`` maps ``(instrument, datetime)`` to the day's ``raw_pre_close``; stock-days without one, or without
    volume, are dropped. ``keys`` has ``instrument`` and ``datetime``; ``bars`` is ``(len(keys), BARS,
    len(BAR_CHANNELS))`` float32. A bar without prints carries the previous bar's close and has no range, volume or
    VWAP gap; bars before the day's first print take its open.
    """
    import numpy as np
    import pandas as pd

    from rquant.data.canonical import ts_code_to_qlib
    from rquant.data.minutes import minute_slots

    stamps = pd.to_datetime(frame["trade_time"])
    work = pd.DataFrame(
        {
            "ts_code": frame["ts_code"].astype(str).to_numpy(),
            "day": stamps.dt.normalize().to_numpy(),
            "bar": np.maximum(minute_slots(stamps) - 1, 0) // MINUTES_PER_BAR,
            "stamp": stamps.to_numpy(),
            "open": frame["open"].astype(float).to_numpy(),
            "high": frame["high"].astype(float).to_numpy(),
            "low": frame["low"].astype(float).to_numpy(),
            "close": frame["close"].astype(float).to_numpy(),
            "vol": frame["vol"].astype(float).fillna(0.0).to_numpy(),
            "amount": frame["amount"].astype(float).fillna(0.0).to_numpy(),
        }
    ).sort_values(["ts_code", "day", "stamp"], kind="stable")
    grouped = work.groupby(["ts_code", "day", "bar"], sort=True).agg(
        open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"),
        vol=("vol", "sum"), amount=("amount", "sum"),
    ).reset_index()
    keys = grouped[["ts_code", "day"]].drop_duplicates().reset_index(drop=True)
    row = pd.MultiIndex.from_frame(keys).get_indexer(pd.MultiIndex.from_frame(grouped[["ts_code", "day"]]))
    bar = grouped["bar"].to_numpy()
    shape = (len(keys), BARS)
    arrays = {}
    for name in ("open", "high", "low", "close"):
        arrays[name] = np.full(shape, np.nan)
        arrays[name][row, bar] = grouped[name].to_numpy()
    for name in ("vol", "amount"):
        arrays[name] = np.zeros(shape)
        arrays[name][row, bar] = grouped[name].to_numpy()

    instruments = keys["ts_code"].map(ts_code_to_qlib)
    previous = pd.Series(pre_close).reindex(pd.MultiIndex.from_arrays([instruments, keys["day"]])).to_numpy(float)
    printed = np.isfinite(arrays["close"])
    close = pd.DataFrame(arrays["close"]).ffill(axis=1).to_numpy()
    first_open = pd.DataFrame(arrays["open"]).bfill(axis=1).to_numpy()[:, 0]
    close = np.where(np.isnan(close), first_open[:, None], close)
    total = arrays["vol"].sum(axis=1)
    keep = (previous > 0) & (total > 0) & np.isfinite(close).all(axis=1) & (close > 0).all(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_close = np.log(close)
        log_previous = np.log(previous)[:, None]
        ret = np.diff(np.concatenate([log_previous, log_close], axis=1), axis=1)
        high = np.where(printed, arrays["high"], close)
        low = np.where(printed, arrays["low"], close)
        spread = np.where(printed & (low > 0), np.log(high / low), 0.0)
        traded = arrays["vol"] > 0
        vwap = np.where(traded, arrays["amount"] / np.where(traded, arrays["vol"], 1.0), close)
        gap = np.where(traded & (vwap > 0), log_close - np.log(vwap), 0.0)
        channels = {
            "ret": ret,
            "cum": log_close - log_previous,
            "range": spread,
            "vwap_gap": gap,
            "vol_share": arrays["vol"] / np.where(total > 0, total, 1.0)[:, None],
            "amount": arrays["amount"],
        }
    bars = np.stack([channels[name] for name in BAR_CHANNELS], axis=-1)[keep]
    bars = np.where(np.isfinite(bars), bars, 0.0).astype(np.float32)
    keys = pd.DataFrame({"instrument": instruments.to_numpy()[keep], "datetime": pd.to_datetime(keys["day"])[keep]})
    return keys.reset_index(drop=True), bars


def prior_mean(frame: Any, column: str, *, window: int = ACTIVITY_DAYS) -> Any:
    """The mean of ``column`` over each instrument's ``window`` rows before every row (that row excluded).

    ``frame`` has ``datetime``, ``instrument`` and ``column``; at least half the window must exist.
    """
    ordered = frame.sort_values(["instrument", "datetime"]).reset_index(drop=True)
    ordered[column] = ordered.groupby("instrument")[column].transform(
        lambda values: values.shift(1).rolling(window, min_periods=max(1, window // 2)).mean()
    )
    return ordered[["datetime", "instrument", column]]


def day_features(bars: Any, mean_amount: Any) -> Any:
    """``FEATURES`` for the stocks of one day: ``bars`` from ``five_minute_bars`` and each stock's ``prior_mean`` daily
    amount. The market channels are the means over the rows given, so pass exactly the day's universe."""
    import numpy as np

    channel = {name: bars[..., index] for index, name in enumerate(BAR_CHANNELS)}
    mean_amount = np.asarray(mean_amount, dtype=float)[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        activity = np.where(mean_amount > 0, np.log1p(channel["amount"] * BARS / mean_amount), 0.0)
    rows = len(bars)
    out = {
        **{name: channel[name] for name in ("ret", "cum", "range", "vwap_gap", "vol_share")},
        "activity": np.where(np.isfinite(activity), activity, 0.0),
        "time": np.broadcast_to(np.arange(BARS) / (BARS - 1), (rows, BARS)),
        "mkt_ret": np.broadcast_to(channel["ret"].mean(axis=0), (rows, BARS)),
        "mkt_vol_share": np.broadcast_to(channel["vol_share"].mean(axis=0), (rows, BARS)),
    }
    return np.stack([out[name] for name in FEATURES], axis=-1).astype(np.float32)


class DailyGRU(DailyMLP):
    """``DailyMLP``'s training, update and IC early stopping around a GRU over each row's ``(BARS, features)``.

    Defaults are the Jane Street model 2: GRU 500 with dropout 0.3 on its output, then linear 500 and 300 with ReLU
    and dropout 0.2 and 0.1; the last hidden state is scored.
    """

    def __init__(
        self,
        width: int,
        *,
        seed: int,
        hidden: int = 500,
        linear: tuple[int, ...] = (500, 300),
        dropout: float = 0.3,
        linear_dropout: tuple[float, ...] = (0.2, 0.1),
        lr: float = 5e-4,
        weight_decay: float = 0.01,
        clip: float = 5.0,
        device: str | None = None,
    ) -> None:
        import torch

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.seed, self.lr, self.weight_decay, self.clip = seed, lr, weight_decay, clip
        torch.manual_seed(seed)
        self.net = _GRUNet(width, hidden, linear, dropout, linear_dropout).to(self.device)

    def predict(self, x: Any) -> Any:
        import torch

        self.net.eval()
        x = self._tensor(x)
        with torch.no_grad():
            parts = [self.net(part.clamp(-self.clip, self.clip)).squeeze(-1) for part in x.split(8192)]
        return torch.cat(parts).cpu().numpy()


def _GRUNet(width: int, hidden: int, linear: tuple[int, ...], dropout: float, linear_dropout: tuple[float, ...]) -> Any:
    import torch

    class Net(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gru = torch.nn.GRU(width, hidden, batch_first=True)
            layers: list[Any] = [torch.nn.Dropout(dropout)]
            size = hidden
            for index, units in enumerate(linear):
                rate = linear_dropout[index] if index < len(linear_dropout) else 0.0
                layers += [torch.nn.Linear(size, units), torch.nn.ReLU(), torch.nn.Dropout(rate)]
                size = units
            self.head = torch.nn.Sequential(*layers, torch.nn.Linear(size, 1))

        def forward(self, x: Any) -> Any:
            output, _ = self.gru(x)
            return self.head(output[:, -1])

    return Net()
