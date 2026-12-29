"""Keep a yearly model learning inside its prediction year: one small update per trading day.

``rquant walk-forward`` trains a model once per prediction year and leaves it alone until the next one. Here the same
model is also updated before every day it scores, on the newest day whose label is already known. The idea comes from
the 8th-place solution of Kaggle's Jane Street 2024 competition (``docs/online-update.md``).

Two models can be updated: a fitted LightGBM booster, whose leaf values are refitted while its trees keep their
structure (``LeafRefit``), and a small neural network that takes one gradient step (``DailyMLP``).

The label of day d is ``open(d+2) / open(d+1) - 1``, so it is known once day d+2 has opened. Day t is scored after its
close, hence from labels up to day t-2; ``online_scores`` enforces that.
"""

from __future__ import annotations

import copy
from typing import Any, Protocol


class OnlineModel(Protocol):
    def predict(self, x: Any) -> Any: ...

    def update(self, x: Any, y: Any) -> None: ...


def online_scores(
    model: OnlineModel, x: Any, y: Any, dates: Any, *, train_end: Any, test_start: Any, lag: int
) -> Any:
    """Score every row from ``test_start`` on, one day at a time, updating ``model`` before each day.

    ``x``, ``y`` and ``dates`` are the rows of every trading day after ``train_end`` (earlier rows are ignored), sorted
    by date; ``y`` is NaN where a row has no label. Before day t the model is updated once, on the day ``lag`` trading
    days earlier, unless that day was already trained on or has no label. ``lag`` is the number of trading days until
    a label is known (``rquant.workflow.tasks.TRUNC_DAYS``).
    """
    import numpy as np

    dates = np.asarray(dates)
    if (dates[1:] < dates[:-1]).any():
        raise ValueError("online_scores needs rows sorted by date")
    days, starts = np.unique(dates, return_index=True)
    rows = [slice(first, last) for first, last in zip(starts, np.r_[starts[1:], len(dates)], strict=True)]
    scores = []
    for position, day in enumerate(days):
        if day < test_start:
            continue
        known = position - lag
        if known >= 0 and days[known] > train_end:
            assert np.count_nonzero((days > days[known]) & (days <= day)) == lag, "the label is not known yet"
            block = rows[known]
            labelled = np.isfinite(y[block])
            if labelled.any():
                model.update(x[block][labelled], y[block][labelled])
        scores.append(model.predict(x[rows[position]]))
    if not scores:
        raise ValueError("No day to score")
    return np.concatenate(scores)


class LeafRefit:
    """A fitted LightGBM booster whose leaf values move with every update (``Booster.refit``).

    A leaf becomes ``decay_rate * old + (1 - decay_rate) * the value the new rows alone would give it``.

    The training penalties ``lambda_l1`` and ``lambda_l2`` act on a leaf's summed gradient, which grows with the rows.
    Against one day's few thousand rows, penalties tuned on ``train_rows`` (about two million) set every new value to
    zero, so each update would only shrink all leaves alike and no rank would change. They are therefore scaled by
    the ratio of the row counts, which keeps the penalty per row as it was in training.
    """

    def __init__(self, booster: Any, *, decay_rate: float, train_rows: int) -> None:
        if not 0 <= decay_rate <= 1:
            raise ValueError(f"decay_rate must lie in [0, 1], got {decay_rate}")
        self.booster = copy.deepcopy(booster)
        self.decay_rate = decay_rate
        self.train_rows = train_rows
        self.penalties = {name: float(booster.params.get(name, 0.0)) for name in ("lambda_l1", "lambda_l2")}

    def predict(self, x: Any) -> Any:
        return self.booster.predict(x)

    def update(self, x: Any, y: Any) -> None:
        scale = len(x) / self.train_rows
        self.booster.params.update({name: value * scale for name, value in self.penalties.items()})
        self.booster = self.booster.refit(x, y, decay_rate=self.decay_rate)


class DailyMLP:
    """A small feed-forward network whose batches are whole trading days, trained on the daily z-scored label."""

    def __init__(
        self,
        width: int,
        *,
        seed: int,
        hidden: tuple[int, ...] = (256, 64),
        dropout: float = 0.3,
        lr: float = 5e-4,
        weight_decay: float = 0.01,
        clip: float = 5.0,
        device: str | None = None,
    ) -> None:
        import torch

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.seed, self.lr, self.weight_decay, self.clip = seed, lr, weight_decay, clip
        torch.manual_seed(seed)
        layers: list[Any] = []
        for size in hidden:
            layers += [torch.nn.Linear(width, size), torch.nn.ReLU(), torch.nn.Dropout(dropout)]
            width = size
        self.net = torch.nn.Sequential(*layers, torch.nn.Linear(width, 1)).to(self.device)

    def fit(self, x: Any, y: Any, dates: Any, *, epochs: int, valid: Any = None, patience: int = 3) -> int:
        """Train for ``epochs`` passes over the days in random order and return the number of epochs kept.

        With ``valid`` (its own ``x, y, dates``) training stops after ``patience`` epochs without a better mean daily
        IC there, and the best epoch's weights are kept.
        """
        import numpy as np
        import torch

        from rquant.workflow.lgb_window import daily_ic

        x, y = self._tensor(x), self._tensor(y)
        starts = np.unique(np.asarray(dates), return_index=True)[1]
        stops = np.r_[starts[1:], len(y)]
        score = None
        if valid is not None:
            valid_x, evaluate = self._tensor(valid[0]), daily_ic(valid[2], valid[1])
            score = lambda: evaluate(self.predict(valid_x), None)[1]  # noqa: E731
        optimizer = self._optimizer(self.lr)
        order = np.random.default_rng(self.seed)
        best_epoch, best_score, best_state = 0, -np.inf, None
        for epoch in range(1, epochs + 1):
            for day in order.permutation(len(starts)):
                self._step(optimizer, x[starts[day] : stops[day]], y[starts[day] : stops[day]])
            if score is None:
                best_epoch = epoch
                continue
            current = score()
            if current > best_score:
                best_epoch, best_score, best_state = epoch, current, copy.deepcopy(self.net.state_dict())
            elif epoch - best_epoch >= patience:
                break
        if best_state is not None:
            self.net.load_state_dict(best_state)
        torch.manual_seed(self.seed)  # the dropout of later updates does not depend on how long training ran
        return best_epoch

    def online_copy(self, lr: float) -> DailyMLP:
        """A copy whose ``update`` steps use ``lr``; this model stays as it is."""
        model = copy.copy(self)
        model.net, model.lr = copy.deepcopy(self.net), lr
        return model

    def predict(self, x: Any) -> Any:
        import torch

        self.net.eval()
        x = self._tensor(x)
        with torch.no_grad():
            parts = [self.net(part.clamp(-self.clip, self.clip)).squeeze(-1) for part in x.split(200_000)]
        return torch.cat(parts).cpu().numpy()

    def update(self, x: Any, y: Any) -> None:
        # A fresh AdamW per step, as in the Jane Street solution: no momentum is carried from one day to the next.
        self._step(self._optimizer(self.lr), self._tensor(x), self._tensor(y))

    def _step(self, optimizer: Any, x: Any, y: Any) -> None:
        import torch

        self.net.train()
        optimizer.zero_grad()
        loss = torch.nn.functional.mse_loss(self.net(x.clamp(-self.clip, self.clip)).squeeze(-1), y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.net.parameters(), max_norm=1.0)
        optimizer.step()

    def _optimizer(self, lr: float) -> Any:
        import torch

        return torch.optim.AdamW(self.net.parameters(), lr=lr, weight_decay=self.weight_decay)

    def _tensor(self, values: Any) -> Any:
        import torch

        return torch.as_tensor(values, dtype=torch.float32, device=self.device)
