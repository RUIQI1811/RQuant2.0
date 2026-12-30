# The 5-minute GRU for PTrade (docs/minute-gru.md): the day's 1-minute bars of every universe member become 48
# five-minute bars and the model's features exactly as rquant.workflow.minute_gru builds them (five_minute_bars,
# prior_mean, day_features), then a numpy forward pass of each exported seed (GRU_MODEL, from
# trading/ptrade/export_gru.py) and the seeds' mean. The blend with jq240 is the mean of the two scores' daily
# percentile ranks over the stocks both score (scripts/analysis/minute_gru.py "blend"), before the micro-cap pool.
GRU_BARS = 48
GRU_MINUTES_PER_BAR = 5
GRU_ACTIVITY_DAYS = 20
GRU_FIELDS = ["open", "high", "low", "close", "volume", "money"]
GRU_LAST_MINUTE = 15 * 60  # the end of a finished session's last bar (gru_end_labels)
GRU_CHUNK = 100  # stocks per get_price call for the minute bars
GRU_DAY_COUNT = 241  # 1-minute bars asked from get_history for the current day (other days' bars are dropped)
GRU_ROWS = 1024  # stocks per numpy forward block


def gru_array(item):
    """A float32 array from GRU_MODEL's [shape, base64 of zlib-compressed float16 bytes], also as the builder's
    packed() rewrites it: "_0" for "+", "_1" for "/", and a third entry when the two bytes of the numbers are split."""
    import base64
    import zlib

    data = zlib.decompress(base64.b64decode(item[1].replace("_0", "+").replace("_1", "/")))
    if len(item) > 2:
        data = np.frombuffer(data, dtype=np.uint8).reshape(2, -1).T.tobytes()
    return np.frombuffer(data, dtype=np.float16).astype(np.float32).reshape(item[0])


def gru_models(model):
    """GRU_MODEL decoded: {"mean", "std", "seeds": [{name: float32 array}]} (cached on the model dict)."""
    if "_decoded" not in model:
        seeds = [dict((name, gru_array(item)) for name, item in seed["params"].items()) for seed in model["seeds"]]
        model["_decoded"] = {"mean": np.asarray(model["mean"], dtype=np.float32),
                             "std": np.asarray(model["std"], dtype=np.float32), "seeds": seeds}
    return model["_decoded"]


def gru_slots(minutes):
    """Slot 0-240 of bar end times given as minutes of the day (rquant.data.minutes.minute_slots)."""
    minutes = np.asarray(minutes, dtype=np.int64)
    morning_open, morning_close = 9 * 60 + 30, 11 * 60 + 30
    afternoon_open, close = 13 * 60, 15 * 60
    slots = np.where(minutes <= morning_open, 0, minutes - morning_open)
    lunch = (minutes > morning_close) & (minutes <= afternoon_open)
    slots = np.where(lunch & (minutes <= (morning_close + afternoon_open) // 2), 120, slots)
    slots = np.where(lunch & (minutes > (morning_close + afternoon_open) // 2), 121, slots)
    afternoon = minutes > afternoon_open
    return np.where(afternoon, np.minimum(minutes - afternoon_open, close - afternoon_open) + 120, slots)


def gru_stamp(value):
    """(YYYYMMDD, minute of the day) of a PTrade minute-bar time: an int like 20261218093100, a string like
    "2026-12-18 09:31:00" or a numpy datetime64."""
    digits = "".join(ch for ch in str(value) if ch.isdigit())
    return digits[:8], int(digits[8:10]) * 60 + int(digits[10:12])


def gru_stock_bars(minute, opens, highs, lows, closes, volumes, amounts, pre_close):
    """(GRU_BARS, 6) float32 channels of one stock-day (minute_gru.BAR_CHANNELS), or None without a previous close
    or volume. Rows are the day's 1-minute bars in time order; ``minute`` holds their minutes of the day."""
    if not pre_close > 0:
        return None
    minute = np.asarray(minute, dtype=np.int64)
    closes = np.asarray(closes, dtype=float)
    keep = np.isfinite(closes)
    if not keep.any():
        return None
    order = np.argsort(minute[keep], kind="mergesort")
    pick = np.flatnonzero(keep)[order]
    bar = np.maximum(gru_slots(minute[pick]) - 1, 0) // GRU_MINUTES_PER_BAR
    o, h, l = (np.asarray(values, dtype=float)[pick] for values in (opens, highs, lows))
    c = closes[pick]
    v, a = (np.nan_to_num(np.asarray(values, dtype=float)[pick]) for values in (volumes, amounts))
    starts = np.flatnonzero(np.r_[True, bar[1:] != bar[:-1]])
    ends = np.r_[starts[1:], len(bar)] - 1
    index = bar[starts]
    full = dict((name, np.full(GRU_BARS, np.nan)) for name in ("open", "high", "low", "close"))
    full["open"][index] = o[starts]
    full["high"][index] = np.fmax.reduceat(h, starts)
    full["low"][index] = np.fmin.reduceat(l, starts)
    full["close"][index] = c[ends]
    vol, amount = np.zeros(GRU_BARS), np.zeros(GRU_BARS)
    vol[index] = np.add.reduceat(v, starts)
    amount[index] = np.add.reduceat(a, starts)
    total = vol.sum()
    printed = np.isfinite(full["close"])
    close = pd.Series(full["close"]).ffill().to_numpy()
    first_open = pd.Series(full["open"]).bfill().to_numpy()[0]
    close = np.where(np.isnan(close), first_open, close)
    if not (total > 0 and np.isfinite(close).all() and (close > 0).all()):
        return None
    with np.errstate(divide="ignore", invalid="ignore"):
        log_close = np.log(close)
        log_previous = np.log(pre_close)
        ret = np.diff(np.r_[log_previous, log_close])
        high = np.where(printed, full["high"], close)
        low = np.where(printed, full["low"], close)
        spread = np.where(printed & (low > 0), np.log(high / low), 0.0)
        traded = vol > 0
        vwap = np.where(traded, amount / np.where(traded, vol, 1.0), close)
        gap = np.where(traded & (vwap > 0), log_close - np.log(vwap), 0.0)
        channels = np.stack([ret, log_close - log_previous, spread, gap, vol / total, amount], axis=-1)
    return np.where(np.isfinite(channels), channels, 0.0).astype(np.float32)


def gru_prior_amount(amount, date, codes):
    """Each code's mean daily turnover (yuan) over its last GRU_ACTIVITY_DAYS traded days before ``date`` (at least
    half of them; NaN otherwise), as minute_gru.prior_mean on the bars with turnover."""
    before = amount.loc[amount.index < date]
    out = []
    for code in codes:
        values = before[code].to_numpy(dtype=float) if code in before.columns else np.zeros(0)
        values = values[np.isfinite(values) & (values > 0)][-GRU_ACTIVITY_DAYS:]
        out.append(values.mean() if len(values) >= max(1, GRU_ACTIVITY_DAYS // 2) else np.nan)
    return np.asarray(out, dtype=float)


def gru_features(bars, mean_amount):
    """minute_gru.day_features: (rows, GRU_BARS, 9) float32; the market channels are means over the rows given."""
    mean_amount = np.asarray(mean_amount, dtype=float)[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        activity = np.where(mean_amount > 0, np.log1p(bars[..., 5] * GRU_BARS / mean_amount), 0.0)
    rows = len(bars)
    out = [bars[..., 0], bars[..., 1], bars[..., 2], bars[..., 3], bars[..., 4],
           np.where(np.isfinite(activity), activity, 0.0),
           np.broadcast_to(np.arange(GRU_BARS) / (GRU_BARS - 1), (rows, GRU_BARS)),
           np.broadcast_to(bars[..., 0].mean(axis=0), (rows, GRU_BARS)),
           np.broadcast_to(bars[..., 4].mean(axis=0), (rows, GRU_BARS))]
    return np.stack(out, axis=-1).astype(np.float32)


def _sigmoid(value):
    return 1.0 / (1.0 + np.exp(-value))


class _no_limit(object):
    """A context manager that does nothing (contextlib's own is one more import for PTrade's check to refuse)."""

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False


def gru_products():
    """{name: (product of two matrices, context manager to run it in)}: the ways to multiply this Python offers."""
    ways = {"matmul": (np.matmul, _no_limit),
            "einsum": (lambda a, b: np.einsum("ij,jk->ik", a, b), _no_limit)}
    try:
        from scipy.linalg.blas import sgemm

        ways["sgemm"] = (lambda a, b: sgemm(1.0, b.T, a.T).T, _no_limit)
    except Exception:
        pass
    try:
        from sklearn.utils.fixes import threadpool_limits

        ways["matmul_1_thread"] = (np.matmul, lambda: threadpool_limits(limits=1))
    except Exception:
        pass
    return ways


def gru_fastest(rows, inner, columns, log=print):
    """The fastest of gru_products on matrices of the GRU's size, timed here once. PTrade's plain product took about
    6 seconds instead of 0.05 (2026-12-22: 2,621 seconds for three seeds)."""
    a, b = np.full((rows, inner), 0.5, dtype=np.float32), np.full((inner, columns), 0.5, dtype=np.float32)
    ways, times = gru_products(), {}
    for name, (product, limit) in ways.items():
        try:
            with limit():
                product(a[:8], b)  # the libraries' own start-up
                began = time.time()
                product(a, b)
                times[name] = time.time() - began
        except Exception as exc:
            log("gru.product_error", "%s: %s: %s" % (name, type(exc).__name__, exc))
    best = min(times, key=times.get)
    log("gru.products", "%s; using %s" % (
        ", ".join("%s %.0f ms" % (name, 1000 * times[name]) for name in sorted(times)), best))
    return ways[best]


def gru_forward(x, params, product=np.matmul):
    """One seed's scores of standardized inputs ``x`` (rows, GRU_BARS, features): torch.nn.GRU (gates r, z, n), the
    last hidden state, then the linear layers with ReLU between them (dropout is off when scoring)."""
    w_in, w_h = (np.ascontiguousarray(params["gru.weight_%s_l0" % name].T) for name in ("ih", "hh"))
    b_in, b_h = params["gru.bias_ih_l0"], params["gru.bias_hh_l0"]
    hidden = w_h.shape[0]
    layers = sorted(int(name.split(".")[1]) for name in params if name.startswith("head.") and name.endswith(".weight"))
    out = np.empty(len(x), dtype=np.float32)
    for first in range(0, len(x), GRU_ROWS):
        block = x[first:first + GRU_ROWS]
        state = np.zeros((len(block), hidden), dtype=np.float32)
        for step in range(block.shape[1]):
            gi = product(block[:, step], w_in) + b_in
            gh = product(state, w_h) + b_h
            reset = _sigmoid(gi[:, :hidden] + gh[:, :hidden])
            update = _sigmoid(gi[:, hidden:2 * hidden] + gh[:, hidden:2 * hidden])
            new = np.tanh(gi[:, 2 * hidden:] + reset * gh[:, 2 * hidden:])
            state = (1.0 - update) * new + update * state
        value = state
        for position, index in enumerate(layers):
            value = product(value, params["head.%d.weight" % index].T) + params["head.%d.bias" % index]
            if position < len(layers) - 1:
                value = np.maximum(value, 0.0)
        out[first:first + len(block)] = value[:, 0]
    return out


def gru_scores(model, features, clip=5.0, log=print):
    """The seeds' mean score of raw features: standardized with the training mean and std, clipped to +-clip."""
    decoded = gru_models(model)
    x = np.clip((features - decoded["mean"]) / decoded["std"], -clip, clip).astype(np.float32)
    hidden = decoded["seeds"][0]["gru.weight_hh_l0"].shape[1]
    product, limit = gru_fastest(min(len(x), GRU_ROWS), hidden, 3 * hidden, log)
    with limit():
        return np.mean([gru_forward(x, params, product) for params in decoded["seeds"]], axis=0)


def gru_minute_frames(data, day):
    """{code: (minutes, open, high, low, close, volume, money)} of ``day`` (YYYYMMDD) from get_price/get_history's
    is_dict result (structured arrays with "datetime") or DataFrames indexed by time."""
    out = {}
    for code, bars in (data or {}).items():
        if bars is None or len(bars) == 0:
            continue
        if hasattr(bars, "index") and hasattr(bars, "columns"):
            stamps = list(bars.index)
            fields = dict((name, bars[name].to_numpy(dtype=float)) for name in GRU_FIELDS)
        else:
            stamps = list(bars["datetime"])
            fields = dict((name, np.asarray(bars[name], dtype=float)) for name in GRU_FIELDS)
        parsed = [gru_stamp(stamp) for stamp in stamps]
        keep = np.asarray([stamp[0] == day for stamp in parsed], dtype=bool)
        if not keep.any():
            continue
        minutes = np.asarray([stamp[1] for stamp in parsed], dtype=np.int64)[keep]
        out[code] = (minutes,) + tuple(fields[name][keep] for name in GRU_FIELDS)
    return out


def gru_end_labels(minutes):
    """``minutes`` ({code: (minutes, ...)}) with every bar labelled by the minute it ends, as Tushare's are.

    A session's bars labelled by their start run 09:30-11:29 and 13:00-14:59, by their end 09:31-11:30 and
    13:01-15:00: only the first have one at 13:00, only the second one at 11:30."""
    at = lambda minute: sum(1 for bars in minutes.values() if (np.asarray(bars[0]) == minute).any())  # noqa: E731
    if at(13 * 60) <= at(11 * 60 + 30):
        return minutes
    return dict((code, (np.minimum(bars[0] + 1, GRU_LAST_MINUTE),) + tuple(bars[1:]))
                for code, bars in minutes.items())


def gru_label_counts(minutes):
    """How many stocks have a bar at each of the minutes that tell the two labellings apart."""
    marks = (570, 571, 689, 690, 780, 781, 899, 900)
    seen = [set(np.asarray(bars[0]).tolist()) for bars in minutes.values()]
    return " ".join("%02d%02d:%d" % (at // 60, at % 60, sum(1 for stock in seen if at in stock)) for at in marks)


def gru_fill_gaps(bars):
    """One stock's (minutes, open, high, low, close, volume, money) with the minutes get_history left empty (NaN) as
    get_price gives them: no volume, at the last close. Empty minutes before the first price are dropped."""
    minutes, prices, traded = np.asarray(bars[0]), np.array(bars[1:5], dtype=float), np.array(bars[5:], dtype=float)
    empty = ~np.isfinite(prices[3])
    if not empty.any():
        return bars
    last = np.maximum.accumulate(np.where(empty, -1, np.arange(len(minutes))))
    prices[:, empty] = prices[3, np.maximum(last, 0)][empty]
    traded[:, empty] = 0.0
    kept = last >= 0
    return (minutes[kept],) + tuple(prices[:, kept]) + tuple(traded[:, kept])


def fetch_session_minutes(codes, day, log=print, today=False):
    """The 1-minute bars of ``day`` (YYYYMMDD) for ``codes``, in chunks of GRU_CHUNK, labelled by the minute they end.

    get_price refuses the current day, also after the close ("start_date ..." errors on 2026-12-30), until PTrade's
    date moves on around 09:10 the next morning. ``today``: ``day`` is the current day, asked from get_history."""
    began, out = time.time(), {}
    for first in range(0, len(codes), GRU_CHUNK):
        chunk = codes[first:first + GRU_CHUNK]
        if today:
            data = get_history(GRU_DAY_COUNT, frequency="1m", field=GRU_FIELDS, security_list=chunk,  # noqa: F821
                               fq=None, include=True, is_dict=True)
            out.update((code, gru_fill_gaps(bars)) for code, bars in gru_minute_frames(data, day).items())
        else:
            data = get_price(chunk, start_date=day, end_date=day, frequency="1m", fields=GRU_FIELDS,  # noqa: F821
                             fq=None, is_dict=True)
            out.update(gru_minute_frames(data, day))
    log("gru.minutes", "%d of %d stocks with minute bars of %s in %.1fs" % (len(out), len(codes), day,
                                                                        time.time() - began))
    log("gru.minute_labels", gru_label_counts(out))
    return gru_end_labels(out)


def gru_finished(minutes, codes):
    """How many of ``codes`` have minute bars through the end of the session."""
    return sum(1 for code in codes if code in minutes and max(minutes[code][0]) >= GRU_LAST_MINUTE)


def gru_day_scores(model, inputs, date, minutes, log=print):
    """GRU scores of the universe members of ``date`` that have minute bars, a previous close and volume."""
    member = inputs["universe"].loc[date]
    codes = sorted(code for code, inside in zip(member.index, member.values) if inside)
    pre_close = inputs["quotes"]["raw_pre_close"].loc[date]
    kept, bars = [], []
    for code in codes:
        if code not in minutes:
            continue
        stock = gru_stock_bars(*minutes[code], pre_close=float(pre_close.get(code, np.nan)))
        if stock is not None:
            kept.append(code)
            bars.append(stock)
    if not kept:
        raise ValueError("no universe member has minute bars on %s" % date.strftime("%Y%m%d"))
    bars = np.stack(bars)
    features = gru_features(bars, gru_prior_amount(inputs["amount"], date, kept))
    began = time.time()
    scores = pd.Series(gru_scores(model, features, log=log), index=kept, dtype=float)
    log("gru.scored", "%d of %d universe members, %d seeds, %.1fs" % (len(kept), len(codes), len(model["seeds"]),
                                                                    time.time() - began))
    return scores


def gru_blend(gru, jq):
    """The mean of the two scores' percentile ranks over the stocks both score."""
    common = gru.index.intersection(jq.index)
    frame = pd.DataFrame({"gru": gru.reindex(common), "jq": jq.reindex(common)}).dropna()
    return frame.rank(pct=True).mean(axis=1)
