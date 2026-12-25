# RQuant2.0 PTrade probe for the 5-minute GRU, run in PTrade's research (Jupyter) module. READ-ONLY: it never
# places or queries orders. It answers: can PTrade give the day's 1-minute bars for every main-board stock, how
# long that takes, whether today's bars are there after the close, and how long a numpy GRU forward pass takes.
#
# How to run: PTrade -> research -> new notebook -> paste this whole file into one cell -> run, after 15:05
# Beijing time on a trading day (so the "today" check means something). It takes a few minutes. Copy every line
# starting with [RQ] and send it back.

import time

import numpy as np

OUT = []
FIELDS = ["open", "high", "low", "close", "volume", "money"]
CHUNK = 100


def say(key, value=""):
    try:
        text = str(value)
    except Exception as exc:
        text = "<unprintable %s>" % type(exc).__name__
    text = text.replace("\n", " | ")
    if len(text) > 700:
        text = text[:700] + "...(%d chars)" % len(text)
    line = "[RQ] %s=%s" % (key, text)
    OUT.append(line)
    print(line)


def attempt(key, fn):
    started = time.time()
    try:
        value = fn()
        say(key + ".seconds", "%.2f" % (time.time() - started))
        return value
    except Exception as exc:
        say(key + ".error", "%s: %s" % (type(exc).__name__, exc))
        return None


def rows(value):
    """Number of bars and first/last timestamps of one stock's result, whatever layout PTrade returns."""
    if value is None:
        return 0, None, None
    if hasattr(value, "index") and hasattr(value, "iloc"):
        return len(value), value.index[0] if len(value) else None, value.index[-1] if len(value) else None
    names = getattr(getattr(value, "dtype", None), "names", None) or ()
    stamp = "datetime" if "datetime" in names else (names[0] if names else None)
    if stamp is not None and len(value):
        return len(value), value[stamp][0], value[stamp][-1]
    return len(value), None, None


say("probe", "start " + time.strftime("%Y-%m-%d %H:%M:%S"))
say("lib.numpy", np.__version__)

# 1. Main-board codes and the last trading day --------------------------------------------------------------------
codes = attempt("ashares", lambda: get_Ashares())  # noqa: F821
codes = sorted(code for code in (codes or []) if (code.startswith("60") and code.endswith(".SS")) or
               (code[:3] in ("000", "001", "002", "003") and code.endswith(".SZ")))
say("main.count", len(codes))
days = attempt("trade_days", lambda: get_trade_days(count=5))  # noqa: F821
day = str(days[-1]).replace("-", "")[:8] if days is not None and len(days) else time.strftime("%Y%m%d")
dash = "%s-%s-%s" % (day[:4], day[4:6], day[6:])
say("day", "%s (today %s)" % (day, time.strftime("%Y%m%d")))

# 2. One stock, three ways of asking for one day's 1-minute bars --------------------------------------------------
probe = "600570.SS" if "600570.SS" in codes else codes[0]
ways = {
    "dates": lambda: get_price(probe, start_date=day, end_date=day, frequency="1m", fields=FIELDS, fq=None),  # noqa: F821
    "minutes": lambda: get_price(probe, start_date=dash + " 09:30", end_date=dash + " 15:00",  # noqa: F821
                                 frequency="1m", fields=FIELDS, fq=None),
    "count": lambda: get_price(probe, end_date=dash + " 15:00", count=241, frequency="1m",  # noqa: F821
                               fields=FIELDS, fq=None),
}
for name, fn in ways.items():
    one = attempt("one_%s" % name, fn)
    if one is not None:
        n, first, last = rows(one)
        say("one_%s.bars" % name, "%d bars, %s .. %s" % (n, first, last))
        say("one_%s.head" % name, one.head(2) if hasattr(one, "head") else one[:2])
        say("one_%s.tail" % name, one.tail(2) if hasattr(one, "tail") else one[-2:])
daily = attempt("one_daily", lambda: get_price(probe, start_date=day, end_date=day, frequency="1d",  # noqa: F821
                                               fields=["close", "volume", "money"], fq=None))
say("one_daily.value", daily)
five = attempt("one_5m", lambda: get_price(probe, start_date=day, end_date=day, frequency="5m",  # noqa: F821
                                           fields=FIELDS, fq=None))
if five is not None:
    n, first, last = rows(five)
    say("one_5m.bars", "%d bars, %s .. %s" % (n, first, last))

# 3. All main-board stocks, in chunks of 100 (dict layout is said to be faster) ----------------------------------
started, got, counts = time.time(), 0, {}
for position in range(0, len(codes), CHUNK):
    part = codes[position:position + CHUNK]
    value = attempt("chunk_%04d" % position if position < 3 * CHUNK else "chunk", lambda part=part: get_price(  # noqa: F821
        part, start_date=day, end_date=day, frequency="1m", fields=FIELDS, fq=None, is_dict=True))
    if value is None:
        continue
    if position == 0:
        first_code = next(iter(value))
        sample = value[first_code]
        say("chunk.layout", "%s %s -> %s" % (type(value).__name__, first_code, getattr(sample, "dtype", type(sample))))
    for code in value:
        n = rows(value[code])[0]
        counts[n] = counts.get(n, 0) + 1
        got += n > 0
    if time.time() - started > 900:
        say("chunk.stopped", "after 15 minutes at %d of %d stocks" % (position + CHUNK, len(codes)))
        break
say("all.seconds", "%.1f" % (time.time() - started))
say("all.stocks_with_bars", "%d of %d" % (got, len(codes)))
say("all.bars_per_stock", sorted(counts.items(), key=lambda item: -item[1])[:8])
whole = attempt("one_call_all", lambda: get_price(codes, start_date=day, end_date=day, frequency="1m",  # noqa: F821
                                                  fields=FIELDS, fq=None, is_dict=True))
if whole is not None:
    say("one_call_all.stocks", len(whole))

# 4. numpy GRU forward pass at the live size: 3000 stocks x 48 bars x 9 features, hidden 500, dense 500-300-1 -----
rng = np.random.default_rng(0)
n, steps, width, hidden = 3000, 48, 9, 500
x = rng.standard_normal((n, steps, width)).astype(np.float32)
w_in = (rng.standard_normal((width, 3 * hidden)) * 0.05).astype(np.float32)
w_h = (rng.standard_normal((hidden, 3 * hidden)) * 0.05).astype(np.float32)
bias = np.zeros(3 * hidden, dtype=np.float32)
dense = [(rng.standard_normal(shape) * 0.05).astype(np.float32) for shape in ((hidden, 500), (500, 300), (300, 1))]


def sigmoid(value):
    return 1.0 / (1.0 + np.exp(-value))


def gru_seed():
    state = np.zeros((n, hidden), dtype=np.float32)
    for step in range(steps):
        gi = x[:, step] @ w_in + bias
        gh = state @ w_h
        reset = sigmoid(gi[:, :hidden] + gh[:, :hidden])
        update = sigmoid(gi[:, hidden:2 * hidden] + gh[:, hidden:2 * hidden])
        new = np.tanh(gi[:, 2 * hidden:] + reset * gh[:, 2 * hidden:])
        state = (1 - update) * new + update * state
    out = state
    for layer in dense[:-1]:
        out = np.maximum(out @ layer, 0)
    return out @ dense[-1]


attempt("gru_one_seed", gru_seed)
blob = np.concatenate([w_in.ravel(), w_h.ravel()] + [layer.ravel() for layer in dense]).astype(np.float16)
say("gru_weights_one_seed_mb_float16", "%.1f" % (blob.nbytes / 1e6))
try:
    import base64
    import zlib
    text = base64.b64encode(zlib.compress(blob.tobytes(), 6)).decode("ascii")
    say("gru_weights_one_seed_mb_text", "%.1f" % (len(text) / 1e6))
    attempt("gru_weights_decode", lambda: np.frombuffer(zlib.decompress(base64.b64decode(text)), dtype=np.float16))
except Exception as exc:
    say("gru_weights_encode.error", "%s: %s" % (type(exc).__name__, exc))

say("probe", "done " + time.strftime("%Y-%m-%d %H:%M:%S"))
