# The paper_alpha factors (docs/factor-sets.md) for PTrade: the 34 columns of rquant.factors.libraries.paper_alpha on
# one day, from PTrade's daily bars, price limits and 1-minute bars, and the scores of the jq240 + paper_alpha LightGBM
# seeds (PAPER_MODEL). The minute statistics, the peers and the correlation are the research functions themselves
# (rquant.data.paper_minutes and paper_panels, bundled above by trading/ptrade/build_microcap_paper.py); the columns
# are numpy versions checked against the library's reference by tests/test_ptrade_paper.py.
#
# 20 of the columns need the minute bars of the last PAPER_MINUTE_DAYS trading days of the whole main board. A day's
# statistics are kept in the plan cache, so only the first plan after a start fetches the past days.
PAPER_MINUTE_DAYS = 20
PAPER_KEEP_DAYS = 40  # days of statistics kept: a stock suspended inside the window then still finds 20 own days
PAPER_MIN_SHARE = 0.9  # share of the day's quoted stocks that must have the whole session's minute bars
PAPER_LIMIT_DAYS = 250  # trading days of price limits read: 120 own quotes also after a long suspension
PAPER_PEER_DAYS = 21
PAPER_DAILY = ("ret_pm", "rv", "jump_share")
PAPER_DAILY_MIN_TRADED = 20  # rquant.data.minutes.MIN_TRADED_MINUTES
PAPER_NAMES = (
    "code_nb_10", "code_nb_res_10", "peer_gap_1", "peer_gap_5", "peer_gap_21", "similar_ret_21", "up_close_20",
    "up_fail_20", "down_close_20", "up_hit_120", "limit_beta_120", "salience_20", "salience_chg_20", "ideal_amp_20",
    "apm_20", "signed_jump_20", "surge_vol_mean_20", "surge_vol_std_20", "surge_ret_mean_20", "surge_ret_std_20",
    "tide_full_20", "tide_strong_20", "tide_weak_std_20", "follow_mean_20", "follow_std_20", "goose_mean_20",
    "goose_std_20", "fog_20", "tree_20", "frost_20", "jump_mean_20", "jump_std_20", "amp_flip_20", "amp_cut_10",
)


# ------------------------------------------------------------------------------------------------ minute statistics
def paper_day_stats(minutes):
    """codes x (PAPER_MINUTE_NAMES + PAPER_DAILY) of one day's 1-minute bars {code: (minutes, open, high, low, close,
    volume, money)}; stocks without volume are left out. Every main-board stock must be in ``minutes``: lone_goose
    compares each with all the others."""
    codes = sorted(minutes)
    sizes = [len(minutes[code][0]) for code in codes]
    row = np.repeat(np.arange(len(codes)), sizes)
    clock = np.concatenate([np.asarray(minutes[code][0], dtype=np.int64) for code in codes])
    order = np.lexsort((clock, row))
    fields = {}
    for position, name in enumerate(("open", "high", "low", "close", "vol", "amount"), 1):
        values = np.concatenate([np.asarray(minutes[code][position], dtype=np.float64) for code in codes])
        fields[name] = values[order]
    grids = _day_grids(np, len(codes), row[order], gru_slots(clock[order]), fields)  # noqa: F821
    present = grids["vol"].sum(axis=1) > 0
    grids = dict((name, grid[present]) for name, grid in grids.items())
    stats = dict(_day_stats(np, grids))  # noqa: F821
    stats.update(paper_daily_stats(grids))
    index = [code for code, kept in zip(codes, present) if kept]
    return pd.DataFrame(stats, index=index, columns=list(PAPER_MINUTE_NAMES) + list(PAPER_DAILY))  # noqa: F821


def paper_daily_stats(grids):
    """ret_pm, rv and jump_share as rquant.data.minutes.minute_daily_stats computes them."""
    with np.errstate(divide="ignore", invalid="ignore"):
        price = np.log(grids["close"])
        r = np.diff(price, axis=1)
        variance = (r * r).sum(axis=1)
        bipower = np.pi / 2.0 * (np.abs(r[:, 1:]) * np.abs(r[:, :-1])).sum(axis=1)
        jump = np.where(variance > 0, np.maximum(variance - bipower, 0.0) / variance, np.nan)
    enough = (grids["vol"][:, 1:] > 0).sum(axis=1) >= PAPER_DAILY_MIN_TRADED
    return {"ret_pm": price[:, -1] - price[:, 120], "rv": np.sqrt(variance), "jump_share": np.where(enough, jump, np.nan)}


def paper_stats(inputs, date, minutes, cache, log=print):
    """{day: paper_day_stats} of the last PAPER_MINUTE_DAYS trading days, plus older ones still kept in ``cache``.

    ``minutes`` holds the bars of ``date``; past days that ``cache`` lacks are fetched, newest first. Each finished day
    is kept at once, so a plan that fails half way goes on from there."""
    store = cache.setdefault(("paper_stats",), {})
    rows = inputs["close"].index
    rows = rows[rows <= date]
    began, asked = time.time(), 0
    for day in rows[-PAPER_MINUTE_DAYS:][::-1]:
        if day in store:
            continue
        quoted = inputs["close"].loc[day]
        codes = sorted(quoted.index[quoted.notna().values])
        bars = minutes
        if day != date:
            bars = fetch_session_minutes(codes, day.strftime("%Y%m%d"), log)  # noqa: F821
            asked += 1
        bars = dict((code, bars[code]) for code in codes if code in bars)
        finished = gru_finished(bars, codes)  # noqa: F821
        if not codes or finished < PAPER_MIN_SHARE * len(codes):
            raise ValueError("whole-session minute bars of %s for %d of %d quoted stocks only" % (
                day.strftime("%Y%m%d"), finished, len(codes)))
        store[day] = paper_day_stats(bars)
    for day in sorted(store)[:-PAPER_KEEP_DAYS]:
        del store[day]
    log("paper.stats", "%d days, %d fetched, %.0fs" % (len(store), asked, time.time() - began))
    return dict((day, frame) for day, frame in store.items() if day <= date)


# --------------------------------------------------------------------------------------------------- daily panels
def paper_limits(codes, dates, end, calendar):
    """(upper, lower) price limits on ``dates`` from PTrade's daily bars."""
    up, down = {}, {}
    for code, index, bars in _bars(codes, ["high_limit", "low_limit"], dates[0].strftime("%Y%m%d"), end,  # noqa: F821
                                   calendar):
        up[code] = pd.Series(np.asarray(bars["high_limit"], dtype=float), index=index)
        down[code] = pd.Series(np.asarray(bars["low_limit"], dtype=float), index=index)
    return tuple(pd.DataFrame(values).reindex(index=dates, columns=codes) for values in (up, down))


def paper_limit_flags(inputs, up, down):
    """rquant.data.paper_panels.limit_panels from the raw prices (canonical over factor) and the limits."""
    dates, codes = up.index, up.columns
    factor = inputs["quotes"]["factor"].reindex(index=dates, columns=codes)
    high = (inputs["high"].reindex(index=dates, columns=codes) / factor).to_numpy(dtype=float).round(2)
    low = (inputs["low"].reindex(index=dates, columns=codes) / factor).to_numpy(dtype=float).round(2)
    close = inputs["basic_close"].reindex(index=dates, columns=codes).to_numpy(dtype=float).round(2)
    upper = up.where(up > 0).to_numpy(dtype=float).round(2)
    lower = down.where(down > 0).to_numpy(dtype=float).round(2)
    known = np.isfinite(close) & np.isfinite(upper) & np.isfinite(lower)
    with np.errstate(invalid="ignore"):
        flags = {
            "pp_up_close": close >= upper,
            "pp_up_fail": (high >= upper) & (close < upper),
            "pp_up_hit": high >= upper,
            "pp_down_close": close <= lower,
            "pp_any_hit": (high >= upper) | (low <= lower),
        }
    return dict((name, pd.DataFrame(np.where(known, flag, np.nan), index=dates, columns=codes))
                for name, flag in flags.items())


def paper_peers(returns):
    """peer_panels on the last PAPER_PEER_DAYS rows, from the shortest history that gives the same peers."""
    months = returns.index.to_period("M")
    first = int(np.flatnonzero(months == months[max(len(returns) - PAPER_PEER_DAYS, 0)])[0])
    return peer_panels(returns.iloc[max(first - PEER_WINDOW, 0):])  # noqa: F821


def paper_frost(panel):
    """Mean absolute correlation of the last PAPER_MINUTE_DAYS rows with every other stock complete there."""
    values = panel.to_numpy(dtype=float)[-PAPER_MINUTE_DAYS:]
    out = np.full(values.shape[1], np.nan)
    complete = np.isfinite(values).all(axis=0)
    if len(values) == PAPER_MINUTE_DAYS and complete.sum() > 1:
        out[complete] = mean_abs_correlation(np, values[:, complete].T)  # noqa: F821
    return out


def paper_book_equity(inputs, date):
    """Latest reported equity of the parent's shareholders on ``date`` (Tushare's pb is market value over it)."""
    codes = inputs["close"].columns
    grid = QuarterGrid(prepare_fundamentals(inputs["fundamentals"]), pd.DatetimeIndex([date]), pd.Index(codes))  # noqa: F821
    return grid.panel(grid.value("total_hldr_eqy_exc_min_int")).iloc[-1]


def paper_inputs(inputs, date, stats, up, down):
    """The input dict of paper_columns: the library's inputs through ``date``."""
    close = inputs["close"].loc[:date]
    dates, codes = close.index, close.columns
    out = dict((name, inputs[name].loc[:date]) for name in ("open", "high", "low", "close", "cap", "universe"))
    shift = [10000000.0 if code.endswith(".SZ") else 0.0 for code in codes]
    number = [float(code[:6]) + extra for code, extra in zip(codes, shift)]
    out["pp_code"] = pd.DataFrame([number], index=dates[-1:], columns=codes)
    out["pp_price"] = inputs["basic_close"].loc[:date]
    out["basic_pb"] = pd.DataFrame([(inputs["cap"].loc[date] / paper_book_equity(inputs, date)).values],
                                   index=dates[-1:], columns=codes)
    for name, panel in paper_limit_flags(inputs, up.loc[:date], down.loc[:date]).items():
        out[name] = panel.reindex(dates)
    returns = close / close.ffill().shift(1) - 1.0
    for name, panel in zip(("pp_peer_ret", "pp_peer_beta"), paper_peers(returns)):
        out[name] = panel.reindex(dates)
    days = sorted(stats)
    for name in list(PAPER_MINUTE_NAMES) + list(PAPER_DAILY):  # noqa: F821
        panel = pd.DataFrame(dict((day, stats[day][name]) for day in days)).T.reindex(index=dates, columns=codes)
        out[("mf_" if name in PAPER_DAILY else "pm_") + name] = panel
    out["pm_frost"] = pd.DataFrame([paper_frost(out["pm_reg_t0"])], index=dates[-1:], columns=codes)
    return out


# -------------------------------------------------------------------------------------------------------- columns
def _paper_last(values, present, window):
    """The last ``window`` rows of each stock where ``present`` holds: arrays window x stocks, oldest first, and
    whether the stock has that many and one of them is the last row."""
    rows = np.arange(len(present))[:, None]
    order = np.argsort(np.where(present, rows, -1), axis=0, kind="stable")[-window:]
    full = (present.sum(axis=0) >= window) & present[-1]
    return [np.take_along_axis(value, order, axis=0) for value in values], full


def _paper_market(values, member):
    """Each row's mean over the members with a value, as a rows x 1 array."""
    use = member & np.isfinite(values)
    count = use.sum(axis=1)
    total = np.where(use, values, 0.0).sum(axis=1)
    return np.where(count > 0, total / np.maximum(count, 1), np.nan)[:, None]


def _paper_residual(y, x, member):
    """Residual of ``y`` on ``x`` and a constant, fitted on the members."""
    use = member & np.isfinite(y) & np.isfinite(x)
    if use.sum() <= 2:
        return np.full(len(y), np.nan)
    dx, dy = x - x[use].mean(), y - y[use].mean()
    spread = (dx[use] ** 2).sum()
    return dy - (dx[use] * dy[use]).sum() / spread * dx if spread > 0 else np.full(len(y), np.nan)


def _paper_mean(values, window=20):
    block = values[-window:]
    count = np.isfinite(block).sum(axis=0)
    total = np.where(np.isfinite(block), block, 0.0).sum(axis=0)
    return np.where(count >= window // 2, total / np.maximum(count, 1), np.nan)


def _paper_std(values, window=20):
    block = values[-window:]
    present = np.isfinite(block)
    count = present.sum(axis=0)
    mean = np.where(present, block, 0.0).sum(axis=0) / np.maximum(count, 1)
    squares = np.where(present, (block - mean) ** 2, 0.0).sum(axis=0)
    return np.where(count >= window // 2, np.sqrt(squares / np.maximum(count - 1, 1)), np.nan)


def _paper_neighbours(value, weight, code, side=5):
    """Weighted mean of ``value`` over the ``side`` nearest codes on either side, of the same exchange."""
    out = np.full(len(value), np.nan)
    usable = np.isfinite(value) & np.isfinite(weight)
    for exchange in (code < 1e7, code >= 1e7):
        order = np.flatnonzero(exchange)
        order = order[np.argsort(code[order], kind="stable")]
        kept = order[usable[order]]
        before = np.searchsorted(code[kept], code[order], side="left")
        after = np.searchsorted(code[kept], code[order], side="right")
        for position, stock in enumerate(order):
            chosen = np.r_[kept[max(before[position] - side, 0):before[position]], kept[after[position]:after[position] + side]]
            if len(chosen) >= side and weight[chosen].sum() > 0:
                out[stock] = (value[chosen] * weight[chosen]).sum() / weight[chosen].sum()
    return out


def _paper_similar(value, weight, traits, member, count=50):
    """Weighted mean of ``value`` over the ``count`` members nearest in the standardised ``traits``."""
    z = []
    for trait in traits:
        use = member & np.isfinite(trait)
        z.append((trait - trait[use].mean()) / trait[use].std(ddof=1))
    z = np.column_stack(z)
    own = np.isfinite(z).all(axis=1)
    candidates = np.flatnonzero(own & member & np.isfinite(value) & np.isfinite(weight))
    out = np.full(len(value), np.nan)
    for stock in np.flatnonzero(own):
        others = candidates[candidates != stock]
        if len(others) < count:
            continue
        distance = ((z[others] - z[stock]) ** 2).sum(axis=1)
        near = others[np.argpartition(distance, count - 1)[:count]]
        if weight[near].sum() > 0:
            out[stock] = (value[near] * weight[near]).sum() / weight[near].sum()
    return out


def _paper_peer_gap(own, peer, beta, days):
    block = own[-days:]
    quoted = np.isfinite(block)
    gap = beta * peer[-days:].sum(axis=0) - np.where(quoted, block, 0.0).sum(axis=0)
    return np.where(quoted.sum(axis=0) >= max(1, round(0.6 * days)), gap, np.nan)


def _paper_salience(daily, market, theta=0.1, delta=0.7):
    """Salience-weighted minus plain mean return of each stock's last 20 returns through the last row."""
    (r, m), full = _paper_last([daily, np.broadcast_to(market, daily.shape)],
                               np.isfinite(daily) & np.isfinite(market), 20)
    salience = np.abs(r - m) / (np.abs(r) + np.abs(m) + theta)
    above = (salience[None] > salience[:, None]).sum(axis=1)
    equal = (salience[None] == salience[:, None]).sum(axis=1)
    weight = delta ** (above + (equal + 1) / 2.0)
    return np.where(full, (weight * r).sum(axis=0) / weight.sum(axis=0) - r.mean(axis=0), np.nan)


def _paper_limit_beta(daily, market, crowd, window=120):
    """|b2| of return = a + b1 market + b2 crowd over each stock's last ``window`` complete rows."""
    wide = [daily, np.broadcast_to(market, daily.shape), np.broadcast_to(crowd, daily.shape)]
    present = np.isfinite(wide[0]) & np.isfinite(wide[1]) & np.isfinite(wide[2])
    (y, m, s), full = _paper_last(wide, present, window)
    if not full.any():
        return np.full(daily.shape[1], np.nan)
    a, b, c = (value - value.mean(axis=0) for value in (y, m, s))
    s11, s22, s12 = (b * b).sum(axis=0), (c * c).sum(axis=0), (b * c).sum(axis=0)
    s01, s02 = (a * b).sum(axis=0), (a * c).sum(axis=0)
    determinant = s11 * s22 - s12 * s12
    solvable = full & (determinant > 1e-12 * s11 * s22)
    return np.where(solvable, np.abs((s11 * s02 - s12 * s01) / np.where(solvable, determinant, 1.0)), np.nan)


def _paper_ideal_amplitude(close, amplitude, days=5):
    (price, spread), full = _paper_last([close, amplitude], np.isfinite(close) & np.isfinite(amplitude), 20)
    order = np.argsort(price, axis=0, kind="stable")
    ranked = np.take_along_axis(spread, order, axis=0)
    return np.where(full, ranked[-days:].mean(axis=0) - ranked[:days].mean(axis=0), np.nan)


def _paper_apm(overnight, afternoon, m_night, m_noon):
    """t-statistic of the overnight minus afternoon residuals against the market, last 20 complete rows."""
    wide = [overnight, afternoon, np.broadcast_to(m_night, overnight.shape), np.broadcast_to(m_noon, overnight.shape)]
    present = np.logical_and.reduce([np.isfinite(value) for value in wide])
    (a, b, x, y), full = _paper_last(wide, present, 20)
    if not full.any():
        return np.full(overnight.shape[1], np.nan)
    own, market = (a + b).mean(axis=0) / 2.0, (x + y).mean(axis=0) / 2.0
    xx = ((x - market) ** 2 + (y - market) ** 2).sum(axis=0)
    xy = ((x - market) * (a - own) + (y - market) * (b - own)).sum(axis=0)
    gap = (a - b) - xy / xx * (x - y)
    spread = gap.std(axis=0, ddof=1)
    return np.where(full & (spread > 0), gap.mean(axis=0) / (spread / np.sqrt(20.0)), np.nan)


def paper_columns(inputs):
    """codes x PAPER_NAMES on the last row of ``inputs`` (the library's inputs; only the last rows are read)."""
    codes = inputs["close"].columns
    rows = min(len(inputs["close"]), 260)
    panel = dict((name, value.iloc[-rows:].to_numpy(dtype=float)) for name, value in inputs.items())
    open_, high, low, close, cap = (panel[name] for name in ("open", "high", "low", "close", "cap"))
    trading, member = np.isfinite(close), panel["universe"] > 0
    today, inside = trading[-1], member[-1]
    known = pd.DataFrame(close).ffill().to_numpy()
    previous = np.vstack([np.full((1, close.shape[1]), np.nan), known[:-1]])

    def over(days):
        return close[-1] / known[-1 - days] - 1.0 if rows > days else np.full(len(codes), np.nan)

    def quoted(name):
        return np.where(trading, panel[name], np.nan)

    def flipped(value, by):
        signed = np.where(by < _paper_market(by, member), -value, value)
        return np.where(np.isfinite(by) & trading, signed, np.nan)

    def share(name, window):
        (block,), full = _paper_last([panel[name]], trading, window)
        return np.where(full, block.mean(axis=0) if len(block) else np.nan, np.nan)

    with np.errstate(divide="ignore", invalid="ignore"):
        daily = close / previous - 1.0
        market = _paper_market(daily, member)
        crowd = _paper_market(panel["pp_any_hit"], member)
        own_10 = over(10)
        neighbours = np.where(today, _paper_neighbours(own_10, cap[-1], panel["pp_code"][-1]), np.nan)
        logs, peer, beta = np.log1p(daily), panel["pp_peer_ret"], panel["pp_peer_beta"][-1]
        amplitude = high / low - 1.0
        salience = _paper_salience(daily, market)
        overnight, afternoon = np.log(open_ / previous), quoted("mf_ret_pm")
        apm = _paper_apm(overnight, afternoon, _paper_market(overnight, member), _paper_market(afternoon, member))
        jump_size = np.sign(close / open_ - 1.0) * np.sqrt(panel["mf_jump_share"]) * panel["mf_rv"]
        surge_vol, surge_ret = (np.abs(value - _paper_market(value, member))
                                for value in (quoted("pm_surge_vol"), quoted("pm_surge_ret")))
        jump, follow, goose = quoted("pm_jump_degree"), quoted("pm_follow"), quoted("pm_lone_goose")
        price, size, pb = panel["pp_price"][-1], cap[-1], panel["basic_pb"][-1]
        traits = [np.log(np.where(price > 0, price, np.nan)), np.log(np.where(size > 0, size, np.nan)),
                  1.0 / np.where(pb > 0, pb, np.nan)]
        out = {
            "code_nb_10": neighbours,
            "code_nb_res_10": _paper_residual(neighbours, own_10, inside),
            "peer_gap_1": _paper_peer_gap(logs, peer, beta, 1),
            "peer_gap_5": _paper_peer_gap(logs, peer, beta, 5),
            "peer_gap_21": _paper_peer_gap(logs, peer, beta, 21),
            "similar_ret_21": _paper_similar(over(21), size, traits, inside),
            "up_close_20": share("pp_up_close", 20),
            "up_fail_20": share("pp_up_fail", 20),
            "down_close_20": share("pp_down_close", 20),
            "up_hit_120": share("pp_up_hit", 120),
            "limit_beta_120": _paper_limit_beta(daily, market, crowd),
            "salience_20": salience,
            "salience_chg_20": salience - _paper_salience(daily[:-20], market[:-20]),
            "ideal_amp_20": _paper_ideal_amplitude(close, amplitude),
            "apm_20": _paper_residual(apm, over(20), inside),
            "signed_jump_20": _paper_mean(np.where(trading, jump_size, np.nan)),
            "surge_vol_mean_20": _paper_mean(surge_vol),
            "surge_vol_std_20": _paper_std(surge_vol),
            "surge_ret_mean_20": _paper_mean(surge_ret),
            "surge_ret_std_20": _paper_std(surge_ret),
            "tide_full_20": _paper_mean(quoted("pm_tide_full")),
            "tide_strong_20": _paper_mean(quoted("pm_tide_strong")),
            "tide_weak_std_20": _paper_std(quoted("pm_tide_weak")),
            "follow_mean_20": _paper_mean(follow),
            "follow_std_20": _paper_std(follow),
            "goose_mean_20": _paper_mean(goose),
            "goose_std_20": _paper_std(goose),
            "fog_20": _paper_mean(quoted("pm_fog_std")),
            "tree_20": _paper_mean(flipped(np.abs(quoted("pm_reg_t0")), quoted("pm_reg_f"))),
            "frost_20": panel["pm_frost"][-1],
            "jump_mean_20": _paper_mean(jump),
            "jump_std_20": _paper_std(jump),
            "amp_flip_20": _paper_mean(flipped(amplitude, jump)),
            "amp_cut_10": _paper_mean(quoted("pm_amp_cut"), 10),
        }
    values = np.column_stack([out[name] for name in PAPER_NAMES])
    values = np.where(np.isfinite(values) & today[:, None], values, np.nan)
    return pd.DataFrame(values, index=codes, columns=list(PAPER_NAMES))


# --------------------------------------------------------------------------------------------------------- scores
def paper_factors(inputs, date, minutes, cache, log=print):
    """codes x PAPER_NAMES on ``date``; ``minutes``: that day's 1-minute bars of the quoted main-board stocks."""
    began = time.time()
    stats = paper_stats(inputs, date, minutes, cache, log)
    dates = inputs["close"].index
    dates = dates[dates <= date][-PAPER_LIMIT_DAYS:]
    up, down = paper_limits(list(inputs["close"].columns), dates, date.strftime("%Y%m%d"), inputs["calendar"])
    columns = paper_columns(paper_inputs(inputs, date, stats, up, down))
    member = inputs["universe"].loc[date].astype(bool)
    present = columns.loc[member.index[member.values]].notna().mean()
    log("paper.columns", "%.0fs, least present: %s" % (time.time() - began, ",".join(
        "%s %.2f" % (name, present[name]) for name in present.sort_values().index[:3])))
    return columns


def paper_model_scores(model, inputs, date, columns):
    """The mean daily z-score of PAPER_MODEL's seeds over the universe (scripts/analysis/blend_runs.py)."""
    member = inputs["universe"].loc[date]
    codes = sorted(code for code, inside in zip(member.index, member.values) if inside)
    calculator = JQFactors(inputs)  # noqa: F821
    source = dict(("jq_%03d" % ordinal, name) for ordinal, name in enumerate(JQ240_NAMES, 1))  # noqa: F821
    paper = dict(("ppr_%03d" % ordinal, name) for ordinal, name in enumerate(PAPER_NAMES, 1))
    matrix = []
    for name in model["features"]:
        if name in paper:
            matrix.append(columns[paper[name]].reindex(codes).to_numpy(dtype=float))
        else:
            matrix.append(calculator.calculate(source[name]).loc[date].reindex(codes).to_numpy(dtype=float))
    return pd.Series(paper_seed_mean(model, np.column_stack(matrix)), index=codes)


def paper_seed_mean(model, matrix):
    """The mean z-score over the rows of ``matrix`` (stocks x model["features"]) of the seeds' scores."""
    total = np.zeros(len(matrix))
    for seed in model["seeds"]:
        prepared = prepare_model(dict(features=model["features"], mean=model["mean"], std=model["std"],  # noqa: F821
                                      trees=seed["trees"]))
        score = predict(prepared, normalise(matrix, prepared))  # noqa: F821
        spread = score.std(ddof=1)
        total += (score - score.mean()) / spread if spread > 0 else 0.0
    return total / len(model["seeds"])
