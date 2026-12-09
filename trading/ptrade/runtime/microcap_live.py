# Micro-cap pool + model live strategy: the main-board blend strategy above (main_live.py), whose scores are kept
# only for the day's MICROCAP_POOL smallest tradable stocks, as RQuant backtested it (PR #36, rquant.workflow.
# rule_strategies "microcap_model", run rules-r1-microcap_model-live200k: 200k top50 drop5 from 2020, 48.4% a year,
# Sharpe 1.46, max drawdown -43.6%). The pool: universe members that traded today, with a mean turnover of at least
# MICROCAP_MIN_AMOUNT yuan over the last MICROCAP_AMOUNT_DAYS bars (at least MICROCAP_AMOUNT_MIN_DAYS of them traded)
# and an unadjusted close of at least MICROCAP_MIN_PRICE yuan, then the MICROCAP_POOL smallest total market values.
# Held stocks outside the pool have no score, so TopkDropout sells them first (at most LIVE_N_DROP a day).
MICROCAP_POOL = 300
MICROCAP_MIN_AMOUNT = 5000000.0
MICROCAP_AMOUNT_DAYS = 20
MICROCAP_AMOUNT_MIN_DAYS = 10
MICROCAP_MIN_PRICE = 2.0


def microcap_pool(inputs, date):
    """Codes of the MICROCAP_POOL smallest total market values among the day's tradable universe members (ties by
    code)."""
    rows = inputs["close"].index
    rows = rows[rows <= date]
    amount = inputs["amount"].reindex(rows[-MICROCAP_AMOUNT_DAYS:])
    mean_amount = amount.mean(axis=0).where(amount.notna().sum(axis=0) >= MICROCAP_AMOUNT_MIN_DAYS)
    member = inputs["universe"].loc[date].astype(bool)
    today = inputs["amount"].loc[date]
    price = inputs["basic_close"].loc[date]
    cap = inputs["cap"].loc[date]
    base = member & (today > 0) & (mean_amount >= MICROCAP_MIN_AMOUNT) & (price >= MICROCAP_MIN_PRICE) & (cap > 0)
    small = cap[base.reindex(cap.index).fillna(False).astype(bool)].sort_index()
    order = np.argsort(small.values, kind="mergesort")
    return list(small.index[order][:MICROCAP_POOL])


_blend_plan_scores = plan_scores  # noqa: F821


def plan_scores(inputs, last, clock):
    """The blend's scores for ``last`` kept only inside the day's micro-cap pool."""
    blend = _blend_plan_scores(inputs, last, clock)
    pool = microcap_pool(inputs, last)
    scores = blend.reindex(pool).dropna()
    caps = inputs["cap"].loc[last].reindex(pool)
    rq_log("live.microcap_pool", "%d stocks, %d scored, total value %.1f-%.1f (100m yuan)" % (  # noqa: F821
        len(pool), len(scores), float(caps.min()) / 1e8 if len(pool) else 0.0,
        float(caps.max()) / 1e8 if len(pool) else 0.0))
    rq_log("live.top10_microcap", ",".join(to_rquant(code) for code in ranked(scores)[:10]))  # noqa: F821
    return scores
