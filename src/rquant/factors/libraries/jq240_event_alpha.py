"""jq240_event_alpha: every jq240 column plus the event_alpha columns, to test whether the event data adds to jq240.

The set copies the published columns of the ``jq240`` and ``event_alpha`` stores of the same universe (build both
first); it recomputes nothing. ``direction`` is +1 for every member and is metadata only. No column was chosen by its
returns.
"""

from __future__ import annotations

from rquant.factors.libraries.base import FactorSelection, SelectedFactor
from rquant.factors.libraries.event_alpha import EventAlphaLibrary
from rquant.factors.libraries.jq240 import JQ240Library

JQ240_EVENT_ALPHA_SELECTION = FactorSelection(
    name="jq240_event_alpha",
    source_factor_sets=("jq240", "event_alpha"),
    members=tuple(
        SelectedFactor(spec.canonical_name, 1)
        for library in (JQ240Library(), EventAlphaLibrary())
        for spec in library.specs
    ),
    criteria={"returns_used": False, "rule": "union of every jq240 column and every event_alpha column"},
    provenance={
        "sources": ["jq240", "event_alpha"],
        "endpoints": ["forecast", "express", "stk_holdernumber", "stk_holdertrade", "repurchase", "share_float",
                      "block_trade", "top_inst", "hk_hold", "pledge_stat"],
    },
)
