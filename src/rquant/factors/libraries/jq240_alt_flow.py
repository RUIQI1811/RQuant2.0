"""jq240_alt_flow: every jq240 column plus the alt_flow columns, to test whether the three data sets add to jq240.

The set copies the published columns of the ``jq240`` and ``alt_flow`` stores of the same universe (build both first);
it recomputes nothing. ``direction`` is +1 for every member and is metadata only. No column was chosen by its returns.
"""

from __future__ import annotations

from rquant.factors.libraries.alt_flow import AltFlowLibrary
from rquant.factors.libraries.base import FactorSelection, SelectedFactor
from rquant.factors.libraries.jq240 import JQ240Library

JQ240_ALT_FLOW_SELECTION = FactorSelection(
    name="jq240_alt_flow",
    source_factor_sets=("jq240", "alt_flow"),
    members=tuple(
        SelectedFactor(spec.canonical_name, 1)
        for library in (JQ240Library(), AltFlowLibrary())
        for spec in library.specs
    ),
    criteria={"returns_used": False, "rule": "union of every jq240 column and every alt_flow column"},
    provenance={"sources": ["jq240", "alt_flow"], "endpoints": ["moneyflow", "margin_detail", "top_list"]},
)
