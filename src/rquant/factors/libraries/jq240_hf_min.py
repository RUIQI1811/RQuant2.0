"""jq240_hf_min: every jq240 column plus every hf_min column, for one model on both. No factor is chosen by returns.

The set copies the published columns of the ``jq240`` and ``hf_min`` stores of the same universe (build both first);
it recomputes nothing. ``direction`` is +1 for every member and is metadata only.
"""

from __future__ import annotations

from rquant.factors.libraries.base import FactorSelection, SelectedFactor
from rquant.factors.libraries.hf_min import HFMinLibrary
from rquant.factors.libraries.jq240 import JQ240Library

JQ240_HF_MIN_SELECTION = FactorSelection(
    name="jq240_hf_min",
    source_factor_sets=("jq240", "hf_min"),
    members=tuple(
        SelectedFactor(spec.canonical_name, 1) for library in (JQ240Library(), HFMinLibrary()) for spec in library.specs
    ),
    criteria={"returns_used": False, "rule": "union of every jq240 and hf_min column"},
    provenance={"sources": ["jq240", "hf_min"]},
)
