"""jq240_paper_alpha_oap_extra: every jq240, paper_alpha and oap_extra column, to test whether oap_extra adds more.

The set copies the published columns of the three stores of the same universe (build them first); it recomputes
nothing. ``direction`` is +1 for every member and is metadata only. No column was chosen by its returns. Compare it
with ``jq240_paper_alpha``.
"""

from __future__ import annotations

from rquant.factors.libraries.base import FactorSelection, SelectedFactor
from rquant.factors.libraries.jq240 import JQ240Library
from rquant.factors.libraries.oap_extra import OAPExtraLibrary
from rquant.factors.libraries.paper_alpha import PaperAlphaLibrary

JQ240_PAPER_ALPHA_OAP_EXTRA_SELECTION = FactorSelection(
    name="jq240_paper_alpha_oap_extra",
    source_factor_sets=("jq240", "paper_alpha", "oap_extra"),
    members=tuple(
        SelectedFactor(spec.canonical_name, 1)
        for library in (JQ240Library(), PaperAlphaLibrary(), OAPExtraLibrary())
        for spec in library.specs
    ),
    criteria={"returns_used": False, "rule": "union of every jq240, paper_alpha and oap_extra column"},
    provenance={"sources": ["jq240", "paper_alpha", "oap_extra"]},
)
