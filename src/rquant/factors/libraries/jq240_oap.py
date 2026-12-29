"""jq240_oap: every jq240 and oap column, to test whether the Open Source Asset Pricing factors add to jq240.

The set copies the published columns of the two stores of the same universe (build them first); it recomputes nothing.
``direction`` is +1 for every member and is metadata only. No column was chosen by its returns. Compare it with
``jq240``.
"""

from __future__ import annotations

from rquant.factors.libraries.base import FactorSelection, SelectedFactor
from rquant.factors.libraries.jq240 import JQ240Library
from rquant.factors.libraries.oap import OAPLibrary

JQ240_OAP_SELECTION = FactorSelection(
    name="jq240_oap",
    source_factor_sets=("jq240", "oap"),
    members=tuple(
        SelectedFactor(spec.canonical_name, 1) for library in (JQ240Library(), OAPLibrary()) for spec in library.specs
    ),
    criteria={"returns_used": False, "rule": "union of every jq240 and oap column"},
    provenance={"sources": ["jq240", "oap"]},
)
