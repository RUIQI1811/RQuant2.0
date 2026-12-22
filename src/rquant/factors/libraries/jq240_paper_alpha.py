"""jq240_paper_alpha: every jq240 column plus the paper_alpha columns, to test whether the papers add to jq240.

The set copies the published columns of the ``jq240`` and ``paper_alpha`` stores of the same universe (build both
first); it recomputes nothing. ``direction`` is +1 for every member and is metadata only. No column was chosen by its
returns.
"""

from __future__ import annotations

from rquant.factors.libraries.base import FactorSelection, SelectedFactor
from rquant.factors.libraries.jq240 import JQ240Library
from rquant.factors.libraries.paper_alpha import PaperAlphaLibrary

JQ240_PAPER_ALPHA_SELECTION = FactorSelection(
    name="jq240_paper_alpha",
    source_factor_sets=("jq240", "paper_alpha"),
    members=tuple(
        SelectedFactor(spec.canonical_name, 1)
        for library in (JQ240Library(), PaperAlphaLibrary())
        for spec in library.specs
    ),
    criteria={"returns_used": False, "rule": "union of every jq240 column and every paper_alpha column"},
    provenance={"sources": ["jq240", "paper_alpha"]},
)
