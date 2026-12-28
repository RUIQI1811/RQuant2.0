"""jq240_paper_alpha2_dedup: jq240, paper_alpha and the paper_alpha2 columns that do not repeat an older column.

Requested on 2026-12-23, after the full union had shown no gain. A paper_alpha2 column is left out when the absolute
value of its mean daily cross-sectional rank correlation with some jq240 or paper_alpha column is 0.80 or more (``main``
members, 119 month-spaced days since 2017). The rule looks at correlations only, never at returns. The set copies the
published columns of the three stores of the same universe; compare it with ``jq240_paper_alpha``.
"""

from __future__ import annotations

from rquant.factors.libraries.base import FactorSelection, SelectedFactor
from rquant.factors.libraries.jq240 import JQ240Library
from rquant.factors.libraries.paper_alpha import PaperAlphaLibrary
from rquant.factors.libraries.paper_alpha2 import PaperAlpha2Library

# Source name: the closest older column and their mean rank correlation.
REPEATED: dict[str, tuple[str, float]] = {
    "turn_reversal_20": ("Rank1M", -0.87),
    "dev_salience_20": ("Rank1M", -0.86),
    "dev_bp": ("Price1Y", -0.86),
    "bp_chg_20": ("sharpe_ratio_20", -0.84),
    "intraday_20": ("Rank1M", -0.83),
    "overnight_20": ("ARBR", -0.83),
    "dev_turn": ("DAVOL20", 0.82),
    "imax_20": ("Variance20", 0.80),
}

JQ240_PAPER_ALPHA2_DEDUP_SELECTION = FactorSelection(
    name="jq240_paper_alpha2_dedup",
    source_factor_sets=("jq240", "paper_alpha", "paper_alpha2"),
    members=tuple(
        SelectedFactor(spec.canonical_name, 1)
        for library in (JQ240Library(), PaperAlphaLibrary(), PaperAlpha2Library())
        for spec in library.specs
        if not (library.family == "paper_alpha2" and spec.source_name in REPEATED)
    ),
    criteria={
        "returns_used": False,
        "rule": "jq240, paper_alpha and the paper_alpha2 columns whose |mean rank correlation| with every older "
        "column is below 0.80",
    },
    provenance={"sources": ["jq240", "paper_alpha", "paper_alpha2"], "left_out": sorted(REPEATED)},
)
