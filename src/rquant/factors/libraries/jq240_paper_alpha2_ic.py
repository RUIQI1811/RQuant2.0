"""jq240_paper_alpha2_ic: jq240, paper_alpha and the paper_alpha2 columns that pass the coarse Rank IC screen.

Requested on 2026-12-23, after the full union and the one without repeated columns. A paper_alpha2 column is kept when,
on ``main`` members and the 1-day open-to-open label,

* its mean daily rank correlation with every column of qlib_alpha158, wq_alpha101, gtja191, jq240, hf_min and
  paper_alpha is below 0.7 in absolute value (sampled days of 2015-2021), and
* its mean daily Rank IC over 2015-2021 is at least 0.01 in absolute value, with that sign in at least 6 of the 7 years.

This is RD-Agent's screen (``rquant.integrations.rdagent_novelty``). It uses returns up to 2021, so a backtest of this
set is out of sample only from 2022 on, and those years had already been seen for the two larger unions. No two of the
nine columns correlate by more than 0.48. Compare it with ``jq240_paper_alpha``.
"""

from __future__ import annotations

from rquant.factors.libraries.base import FactorSelection, SelectedFactor
from rquant.factors.libraries.jq240 import JQ240Library
from rquant.factors.libraries.paper_alpha import PaperAlphaLibrary
from rquant.factors.libraries.paper_alpha2 import PaperAlpha2Library

# Source name: mean daily Rank IC 2015-2021, years with that sign.
PASSED: dict[str, tuple[float, int]] = {
    "low_open_high_20": (-0.0196, 7),
    "mom_no_limit_240": (0.0171, 6),
    "same_weekday_60": (-0.0105, 6),
    "regret_sector_20": (0.0184, 7),
    "regret_size_20": (0.0107, 7),
    "prospect_250": (0.0125, 6),
    "beta_disp_250": (-0.0194, 7),
    "dev_sp": (0.0258, 7),
    "dev_illiq": (0.0222, 7),
}

JQ240_PAPER_ALPHA2_IC_SELECTION = FactorSelection(
    name="jq240_paper_alpha2_ic",
    source_factor_sets=("jq240", "paper_alpha", "paper_alpha2"),
    members=tuple(
        SelectedFactor(spec.canonical_name, 1)
        for library in (JQ240Library(), PaperAlphaLibrary(), PaperAlpha2Library())
        for spec in library.specs
        if library.family != "paper_alpha2" or spec.source_name in PASSED
    ),
    criteria={
        "returns_used": True,
        "returns_through": "2021-12-31",
        "rule": "jq240, paper_alpha and the paper_alpha2 columns with |mean rank correlation| below 0.7 with every "
        "older column, |mean daily Rank IC| of 2015-2021 at least 0.01 and the same sign in at least 6 of 7 years",
    },
    provenance={"sources": ["jq240", "paper_alpha", "paper_alpha2"], "kept": sorted(PASSED)},
)
