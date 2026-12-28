"""jq240_rdagent_v5: every jq240 column plus the three rdagent_v5 columns, to test RD-Agent's round-5 factors.

The set copies the published columns of the ``jq240`` and ``rdagent_v5`` stores of the same universe (build both
first); it recomputes nothing. ``direction`` is +1 for every member and is metadata only. The three factors were picked
after looking at their single-factor IC on 2019-2021 and 2022 onwards, so no period is clean out of sample for them.
"""

from __future__ import annotations

from rquant.factors.libraries.base import FactorSelection, SelectedFactor
from rquant.factors.libraries.jq240 import JQ240Library
from rquant.factors.libraries.rdagent_v5 import RDAgentV5Library

JQ240_RDAGENT_V5_SELECTION = FactorSelection(
    name="jq240_rdagent_v5",
    source_factor_sets=("jq240", "rdagent_v5"),
    members=tuple(
        SelectedFactor(spec.canonical_name, 1)
        for library in (JQ240Library(), RDAgentV5Library())
        for spec in library.specs
    ),
    criteria={
        "returns_used": True,
        "rule": "union of every jq240 column and three main_v5 factors picked on their 2019-2021 and 2022+ single "
        "IC",
    },
    provenance={"sources": ["jq240", "rdagent_v5"], "rdagent_run": "main_v5", "ic_seen_through": "2026-12-08"},
)
