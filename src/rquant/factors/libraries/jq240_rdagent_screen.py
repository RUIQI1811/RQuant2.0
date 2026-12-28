"""jq240_rdagent_screen: every jq240 column plus the 66 rdagent_screen columns, to test them beside jq240.

The set copies the published columns of the ``jq240`` and ``rdagent_screen`` stores of the same universe (build both
first); it recomputes nothing. ``direction`` is +1 for every member and is metadata only. The rdagent_screen columns
were picked by their 2015-2021 single-factor IC, so only 2022 onwards is out of sample.
"""

from __future__ import annotations

from rquant.factors.libraries.base import FactorSelection, SelectedFactor
from rquant.factors.libraries.jq240 import JQ240Library
from rquant.factors.libraries.rdagent_screen import RDAgentScreenLibrary

JQ240_RDAGENT_SCREEN_SELECTION = FactorSelection(
    name="jq240_rdagent_screen",
    source_factor_sets=("jq240", "rdagent_screen"),
    members=tuple(
        SelectedFactor(spec.canonical_name, 1)
        for library in (JQ240Library(), RDAgentScreenLibrary())
        for spec in library.specs
    ),
    criteria={
        "returns_used": True,
        "rule": "union of every jq240 column and the RD-Agent factors that pass the 2026-12-23 rescreen on 2015-2021",
    },
    provenance={
        "sources": ["jq240", "rdagent_screen"],
        "rdagent_runs": ["main_v1", "main_v2", "main_v3", "main_v4", "main_v5"],
        "in_sample_through": "2021-12-31",
    },
)
