"""jq240_rdagent_v2: every jq240 column plus the eight rdagent_v2 columns, to test RD-Agent's factors beside jq240.

The set copies the published columns of the ``jq240`` and ``rdagent_v2`` stores of the same universe (build both
first); it recomputes nothing. ``direction`` is +1 for every member and is metadata only. RD-Agent chose its factors
on 2020-2021 with jq240 as its baseline, so only 2022 onwards is out of sample.
"""

from __future__ import annotations

from rquant.factors.libraries.base import FactorSelection, SelectedFactor
from rquant.factors.libraries.jq240 import JQ240Library
from rquant.factors.libraries.rdagent_v2 import RDAgentV2Library

JQ240_RDAGENT_V2_SELECTION = FactorSelection(
    name="jq240_rdagent_v2",
    source_factor_sets=("jq240", "rdagent_v2"),
    members=tuple(
        SelectedFactor(spec.canonical_name, 1)
        for library in (JQ240Library(), RDAgentV2Library())
        for spec in library.specs
    ),
    criteria={
        "returns_used": True,
        "rule": "union of every jq240 column and the rdagent_v2 columns RD-Agent kept on its 2020-2021 test segment",
    },
    provenance={"sources": ["jq240", "rdagent_v2"], "rdagent_run": "main_v2", "in_sample_through": "2021-12-31"},
)
