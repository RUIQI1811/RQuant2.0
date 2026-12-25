import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
import multiple_testing as mt  # noqa: E402


def test_bonferroni_raises_the_bar_with_the_number_of_tests():
    assert mt.bonferroni_t(1) == pytest.approx(1.96, abs=0.001)
    assert mt.bonferroni_t(13) == pytest.approx(2.89, abs=0.005)


def test_benjamini_hochberg_matches_a_worked_example():
    p = np.array([0.041, 0.001, 0.039, 0.008, 0.6])
    # Sorted: 0.001*5/1, 0.008*5/2, 0.039*5/3 (0.065, capped by the next), 0.041*5/4, 0.6
    assert np.allclose(mt.benjamini_hochberg(p), [0.05125, 0.005, 0.05125, 0.02, 0.6])
    with pytest.raises(ValueError, match="p value"):
        mt.benjamini_hochberg(np.array([0.1, np.nan]))


# Break caught: judging only the factors that were kept, which hides the tries.
def test_rejected_factors_count_as_tests(tmp_path):
    log = tmp_path / "rquant_ic_log.jsonl"
    rows = [{"factor": "kept", "t": 2.5}, *({"factor": f"bad{i}", "t": 0.1} for i in range(19)),
            {"factor": "never measured", "t": None}]
    pd.DataFrame(rows).to_json(log, orient="records", lines=True)
    factors = mt.read_factors(log)
    assert len(factors) == 20
    assert not mt.judge_factors(factors)["bh_pass"].any()
    assert mt.judge_factors(factors[factors["factor"] == "kept"])["bh_pass"].all()


# Break caught: a best-of-many result that looks significant alone but not after counting the other variants.
def test_reality_check_accounts_for_the_number_of_variants():
    rng = np.random.default_rng(4)
    noise = pd.DataFrame(rng.normal(0, 0.01, (1000, 40)))
    best = noise[[noise.mean().idxmax()]]
    assert mt.reality_check(best, draws=1000) < 0.05 < mt.reality_check(noise, draws=1000)
    noise[0] += 0.002
    assert mt.reality_check(noise, draws=1000) < 0.01


def test_ledger_lists_every_group_once_per_base():
    ledger = mt.tried_groups(ROOT)
    assert not ledger.duplicated(["group", "base"]).any()
    assert set(ledger["added"]) <= {"yes", "no", "pending"}  # pending: entered before its runs, no result yet
