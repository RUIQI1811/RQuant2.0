from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rquant.errors import DataContractError
from rquant.qlib_ext.loader import KunQuantDataLoader, _load_feature_block, kept_columns
from rquant.workflow.tasks import BUILT_IN_WORKFLOWS, load_workflow, rolling_template
from rquant.workflow.trainer import lean_window

NAMES = ["f1", "f2", "f3", "f4"]


# Break caught: leaving out a column shifts the values of the ones after it.
def test_feature_block_reads_only_the_kept_columns(tmp_path):
    days = pd.bdate_range("2020-01-01", periods=3)
    keys = pd.MultiIndex.from_product([days, ["SH600000", "SZ000001"]], names=["datetime", "instrument"])
    store = pd.DataFrame({name: np.arange(6) + 10.0 * i for i, name in enumerate(NAMES)}, index=keys)
    path = tmp_path / "factors.parquet"
    store.reset_index().to_parquet(path, index=False)
    kept = kept_columns(NAMES, ["f2"], "set")
    index, panel = _load_feature_block(pd, [path], NAMES, None, None, None, columns=kept, columns_per_read=2)
    assert index.equals(keys)
    np.testing.assert_array_equal(panel[:, :-1], store[["f1", "f3", "f4"]].to_numpy(dtype=np.float32))
    assert _load_feature_block(pd, [path], NAMES, None, None, None)[1].shape == (6, 5)


def test_unknown_or_all_columns_are_refused():
    with pytest.raises(DataContractError, match="does not have"):
        kept_columns(NAMES, ["g"], "set")
    with pytest.raises(DataContractError, match="Every column"):
        kept_columns(NAMES, NAMES, "set")


# Break caught: the exclusion never reaches the loader, so the "without" runs train on everything.
def test_template_hands_the_exclusion_to_the_loader_on_the_lean_path():
    task = load_workflow(BUILT_IN_WORKFLOWS["lgb"])["task"]
    settings = {"factor_root": "store", "factor_set": "jq240_paper_alpha", "horizon": "1d", "universe": "main"}
    lean = lean_window(rolling_template(task, **settings, exclude_factors=["ppr_001"]))
    assert lean is not None and lean["data_loader"]["kwargs"]["exclude"] == ["ppr_001"]
    loader = KunQuantDataLoader(**lean["data_loader"]["kwargs"])
    assert len(loader.columns) == 266 and "ppr_001" not in loader.columns
    assert "exclude" not in lean_window(rolling_template(task, **settings))["data_loader"]["kwargs"]
