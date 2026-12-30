import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "factor_selection"))
import dedup_new_columns as dd  # noqa: E402

from rquant.factors.rolling_screen import rank_pct  # noqa: E402


def test_correlation_uses_only_the_stocks_both_columns_have():
    rng = np.random.default_rng(0)
    values = rng.normal(size=(600, 3))
    values[200:, 0] = np.nan
    values[:200, 0] = -values[:200, 2]
    values[50:, 1] = np.nan  # too few stocks
    ranks = rank_pct(values)
    result = dd.pairwise_correlation(ranks, 2)
    expected = pd.DataFrame(ranks).iloc[:200].corr().iloc[0, 2]
    np.testing.assert_allclose(result[0, 2], expected)
    assert result[0, 2] < -0.99
    assert np.isnan(result[1]).all()


def test_drops_repeats_of_old_columns_and_of_better_covered_new_ones():
    new, old = ["a", "b", "c", "d"], ["x", "y"]
    correlation = np.array([
        # a     b     c     d     x     y
        [1.00, 0.90, 0.10, 0.80, 0.10, 0.00],
        [0.90, 1.00, 0.20, 0.10, 0.20, -0.3],
        [0.10, 0.20, 1.00, 0.75, 0.10, -0.7],
        [0.80, 0.10, 0.75, 1.00, np.nan, 0.1],
    ])
    table = dd.deduplicate(correlation, np.array([0.5, 0.9, 1.0, 0.4]), new, old).set_index("column")
    # c repeats y; a repeats b, which has more values; d only resembles columns that were dropped.
    assert list(table.index[table["kept"]]) == ["b", "d"]
    assert table.loc["c", "closest"] == "y"
    assert table.loc["a", "closest"] == "b"
    assert table.loc["a", "closest_old"] == "x"


def test_main_reads_the_stores(tmp_path, monkeypatch):
    rng = np.random.default_rng(1)
    dates = pd.bdate_range("2020-01-01", periods=10)
    names = [f"SH60{i:04d}" for i in range(150)]
    index = pd.MultiIndex.from_product([dates, names], names=["datetime", "instrument"])
    base = pd.DataFrame(rng.normal(size=(len(index), 2)), index=index, columns=["x", "y"])
    fresh = pd.DataFrame({"n1": -base["x"], "n2": rng.normal(size=len(index))}, index=index)
    for store, frame in (("old", base), ("new", fresh)):
        folder = tmp_path / "data" / "factors-main" / store / "year=2020"
        folder.mkdir(parents=True)
        frame.reset_index().to_parquet(folder / "factors.parquet")
    targets = index.to_frame(index=False)
    monkeypatch.setattr(dd, "load_targets", lambda root, year: targets)
    monkeypatch.setattr(sys, "argv", ["x", "--root", str(tmp_path), "--new", "new", "--old", "old", "--output", "out",
                                      "--first-year", "2020", "--last-year", "2020"])
    dd.main()
    table = pd.read_csv(tmp_path / "out" / "columns.csv").set_index("column")
    assert table["kept"].to_dict() == {"new:n1": False, "new:n2": True}
    assert table.loc["new:n1", "closest"] == "old:x"


def test_deduplicated_oap_union_drops_only_the_repeated_columns():
    from rquant.factors.catalog import get_catalog
    from rquant.factors.libraries.jq240_paper_alpha_oap_dedup import REPEATED
    from rquant.factors.libraries.oap import OAPLibrary
    from rquant.factors.libraries.registry import get_library_registry

    catalog = get_catalog()
    selection = get_library_registry().selection("jq240_paper_alpha_oap_dedup")
    oap = {spec.source_name: spec.canonical_name for spec in OAPLibrary().specs}
    dropped = {oap[name] for name in REPEATED}
    base = catalog.canonical_names("jq240") + catalog.canonical_names("paper_alpha")
    kept = tuple(name for name in catalog.canonical_names("oap") if name not in dropped)
    assert selection.canonical_names == base + kept
    assert (len(dropped), len(kept)) == (70, 72)
    assert all(abs(correlation) >= 0.7 for _, correlation in REPEATED.values())
    assert not {closest for closest, _ in REPEATED.values()} & set(REPEATED)
