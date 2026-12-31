"""What every registered factor library must satisfy, checked from the registry so that a new one is covered too."""

from __future__ import annotations

import ast
import csv
import hashlib
import inspect
import io
import sys
from pathlib import Path

import pytest

from rquant.factors.catalog import get_catalog
from rquant.factors.libraries.registry import get_library_registry

sys.path.insert(0, str(Path(__file__).parent))
from test_price_volume_no_future import BARS_AND_INDEX  # noqa: E402

LOCK = Path(__file__).parent / "data" / "factor_catalog.csv"
FIELDS = ("factor_set", "columns", "first", "last", "names_sha", "required_inputs")
NO_FUTURE = "uses_information_after_its_row"
# gtja_030 needs data Tushare does not have and was dropped after the numbers were fixed.
GAPS = {"gtja191": {30}}
LIBRARIES = get_library_registry().libraries()


def current_catalog() -> str:
    catalog, registry, output = get_catalog(), get_library_registry(), io.StringIO()
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(FIELDS)
    for name in catalog.factor_sets():
        columns = catalog.canonical_names(name)
        digest = hashlib.sha256("\n".join(columns).encode()).hexdigest()[:12]
        writer.writerow([name, len(columns), columns[0], columns[-1], digest, " ".join(registry.required_inputs(name))])
    return output.getvalue()


def test_published_columns_do_not_change() -> None:
    """Stores, models and the live strategy name these columns: append factor sets, never edit an existing row."""
    locked, current = LOCK.read_text(encoding="utf-8").splitlines(), current_catalog().splitlines()
    changed = [row for row in locked if row not in current]
    assert not changed, f"these factor sets changed or disappeared: {changed}"
    added = [row for row in current if row not in locked]
    assert not added, "a new factor set: append to tests/data/factor_catalog.csv, in this order:\n" + "\n".join(added)
    assert locked == current, "the registration order changed: register new factor sets after the existing ones"


@pytest.mark.parametrize("library", LIBRARIES, ids=lambda library: library.family)
def test_library_contract(library) -> None:
    assert library.backend == "kunquant", "write factors with KunQuant; the pandas backend is for references in tests"
    prefixes = {spec.canonical_name.rsplit("_", 1)[0] for spec in library.specs}
    assert len(prefixes) == 1, f"one column prefix per library, got {prefixes}"
    others = {spec.canonical_name.rsplit("_", 1)[0] for other in LIBRARIES if other is not library
              for spec in other.specs}
    assert not prefixes & others, f"another library already uses the prefix {prefixes}"
    numbers = [int(spec.canonical_name.rsplit("_", 1)[1]) for spec in library.specs]
    expected = [n for n in range(1, numbers[-1] + 1) if n not in GAPS.get(library.family, ())]
    assert numbers == expected, "columns are numbered from 001 without gaps, in catalog order"
    assert all(spec.formula and spec.max_lookback >= 0 for spec in library.specs)
    docstring = sys.modules[type(library).__module__].__doc__ or ""
    assert len(docstring) >= 60, "the module docstring names the source and how the definitions were adapted"


def _tested_without_future() -> set[str]:
    """Names of the classes and factor sets mentioned in test files that recompute on truncated data."""
    names: set[str] = set()
    for path in Path(__file__).parent.glob("test_*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        if any(isinstance(node, ast.FunctionDef) and NO_FUTURE in node.name for node in ast.walk(tree)):
            names |= {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
            names |= {node.value for node in ast.walk(tree) if isinstance(node, ast.Constant)
                      and isinstance(node.value, str)}
    return names


@pytest.mark.parametrize("library", [lib for lib in LIBRARIES if not set(lib.reference_inputs) <= BARS_AND_INDEX],
                         ids=lambda library: library.family)
def test_library_with_reference_data_has_its_own_no_future_test(library) -> None:
    """Libraries that read only bars and the index are covered by test_price_volume_no_future.py without any work."""
    covered = _tested_without_future()
    assert library.family in covered or type(library).__name__ in covered, (
        f"add a test named test_no_output_{NO_FUTURE} that recomputes {library.family} on inputs cut at two dates "
        "(statements by ann_date) and compares every factor up to the cut; tests/test_jq240.py shows how"
    )


def test_factor_set_names_are_not_hard_coded_outside_the_libraries() -> None:
    """The CLI, loader and runner take factor sets from the registry."""
    names = set(get_catalog().factor_sets()) - {"jq240", "talib"}  # the documented default; also a package name
    for module in ("rquant.cli", "rquant.qlib_ext.loader", "rquant.factors.catalog", "rquant.workflow.runner"):
        __import__(module)
        tree = ast.parse(inspect.getsource(sys.modules[module]))
        used = {node.value for node in ast.walk(tree) if isinstance(node, ast.Constant)
                and isinstance(node.value, str)} & names
        assert not used, f"{module} names {sorted(used)}: register them instead"
