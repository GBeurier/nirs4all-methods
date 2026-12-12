"""Published-reference adapters of the models and diagnostics methods.

Each adapter fits the native method through the C ABI and the published
implementation on the same inputs. The first cell of every (method, reference)
pair runs here: a primary must agree at the equivalence budget (or be outside
its declared domain), and a secondary must match the status declared in
``parity/reference_model.json``. A cell is skipped only when the package, R or
libn4m is truly absent.
"""

from __future__ import annotations

import importlib
import os
import shutil
from pathlib import Path

import pytest

from benchmarks.cross_binding import reference_model
from benchmarks.cross_binding.model_references import common, run

REPO = Path(__file__).resolve().parents[3]
LIBRARY = Path(
    os.environ.get(
        "N4M_LIB_PATH", REPO / "build" / "dev-release" / "cpp" / "src" / "libn4m.so"
    )
)

pytestmark = pytest.mark.skipif(
    not LIBRARY.exists()
    or not Path(common.RSCRIPT).exists()
    and shutil.which("Rscript") is None,
    reason="needs libn4m and an R installation",
)


def first_cells():
    seen = {}
    for family in run.FAMILIES:
        module = importlib.import_module(
            f"benchmarks.cross_binding.model_references.{family}"
        )
        for case in module.cases():
            seen.setdefault((case.method, case.reference_id, case.role), case)
    return list(seen.values())


CELLS = first_cells()


@pytest.fixture(scope="module", autouse=True)
def native_library():
    import sys

    os.environ["N4M_LIB_PATH"] = str(LIBRARY)
    sys.path.insert(0, str(REPO / "bindings" / "python" / "src"))


@pytest.mark.parametrize("case", CELLS, ids=lambda case: case.id)
def test_adapter_matches_its_declared_status(case):
    cell = common.run_case(case)
    if cell["status"] == "skipped":
        pytest.skip(cell["reason"])
    assert cell["status"] != "error", cell.get("error")
    declaration = reference_model.declaration(case.method)
    if case.role == "candidate":
        assert cell["status"] in {"within", "outside-domain"}, cell
        return
    if case.role == "primary":
        assert declaration["primary"]["id"] == case.reference_id
        assert cell["status"] in {"within", "outside-domain"}, cell
        return
    declared = next(
        item for item in declaration["secondaries"] if item["id"] == case.reference_id
    )
    if declared["status"] == "equivalent":
        assert cell["status"] == "within", cell
    elif declared["status"] == "equivalent-on-domain":
        assert cell["status"] in {"within", "outside-domain"}, cell
    elif declared["status"] == "known-divergence":
        assert cell["status"] in {"outside", "outside-domain"}, cell
