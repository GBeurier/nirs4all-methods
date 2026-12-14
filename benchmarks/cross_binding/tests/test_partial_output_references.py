# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Partial-output references of formerly n4m-original methods.

Every case runs a stock package function unchanged and compares the native
output fields it covers at atol 1e-12 + rtol 1e-10 (``partial_outputs.py``). A
cell is skipped only when libn4m, R or the package is absent.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest

from benchmarks.cross_binding import reference_model
from benchmarks.cross_binding.model_references import common, partial_outputs

REPO = Path(__file__).resolve().parents[3]
LIBRARY = Path(
    os.environ.get(
        "N4M_LIB_PATH", REPO / "build" / "dev-release" / "cpp" / "src" / "libn4m.so"
    )
)

pytestmark = pytest.mark.skipif(
    not LIBRARY.exists()
    or (not Path(common.RSCRIPT).exists() and shutil.which("Rscript") is None),
    reason="needs libn4m and an R installation",
)

# Measured binary64 rounding beyond the strict budget in components fitted to
# the post-signal residual of the rank-2 reflectance design. The signal-carrying
# components agree within budget. Register entries:
# wvc-plsvarsel-residual-component-rounding and
# approximate-press-pls-simpls-residual-rank-rounding.
OVER_BUDGET = {
    "selection.wvc/r-plsvarsel-wvc-pls/reflectance-40x120-seed21-k3-normalize1": 1e-11,
    "selection.wvc/r-plsvarsel-wvc-pls/reflectance-40x120-seed21-k5-normalize0": 1.5e-11,
    "diagnostics.approximate_press/r-pls-simpls-loo/reflectance-40x60-seed21-k4": 1e-11,
}

CASES = list(partial_outputs.cases())


@pytest.fixture(scope="module", autouse=True)
def native_library():
    import sys

    os.environ["N4M_LIB_PATH"] = str(LIBRARY)
    sys.path.insert(0, str(REPO / "bindings" / "python" / "src"))


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.id)
def test_partial_output_reference(case):
    pytest.importorskip("sklearn" if "sklearn" in case.reference_id else "scipy")
    cell = common.run_case(case)
    if cell["status"] == "skipped":
        pytest.skip(cell["reason"])
    assert cell["status"] != "error", cell.get("error")
    declaration = reference_model.declaration(case.method)
    if case.role == "primary":
        assert declaration["primary"]["id"] == case.reference_id
    else:
        assert any(
            item["id"] == case.reference_id for item in declaration["secondaries"]
        )
    if case.reference_id == "r-jico-continuum" and cell["status"] == "outside":
        k = case.parameters["n_components"]
        if case.parameters["alpha"] == 0 and k > 1:
            # At OLS, M d vanishes after one component. JICO still normalizes
            # the rounding residual. Check the identifiable column strictly.
            ref = case.reference()["outputs"]["directions"]
            native = case.native()["directions"]
            assert ref.shape == (native.shape[0], k) and native.shape[1] == k
            first = ref[:, :1]
            assert common.compare(first, common.sign_align(first, native[:, :1]))["within_budget"]
            pytest.xfail("continuum-jico-exhausted-ols")
        if case.scenario == "reflectance-40x60-seed21-k3-alpha0.9":
            ref = case.reference()["outputs"]["directions"]
            native = common.sign_align(ref, case.native()["directions"])
            assert ref.shape == native.shape == (60, 3)
            assert common.compare(ref[:, :2], native[:, :2])["within_budget"]
            assert cell["max_abs_diff"] <= 3.3e-6
            pytest.xfail("continuum-jico-root-stopping")
    bound = OVER_BUDGET.get(case.id)
    if bound is None:
        assert cell["status"] == "within", cell
        return
    assert cell["status"] == "outside", cell
    assert cell["max_abs_diff"] <= bound, cell
    pytest.xfail(f"measured residual-component rounding {cell['max_abs_diff']:.3g}")
