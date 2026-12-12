"""Published-reference qualification of the stochastic selectors.

Each test runs the first harness cell of one selector against its reference
with the reference's recorded draws injected into the native fit. A test
skips only when its reference tool (R plsVarSel, Octave, pyswarms) or its
unredistributable authors' sources are absent; the paper-derived UVE and
EMCUVE references need only the native library.
"""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from benchmarks.cross_binding import qualify_selector_published as q

LIBRARY = Path(
    os.environ.get(
        "N4M_LIB_PATH", q.REPO / "build" / "dev-release" / "cpp" / "src" / "libn4m.so"
    )
)


@pytest.fixture(scope="module", autouse=True)
def _native() -> None:
    if not LIBRARY.exists():
        pytest.skip(f"native library {LIBRARY} not built")
    os.environ["N4M_LIB_PATH"] = str(LIBRARY.resolve())
    sys.path.insert(0, str(q.REPO / "bindings" / "python" / "src"))


def _has_r_package(name: str) -> bool:
    if shutil.which(q.RSCRIPT) is None:
        return False
    probe = subprocess.run(
        [
            q.RSCRIPT,
            "-e",
            f"quit(status = !requireNamespace('{name}', quietly = TRUE))",
        ],
        capture_output=True,
        check=False,
    )
    return probe.returncode == 0


needs_plsvarsel = pytest.mark.skipif(
    not _has_r_package("plsVarSel"), reason="R plsVarSel not installed"
)
needs_octave = pytest.mark.skipif(
    shutil.which(q.OCTAVE) is None, reason="Octave not installed"
)
needs_pyswarms = pytest.mark.skipif(
    importlib.util.find_spec("pyswarms") is None, reason="pyswarms not installed"
)


def _assert_pass(method: str, reference_prefix: str = "") -> None:
    case = next(
        c
        for c in q.all_cases()
        if c.method == method and c.reference.startswith(reference_prefix)
    )
    cell = q.run_case(case)
    if cell["status"] == "skipped":
        pytest.skip(cell["reason"])
    assert cell["status"] == "pass", cell
    assert cell["n_draw_records"] > 0


@needs_plsvarsel
def test_bve_plsvarsel() -> None:
    _assert_pass("selection.bve")


@needs_plsvarsel
def test_rep_plsvarsel() -> None:
    _assert_pass("selection.rep")


@needs_plsvarsel
def test_ipw_plsvarsel() -> None:
    _assert_pass("selection.ipw")


@needs_plsvarsel
def test_st_plsvarsel() -> None:
    _assert_pass("selection.st")


@needs_octave
def test_cars_libpls() -> None:
    _assert_pass("selection.cars")


@needs_octave
def test_random_frog_libpls() -> None:
    _assert_pass("selection.random_frog")


@needs_octave
def test_stability_libpls_mcuvepls() -> None:
    _assert_pass("selection.stability")


@needs_octave
def test_ga_leardi_gapls() -> None:
    _assert_pass("selection.ga")


@needs_octave
def test_vissa_authors_code() -> None:
    _assert_pass("selection.vissa")


@needs_octave
def test_scars_paper_reference() -> None:
    _assert_pass("selection.scars")


def test_pso_minimum_size_repair():
    X, y = q.band_data(310, 30, 6)
    params = {
        "n_components": 2,
        "n_swarm": 2,
        "n_iterations": 1,
        "w": 0.0,
        "c1": 0.0,
        "c2": 0.0,
    }
    # Both particles start empty and both sigmoid updates produce an empty
    # mask. Repair picks the same two distinct columns on each occasion.
    records = [
        np.zeros(12),
        [1.0, 4.0],
        [1.0, 4.0],
        np.full(12, 0.5),
        np.zeros(12),
        np.zeros(12),
        np.full(12, 0.75),
        [1.0, 4.0],
        [1.0, 4.0],
    ]
    selected, fit = q.native_fit("PSO", params, X, y, records)
    np.testing.assert_array_equal(selected, [1, 4])
    assert np.asarray(fit["n_repairs"]).item() == 4


@needs_pyswarms
@pytest.mark.parametrize("case", list(q.pso_cases()), ids=lambda case: case.data_seed)
def test_pso_pyswarms(case) -> None:
    cell = q.run_case(case)
    assert cell["status"] == "pass", cell
    assert cell["n_draw_records"] > 0
    assert cell["native_scalars"]["n_repairs"] == 0


def test_uve_paper_reference() -> None:
    _assert_pass("selection.uve")


def test_emcuve_paper_reference() -> None:
    _assert_pass("selection.emcuve")


def test_external_source_is_pinned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(q, "EXTERNAL", tmp_path)
    with pytest.raises(q.SkipCell):
        q.external_source("genpls/gapls.m")
    (tmp_path / "genpls").mkdir()
    (tmp_path / "genpls" / "gapls.m").write_text("function gapls\n")
    with pytest.raises(RuntimeError, match="pinned SHA-256"):
        q.external_source("genpls/gapls.m")
