"""Published-reference qualification of the stochastic selectors.

Each test runs one published cell with the reference's recorded draws injected
into the native fit. A test
skips only when its reference tool (R plsVarSel, Octave, pyswarms) or its
unredistributable authors' sources are absent.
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


def published_cases(method: str):
    cases = [
        case for case in q.all_cases() if case.method == method and case.uses_draws
    ]
    return pytest.mark.parametrize("case", cases, ids=lambda case: case.id)


def _assert_replay(case: q.Case) -> None:
    cell = q.run_case(case)
    if cell["status"] == "skipped":
        pytest.skip(cell["reason"])
    assert cell["status"] == "pass", cell
    assert cell["n_draw_records"] > 0


@needs_plsvarsel
@published_cases("selection.bve")
def test_bve_plsvarsel(case: q.Case) -> None:
    _assert_replay(case)


@needs_plsvarsel
@published_cases("selection.rep")
def test_rep_plsvarsel(case: q.Case) -> None:
    _assert_replay(case)


@needs_plsvarsel
@published_cases("selection.ipw")
def test_ipw_plsvarsel(case: q.Case) -> None:
    _assert_replay(case)


@needs_plsvarsel
@published_cases("selection.st")
def test_st_plsvarsel(case: q.Case) -> None:
    _assert_replay(case)


@needs_octave
@published_cases("selection.cars")
def test_cars_libpls(case: q.Case) -> None:
    _assert_replay(case)


@needs_octave
@published_cases("selection.random_frog")
def test_random_frog_libpls(case: q.Case) -> None:
    _assert_replay(case)


@needs_octave
@published_cases("selection.stability")
def test_stability_libpls_mcuvepls(case: q.Case) -> None:
    _assert_replay(case)


@needs_octave
@published_cases("selection.ga")
def test_ga_leardi_gapls(case: q.Case) -> None:
    _assert_replay(case)


@needs_octave
@published_cases("selection.vissa")
def test_vissa_authors_code(case: q.Case) -> None:
    _assert_replay(case)


@needs_octave
def test_vissa_instrumentation_matches_stock():
    case = next(c for c in q.published_octave_cases() if c.method == "selection.vissa")
    x, y = q.band_data(case.data_seed, *case.shape)
    args = ("run_vissa", "vissa", x, y, case.reference_params, case.data_seed)
    try:
        stock = q.run_octave(*args, prepare=q._prepare_vissa_stock, stock_vissa=True)
        instrumented = q.run_octave(*args, prepare=q._prepare_vissa)
    except q.SkipCell as exc:
        pytest.skip(str(exc))
    assert stock["result"] == instrumented["result"]
    assert stock["rounds"] == []
    assert instrumented["rounds"]


@needs_octave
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
