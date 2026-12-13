"""Live IRIV qualification against public outputs of unchanged libPLS 1.95."""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

import pytest

from benchmarks.cross_binding import qualify_selector_published as q
from benchmarks.cross_binding.selector_references import libpls_iriv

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


@pytest.mark.skipif(shutil.which(q.OCTAVE) is None, reason="Octave not installed")
@pytest.mark.parametrize("case", list(libpls_iriv.cases(q)), ids=lambda c: c.id)
def test_iriv_libpls(case) -> None:
    cell = q.run_case(case)
    assert cell["status"] == "pass", cell
    assert cell["n_draw_records"] > 0
