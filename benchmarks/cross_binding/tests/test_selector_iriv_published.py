"""IRIV against the authors' libPLS 1.95 iriv.m, with its draws injected.

Every harness cell runs the traced iriv.m in Octave with randperm recorded and
the native fit on the same records; the selection and every trace must agree
within atol 1e-12 + rtol 1e-10. Skips when Octave or the native library is
absent.
"""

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


def test_traced_source_only_adds_statements() -> None:
    original = (q.LIBPLS / "iriv.m").read_text().split("\n")
    traced = libpls_iriv.traced_source(q.LIBPLS).split("\n")
    renamed = [line.replace("iriv_traced(", "iriv(", 1) for line in traced]
    it = iter(renamed)
    assert all(any(line == other for other in it) for line in original)


@pytest.mark.skipif(shutil.which(q.OCTAVE) is None, reason="Octave not installed")
@pytest.mark.parametrize("case", list(libpls_iriv.cases(q)), ids=lambda c: c.id)
def test_iriv_libpls(case) -> None:
    cell = q.run_case(case)
    assert cell["status"] == "pass", cell
    assert cell["n_draw_records"] > 0
