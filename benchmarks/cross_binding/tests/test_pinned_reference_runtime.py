"""Check the pinned reference overlay: what it links, what it excludes and how it proves the pins."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from benchmarks.cross_binding import pinned_reference_runtime as pinned


def test_the_lock_names_the_direct_reference_versions():
    pins = pinned.read_lock()
    assert pins["numpy"] == "1.26.4" and pins["scikit_learn"] == "1.4.2" and pins["scipy"] == "1.11.4"
    assert set(pins) <= set(pinned.PINNED)


@pytest.mark.parametrize("entry, reason", [
    ("numpy", "pinned"), ("numpy-2.4.6.dist-info", "pinned"), ("numpy.libs", "pinned"),
    ("scipy.libs", "pinned"), ("sklearn", "pinned"), ("scikit_learn-1.9.1.dist-info", "pinned"),
    ("scikit_learn.libs", "pinned"), ("joblib-1.6.0.dist-info", "pinned"), ("threadpoolctl.py", "pinned"),
    ("threadpoolctl-3.7.0.dist-info", "pinned"),
    ("pip", "tooling"), ("setuptools-80.0.dist-info", "tooling"), ("__editable__.nirs4all-1.4.8.pth", "tooling"),
    ("__editable___nirs4all_1_4_8_finder.py", "tooling"), ("distutils-precedence.pth", "tooling"),
    ("jax", "numpy2-only"), ("jaxlib-0.7.dist-info", "numpy2-only"), ("flax", "numpy2-only"),
    ("pandas", None), ("polars", None), ("scipy_stubs", None), ("numpy_financial", None), ("n4m", None),
])
def test_classification(entry, reason):
    assert pinned.classify(entry) == reason


def test_build_links_the_rest_and_records_the_exclusions(tmp_path):
    site = tmp_path / "site"
    for name in ("pandas", "numpy", "sklearn", "jax", "pandas-3.0.dist-info"):
        (site / name).mkdir(parents=True)
    out = tmp_path / "overlay"
    manifest = pinned.build(site, out)
    assert sorted(path.name for path in out.iterdir() if path.is_symlink()) == ["pandas", "pandas-3.0.dist-info"]
    assert manifest["excluded"] == {"jax": "numpy2-only", "numpy": "pinned", "sklearn": "pinned"}
    assert json.loads((out / "overlay.json").read_text()) == manifest
    with pytest.raises(FileExistsError):
        pinned.build(site, out)


def test_check_accepts_this_interpreter_only_when_it_matches_the_lock(tmp_path):
    lock = tmp_path / "lock"
    import numpy
    import scipy
    import sklearn

    lock.write_text(f"numpy=={numpy.__version__}\nscipy=={scipy.__version__}\nscikit-learn=={sklearn.__version__}\n")
    assert pinned.check(Path(sys.executable), None, lock)["numpy"] == numpy.__version__
    lock.write_text("numpy==0.0.1\n")
    with pytest.raises(ValueError, match="differs from the lock"):
        pinned.check(Path(sys.executable), None, lock)


def test_check_refuses_an_overlay_that_shadows_a_pinned_package(tmp_path):
    shadow = tmp_path / "overlay"
    (shadow / "joblib").mkdir(parents=True)
    (shadow / "joblib" / "__init__.py").write_text("__version__ = '1.4.0'\n")
    lock = tmp_path / "lock"
    lock.write_text("joblib==1.4.0\n")
    with pytest.raises(ValueError, match="would shadow"):
        pinned.check(Path(sys.executable), shadow, lock)
    assert subprocess.run([sys.executable, "-m", "benchmarks.cross_binding.pinned_reference_runtime", "--help"],
                          capture_output=True, check=False).returncode == 0
