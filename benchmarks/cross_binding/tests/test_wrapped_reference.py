"""The SciPy callable behind the audited SDK Resampler is named only when the archive proves it."""

import copy
import json
import os
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest

from benchmarks.cross_binding.wrapped_reference import (
    AUDITED_COMMITS,
    CALLABLE,
    WRAPPER,
    WrappedReferenceError,
    epo_projection,
    expose_wrapped_reference,
    refusal,
    wrapped_reference,
)

COMMIT = next(iter(AUDITED_COMMITS[WRAPPER]))


@pytest.mark.parametrize("scale", [False, True])
def test_epo_uses_uncentered_differences_and_the_calibration_mean(scale):
    differences = np.array([[1.0, 0.0, 0.0], [1.0, 3.0, 1.0], [1.0, 4.0, 0.0]])
    calibration = np.array([[3.0, 5.0, 3.0], [3.0, 7.0, 1.0]])
    x = np.array([[3.0, 8.0, 5.0], [6.0, 2.0, 1.0]])
    _, eigenvectors = np.linalg.eigh(differences.T @ differences)
    basis = eigenvectors[:, -2:]
    mean = calibration.mean(axis=0) if scale else 0.0
    expected = (x - mean) @ (np.eye(3) - basis @ basis.T) + mean
    np.testing.assert_allclose(epo_projection(x, calibration, differences, 2, scale=scale), expected)


RECIPE = {
    "language": "Python",
    "pipeline": [
        {"operator": WRAPPER, "id": "transform",
         "params": {"target_wavelengths": [4050.0, 5000.0, 5900.0], "method": "linear", "bounds_error": True}},
        {"id": "capture", "operator": "qualification_capture_spectra", "params": {"partition": "test", "source": 0}},
    ],
}
RUNTIME = {
    "python": "3.11.15", "numpy": "2.4.6", "sdk": "nirs4all", "sdk_version": "1.4.15", "engine": "dag-ml",
    "entrypoint": "nirs4all.run", "sdk_git_commit": COMMIT, "sdk_source_dirty": False, "scipy": "1.17.1",
    "execution_engine": "dag-ml",
    "route": {"engine": "dag-ml", "lane": "host_callback", "execution_profile": "strict"},
}
LEGACY_ROUTE = {"code": "nirs4all.explicit_legacy_engine", "engine": "legacy", "operation": "run", "schema_version": 1}


def row(**overrides):
    return {"name": "SciPy", "symbol": WRAPPER, "version": "1.17.1", "language": "Python", "status": "measured",
            "note": "nirs4all 1.4.15 · Python 3.11.15", **overrides}


def recipe(**params):
    value = copy.deepcopy(RECIPE)
    value["pipeline"][0]["params"].update(params)
    return value


def runtime(**overrides):
    return {**copy.deepcopy(RUNTIME), **overrides}


def test_audited_wrapper_publishes_the_scipy_callable_and_keeps_the_sdk_in_the_note():
    identity = wrapped_reference(RECIPE, RUNTIME)
    assert (identity["name"], identity["language"], identity["symbol"], identity["version"]) == (
        "SciPy", "Python", "scipy.interpolate.interp1d", "1.17.1")
    assert WRAPPER in identity["note"] and "nirs4all 1.4.15" in identity["note"]
    published = expose_wrapped_reference(row(), RECIPE, RUNTIME)
    assert published["symbol"] == CALLABLE and published["name"] == "SciPy"
    assert "nirs4all" not in published["name"] and WRAPPER in published["note"]
    # Proof is idempotent: a row that already names the callable is proven again, not trusted.
    assert expose_wrapped_reference(dict(published), RECIPE, RUNTIME) == published


@pytest.mark.parametrize("name,bad_recipe,bad_runtime,reason", [
    ("another SDK operator", {**RECIPE, "pipeline": [{**RECIPE["pipeline"][0], "operator": WRAPPER + "2"}]}, RUNTIME,
     "transform node is not"),
    ("the C++ role is not an external reference",
     {**RECIPE, "pipeline": [{**RECIPE["pipeline"][0], "operator": "MethodsSdkResampler"}]}, RUNTIME, "transform node is not"),
    ("transform node renamed", {**RECIPE, "pipeline": [{**RECIPE["pipeline"][0], "id": "x"}]}, RUNTIME, "transform node is not"),
    ("not Python", {**RECIPE, "language": "R"}, RUNTIME, "transform node is not"),
    ("pass-through without a grid", recipe(target_wavelengths=None), RUNTIME, "pass-through"),
    ("empty grid", recipe(target_wavelengths=[]), RUNTIME, "pass-through"),
    ("kind SciPy would reject", recipe(method="pchip"), RUNTIME, "audited"),
    ("option outside the audit", recipe(crop_range=[4000.0, 6000.0]), RUNTIME, "audited"),
    ("bounds_error not recorded as a boolean", recipe(bounds_error="yes"), RUNTIME, "audited"),
    ("legacy execution", RECIPE, runtime(execution_engine="legacy", route=LEGACY_ROUTE), "strict DAG-ML"),
    ("unrecorded execution engine", RECIPE, {k: v for k, v in RUNTIME.items() if k != "execution_engine"},
     "strict DAG-ML"),
    ("another entrypoint", RECIPE, runtime(entrypoint="nirs4all.predict"), "strict DAG-ML"),
    ("another SDK", RECIPE, runtime(sdk="other"), "strict DAG-ML"),
    ("unrecorded route", RECIPE, {k: v for k, v in RUNTIME.items() if k != "route"}, "strict DAG-ML"),
    ("non-strict receipt", RECIPE, runtime(route={"engine": "dag-ml"}), "strict DAG-ML"),
    ("dirty checkout", RECIPE, runtime(sdk_source_dirty=True), "clean"),
    ("cleanliness not recorded", RECIPE, {k: v for k, v in RUNTIME.items() if k != "sdk_source_dirty"}, "clean"),
    ("unaudited commit", RECIPE, runtime(sdk_git_commit="0" * 40), "not audited"),
    ("no commit", RECIPE, {k: v for k, v in RUNTIME.items() if k != "sdk_git_commit"}, "not audited"),
    ("no SciPy version", RECIPE, {k: v for k, v in RUNTIME.items() if k != "scipy"}, "no SciPy version"),
    ("placeholder SciPy version", RECIPE, runtime(scipy="unknown"), "no SciPy version"),
    ("SciPy version with a label", RECIPE, runtime(scipy="scipy 1.17.1"), "no SciPy version"),
])
def test_wrapped_identity_is_refused_without_every_proof(name, bad_recipe, bad_runtime, reason):
    assert reason in refusal(bad_recipe, bad_runtime), name
    assert wrapped_reference(bad_recipe, bad_runtime) is None
    # The wrapper row keeps its honest SDK identity: it is not rewritten, hidden or relabelled.
    kept = expose_wrapped_reference(row(), bad_recipe, bad_runtime)
    assert kept == row()
    # A row that claims the callable without the proof is refused rather than published.
    with pytest.raises(WrappedReferenceError, match="names scipy.interpolate.interp1d"):
        expose_wrapped_reference(row(symbol=CALLABLE), bad_recipe, bad_runtime)


@pytest.mark.parametrize("overrides", [{"version": "1.18.1"}, {"language": "R"}, {"name": "nirs4all"}])
def test_a_verified_row_that_disagrees_with_the_archive_is_refused(overrides):
    with pytest.raises(WrappedReferenceError, match="disagrees with the archive"):
        expose_wrapped_reference(row(**overrides), RECIPE, RUNTIME)


def test_unrelated_references_are_untouched():
    for symbol in ("scipy.interpolate.CubicSpline", "pybaselines.whittaker.asls", "nirs4all.operators.transforms.Other"):
        before = row(symbol=symbol)
        assert expose_wrapped_reference(before, RECIPE, runtime(execution_engine="legacy")) == row(symbol=symbol)


REAL = Path(os.environ.get(
    "N4M_RESAMPLER_STAGE", "/mnt/d/workspace/n4m-candidate-e1168a37.IRcSCz/cpp-resampler-pipeline/stage-input"
)) / "preprocessing.resampling.resampler"


@pytest.mark.skipif(not REAL.is_dir(), reason="the real SDK resampler archives are not mounted")
@pytest.mark.parametrize("case", ["linear-nonuniform-contracting", "linear-nonuniform-expanding"])
def test_real_sdk_resampler_archives_prove_the_wrapped_scipy_callable(case):
    with ZipFile(REAL / case / "python-reference.n4a") as archive:
        real_recipe = json.loads(archive.read("recipe.json"))
        real_runtime = json.loads(archive.read("run.json"))["runtime"]
    if real_runtime.get("execution_engine") not in {"dag-ml", "native"}:
        # Archived legacy-engine runs are historical evidence: they no longer prove an in-n4a identity.
        assert "strict DAG-ML" in refusal(real_recipe, real_runtime)
        return
    assert refusal(real_recipe, real_runtime) is None
    identity = wrapped_reference(real_recipe, real_runtime)
    assert (identity["symbol"], identity["version"], identity["language"]) == (CALLABLE, real_runtime["scipy"], "Python")
    # The same archive no longer proves it once the recorded engine or commit is altered.
    assert wrapped_reference(real_recipe, {**real_runtime, "execution_engine": "legacy"}) is None
    assert wrapped_reference(real_recipe, {**real_runtime, "sdk_git_commit": "1" * 40}) is None
