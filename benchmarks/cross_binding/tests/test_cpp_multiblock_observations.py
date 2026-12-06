"""Check which multiblock observations the C++ pipeline campaign may reproduce, without a native build."""

import numpy as np
import pytest

pytest.importorskip("nirs4all")
pytest.importorskip("n4m")
pytest.importorskip("pls4all")

from benchmarks.cross_binding import run_multiblock_observation_sdk as observation
from benchmarks.cross_binding.pipeline_qualification import CPP_MULTIBLOCK_OPERATOR
from benchmarks.cross_binding.run_cpp_pipeline_reference import _eligible

REVISION = "e" * 40
SO_PLS = "models.multiblock.so_pls"
RUNNER = {"executable": "runner", "library": "libn4m.so", "revision": REVISION, "version": "1.6.0"}


def archive(method, operator, operation, revision=REVISION):
    return {
        "run": {"method": method, "mode": "in-n4a", "role": "binding", "runtime": {"library_revision": revision}},
        "result": {"outputs": [{}]},
        "recipe": {"language": "Python", "pipeline": [
            {"id": "observer", "operator": operator, "operation": operation, "blocks": [2, 1], "params": {}},
        ]},
    }


def test_only_single_owner_call_observations_are_eligible():
    case = {"kind": "spectra"}
    assert _eligible(case, archive("models.multiblock.on_pls", "pls4all.on_pls_fit", "block_reconstruction_0"), REVISION)
    assert _eligible(case, archive(SO_PLS, "pls4all.so_pls_fit", "calibration_fitted"), REVISION)
    assert not _eligible(case, archive(SO_PLS, "pls4all.so_pls_fit", "calibration_fitted", "f" * 40), REVISION)
    # Held-out SO-PLS rows have only the analytical NumPy control; the R reference covers calibration only.
    assert not _eligible(case, archive(SO_PLS, "n4m.roles.SOPLS", "heldout_predict"), REVISION)
    # MomentStack orchestrates several owner fits and a host meta solve; it has no single C ABI role.
    for operation in ("base_oof", "heldout_predict"):
        assert not _eligible(case, archive("models.ensembles.moment_stack", "n4m.ensemble.MomentStack", operation),
                             REVISION)


def config(method, operation, params=None):
    return {"operator": CPP_MULTIBLOCK_OPERATOR, "method": method, "operation": operation, "blocks": [2, 1],
            "params": params or {"n_components_per_block": [1, 1]}, "native_runner": RUNNER}


def test_so_pls_calibration_reads_the_fitted_estimator_result(monkeypatch):
    from benchmarks.cross_binding import run_standalone_originals

    x, y = np.arange(12.0).reshape(4, 3), np.array([[0.5], [1.5], [2.0], [3.25]])
    requests = []

    def run(runner, request):
        requests.append((runner, request))
        return {"fit_result": {"predictions": {"kind": "double_matrix",
                                               "value": {"rows": 4, "cols": 1, "data": [1.0, 2.0, 3.0, 4.0]}}}}

    monkeypatch.setattr(run_standalone_originals, "run_role_request", run)
    values, versions = observation.observe(x, y, x[:1], config(SO_PLS, "calibration_fitted"))
    assert values.tolist() == [[1.0], [2.0], [3.0], [4.0]] and versions == {}
    ((runner, request),) = requests
    assert runner is RUNNER
    assert request["op"] == "fit" and request["method_id"] == SO_PLS and request["roles"] == ["fit_result"]
    assert request["inputs"]["blocks"] == [2, 1]
    assert request["inputs"]["X"]["data"] == x.ravel().tolist() and request["inputs"]["Y"]["data"] == y.ravel().tolist()


def test_the_cpp_observer_refuses_routes_without_a_single_owner_call(monkeypatch):
    from benchmarks.cross_binding import run_standalone_originals

    monkeypatch.setattr(run_standalone_originals, "run_role_request", lambda *_: pytest.fail("no native call"))
    x, y = np.arange(12.0).reshape(4, 3), np.ones((4, 1))
    for method, operation in ((SO_PLS, "heldout_predict"), ("models.ensembles.moment_stack", "base_oof"),
                              ("models.ensembles.moment_stack", "heldout_predict")):
        with pytest.raises(ValueError, match="supports the ON-PLS block reconstruction and the SO-PLS calibration"):
            observation.observe(x, y, x[:1], {**config(method, operation), "blocks": None})


def test_sealed_so_pls_references_carry_the_identity_of_the_live_function_they_ran():
    import sys
    from pathlib import Path

    from benchmarks.cross_binding.diagnostic_live_cases import (
        SO_PLS_HOLDOUT_CONTROL,
        SO_PLS_R_CALIBRATION,
    )
    from benchmarks.cross_binding.stage_spectral_sdk_preview import (
        OBSERVATION_REFERENCES,
    )

    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "docs" / "_extras"))
    from comparison_reference import _named_implementation, _same_reference, attach_canonical_reference

    runtime = {"R": "4.3.3", "multiblock": "0.8.10", "numpy": "2.4.6"}
    canonical = {"name": SO_PLS_R_CALIBRATION, "implementationName": "r multiblock", "language": "R",
                 "symbol": SO_PLS_R_CALIBRATION, "version": "R 4.3.3; multiblock 0.8.10"}

    def row(operator, operation, name, language):
        symbol, version = OBSERVATION_REFERENCES[operator, operation]
        return {"name": name, "symbol": symbol, "version": version.format(**runtime), "language": language}

    calibration = row("multiblock.sopls", "calibration_fitted", "R multiblock", "R")
    assert _named_implementation(calibration) and _same_reference(calibration, canonical, {})
    # The held-out NumPy sequential projection stays an analytical control, never a named third-party implementation.
    holdout = row("numpy.sopls_holdout", "heldout_predict", "NumPy", "Python")
    assert holdout["symbol"] == SO_PLS_HOLDOUT_CONTROL and not _named_implementation(holdout)
    assert not _same_reference(holdout, canonical, {})
    # The R prediction route (predict.sopls) is not a recorded SDK reference operator.
    assert {operator for operator, _ in OBSERVATION_REFERENCES} == {"multiblock.sopls", "numpy.sopls_holdout"}
    standalone = {"reference": {"name": SO_PLS_R_CALIBRATION, "language": "R", "symbol": SO_PLS_R_CALIBRATION,
                               "version": calibration["version"]}, "variants": []}
    pipeline = {"reference": {**calibration, "name": "multiblock"}, "variants": []}
    method = {"id": SO_PLS, "scenarios": [standalone], "pipelineScenarios": [pipeline],
              "validation": {"category": "reproducible_reference"}}
    attach_canonical_reference(method)
    assert method["canonicalReference"]["measurement"]["symbol"] == "multiblock::sopls"
    assert all(scenario["canonicalReferenceOperand"] == "reference" for scenario in (standalone, pipeline))


def test_stock_so_pls_warning_checks_same_fit_calibration_rows():
    from benchmarks.cross_binding.stage_spectral_sdk_preview import sopls_stock_warning

    step = {"operation": "heldout_predict", "blocks": [2, 1], "params": {"n_components_per_block": [1, 1]}}
    output = {"name": "heldout_response_values", "input_partition": "evaluate", "shape": [1, 1],
              "stock_calibration": {"sample_ids": ["one", "two"], "predicted": [[1.0], [1.5]],
                                    "fitted": [[0.75], [1.5]]}}
    run = {"recipe": {"pipeline": [step]}, "dataset": {"fit": {"sample_ids": ["one", "two"]}},
           "result": {"outputs": [output]}}
    binding = {"recipe": {"pipeline": [dict(step)]}}
    comparison = {"atol": 1e-10, "stock_calibration_delta": 0.25}
    assert "0.25" in sopls_stock_warning(run, binding, comparison)
    with pytest.raises(ValueError, match="disagrees with archive outputs"):
        sopls_stock_warning(run, binding, {**comparison, "stock_calibration_delta": 0.3})
    output["stock_calibration"]["sample_ids"].reverse()
    with pytest.raises(ValueError, match="Invalid stock SO-PLS calibration observations"):
        sopls_stock_warning(run, binding, comparison)
