# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Use the standalone C ABI prediction probe at the estimator node of an SDK recipe."""

import copy
import hashlib
from importlib.metadata import version
from pathlib import Path

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin

from benchmarks.cross_binding.pipeline_qualification import (
    CPP_METHOD_BASIS,
    CPP_PREDICTION_OPERATOR,
    prediction_runtime_identity,
)
from benchmarks.cross_binding.run_prediction_qualification import (
    archived_refit_sample_weight,
    sdk_model,
    sdk_predictions,
)
from benchmarks.cross_binding.run_standalone_originals import (
    mat,
    matrix_of,
    run_role_request,
)
from benchmarks.cross_binding.run_transform_qualification import sdk_run_runtime
from benchmarks.cross_binding.spectral_estimator_probe import probe_transform


class CppAffineStackCompression(RegressorMixin, BaseEstimator):
    """Use the native affine compression call and apply its fitted coefficients."""

    def __init__(self, parameters, runner):
        self.parameters = parameters
        self.runner = runner

    def fit(self, X, y):
        method = "aom_pop.linear_stack_compress"
        request = {"id": method, "method_id": method, "op": "linear_stack_compress"}
        request.update(
            {key: mat(np.atleast_2d(value)) for key, value in self.parameters.items()}
        )
        result = run_role_request(self.runner, request)
        self.coefficients_ = matrix_of(result["coefficients"])
        self.intercept_ = matrix_of(result["intercept"])
        self.flatten_ = np.ndim(y) == 1
        return self

    def predict(self, X):
        values = X @ self.coefficients_ + self.intercept_
        return values.ravel() if self.flatten_ and values.shape[1] == 1 else values


class CppProbeRegressor(RegressorMixin, BaseEstimator):
    """Send each prediction and its SDK-selected calibration to the C++ probe."""

    def __init__(self, method, parameters, probe, library, revision, version, threads):
        self.method = method
        self.parameters = parameters
        self.probe = probe
        self.library = library
        self.revision = revision
        self.version = version
        self.threads = threads

    def fit(self, X, y, *, sample_weight=None, feature_groups=None, blocks=None, X_target=None):
        self.x_fit_ = np.array(X, copy=True)
        self.y_fit_ = np.array(y, copy=True)
        self.sample_weight_ = sample_weight
        self.feature_groups_ = feature_groups
        self.blocks_ = blocks
        self.x_target_ = None if X_target is None else np.asarray(X_target)
        return self

    def predict(self, X):
        values, _ = probe_transform(
            Path(self.probe), Path(self.library), self.revision, self.version,
            self.method, self.parameters, self.x_fit_, X, self.y_fit_, None, False,
            target_domain=self.x_target_, sample_weights=self.sample_weight_,
            feature_groups=self.feature_groups_, block_sizes=self.blocks_,
            threads=self.threads, role="predict",
        )
        return values.ravel() if self.y_fit_.ndim == 1 and values.shape[1] == 1 else values


def _sdk_predictions(method, scenario, inputs, recipe, build):
    metadata = build["metadata"]

    def model_factory(node):
        parameters = {key: value for key, value in node["params"].items() if key not in {"blocks", "feature_groups"}}
        return CppProbeRegressor(
            method, parameters, str(build["probe"]), str(build["library_path"]), metadata["library_revision"],
            metadata["library_version"], metadata["effective_threads"],
        )

    return sdk_predictions(scenario, inputs, recipe, model_factory=model_factory, record_refit_inputs=True)


def _require_archived_sdk(run, sdk_runtime):
    fields = ("sdk", "sdk_version", "sdk_git_commit", "python", "numpy")
    recorded = prediction_runtime_identity(run["runtime"])
    if (any(recorded.get(key) != sdk_runtime.get(key) for key in fields)
            or sdk_runtime.get("sdk_source_dirty") is not False or recorded.get("sdk_source_dirty") is True):
        raise ValueError(f"{run['scenario']}: source replay requires the recorded SDK")
    for key, package in (("scikit_learn", "scikit-learn"), ("scipy", "scipy")):
        if key in recorded and recorded[key] != version(package):
            raise ValueError(f"{run['scenario']}: source replay requires {package} {recorded[key]}")


def replay_sdk_prediction_source(archive, inputs, sdk_runtime):
    """Reproduce the exact archived SDK result and capture the inputs to its final fit."""
    run = archive["run"]
    _require_archived_sdk(run, sdk_runtime)
    if archive["recipe"]["pipeline"][-1].get("qualification_route") == "sdk":
        from benchmarks.cross_binding.run_aom_sdk_qualification import (
            model_factory as original_model,
        )
    else:
        original_model = sdk_model
    fresh = sdk_predictions(run["scenario"], inputs, archive["recipe"], model_factory=original_model,
                            record_refit_inputs=True)
    if any(fresh[key] != archive["result"][key] for key in ("outputs", "metrics")):
        raise ValueError(f"{run['scenario']}: source replay did not reproduce the archived results")
    return fresh



def run_prediction(method, archive, reference, inputs, build, sdk_runtime):
    """Replay the recorded SDK graph with C++ as its learner and attest the actual refit inputs."""
    recipe = copy.deepcopy(archive["recipe"])
    runtime = archive["run"]["runtime"]
    scenario = archive["run"]["scenario"]
    metadata = build["metadata"]
    source_inputs = runtime.get("effective_input_sha256")
    if source_inputs is not None:
        _require_archived_sdk(archive["run"], sdk_runtime)
    result = _sdk_predictions(method, scenario, inputs, recipe, build)
    inputs_observed = result["effective_input_sha256"]
    source_replay = None
    proof = {}
    if source_inputs is None:
        source_replay = replay_sdk_prediction_source(archive, inputs, sdk_runtime)
        source_inputs = source_replay["effective_input_sha256"]
        replay = {"sourceArchiveSha256": archive["sha256"]}
        if reference is not None:
            reference_replay = replay_sdk_prediction_source(reference, inputs, sdk_runtime)
            if reference_replay["effective_input_sha256"] != source_inputs:
                raise ValueError(f"{method}/{scenario}: the source replays used different effective inputs")
            if (
                reference_replay.get("effective_refit_sample_weight")
                != source_replay.get("effective_refit_sample_weight")
            ):
                raise ValueError(f"{method}/{scenario}: the source replays used different calibration weights")
            replay["referenceArchiveSha256"] = reference["sha256"]
        proof["input_replay"] = replay
    if inputs_observed != source_inputs:
        raise ValueError(f"{method}/{scenario}: C++ prediction used different effective inputs")
    weights = {}
    if recipe.get("fit_influence"):
        expected_weights = (
            archived_refit_sample_weight(archive, inputs)[0]
            if source_replay is None else source_replay.get("effective_refit_sample_weight")
        )
        if (expected_weights is None or len(expected_weights) != len(inputs["fit"]["sample_ids"])
                or expected_weights != result.get("effective_refit_sample_weight")):
            raise ValueError(f"{method}/{scenario}: C++ received different calibration weights")
        weight_bytes = np.asarray(expected_weights, dtype="<f8").tobytes()
        weights["sample_weight_sha256"] = hashlib.sha256(weight_bytes).hexdigest()

    learner = recipe["pipeline"][-1]
    learner.update(operator=CPP_PREDICTION_OPERATOR, method=method, library_version=metadata["library_version"])
    return {
        "id": "cpp-sdk-method", "mode": "in-n4a", "role": "methods",
        "recipe": recipe, "outputs": result["outputs"], "metrics": result["metrics"],
        "runtime": {**sdk_run_runtime(sdk_runtime, result["engine_receipt"], result["elapsed_ms"]),
                    **metadata, "evidence_basis": CPP_METHOD_BASIS, "implementation_language": "C++",
                    "symbol": "n4m_estimator_fit + n4m_estimator_predict",
                    "scikit_learn": version("scikit-learn"), "scipy": version("scipy"),
                    "build_profile": "dev-release", "native_library_sha256": metadata["library_sha256"],
                    "source_archive_sha256": archive["sha256"], "dataset_sha256": archive["datasetSha256"],
                    "effective_input_sha256": inputs_observed, **weights, **proof},
    }


def replay_prediction(scenario, inputs, recipe, archived, current, library):
    """Recreate a sealed C++ prediction using its recorded SDK and native probe."""
    from benchmarks.cross_binding.qualify_spectral_variants import identify_build

    method = recipe["pipeline"][-1]["method"]
    fields = ("sdk", "sdk_version", "sdk_git_commit", "sdk_source_dirty", "python", "numpy")
    if any(current.get(key) != archived.get(key) for key in fields):
        raise ValueError(f"{scenario}: replay requires the recorded SDK environment")
    for key, package in (("scikit_learn", "scikit-learn"), ("scipy", "scipy")):
        if key in archived and archived[key] != version(package):
            raise ValueError(f"{scenario}: replay requires {package} {archived[key]}")
    build = identify_build(library.parents[3], "native_c_abi", "dev-release", archived["library_revision"])
    if any(build["metadata"][key] != archived[key] for key in ("native_probe_sha256", "library_version")):
        raise ValueError(f"{scenario}: replay requires the recorded C++ probe")
    value = _sdk_predictions(method, scenario, inputs, recipe, build)
    if value["effective_input_sha256"] != archived["effective_input_sha256"]:
        raise ValueError(f"{scenario}: replay changed the effective C++ refit inputs")
    if (expected := archived.get("sample_weight_sha256")) is not None:
        supplied = np.asarray(value.get("effective_refit_sample_weight"), dtype="<f8")
        if hashlib.sha256(supplied.tobytes()).hexdigest() != expected:
            raise ValueError(f"{scenario}: replay changed the effective C++ refit weights")
    return value
