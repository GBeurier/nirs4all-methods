# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Execute the standalone C ABI probe inside matched spectral SDK recipes."""

import atexit
import copy
import hashlib
import os
from pathlib import Path

import numpy as np
from n4m import roles
from nirs4all.operators.base.spectra_mixin import SpectraTransformerMixin
from nirs4all.operators.transforms import Resampler
from sklearn.base import BaseEstimator, TransformerMixin

from benchmarks.cross_binding.cpp_pipeline_reference_evidence import spectral_node
from benchmarks.cross_binding.pipeline_qualification import (
    CPP_AUGMENTATION_OPERATOR,
    CPP_ENCODER_CONTROLLER,
    CPP_EXTERNAL_PARAMETER_CONTROLLER,
    CPP_METHOD_BASIS,
    CPP_MULTIBLOCK_OPERATOR,
    CPP_REFERENCE_BASIS,
    CPP_REFERENCE_OPERATOR,
    ENCODER_KINDS,
    SDK_MIXTURE_CAPTURE,
)
from benchmarks.cross_binding.run_transform_qualification import (
    UNIT as RESAMPLER_UNIT,
)
from benchmarks.cross_binding.run_transform_qualification import (
    Float64Transformer,
    declared_unit,
    missing_splice_options,
    sdk_run_runtime,
    sdk_transform,
)
from benchmarks.cross_binding.spectral_estimator_probe import (
    DIAGNOSTIC_SYMBOLS,
    ENCODER_SYMBOL,
    OperatorProbeSession,
    probe_transform,
)

# Every option of the native resampler the qualification invokes. Archives record
# all of them, so the C++ run never depends on a native default.
RESAMPLER_OPERATOR = "MethodsSdkResampler"
RESAMPLER_OPTIONS = ("target_wavelengths", "method", "bounds_error", "axis_unit")


def missing_resampler_options(params: dict) -> list[str]:
    """Name the resampler options an archived recipe leaves implicit."""
    return [name for name in RESAMPLER_OPTIONS if name not in params]


_SESSIONS: dict = {}


def _close_sessions():
    while _SESSIONS:
        _SESSIONS.popitem()[1].__exit__(RuntimeError, None, None)


atexit.register(_close_sessions)


def probe_session(probe, method, threads):
    """A warm probe process for one method, build and environment.

    The process start, library load and device initialisation happen once,
    before the first timed call, as in the CLI operator lanes.
    """
    key = (str(probe), method, threads, tuple(sorted(os.environ.items())))
    session = _SESSIONS.get(key)
    if session is None:
        session = _SESSIONS[key] = OperatorProbeSession(warm_up=True).__enter__()
    return session


class CppProbeTransformer(TransformerMixin, BaseEstimator):
    """Forward calibration and transform matrices to the standalone C ABI probe."""

    def __init__(self, method, params, library, probe, revision, version, with_target=False,
                 output_axis=False, record_inputs=False, threads=1,
                 operator_trials=0, operator_measurements=None):
        self.method = method
        self.params = params
        self.library = library
        self.probe = probe
        self.revision = revision
        self.version = version
        self.with_target = with_target
        self.output_axis = output_axis
        self.record_inputs = record_inputs
        self.threads = threads
        self.operator_trials = operator_trials
        self.operator_measurements = operator_measurements

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.target_tags.required = self.with_target
        return tags

    def fit(self, X, y=None, *, X_target=None, axis=None):
        self.calibration_ = np.asarray(X, dtype=np.float64).copy()
        self.domain_ = None if X_target is None else np.asarray(X_target, dtype=np.float64).copy()
        self.axis_ = None if axis is None else np.asarray(axis, dtype=np.float64).copy()
        if self.record_inputs:
            Float64Transformer._record("fit", self.calibration_)
            if self.domain_ is not None:
                Float64Transformer._record("target-domain", self.domain_)
            if self.axis_ is not None:
                Float64Transformer._record("fit-axis", self.axis_)
        self.target_ = None
        if self.with_target:
            if y is None:
                raise ValueError(f"{self.method}: SDK omitted the calibration target")
            self.target_ = _target_matrix(y).copy()
            Float64Transformer._record("fit-target", self.target_)
        return self

    def transform(self, X, *, evaluation_target=None):
        if self.record_inputs:
            Float64Transformer._record("transform", X)
            if evaluation_target is not None:
                Float64Transformer._record("transform-condition", evaluation_target)
        session = probe_session(self.probe, self.method, self.threads)
        try:
            values, _ = probe_transform(
                Path(self.probe), Path(self.library), self.revision, self.version, self.method,
                self.params, self.calibration_, X, self.target_, self.axis_, self.output_axis,
                evaluation_target=evaluation_target, target_domain=self.domain_, threads=self.threads,
                operator_trials=max(self.operator_trials, 1),
                operator_measurements=self.operator_measurements,
                session=session,
            )
        except BaseException:
            # A refused or failed request ends the probe process; start a new one next time.
            _SESSIONS.pop(next(k for k, v in _SESSIONS.items() if v is session), None)
            session.__exit__(RuntimeError, None, None)
            raise
        if self.output_axis:
            values, axis = values
            self.fit_result_ = {"axis": axis}
        return values

    def transform_with_d(self, X, d):
        return self.transform(X, evaluation_target=_target_matrix(d))


class CppProbeSplice(SpectraTransformerMixin):
    """Pass the SDK's wavelength metadata to the native splice operator."""

    def __init__(self, transformer):
        self.transformer = transformer

    def fit(self, X, y=None, wavelengths=None):
        super().fit(X, y, wavelengths=wavelengths)
        self.transformer.fit(X, axis=wavelengths)
        return self

    def _transform_impl(self, X, wavelengths):
        if not np.array_equal(wavelengths, self.transformer.axis_):
            raise ValueError("The splice transform received different wavelengths from the fitted axis")
        return self.transformer.transform(X)


class CppProbeResampler(Resampler):
    """Run the native resampler through the C ABI probe under the SDK resampler controller.

    The controller labels the resampled dataset from ``interpolator_params_``. That
    attribute is filled only from the axis the owner publishes in its fit result,
    never from the recipe, so an owner axis that differs from the request reaches
    the comparison. ``cpp`` carries the probe invocation; the recipe options keep
    the ``MethodsSdkResampler`` signature, and ``axis_unit`` is forwarded as
    declared (the SDK supplies cm-1 wavelengths) and never inferred.
    """

    def __init__(self, target_wavelengths=None, method="linear", bounds_error=False, axis_unit=None, cpp=None):
        super().__init__(target_wavelengths=target_wavelengths, method=method, bounds_error=bounds_error)
        self.axis_unit = axis_unit
        self.cpp = cpp

    def fit(self, X, y=None, wavelengths=None):
        if wavelengths is None:
            raise ValueError("The SDK resampler controller supplied no fit wavelengths")
        params = {
            "target_wavelengths": np.asarray(self.target_wavelengths, dtype=np.float64),
            "method": self.method,
            "bounds_error": self.bounds_error,
            **declared_unit(self.axis_unit, RESAMPLER_UNIT),
        }
        self.transformer_ = CppProbeTransformer(
            params=params, output_axis=True, record_inputs=True, **self.cpp,
        ).fit(X, axis=wavelengths)
        return self

    def transform(self, X):
        values = self.transformer_.transform(X)
        axis = np.asarray(self.transformer_.fit_result_["axis"], dtype=np.float64)
        Float64Transformer._record("fit-result-axis", axis)
        self.interpolator_params_ = {"target_wavelengths": axis}
        return values


def _target_matrix(values):
    array = np.asarray(values, dtype=np.float64)
    return array[:, None] if array.ndim == 1 else array


def _fingerprint(matrix):
    values = np.ascontiguousarray(matrix, dtype="<f8")
    return {"shape": list(values.shape), "raw_f64le_sha256": hashlib.sha256(values.tobytes()).hexdigest()}


def run_spectral_pipeline(method, archive, inputs, build, sdk_runtime, *, as_reference=True):
    recipe = copy.deepcopy(archive["recipe"])
    metadata = build["metadata"]
    probe = {"library": str(build["library_path"]), "probe": str(build["probe"]),
             "revision": metadata["library_revision"], "version": metadata["library_version"]}
    node = spectral_node(recipe)
    if node == "augmenter":
        recipe["pipeline"][1].update(operator=CPP_AUGMENTATION_OPERATOR, method=method,
                                     library_version=metadata["library_version"])
        if recipe["pipeline"][0]["operator"] == "qualification_mix_calibration":
            from benchmarks.cross_binding.run_mixup_qualification import sdk_mixture

            if "role_runner" not in build:
                raise ValueError(f"{method}: mixture qualification requires --cpp-role-runner")
            recipe["pipeline"][1]["lineage_observation"] = "joint-target-identity-basis-v1"
            output, route, elapsed = sdk_mixture(archive["run"]["scenario"], inputs, recipe,
                                                 native_runner=build["role_runner"])
            metadata = {**metadata, "native_probe_sha256": build["role_runner_sha256"]}
        elif recipe["pipeline"][2]["operator"] == SDK_MIXTURE_CAPTURE:
            # The SDK's own supervised mixture controller runs unchanged; its one role call is
            # executed by the standalone C ABI role runner and its arguments are recorded.
            from benchmarks.cross_binding.sdk_mixture_route import (
                sdk_mixture as sdk_step_mixture,
            )

            if "role_runner" not in build:
                raise ValueError(f"{method}: mixture qualification requires --cpp-role-runner")
            output, route, elapsed, calls = sdk_step_mixture(archive["run"]["scenario"], inputs, recipe,
                                                             native_runner=build["role_runner"])
            metadata = {**metadata, "native_probe_sha256": build["role_runner_sha256"],
                        "symbol": "n4m_procedure_run (return_lineage)"}
            return _spectral_observation(archive, recipe, output, route, elapsed, metadata, sdk_runtime,
                                         calls, as_reference=as_reference)
        else:
            from benchmarks.cross_binding.run_augmentation_qualification import (
                sdk_augmentation,
            )

            output, route, elapsed = sdk_augmentation(archive["run"]["scenario"], inputs, recipe, native_probe=probe)
        calls = [{"call": "augment", **_fingerprint(inputs["fit"]["x"])}]
        return _spectral_observation(archive, recipe, output, route, elapsed, metadata, sdk_runtime,
                                     calls, as_reference=as_reference)
    if node == "observer":
        from benchmarks.cross_binding.run_multiblock_observation_sdk import (
            FIT_RESULT_OBSERVATIONS,
            sdk_observe,
        )

        step = recipe["pipeline"][0]
        runner = None
        if (method, step["operation"]) in FIT_RESULT_OBSERVATIONS:
            if "role_runner" not in build:
                raise ValueError(f"{method}: the fit-result observation requires --cpp-role-runner")
            runner = build["role_runner"]
            metadata = {**metadata, "native_probe_sha256": build["role_runner_sha256"],
                        "symbol": FIT_RESULT_OBSERVATIONS[method, step["operation"]]}
        if step["operation"] == "heldout_predict":
            metadata = {**metadata, "symbol": DIAGNOSTIC_SYMBOLS[method]}
        step.update(operator=CPP_MULTIBLOCK_OPERATOR, method=method, library_version=metadata["library_version"])
        output, route, elapsed, _ = sdk_observe(archive["run"]["scenario"], inputs, recipe, native_probe=probe,
                                                native_runner=runner)
        calls = [{"call": "fit-observe", **_fingerprint(inputs["fit"]["x"])}]
        if step["operation"] == "heldout_predict":
            calls.extend([{"call": "fit-target", **_fingerprint(_target_matrix(inputs["fit"]["y"]))},
                          {"call": "predict", **_fingerprint(inputs["evaluate"]["x"])}])
        return _spectral_observation(archive, recipe, output, route, elapsed, metadata, sdk_runtime,
                                     calls, as_reference=as_reference)
    tested, _ = recipe["pipeline"]
    domain = tested.get("controller")
    if domain == CPP_ENCODER_CONTROLLER:
        tested["encoding_kind"] = ENCODER_KINDS[tested["operator"]]
        metadata = {**metadata, "symbol": ENCODER_SYMBOL}
    splice = tested["operator"] == "MethodsSdkSplice"
    if splice and (missing := missing_splice_options(tested["params"])):
        raise ValueError(f"{method}/{archive['run']['scenario']}: the archived splice recipe omits {missing}; "
                         "the C++ run will not infer native defaults")
    resampler = tested["operator"] == RESAMPLER_OPERATOR
    if resampler and (missing := missing_resampler_options(tested["params"])):
        raise ValueError(f"{method}/{archive['run']['scenario']}: the archived resampler recipe omits {missing}; "
                         "the C++ run will not infer native defaults")
    role = None if domain or splice or resampler else getattr(roles, tested["operator"].rsplit(".", 1)[-1])
    with_target = role is not None and role.input_requirements()["y"] == "required"
    target = inputs["fit"].get("y") if with_target else None
    if with_target and target is None:
        raise ValueError(f"{method}/{archive['run']['scenario']}: the role requires calibration targets")
    tested["operator"] = CPP_REFERENCE_OPERATOR
    tested["method"] = method
    tested["library_version"] = metadata["library_version"]
    recorded_calls = []
    Float64Transformer.input_digests = recorded_calls
    try:
        label = archive["run"]["scenario"]
        if domain:
            from benchmarks.cross_binding.run_domain_transform_qualification import (
                sdk_run,
            )

            output, route, elapsed = sdk_run(label, inputs, recipe, native_probe=probe)
        elif splice:
            output, route, elapsed = sdk_transform(label, inputs, recipe, estimator_factory=lambda _, params:
                CppProbeSplice(CppProbeTransformer(method, params, **probe, record_inputs=True)))
        elif resampler:
            output, route, elapsed = sdk_transform(label, inputs, recipe, estimator_factory=lambda _, params:
                CppProbeResampler(**params, cpp={"method": method, **probe}))
        else:
            output, route, elapsed = sdk_transform(label, inputs, recipe, estimator_factory=lambda _, params:
                CppProbeTransformer(method, params, **probe, with_target=with_target))
    finally:
        Float64Transformer.input_digests = None
    fit = _fingerprint(inputs["fit"]["x"])
    if [item for item in recorded_calls if item["call"] == "fit"] != [{"call": "fit", **fit}]:
        raise ValueError(f"{method}/{archive['run']['scenario']}: SDK passed unexpected calibration rows")
    if domain in {"qualification_paired_calibration", CPP_EXTERNAL_PARAMETER_CONTROLLER}:
        from benchmarks.cross_binding.run_domain_transform_qualification import (
            aligned_values,
        )

    if domain == "qualification_paired_calibration":
        paired = aligned_values(inputs["fit"]["sample_ids"], inputs["target_domain"], "x")
        if [item for item in recorded_calls if item["call"] == "target-domain"] != [
            {"call": "target-domain", **_fingerprint(paired)}
        ]:
            raise ValueError(f"{method}/{label}: SDK passed unexpected target calibration pairs")
    if domain == CPP_EXTERNAL_PARAMETER_CONTROLLER:
        fit_ids = inputs["fit"]["sample_ids"]
        apply_ids = fit_ids + inputs["evaluate"]["sample_ids"]
        fitted = _target_matrix(aligned_values(fit_ids, inputs["calibration_d"], "values"))
        applied = _target_matrix(aligned_values(apply_ids, inputs["all_d"], "values"))
        if [item for item in recorded_calls if item["call"] in {"fit-target", "transform-condition"}] != [
            {"call": "fit-target", **_fingerprint(fitted)}, {"call": "transform-condition", **_fingerprint(applied)}
        ]:
            raise ValueError(f"{method}/{label}: SDK passed unexpected external parameter values")
    if (splice or resampler or domain == "qualification_axis_conversion") and [
        item for item in recorded_calls if item["call"] == "fit-axis"
    ] != [{"call": "fit-axis", **_fingerprint(inputs["fit"]["axis"])}]:
        raise ValueError(f"{method}/{label}: SDK passed unexpected fitted wavelengths")
    if resampler and [item for item in recorded_calls if item["call"] == "fit-result-axis"] != [
        {"call": "fit-result-axis", **_fingerprint(np.asarray(tested["params"]["target_wavelengths"]))}
    ]:
        # The owner publishes the resampled grid; the recipe only requests it.
        raise ValueError(f"{method}/{label}: the owner published a different resampled axis than the request")
    if target is not None:
        # The legacy SDK stores the numeric regression target in binary32
        # before delivering it to the float64 transformer.
        expected = {"call": "fit-target", **_fingerprint(_target_matrix(np.asarray(target, dtype=np.float32)))}
        if [item for item in recorded_calls if item["call"] == "fit-target"] != [expected]:
            raise ValueError(f"{method}/{archive['run']['scenario']}: SDK passed unexpected calibration targets")
    evaluation = _fingerprint(inputs["evaluate"]["x"])
    combined = _fingerprint(inputs["fit"]["x"] + inputs["evaluate"]["x"])
    if not any(item in recorded_calls for item in ({"call": "transform", **evaluation}, {"call": "transform", **combined})):
        raise ValueError(f"{method}/{archive['run']['scenario']}: SDK never transformed the declared held-out inputs")
    return _spectral_observation(archive, recipe, output, route, elapsed, metadata, sdk_runtime, recorded_calls,
                                 as_reference=as_reference, with_target=with_target)


def _spectral_observation(archive, recipe, output, route, elapsed, metadata, sdk_runtime, recorded_calls, *,
                          as_reference, with_target=False):
    return {
        "id": "cpp-sdk-reference" if as_reference else "cpp-sdk-method",
        "mode": "in-n4a", "role": "reference" if as_reference else "methods",
        "recipe": recipe, "outputs": [output],
        "runtime": {**sdk_run_runtime(sdk_runtime, route, elapsed), **metadata,
                    "evidence_basis": CPP_REFERENCE_BASIS if as_reference else CPP_METHOD_BASIS,
                    "implementation_language": "C++",
                    "build_profile": "dev-release", "native_library_sha256": metadata["library_sha256"],
                    "source_archive_sha256": archive["sha256"], "dataset_sha256": archive["datasetSha256"],
                    "estimator_calls": recorded_calls,
                    **({"calibration_target_profile": "legacy-sdk-numeric-binary32"} if with_target else {})},
    }


def uses_specialized_spectral_adapter(archive):
    if archive["recipe"]["language"] != "Python":
        return False
    step = archive["recipe"]["pipeline"][0]
    return (spectral_node(archive["recipe"]) in {"augmenter", "domain-transform", "observer"}
            or step.get("operator") in {"MethodsSdkSplice", RESAMPLER_OPERATOR})
