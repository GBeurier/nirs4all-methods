"""Locate and drive the standalone C ABI estimator probe on Linux."""

from __future__ import annotations

import os
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from select import select
from statistics import median
from tempfile import TemporaryFile

import numpy as np

from benchmarks.cross_binding.pipeline_qualification import (
    ENCODER_METHOD as ENCODER_METHOD,
)

SOURCE = Path(__file__).with_suffix(".cpp")
SYMBOL = "n4m_estimator_fit + n4m_estimator_transform"
EPO_METHOD = "preprocessing.orthogonalization.epo"
EPO_SYMBOL = (
    "n4m_domain_adaptation_epo_fit + n4m_domain_adaptation_epo_transform_with_d"
)
ENCODER_SYMBOL = "n4m_decomposition_spectral_fit + n4m_decomposition_spectral_transform"
INTRINSIC_PROCEDURES = frozenset(
    {
        "diagnostics.local_density",
        "diagnostics.pca_reference_qc",
        "diagnostics.spectral_events_qc",
        "diagnostics.spectral_noise_proxy",
        "diagnostics.spectral_population_events_qc",
        "diagnostics.spectral_reference_qc",
        "diagnostics.approximate_press",
        "diagnostics.model_selection",
        "diagnostics.pls_diagnostics",
        "diagnostics.pls_monitoring",
    }
)
DIAGNOSTIC_SYMBOLS = {
    **{
        method: f"n4m_procedure_run ({method.split('.')[-1]})"
        for method in INTRINSIC_PROCEDURES
    },
    "model_selection.relative_gain": "n4m_ranking_relative_gain_v1",
    "model_selection.ranking": "n4m_ranking_compute_v1 (complete blocks)",
    "diagnostics.variance_components": "n4m_stats_variance_components_reml + n4m_stats_variance_components_intervals",
    "models.specialized.missing_aware_nipals": "n4m_estimators_missing_aware_nipals_fit + n4m_estimator_fit + n4m_estimator_predict",
    "models.multiblock.so_pls": "n4m_estimators_so_pls_fit + n4m_model_from_method_result + n4m_model_predict",
    "diagnostics.explain.linear_shap": "n4m_explain_linear_v1",
    "diagnostics.factor_association_exact": "n4m_stats_factor_association_exact",
    "diagnostics.adjusted_rand_index": "n4m_preflight_adjusted_rand_index",
    "diagnostics.bh_adjust": "n4m_stats_bh_adjust",
    "diagnostics.cluster_jaccard_matrix": "n4m_cluster_jaccard_matrix",
    "diagnostics.correlation_test": "n4m_stats_correlation_test",
    "diagnostics.pca_monitor": "n4m_stats_pca_monitor",
    "diagnostics.permanova": "n4m_stats_permanova + n4m_stats_permanova_freedman_lane",
    "diagnostics.permdisp": "n4m_stats_permdisp",
    "diagnostics.energy_distance": "n4m_stats_energy_distance",
    "diagnostics.regression_metrics": "n4m_metrics_regression_metrics_* (eight NIRS regression metrics)",
    "utilities.ragged_summary": "n4m_procedure_run (ragged_summary)",
    "utilities.sweep": "n4m_model_selection_sweep_run",
    "utilities.transfer_metrics": "n4m_domain_adaptation_transfer_metrics_compute_v2",
    "utilities.moments": "n4m_lowlevel_moments_compute + n4m_lowlevel_moments_subset_compute",
    "utilities.hotelling_t2": "n4m_outlier_detection_hotelling_t2",
    "utilities.q_residuals": "n4m_outlier_detection_q_residuals",
    "diagnostics.group_means": "n4m_stats_group_means",
    "diagnostics.holm_adjust": "n4m_preflight_holm_adjust",
    "diagnostics.linear_sum_assignment": "n4m_linear_sum_assignment",
    "diagnostics.regression_scores": "n4m_stats_regression_scores",
}
MASK_METHODS = frozenset(
    {
        "filters.composite",
        "filters.high_leverage",
        "filters.spectral_quality",
        "filters.x_outlier",
        "filters.y_outlier",
    }
)
TIMING_SCOPE = "Native estimator construction, fit, transform and fitted-axis retrieval when requested"


class UnsupportedProfile(RuntimeError):
    """The standalone probe does not implement this profile."""


_native_clock: list[float] | None = None


@contextmanager
def native_clock():
    """Collect the in-process milliseconds reported by every probe call in the block.

    The probe clocks its own work after reading its request, so the collected
    values exclude process startup and data transfer.
    """
    global _native_clock
    previous, _native_clock = _native_clock, []
    try:
        yield _native_clock
    finally:
        _native_clock = previous


def transform_symbol(method: str, inputs: dict) -> str:
    """Identify the native lifecycle used by the transform probe."""
    if method == EPO_METHOD and "y_eval" in inputs:
        return EPO_SYMBOL
    if method == ENCODER_METHOD:
        return ENCODER_SYMBOL
    if method.startswith("augmentation."):
        outputs = "X, Y" if "y" in inputs else "X"
        return f"n4m_procedure_run + n4m_method_result_get_double_matrix({outputs})"
    if method == "filters.composite":
        return "n4m_outlier_detection_high_leverage_fit + n4m_outlier_detection_composite_apply"
    if method in MASK_METHODS:
        return "n4m_estimator_fit + n4m_estimator_apply_mask"
    return DIAGNOSTIC_SYMBOLS.get(method, SYMBOL)


def find_probe(library: Path) -> Path:
    """Locate the probe in the same Linux CMake build as the shared library."""
    if sys.platform != "linux":
        raise RuntimeError(
            "The spectral C ABI probe currently requires a Linux release build"
        )
    build = library.parents[2]
    probe = build / "bench/cpp/n4m_spectral_estimator_probe"
    if not probe.is_file() or not os.access(probe, os.X_OK):
        raise RuntimeError(
            f"Missing executable {probe}. Enable -DN4M_BUILD_BENCH=ON "
            "and build the n4m_spectral_estimator_probe target."
        )
    return probe


def _scalar(value: object) -> str:
    if isinstance(value, (bool, np.bool_)):
        return str(int(value))
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        return str(float(value))
    if (
        isinstance(value, str)
        and value
        and not any(character.isspace() for character in value)
    ):
        return value
    raise UnsupportedProfile(f"Unsupported parameter value {value!r}")


def _matrix(values: np.ndarray | None) -> str:
    if values is None:
        return "0 0"
    values = np.asarray(values, dtype=np.float64)
    if values.ndim == 1:
        values = values.reshape(-1, 1)
    rows, cols = values.shape
    return f"{rows} {cols} " + " ".join(map(str, values.ravel()))


class OperatorProbeSession:
    """Keep one probe process warm while alternating native and reference blocks."""

    def __init__(self, *, env=None, include_fit=True, warm_up=False):
        self.env = env
        self.include_fit = include_fit
        self.warm_up = warm_up
        self.process = None
        self.command = None

    def __enter__(self):
        self.errors = TemporaryFile()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        try:
            if self.process is not None:
                try:
                    self.process.stdin.close()
                    status = self.process.wait(timeout=10)
                    if status and exc_type is None:
                        self._failed_response()
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
                    if exc_type is None:
                        raise
                finally:
                    self.process.stdout.close()
        finally:
            self.errors.close()

    def _failed_response(self):
        status = self.process.wait(timeout=10)
        self.errors.seek(0)
        message = self.errors.read().decode(errors="replace").strip()
        if status == 2:
            raise UnsupportedProfile(message)
        raise RuntimeError(f"The operator probe session returned {status}: {message}")

    def request(self, command, payload, trials, env):
        if trials < 1:
            raise ValueError("An operator request needs at least one call")
        if self.process is None:
            child_env = dict(env if env is not None else (os.environ if self.env is None else self.env))
            child_env["N4M_PROBE_OPERATOR_SESSION"] = "1"
            self.process = subprocess.Popen(
                command, env=child_env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.errors,
            )
            self.command = command
            if self.warm_up:
                # Keep library loading and device initialisation out of the first timed call.
                self._exchange(payload, 1)
        elif self.command != command:
            raise ValueError("A probe session serves a single method, build and role")
        return self._exchange(payload, trials)

    def _exchange(self, payload, trials):
        data = payload.encode()
        self.process.stdin.write(f"{trials} {len(data)} {int(self.include_fit)}\n".encode() + data)
        self.process.stdin.flush()
        if not select([self.process.stdout], [], [], 60)[0]:
            raise TimeoutError("The operator probe session did not finish its timed request")
        header = self.process.stdout.readline()
        if not header:
            self._failed_response()
        size = int(header)
        response = self.process.stdout.read(size)
        if len(response) != size:
            self._failed_response()
        return response.decode()


def probe_transform(
    probe: Path,
    library: Path,
    revision: str,
    version: str,
    method: str,
    parameters: dict,
    train: np.ndarray,
    evaluation: np.ndarray | None,
    target: np.ndarray | None,
    axis: np.ndarray | None,
    output_axis: bool,
    evaluation_target: np.ndarray | None = None,
    *,
    target_domain: np.ndarray | None = None,
    env: dict[str, str] | None = None,
    threads: int | None = None,
    role: str = "transform",
    labels: np.ndarray | None = None,
    sample_weights: np.ndarray | None = None,
    fold_ids: np.ndarray | None = None,
    feature_groups: np.ndarray | None = None,
    block_sizes: np.ndarray | None = None,
    stderr: list[str] | None = None,
    operator_trials: int = 0,
    operator_measurements: list[float] | None = None,
    session: OperatorProbeSession | None = None,
) -> tuple[np.ndarray | tuple[np.ndarray, np.ndarray], float]:
    """Return native outputs and elapsed milliseconds measured inside the process."""
    axis_values = () if axis is None else axis
    lines = [
        _matrix(train),
        _matrix(evaluation),
        _matrix(target),
        _matrix(evaluation_target),
        _matrix(target_domain),
        f"{len(axis_values)} " + " ".join(map(str, axis_values)),
        str(int(output_axis)),
        str(len(parameters)),
    ]
    for name, value in parameters.items():
        if isinstance(value, (tuple, list, np.ndarray)):
            tokens = [str(len(value)), *map(_scalar, value)]
        else:
            tokens = [_scalar(value)]
        lines.append(" ".join([name, *tokens]))
    block_roles = {"predict", "on_pls_scores", "on_pls_reconstruction"}
    if (role != "predict" and feature_groups is not None) or (
        role not in block_roles and block_sizes is not None
    ):
        raise UnsupportedProfile(
            "The probe accepts feature groups and blocks for prediction"
        )
    command = [str(probe), method]
    if role != "transform":
        if threads is None:
            raise ValueError("Specify the context thread count for a prediction role")
        fit_vectors = (labels, sample_weights)
        if role == "selected_indices":
            fit_vectors = (*fit_vectors, fold_ids)
        elif fold_ids is not None:
            raise UnsupportedProfile(
                "The probe accepts fold IDs for selected-index profiles"
            )
        if role == "predict":
            fit_vectors = (*fit_vectors, feature_groups)
        if role in block_roles:
            fit_vectors = (*fit_vectors, block_sizes)
        for values in fit_vectors:
            encoded = [] if values is None else list(map(_scalar, values))
            lines.append(" ".join([str(len(encoded)), *encoded]))
    elif labels is not None or sample_weights is not None or fold_ids is not None:
        raise UnsupportedProfile(
            "The transform protocol excludes labels, weights and fold IDs"
        )
    if threads is not None:
        command.append(str(threads))
    if role != "transform":
        command.append(role)
    request = "\n".join(lines) + "\n"
    if session is not None:
        if threads is None or stderr is not None:
            raise ValueError("Operator sessions require an explicit thread count and use their own diagnostic capture")
        report = session.request(command, request, operator_trials, env).splitlines()
    else:
        if operator_trials:
            env = dict(os.environ if env is None else env, N4M_PROBE_OPERATOR_TRIALS=str(operator_trials))
        result = subprocess.run(
            command, env=env, check=False, input=request, capture_output=True, text=True, timeout=60,
        )
        if result.returncode == 2:
            raise UnsupportedProfile(result.stderr.strip())
        result.check_returncode()
        if stderr is not None:
            stderr.append(result.stderr)
        report = result.stdout.splitlines()
    offset = 0
    timings = []
    previous = None
    for _trial in range(operator_trials or 1):
        loaded_library, loaded_revision, loaded_version, metrics = report[offset:offset + 4]
        if (Path(loaded_library).resolve(), loaded_revision, loaded_version) != (
            library.resolve(), revision, version,
        ):
            raise RuntimeError("C ABI probe loaded a different library from the expected build")
        elapsed, rows, columns, axis_size = metrics.split()
        count = int(axis_size)
        size = int(rows) * int(columns) + count
        values = report[offset + 4:offset + 4 + size]
        if len(values) != size or bool(count) != output_axis:
            raise RuntimeError("C ABI probe returned an inconsistent result shape")
        output_identity = (rows, columns, axis_size, values)
        if previous is not None and previous != output_identity:
            raise RuntimeError("C ABI probe trials did not reproduce the same outputs")
        previous = output_identity
        offset += 4 + size
        timings.append(float(elapsed))
    if offset != len(report):
        raise RuntimeError("Unexpected trailing native probe output")
    if operator_measurements is not None:
        operator_measurements.extend(timings)
    output = np.asarray(values, dtype=np.float64)
    transformed = output[: output.size - count].reshape(int(rows), int(columns))
    data = (transformed, output[-count:]) if output_axis else transformed
    # A block of repeated calls reports the mean call time, the statistic of the reference arms.
    elapsed = (
        sum(timings) / len(timings) if session is not None
        else median(timings[1:] if operator_trials else timings)
    )
    if _native_clock is not None:
        _native_clock.append(elapsed)
    return data, elapsed
