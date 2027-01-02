"""Measure live spectral and preprocessing references on generated spectra."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import platform
import subprocess
import sys
import tempfile
from collections import Counter
from collections.abc import Callable, Collection
from dataclasses import dataclass, field
from functools import partial
from importlib.metadata import version
from io import BytesIO
from pathlib import Path
from time import perf_counter_ns
from typing import Literal
from zipfile import ZipFile

import numpy as np

from benchmarks.cross_binding import diagnostic_live_cases
from benchmarks.cross_binding import spectral_estimator_probe as native_probe
from benchmarks.cross_binding.execution_host import execution_host
from benchmarks.cross_binding.qualification_scenarios import SCENARIOS, generate
from benchmarks.cross_binding.qualify_predict import REPO, digest, store_array, timing
from benchmarks.cross_binding.reference_identity_worker import (
    ASTROPY_FLOORED_ABSORBANCE,
    ASTROPY_RAW_ABSORBANCE,
    CLAIMS,
)
from benchmarks.cross_binding.replay_evidence import replay
from benchmarks.cross_binding.validation_limits import BEADS_INPUT_SHA256
from benchmarks.cross_binding.wrapped_reference import epo_projection, icoshift_reference

SPLINE_SMOOTHING = "augmentation.splines.spline_smoothing"
SPLINE_REFERENCE_PACKAGES = {"numpy": "1.26.4", "scipy": "1.11.4"}
FITTED_LOG_REFERENCE = "numpy.log (fitted offset)"
LOCAL_CENTERING_REFERENCE = "numpy.mean of paired calibration differences"
EXTERNAL_PARAMETER_REFERENCE = "sklearn.linear_model.LinearRegression"
EPO_PROJECTION_REFERENCE = "NumPy SVD projector of the sklearn LinearRegression direction"
POSITIONAL_CROP_REFERENCE = "numpy.ndarray.__getitem__"
SPECTRAL_QUALITY_REFERENCE = "NumPy nanvar, nanmin, nanmax and boolean reductions"
SPECTRAL_QUALITY_OPTIONS = {"max_nan_ratio", "max_zero_ratio", "min_variance", "min_value", "max_value"}
Q_RESIDUALS = "utilities.q_residuals"
Q_RESIDUALS_LIMIT_ATOL = 1e-6

BEADS = "preprocessing.baselines.beads"
BEADS_PROFILE = "beads_authors_octave_v1"
BEADS_TOOLBOX_VERSION = "2014-10-29"
BEADS_TOOLBOX_SHA256 = (
    "e4536acb5586e9874e17ad3254c4a5d278725669db4f8da84775ff83609cf8f5"
)
BEADS_PARAMS = {"lam_0": 0.15, "lam_1": 0.5, "lam_2": 0.5, "max_iter": 29, "tol": 0.0}
BEADS_TOLERANCE = (1e-7, 1e-6)
BEADS_PROTOCOL = (
    "Ning, Selesnick and Duval’s BEADS toolbox. The same endpoint-parabola "
    "adjustment precedes 30 iterations with filter order 1, cutoff 0.005 and asymmetry 6."
)
BEADS_TIMING_SCOPE = "Endpoint adjustment, 30 BEADS iterations and baseline subtraction"
_DECLARED_SPECTRAL_PROFILES = {
    BEADS: BEADS_PROFILE,
    "preprocessing.signal_conversion.to_absorbance": "astropy_dex_transmittance_v1",
}


def spectral_profile_id(method: str) -> str:
    """Use the declared profile ID where the catalog defines a named comparison."""
    return _DECLARED_SPECTRAL_PROFILES.get(method, f"live_spectral_v1/{method}")


@dataclass(frozen=True)
class SecondaryReference:
    key: str
    symbol: str
    packages: tuple[str, ...]
    call: Callable
    # An interpreter other than Python returns ``(values, versions)`` and records that interpreter's versions.
    language: str = "Python"
    # What the call recorded about itself (callable digests, adapter record); the call fills it, the cell carries it.
    evidence: dict | None = None


@dataclass(frozen=True)
class Case:
    method: str
    variant: str
    x: np.ndarray
    symbol: str
    packages: tuple[str, ...]
    reference: Callable
    params: dict = field(default_factory=dict)
    axis: np.ndarray | None = None
    evaluation: np.ndarray | None = None
    rtol: float = 1e-10
    atol: float = 1e-11
    language: str = "Python"
    target: np.ndarray | None = None
    evaluation_target: np.ndarray | None = None
    secondary: SecondaryReference | None = None
    description: str | None = None
    target_domain: np.ndarray | None = None
    seed: int = 20261203
    external_reference: bool = False
    # What the reference call recorded about itself (callable digests, adapter record); the call fills it, the cell carries it.
    evidence: dict | None = None


def canonical_scores(scores: np.ndarray) -> np.ndarray:
    """Orient each component by its largest absolute evaluation score."""
    largest = scores[np.argmax(np.abs(scores), axis=0), np.arange(scores.shape[1])]
    return scores * np.copysign(1, largest)


def spectra():
    rng = np.random.default_rng(20261203)
    for name, rows, cols, scale, noise in (
        ("gaussian", 8, 48, 1.0, rng.normal),
        ("laplace", 11, 63, 0.02, rng.laplace),
        ("uniform", 15, 96, 17.0, rng.uniform),
    ):
        t = np.linspace(0, 1, cols)
        peaks = np.exp(-(((t - rng.uniform(0.3, 0.7, (rows, 1))) / 0.071) ** 2))
        x = scale * (
            0.25 + 0.4 * t + 0.13 * t**2 + peaks + 0.04 * noise(size=(rows, cols))
        )
        yield name, x, rng


def intervals_reference(X, *, interval_size, step, axis):
    """Concatenate ordered bands, retaining a truncated final band."""
    stride = step or interval_size
    return np.concatenate(
        [X[:, start : start + interval_size] for start in range(0, X.shape[axis], stride)],
        axis=axis,
    )


def interval_cases(x, profile):
    """Exercise disjoint, overlapping and gapped bands on distinct matrix shapes."""
    if profile == "laplace":
        x = x.T.copy()
    elif profile == "uniform":
        x = x[:, :len(x)].copy()
    for width, step in ((4, 0), (7, 3), (5, 8)):
        params = {"interval_size": width, "step": step}
        yield Case(
            "selection.interval",
            f"width{width}-step{step}",
            x,
            "numpy.concatenate (ordered interval slices)",
            ("numpy",),
            partial(intervals_reference, x, axis=1, **params),
            params,
            rtol=0.0,
            atol=0.0,
        )


def beads_input(profile: str) -> np.ndarray:
    """Load the exact generated input used by the BEADS solver study."""
    digest_expected = BEADS_INPUT_SHA256[profile]
    path = REPO / "parity" / "fixtures" / f"live_beads_{profile}_v1.npy"
    raw = path.read_bytes()
    if digest(raw) != digest_expected:
        raise ValueError(f"{path}: BEADS input digest differs from the declared fixture")
    return np.load(BytesIO(raw), allow_pickle=False)


def baseline_cases(x, profile: str):
    from pybaselines import Baseline
    from scipy.signal import detrend

    settings = {
        "asls": ({"lam": 50_000, "p": 0.02}, {}),
        "arpls": ({"lam": 7_000}, {}),
        "airpls": ({"lam": 4_000}, {"normalize_weights": False}),
        "iasls": ({"lam": 5000, "p": 0.02}, {}),
        "modpoly": ({"polyorder": 2}, {}),
        "imodpoly": ({"polyorder": 2}, {"mask_initial_peaks": False}),
        "snip": ({"max_half_window": 5}, {}),
    }
    prefix = "preprocessing.baselines."
    beads_x = beads_input(profile)
    yield Case(
        BEADS,
        "beads",
        beads_x,
        "BEADS toolbox.beads",
        (),
        lambda: octave_beads(beads_x),
        BEADS_PARAMS,
        rtol=BEADS_TOLERANCE[0],
        atol=BEADS_TOLERANCE[1],
        language="Octave",
        secondary=SecondaryReference(
            "pybaselines",
            "pybaselines.Baseline.beads",
            ("pybaselines", "numpy", "scipy"),
            lambda: pybaselines_beads(beads_x, BEADS_PARAMS),
        ),
        description=BEADS_PROTOCOL,
    )
    yield Case(
        prefix + "detrend",
        "linear",
        x,
        "scipy.signal.detrend",
        ("scipy",),
        lambda: detrend(x),
    )

    yield Case(
        prefix + "detrend",
        "quadratic",
        x,
        "GNU Octave detrend",
        (),
        lambda: octave_detrend(x),
        {"polyorder": 2},
        language="Octave",
    )

    from benchmarks.cross_binding.model_references.rolling_ball import (
        baseline_rolling_ball,
    )

    rolling_ball_params = {"half_window": 5, "smooth_half_window": 3}

    yield Case(
        prefix + "rolling_ball",
        "clipped-window",
        x,
        "baseline::baseline.rollingBall",
        ("baseline",),
        partial(baseline_rolling_ball, x, **rolling_ball_params),
        {**rolling_ball_params, "preset": "liland_2010"},
        atol=1e-12,
        language="R",
    )
    # pybaselines airPLS has no edge weights: compare on the paper-rule option of the native.
    native_extras = {
        "airpls": {"edge_fraction": 0.0, "edge_weight": 0.0},
        "modpoly": {"reference_spectrum": "previous", "stop_rule": "baseline_change"},
        "imodpoly": {"mask_initial_peaks": False, "deviation_points": "all", "tol": 1e-3},
    }
    for method, (params, extras) in settings.items():
        ref_params = {
            "poly_order" if k == "polyorder" else k: v for k, v in params.items()
        }
        ref_params.update(extras)
        params = {**params, **native_extras.get(method, {})}
        donor = getattr(Baseline(), method)
        yield Case(
            prefix + method,
            method,
            x,
            f"pybaselines.Baseline.{method}",
            ("pybaselines", "numpy", "scipy"),
            lambda donor=donor, ref_params=ref_params: np.array(
                [row - donor(row, **ref_params)[0] for row in x]
            ),
            params,
            rtol=2e-8,
            atol=2e-9,
        )


def wavelet_cases(x, rng, family, mode):
    import pywt
    from scipy.stats import entropy
    from sklearn.decomposition import PCA, TruncatedSVD

    prefix = "preprocessing.wavelets."
    packages = ("PyWavelets", "numpy")
    parameters = {"family": family, "mode": mode}
    evaluation = x[:4] + rng.normal(0, x.std() * 0.2, (4, x.shape[1]))

    def dwt(data, family, mode):
        return np.concatenate(pywt.dwt(data, family, mode), axis=1)

    def dec(data):
        return pywt.wavedec(data, family, mode, level=2)

    def denoise():
        coeff = dec(x)
        sigma = np.median(np.abs(coeff[-1]), axis=1, keepdims=True) / 0.6745
        threshold = sigma * np.sqrt(2 * np.log(x.shape[1]))
        filtered = [pywt.threshold(band, threshold, mode="soft") for band in coeff[1:]]
        return pywt.waverec([coeff[0], *filtered], family, mode)[:, : x.shape[1]]

    def features():
        result = []
        for band in dec(x):
            power = band**2
            result.extend(
                [
                    band.mean(axis=1),
                    band.std(axis=1),
                    power.sum(axis=1),
                    entropy(power, axis=1),
                ]
            )
        return np.column_stack(result)

    def projection(center):
        train = np.concatenate(dec(x), axis=1)
        test = np.concatenate(dec(evaluation), axis=1)
        estimator = (
            PCA(n_components=3, svd_solver="full")
            if center
            else TruncatedSVD(
                n_components=3,
                algorithm="arpack",
                random_state=20,
            )
        )
        scores = estimator.fit(train).transform(test)
        # Signs of singular vectors are arbitrary. Compare the score magnitudes.
        return canonical_scores(scores)

    yield Case(
        prefix + "haar",
        "periodization",
        x,
        "pywt.dwt",
        packages,
        lambda: dwt(x, "haar", "periodization"),
    )
    yield Case(
        prefix + "wavelet",
        family,
        x,
        "pywt.dwt",
        packages,
        lambda: dwt(x, family, mode),
        parameters,
    )
    yield Case(
        prefix + "wavelet_denoise",
        family,
        x,
        "pywt.wavedec/threshold/waverec",
        packages,
        denoise,
        {**parameters, "level": 2},
    )
    yield Case(
        prefix + "wavelet_features",
        family,
        x,
        "pywt.wavedec + scipy.stats.entropy",
        (*packages, "scipy"),
        features,
        {**parameters, "max_level": 2},
    )
    for method, center, symbol in (
        ("wavelet_pca", True, "PCA"),
        ("wavelet_svd", False, "TruncatedSVD"),
    ):
        yield Case(
            prefix + method,
            family,
            x,
            f"pywt.wavedec + sklearn.decomposition.{symbol}",
            (*packages, "scikit-learn"),
            lambda center=center: projection(center),
            {**parameters, "max_level": 2, "n_components": 3},
            evaluation=evaluation,
            rtol=2e-7,
            atol=2e-10,
        )


def fit_external_parameter(spectra: np.ndarray, parameter: np.ndarray, centered: bool) -> tuple[np.ndarray, float]:
    """Fit the declared scikit-learn correction with or without an intercept."""
    from sklearn.linear_model import LinearRegression

    fitted = LinearRegression(fit_intercept=centered).fit(parameter[:, None], spectra)
    return fitted.coef_.ravel(), float(parameter.mean()) if centered else 0.0


def fitted_preprocessing_cases(x):
    from scipy.linalg import svd
    from sklearn.cross_decomposition import PLSRegression
    from sklearn.decomposition import PCA, TruncatedSVD
    from sklearn.linear_model import LinearRegression

    rng = np.random.default_rng(20261203 + x.shape[1])
    evaluation = x[:4] + rng.normal(0, x.std() * 0.3, (4, x.shape[1]))
    for count in (3, 0.85):

        def pca(count=count):
            donor = PCA(n_components=count, svd_solver="full")
            return canonical_scores(donor.fit(x).transform(evaluation))

        yield Case(
            "preprocessing.feature_selection.flexible_pca",
            f"components-{count}",
            x,
            "sklearn.decomposition.PCA",
            ("scikit-learn",),
            pca,
            {"n_components": count},
            evaluation=evaluation,
        )

        def svd_scores(count=count):
            if count >= 1:
                donor = TruncatedSVD(
                    n_components=count, algorithm="arpack", random_state=20
                )
                return canonical_scores(donor.fit(x).transform(evaluation))
            u, singular_values, basis = svd(x, full_matrices=False)
            variance = np.var(u * singular_values, axis=0) / np.var(x, axis=0).sum()
            kept = np.searchsorted(np.cumsum(variance), count) + 1
            return canonical_scores(evaluation @ basis[:kept].T)

        yield Case(
            "preprocessing.feature_selection.flexible_svd",
            f"components-{count}",
            x,
            "sklearn.decomposition.TruncatedSVD" if count >= 1 else "scipy.linalg.svd",
            ("scikit-learn",) if count >= 1 else ("scipy", "numpy"),
            svd_scores,
            {"n_components": count},
            evaluation=evaluation,
        )

    condition = rng.uniform(-0.2, 1.1, x.shape[0])
    eval_condition = rng.uniform(-0.2, 1.1, evaluation.shape[0])
    nuisance = np.sin(np.linspace(0, 3 * np.pi, x.shape[1])) * x.std() * 1.4
    shifted = x + np.outer(condition, nuisance)
    eval_shifted = evaluation + np.outer(eval_condition, nuisance)
    for centered in (False, True):

        def epo_regression_projection(centered=centered):
            coefficients, _ = fit_external_parameter(shifted, condition, centered)
            return epo_projection(eval_shifted, shifted, coefficients[None, :], scale=centered)

        yield Case(
            "preprocessing.orthogonalization.epo",
            f"regression-projection-centered-{centered}",
            shifted,
            EPO_PROJECTION_REFERENCE,
            ("numpy", "scikit-learn"),
            epo_regression_projection,
            {"scale": centered},
            evaluation=eval_shifted,
            target=condition,
        )

        yield Case(
            "preprocessing.orthogonalization.epo",
            f"external-parameter-centered-{centered}",
            shifted,
            EPO_PROJECTION_REFERENCE,
            ("numpy", "scikit-learn"),
            epo_regression_projection,
            {"scale": centered},
            evaluation=eval_shifted,
            target=condition,
            evaluation_target=eval_condition,
        )

    y = x[:, x.shape[1] // 2] + rng.normal(0, x.std() * 0.2, x.shape[0])
    for count in (1, 2):

        def osc(count=count):
            mean, scale = x.mean(axis=0), x.std(axis=0, ddof=1)
            train, test = (x - mean) / scale, (evaluation - mean) / scale
            donor = PLSRegression(n_components=1, scale=False).fit(train, y)
            predictive = donor.x_weights_[:, 0]
            for i in range(count):
                if i:
                    donor.fit(train, y)
                loading = donor.x_loadings_[:, 0]
                orthogonal = loading - np.dot(loading, predictive) * predictive
                orthogonal /= np.linalg.norm(orthogonal)
                scores = train @ orthogonal
                coef = (
                    LinearRegression(fit_intercept=False)
                    .fit(scores[:, None], train)
                    .coef_
                )
                train -= scores[:, None] @ coef.T
                test -= (test @ orthogonal)[:, None] @ coef.T
            return test * scale + mean

        yield Case(
            "preprocessing.orthogonalization.osc",
            f"components-{count}",
            x,
            "sklearn.cross_decomposition.PLSRegression + LinearRegression",
            ("scikit-learn", "numpy"),
            osc,
            {"n_components": count, "scale": True},
            evaluation=evaluation,
            target=y,
        )


def resampling_cases(x, rng):
    import astropy.units as u
    from astropy.constants import c
    from scipy.interpolate import CubicSpline, interp1d

    prefix = "preprocessing.resampling."
    nm = np.sort(rng.uniform(800, 2500, x.shape[1]))
    target = np.sort(rng.uniform(nm[1], nm[-2], nm.size // 2 + 3))
    for mode in ("linear", "nearest", "cubic"):

        def interpolate(mode=mode):
            if mode == "cubic":
                return CubicSpline(nm, x, axis=1)(target), target
            return interp1d(nm, x, axis=1, kind=mode)(target), target

        # The fit axis is generated in nm; the recipe declares it, nothing infers it.
        yield Case(
            prefix + "resampler",
            mode,
            x,
            "scipy.interpolate." + ("CubicSpline" if mode == "cubic" else "interp1d"),
            ("scipy",),
            interpolate,
            {"target_wavelengths": target.tolist(), "method": mode, "axis_unit": "nm"},
            axis=nm,
        )

    units = {"nm": u.nm, "um": u.um, "cm-1": u.cm**-1}
    axes = {"nm": nm, "um": nm / 1000, "cm-1": 1e7 / nm[::-1]}
    flux_unit = u.W / u.m**2
    for source, source_unit in units.items():
        for dest, dest_unit in units.items():
            if source == dest:
                continue
            axis = axes[source]
            for density in (False, True):

                def convert(
                    axis=axis,
                    source=source,
                    source_unit=source_unit,
                    dest=dest,
                    dest_unit=dest_unit,
                    density=density,
                ):
                    converted = (axis * source_unit).to_value(
                        dest_unit, equivalencies=u.spectral()
                    )
                    order = np.argsort(converted)
                    values = x
                    if density:
                        f = x * flux_unit / source_unit
                        equiv = u.spectral_density(axis * source_unit)
                        c_cm = c.to(u.cm / u.s)
                        if source == "cm-1":
                            f = (f / c_cm).to(flux_unit / u.Hz)
                        if dest == "cm-1":
                            f = f.to(flux_unit / u.Hz, equivalencies=equiv) * c_cm
                        values = f.to_value(flux_unit / dest_unit, equivalencies=equiv)
                    return values[:, order], converted[order]

                yield Case(
                    prefix + "axis_unit_conversion",
                    f"{source}-to-{dest}/density-{density}",
                    x,
                    "astropy.units.spectral"
                    + (" + spectral_density" if density else ""),
                    ("astropy",),
                    convert,
                    {
                        "source_unit": source,
                        "target_unit": dest,
                        "spectral_density": density,
                    },
                    axis=axis,
                )


_R_KM = """
x <- as.matrix(read.csv(file("stdin"), header = FALSE))
case <- commandArgs(trailingOnly = TRUE)[1]
km <- function(x) as.numeric(mdatools::prep.ref2km(matrix(x, 1, 1)))
inverse <- function(f) {
    if (f == 0) return(1)
    stats::uniroot(function(r) km(r) - f, c(.Machine$double.xmin ^ 0.5, 1),
                   tol = 1e-16)$root
}
f <- if (case == "forward") km else inverse
y <- matrix(vapply(x, f, 0.0), nrow(x))
cat(getRversion() |> as.character(), packageVersion("mdatools") |> as.character(), "\n")
write.table(y, row.names = FALSE, col.names = FALSE, sep = ",")
"""


def csv_matrix(x):
    return "\n".join(",".join(format(value, ".17g") for value in row) for row in x)


def octave_detrend(x):
    command = (
        "x = dlmread('/dev/stdin', ','); "
        "disp(OCTAVE_VERSION); "
        "dlmwrite(stdout, detrend(x.', 2).', 'precision', '%.17g');"
    )
    result = subprocess.run(
        ["octave-cli", "--quiet", "--no-history", "--eval", command],
        input=csv_matrix(x),
        check=True,
        text=True,
        capture_output=True,
        timeout=60,
    )
    runtime, *values = result.stdout.splitlines()
    return np.loadtxt(values, delimiter=",", ndmin=2), {"Octave": runtime}


_OCTAVE_BEADS = """
addpath(getenv('N4M_BEADS_REFERENCE_DIR'));
x = dlmread('/dev/stdin', ',');
[rows, cols] = size(x);
for trial = 1:str2double(getenv('N4M_BEADS_REPETITIONS'))
    corrected = zeros(rows, cols);
    started = tic();
    coordinate = -1 + (2 / (cols - 1)) * (0:cols-1);
    for i = 1:rows
        signal = x(i, :);
        ymin = min(signal);
        left = signal(1) - ymin;
        right = signal(end) - ymin;
        c = 0.5 * (right + left);
        b = c - left;
        parabola = ymin + b * coordinate + (c * coordinate) .* coordinate;
        [~, baseline] = beads(signal - parabola, 1, 0.005, 6, 0.15, 0.5, 0.5);
        corrected(i, :) = signal - (baseline.' + parabola);
    end
    printf('%.17g\\n', 1000 * toc(started));
    disp(OCTAVE_VERSION);
    dlmwrite(stdout, corrected, 'precision', '%.17g');
end
"""

_OCTAVE_BEADS_NORMAL_SOLVE = rb"    x = A * ((BTB + A'*M*A)\d);"
_OCTAVE_BEADS_QR_SOLVE = rb"""    a = sqrt(2 * lam0 * gamma);
    K = [B; spdiags(a, 0, N, N) * A; sqrt(Lambda) * D * A];
    z = [H(y); -lam0 * b ./ a; zeros(2*N-3, 1)];
    [Q, R] = qr(full(K), 0);
    x = A * (R \ (Q' * z));"""


def octave_beads(
    x, *, iterations=30, solver: Literal["default", "no_banded", "qr"] = "default"
):
    """Run the author's source, optionally adapting it for a diagnostic."""
    return octave_beads_trials(x, 1, iterations=iterations, solver=solver)[0]


def octave_beads_trials(
    x: np.ndarray,
    repetitions: int,
    *,
    iterations: int = 30,
    solver: Literal["default", "no_banded", "qr"] = "default",
) -> list[tuple[np.ndarray, dict[str, str], float]]:
    """Measure successive calls after loading the toolbox and inputs once."""
    archive_path = os.environ.get("N4M_BEADS_TOOLBOX")
    if not archive_path:
        raise ValueError("Set N4M_BEADS_TOOLBOX to the authors’ BEADS_toolbox.zip")
    archive = Path(archive_path).read_bytes()
    if digest(archive) != BEADS_TOOLBOX_SHA256:
        raise ValueError("The authors’ BEADS toolbox archive has an unexpected SHA-256")
    with ZipFile(BytesIO(archive)) as source, tempfile.TemporaryDirectory() as work:
        beads = source.read("BEADS_toolbox/beads.m")
        if iterations != 30:
            beads = beads.replace(b"Nit = 30;", f"Nit = {iterations:d};".encode(), 1)
        if solver == "qr":
            beads = beads.replace(_OCTAVE_BEADS_NORMAL_SOLVE, _OCTAVE_BEADS_QR_SOLVE, 1)
        Path(work, "beads.m").write_bytes(beads)
        command = (
            "spparms('bandden', 1);\n" + _OCTAVE_BEADS
            if solver == "no_banded"
            else _OCTAVE_BEADS
        )
        result = subprocess.run(
            [
                "octave-cli",
                "--quiet",
                "--norc",
                "--no-history",
                "--eval",
                command,
            ],
            input=csv_matrix(x),
            env={
                **os.environ,
                "N4M_BEADS_REFERENCE_DIR": work,
                "N4M_BEADS_REPETITIONS": str(repetitions),
            },
            check=True,
            text=True,
            capture_output=True,
            timeout=60,
        )
    lines = result.stdout.splitlines()
    trial_lines = len(x) + 2
    if len(lines) != trial_lines * repetitions:
        raise ValueError("The BEADS command returned an incomplete set of trials")
    trials = []
    for offset in range(0, len(lines), trial_lines):
        elapsed, runtime, *values = lines[offset : offset + trial_lines]
        trials.append(
            (
                np.loadtxt(values, delimiter=",", ndmin=2),
                {"Octave": runtime, "BEADS toolbox": BEADS_TOOLBOX_VERSION},
                float(elapsed),
            )
        )
    return trials


def pybaselines_beads(x, params):
    """Return the baseline-corrected signal from the pybaselines public API."""
    from pybaselines import Baseline

    beads = Baseline().beads
    return np.array(
        [
            row - beads(row, freq_cutoff=0.005, fit_parabola=True, **params)[0]
            for row in x
        ]
    )


def native_beads(x, params):
    """Call the n4m C ABI directly, bypassing the Python estimator API."""
    from n4m._errors import check
    from n4m._ffi import lib
    from n4m._types import Dtype, MatrixView

    data = np.ascontiguousarray(x, dtype=np.float64)
    corrected = np.empty_like(data)
    rows, cols = data.shape
    source = MatrixView(data.ctypes.data, rows, cols, cols, 1, Dtype.F64)
    target = MatrixView(corrected.ctypes.data, rows, cols, cols, 1, Dtype.F64)
    handle = ctypes.c_void_p()
    check(
        lib.n4m_transform_beads_create(
            ctypes.byref(handle),
            params["lam_0"],
            params["lam_1"],
            params["lam_2"],
            params["max_iter"],
            params["tol"],
        ),
        "n4m_transform_beads_create",
    )
    try:
        check(
            lib.n4m_transform_beads_transform(handle, source, target),
            "n4m_transform_beads_transform",
        )
    finally:
        lib.n4m_transform_beads_destroy(handle)
    return corrected


def r_km(x, mode):
    result = subprocess.run(
        ["Rscript", "--vanilla", "-e", _R_KM, mode],
        input=csv_matrix(x),
        check=True,
        text=True,
        capture_output=True,
        timeout=60,
    )
    versions, *values = result.stdout.splitlines()
    r, mdatools = versions.split()
    return np.loadtxt(values, delimiter=",", ndmin=2), {"R": r, "mdatools": mdatools}


KM_ADAPTER_FILE = Path(__file__).with_name("qualification_drivers") / "km_epsilon_clip.R"
KM_DEFAULT_EPSILON = 1e-10  # the catalog default of ``kubelka_munk.epsilon``, which the probe applies when none is declared
# The stock Kubelka-Munk calls of the CLI mode, the very ones the R SDK driver runs in n4a mode: the forward is the
# documented whole-matrix ``mdatools::prep.ref2km`` after the named adapter ``epsilon_clip`` (the same sourced file),
# the inverse is ``stats::uniroot`` per value over ``mdatools::prep.ref2km``. ``forward-raw`` is the stock default.
_R_KM_STOCK = """
args <- commandArgs(trailingOnly = TRUE)
case <- args[1]; scale <- as.numeric(args[2]); epsilon <- as.numeric(args[3]); adapter_file <- args[4]
x <- as.matrix(read.csv(file("stdin"), header = FALSE))
sha <- function(bytes) digest::digest(bytes, algo = "sha256", serialize = FALSE)
function_sha <- function(pkg, name) sha(charToRaw(paste(deparse(getExportedValue(pkg, name)), collapse = "\\n")))
km <- function(x) as.numeric(mdatools::prep.ref2km(matrix(x, 1, 1)))
inverse <- function(f) {
    if (f == 0) return(1)
    stats::uniroot(function(r) km(r) - f, c(.Machine$double.xmin ^ 0.5, 1), tol = 1e-16)$root
}
adapter <- NULL
invisible(loadNamespace("mdatools"))
elapsed_ms <- function(started) as.numeric(difftime(Sys.time(), started, units = "secs")) * 1e3
if (case == "forward") {
    source(adapter_file)
    started <- Sys.time()
    clipped <- epsilon_clip(x, scale, epsilon)
    y <- mdatools::prep.ref2km(clipped$value)
    milliseconds <- elapsed_ms(started)
    f64 <- function(M) writeBin(as.double(t(M)), raw(), size = 8L, endian = "little")
    adapter <- list(name = "epsilon_clip", file_sha256 = digest::digest(file = adapter_file, algo = "sha256"),
                    function_sha256 = sha(charToRaw(paste(deparse(epsilon_clip), collapse = "\\n"))),
                    scale = scale, epsilon = epsilon, lower = epsilon, upper = 1 - epsilon,
                    elements = length(clipped$mask), below = clipped$below, above = clipped$above,
                    mask_sha256 = sha(as.raw(as.integer(t(clipped$mask)))), input_f64le_sha256 = sha(f64(clipped$value)))
} else if (case == "forward-raw") {
    started <- Sys.time()
    y <- mdatools::prep.ref2km(x / scale)
    milliseconds <- elapsed_ms(started)
} else {
    started <- Sys.time()
    y <- matrix(vapply(x, inverse, 0.0), nrow(x))
    milliseconds <- elapsed_ms(started)
}
y <- as.matrix(y); attributes(y) <- list(dim = dim(y))
record <- list(R = as.character(getRversion()), mdatools = as.character(packageVersion("mdatools")),
               stats = as.character(packageVersion("stats")), protocol = case, adapter = adapter, milliseconds = milliseconds,
               callable_sha256 = list(prep.ref2km = function_sha("mdatools", "prep.ref2km"),
                                      uniroot = function_sha("stats", "uniroot")))
cat(jsonlite::toJSON(record, auto_unbox = TRUE, digits = I(17L), null = "null"), "\\n", sep = "")
cat(apply(y, 1, function(r) paste(sprintf("%.17g", r), collapse = ",")), sep = "\\n")
"""


def r_km_stock(x, case, *, scale=1.0, epsilon=KM_DEFAULT_EPSILON, evidence=None, timing=None):
    """One stock Kubelka-Munk call in a fresh R process: ``forward`` (named adapter, then the documented call),
    ``forward-raw`` (the stock default, no clip) or ``inverse``. Returns the values and the R and mdatools versions;
    ``evidence`` receives the process's own record: callable digests, adapter record and package versions."""
    result = subprocess.run(
        ["Rscript", "--vanilla", "-e", _R_KM_STOCK, case, repr(float(scale)), repr(float(epsilon)), str(KM_ADAPTER_FILE)],
        input=csv_matrix(x),
        check=True,
        text=True,
        capture_output=True,
        timeout=60,
    )
    header, *values = result.stdout.splitlines()
    record = json.loads(header)
    elapsed = record.pop("milliseconds")
    if timing is not None:
        timing["reference"] = elapsed
    if evidence is not None:
        evidence.clear()
        evidence.update(record)
    return (
        np.loadtxt(values, delimiter=",", ndmin=2),
        {"R": record["R"], "mdatools": record["mdatools"]},
    )


_R_PROSPECTR = """
args <- commandArgs(trailingOnly = TRUE)
rows <- as.integer(args[2])
x <- as.matrix(read.csv(file("stdin"), header = FALSE))
fit <- x[seq_len(rows), , drop = FALSE]
evaluation <- x[seq.int(rows + 1L, nrow(x)), , drop = FALSE]
fn <- getExportedValue("prospectr", if (args[1] == "snv") "standardNormalVariate" else "msc")
started <- Sys.time()
y <- if (args[1] == "snv") {
    fn(evaluation)
} else {
    fn(evaluation, ref_spectrum = colMeans(fit))
}
elapsed <- as.double(difftime(Sys.time(), started, units = "secs")) * 1000
cat(getRversion() |> as.character(), packageVersion("prospectr") |> as.character(), elapsed, "\\n")
cat(apply(y, 1, function(r) paste(sprintf("%.17g", r), collapse = ",")), sep = "\\n")
"""


def r_prospectr(mode, fit, evaluation, *, with_timing=False, rscript="Rscript"):
    """Run the whole-method prospectr function on the evaluation rows: SNV standardizes each row with the sample
    standard deviation (ddof 1); MSC regresses each row on the calibration mean spectrum."""
    rows = len(fit) if mode == "msc" else 0
    stacked = np.vstack((fit, evaluation)) if mode == "msc" else evaluation
    result = subprocess.run(
        [rscript, "--vanilla", "-e", _R_PROSPECTR, mode, str(rows)],
        input=csv_matrix(stacked),
        check=True,
        text=True,
        capture_output=True,
        timeout=60,
    )
    versions, *values = result.stdout.splitlines()
    r, prospectr, elapsed = versions.split()
    runtime = {"R": r, "prospectr": prospectr}
    if with_timing:
        runtime["elapsed_ms"] = float(elapsed)
    return np.loadtxt(values, delimiter=",", ndmin=2), runtime


PROSPECTR_SNV_OPTIONS = (True, True, 1)
SNV_REFERENCE_CALL = "numpy.mean + numpy.std"
PROSPECTR_SNV_DESCRIPTION = (
    "prospectr::standardNormalVariate is a third-party comparator, not the reference: it centres each row on its mean "
    "and divides by the sample standard deviation (ddof 1), has no ddof 0, centre-only or scale-only form, and returns "
    "NaN (0 / 0) on an exactly constant row where Methods returns an exact zero row."
)
PROSPECTR_MSC_DESCRIPTION = (
    "prospectr::msc (ref_spectrum = calibration column means) is a third-party comparator, not the reference: its "
    "compiled get_msc_coeff routine regresses each row on the reference, then R subtracts the offset and divides by "
    "the slope. With a reference whose mean is far above its spread (offset +500: kappa about 1.4e6) it loses precision "
    "against a centred two-pass least-squares solve and QR (6.1e-8 against 2.3e-13 for n4m), so it is not the reference."
)


def standard_normal_variate(X, *, with_mean, with_std, ddof, axis):
    """Rowwise NumPy mean and standard deviation with an identity scale for constant rows."""
    output = X - X.mean(axis=axis, keepdims=True) if with_mean else X
    if not with_std:
        return output
    scale = X.std(axis=axis, ddof=ddof, keepdims=True)
    return output / np.where(scale == 0, 1, scale)


def prospectr_snv_refusal(params, rows):
    """Why prospectr::standardNormalVariate cannot stand for these SNV options on these rows, or None.

    It only has the form (centre, scale, ddof 1), and 0 / 0 on an exactly constant row is NaN, not the exact zero row
    Methods returns. Anything else is refused here, so a claim for another ddof or a degenerate row cannot be made.
    """
    options = (params.get("with_mean"), params.get("with_std"), params.get("ddof"))
    if options != PROSPECTR_SNV_OPTIONS:
        return (
            f"prospectr::standardNormalVariate has no form for with_mean, with_std, ddof = {options}; "
            "it always centres and scales with the sample standard deviation (ddof 1)"
        )
    constant = [int(i) for i, row in enumerate(np.asarray(rows)) if np.all(row == row[0])]
    if constant:
        return f"rows {constant} are exactly constant, where prospectr::standardNormalVariate is NaN (0 / 0)"
    return None


def prospectr_snv_secondary(params, rows):
    """The prospectr third-party comparator of one SNV case, or None when it cannot stand for the case."""
    if prospectr_snv_refusal(params, rows) is not None:
        return None

    def call():
        # The domain is checked again at measurement time, so a changed input can never publish a NaN row as a result.
        if reason := prospectr_snv_refusal(params, rows):
            raise ValueError(reason)
        return r_prospectr("snv", rows, rows)

    return SecondaryReference("prospectr", "prospectr::standardNormalVariate", (), call, language="R")


ABSORBANCE = "preprocessing.signal_conversion.to_absorbance"
ABSORBANCE_DEFAULT_EPSILON = 1e-10
ABSORBANCE_STRESS_EPSILON = 0.15


def fraction_signal(X):
    """Map the generated spectrum monotonically to fractions strictly inside (0, 1)."""
    return 0.015 + 0.97 * (0.5 + 0.5 * np.tanh(X / 3))


def absorbance_inputs():
    """Yield the union of standalone and SDK fixtures with identical stored input precision."""
    for name, x, _ in spectra():
        fraction = np.exp(-x / max(x.max(), 0.01) * 7)
        for percent in (False, True):
            values = np.asarray(100 * fraction if percent else fraction, dtype=np.float32)
            yield name, percent, ABSORBANCE_DEFAULT_EPSILON, 20261203, values, None
    for scenario in SCENARIOS[:3]:
        design = generate(scenario)
        for percent in (False, True):
            scale = 100 if percent else 1
            epsilon = ABSORBANCE_STRESS_EPSILON if percent else ABSORBANCE_DEFAULT_EPSILON
            fit, evaluate = (
                np.asarray(scale * fraction_signal(design[block]), dtype=np.float32)
                for block in ("x_train", "x_eval")
            )
            yield scenario.id, percent, epsilon, scenario.seed, fit, evaluate


def absorbance_cases():
    """Use the same floor adapter and stock Astropy callable in both modes."""
    for name, percent, epsilon, seed, fit, evaluate in absorbance_inputs():
        params = {"is_percent": percent, "epsilon": epsilon}
        query = np.asarray(fit if evaluate is None else evaluate, dtype=np.float64)
        yield name, Case(
            ABSORBANCE,
            "percent" if percent else "fraction",
            fit,
            ASTROPY_FLOORED_ABSORBANCE,
            ("astropy",),
            partial(CLAIMS[ASTROPY_FLOORED_ABSORBANCE]["call"], None, query, params),
            params,
            evaluation=evaluate,
            seed=seed,
            secondary=SecondaryReference(
                "astropy_raw_dex", ASTROPY_RAW_ABSORBANCE, ("astropy",),
                partial(CLAIMS[ASTROPY_RAW_ABSORBANCE]["call"], None, query, {"is_percent": percent}),
            ),
            description="Percent input is converted to fractions before applying the fractional epsilon floor.",
        )


def conversion_cases(x, rng):
    import astropy.units as u
    import pandas as pd
    from specdal.operator import jump_correct

    prefix = "preprocessing.signal_conversion."
    fraction = np.exp(-x / max(x.max(), 0.01) * 7)
    absorbance = x / max(x.max(), 0.01) * 3

    yield Case(
        prefix + "fraction_to_percent",
        "dimensionless",
        fraction,
        "astropy.units dimensionless to percent",
        ("astropy",),
        lambda: (fraction * u.dimensionless_unscaled).to_value(u.percent),
    )
    yield Case(
        prefix + "percent_to_fraction",
        "percent",
        100 * fraction,
        "astropy.units percent to dimensionless",
        ("astropy",),
        lambda: (100 * fraction * u.percent).to_value(u.dimensionless_unscaled),
    )

    for percent in (False, True):
        unit = u.percent if percent else u.dimensionless_unscaled
        transmittance = (fraction * u.dimensionless_unscaled).to_value(unit)
        params = {"is_percent": percent}
        label = "percent" if percent else "fraction"
        yield Case(
            prefix + "from_absorbance",
            label,
            absorbance,
            "astropy.units dex to dimensionless",
            ("astropy",),
            lambda unit=unit: u.Dex(-absorbance).to_value(unit),
            params,
        )
        # The stock reference of every forward case is the documented mdatools call after the named adapter
        # ``epsilon_clip`` (the clamp the n4m role declares), the same function and file as the R SDK mode; the
        # native role gets the raw rows and the epsilon option. Where the clip changes nothing the adapter is the
        # identity, and its record says so.
        for suffix, epsilon, options in (
            ("", KM_DEFAULT_EPSILON, params),
            ("-epsilon-clip", 0.15, {**params, "epsilon": 0.15}),
        ):
            evidence: dict = {}
            raw_evidence: dict = {}
            scale = 100.0 if percent else 1.0
            yield Case(
                prefix + "kubelka_munk",
                label + suffix,
                transmittance,
                "mdatools::prep.ref2km",
                (),
                lambda transmittance=transmittance, scale=scale, epsilon=epsilon, evidence=evidence: r_km_stock(
                    transmittance,
                    "forward",
                    scale=scale,
                    epsilon=epsilon,
                    evidence=evidence,
                ),
                options,
                language="R",
                secondary=SecondaryReference(
                    "mdatools_raw_default",
                    "mdatools::prep.ref2km (raw default, no epsilon clip)",
                    (),
                    lambda transmittance=transmittance, scale=scale, raw_evidence=raw_evidence: r_km_stock(
                        transmittance,
                        "forward-raw",
                        scale=scale,
                        evidence=raw_evidence,
                    ),
                    language="R",
                    evidence=raw_evidence,
                )
                if suffix
                else None,
                evidence=evidence,
            )
        f = np.exp(x / max(x.max(), 0.01) * 13 - 9)
        inverse_evidence: dict = {}
        yield Case(
            prefix + "from_kubelka_munk",
            label,
            f,
            "stats::uniroot over mdatools::prep.ref2km",
            (),
            lambda percent=percent, f=f, inverse_evidence=inverse_evidence: _inverse_km(
                f, percent, inverse_evidence
            ),
            params,
            language="R",
            evidence=inverse_evidence,
        )

    for percent in (False, True):
        dark = (
            rng.uniform(-0.2, 0.2, size=x.shape[1]) * x.std()
            if percent
            else np.zeros(x.shape[1])
        )
        white = dark + rng.uniform(0.7, 2.5, size=x.shape[1]) * x.std()
        radiance = dark + fraction * (white - dark)
        params = {"white_reference": white.tolist(), "as_percent": percent}
        if percent:
            params["dark_reference"] = dark.tolist()
        yield Case(
            prefix + "reflectance_from_references",
            f"dark-and-percent-{percent}",
            radiance,
            "Analytic dark/white reflectance ratio",
            ("numpy",),
            lambda radiance=radiance, dark=dark, white=white, percent=percent: (
                (100 if percent else 1) * (radiance - dark) / (white - dark)
            ),
            params,
        )

    axis = np.arange(x.shape[1], dtype=float) + 850
    first, second = axis.size // 3, 2 * axis.size // 3
    splices = axis[[first, second]] - 0.5
    donor_splices = axis[[first, second]] - 1
    detectors = x + np.choose(np.digitize(axis, splices), [0.85, 0.1, 0.55]) * x.std()
    for reference in range(3):
        yield Case(
            prefix + "splice_correction",
            f"additive-reference-{reference}",
            detectors,
            "specdal.operator.jump_correct",
            ("specdal", "pandas"),
            lambda reference=reference: np.array(
                [
                    jump_correct(
                        pd.Series(row, index=axis), donor_splices.tolist(), reference
                    )
                    for row in detectors
                ]
            ),
            {
                "splices": splices.tolist(),
                "method": "additive",
                "reference_segment": reference,
                "axis_unit": "nm",  # the 850-nm-based detector axis above
            },
            axis=axis,
        )


def _inverse_km(f, percent, evidence=None):
    result, versions = r_km_stock(f, "inverse", evidence=evidence)
    return result * (100 if percent else 1), versions


# Methods whose fit result publishes the output axis the receipt compares as well.
AXIS_RESULTS = (
    "preprocessing.resampling.axis_unit_conversion",
    "preprocessing.resampling.resampler",
)


def verify_declared_unit(fitted, axis_unit) -> None:
    """A fit result publishes exactly the unit its recipe declares, never an inferred one."""
    result = fitted.fit_result_ or {}
    published = {key: result[key] for key in ("fit_axis_unit", "axis_unit") if key in result}
    expected = {} if axis_unit is None else {"fit_axis_unit": [axis_unit]}
    if axis_unit is not None and "axis" in result:
        expected["axis_unit"] = [axis_unit]  # the resampler grid is in the fit unit
    if published != expected:
        raise ValueError(
            f"Declared axis_unit {axis_unit!r} but the fit result published {published}"
        )


def measure(out, name, case, native_metadata, probe, library, *, threads=None):
    from n4m import roles

    parameters = case.params
    operation = "fit_transform"
    if case.method.startswith("augmentation."):
        operation = "augment"
    elif case.method in native_probe.MASK_METHODS:
        operation = "get_mask"
    if case.method in native_probe.DIAGNOSTIC_SYMBOLS:
        operation = "diagnostic"
    if case.method == diagnostic_live_cases.RELATIVE_GAIN:
        operation = "score"
    elif case.method in (
        diagnostic_live_cases.SO_PLS,
        diagnostic_live_cases.MISSING_NIPALS,
    ):
        operation = "fit_predict"
    inputs = {"X": store_array(out, case.x)}
    fit_inputs = {}
    if case.axis is not None:
        fit_inputs["axis"] = case.axis
        inputs["axis"] = store_array(out, case.axis)
    evaluation = case.x if case.evaluation is None else case.evaluation
    if case.evaluation is not None:
        inputs["X_eval"] = store_array(out, evaluation)
    if case.target is not None:
        inputs["y"] = store_array(out, case.target)
    if case.target_domain is not None:
        fit_inputs["X_target"] = case.target_domain
        inputs["X_target"] = store_array(out, case.target_domain)
    if case.evaluation_target is not None:
        inputs["y_eval"] = store_array(out, case.evaluation_target)
    operands = {}
    row = {
        "method": case.method,
        "operation": operation,
        "source_kind": "independent_reference",
        "canonical_reference": "spectral_reference",
        "profile_id": spectral_profile_id(case.method),
        "scenario": {
            "id": f"live-spectral/{case.method}/{name}/{case.variant}",
            "parameters": parameters,
            "inputs": inputs,
            "seed": case.seed,
        },
        "operands": operands,
        "comparisons": [],
    }
    if case.description:
        row["scenario"]["description"] = case.description

    def python_binding():
        if case.method in native_probe.DIAGNOSTIC_SYMBOLS:
            return diagnostic_live_cases.binding(
                case.method,
                case.x,
                case.target,
                parameters,
                case.target_domain,
                evaluation,
            )
        if case.method == "preprocessing.orthogonalization.epo":
            from n4m.domain_adaptation.orthogonalization import EPO

            model = EPO(**parameters).fit(case.x, case.target)
            if case.evaluation_target is None:
                return model.transform(evaluation)
            return model.transform_with_d(evaluation, case.evaluation_target)
        if case.method == native_probe.ENCODER_METHOD:
            from n4m.decomposition import GCU, LVSE

            if parameters["kind"] == 0:
                encoder = LVSE(width=parameters["width"], rank=parameters["rank"])
                return gram_matrix(encoder.fit(case.x).transform(evaluation))
            encoder = GCU(
                rank=parameters["rank"],
                max_iter=parameters["max_iter"],
                tol=parameters["tol"],
            )
            return encoder.fit(case.x).transform(evaluation)
        if case.method == "filters.composite":
            from n4m.outlier_detection import (
                CompositeFilter,
                HighLeverageFilter,
                SpectralQualityFilter,
            )

            quality = dict(parameters)
            mode, absolute = quality.pop("mode"), quality.pop("absolute_threshold")
            model = CompositeFilter(
                mode,
                [
                    HighLeverageFilter(absolute_threshold=absolute),
                    SpectralQualityFilter(**quality),
                ],
            ).fit(case.x)
            mask, stats = model.apply(evaluation)
            if (stats.n_samples, stats.n_kept, stats.n_excluded) != (
                len(mask),
                int(mask.sum()),
                len(mask) - int(mask.sum()),
            ):
                raise ValueError("Composite filter counts do not match its mask")
            return mask[:, None]
        model = roles.method_class(case.method)(**parameters)
        if case.method.startswith("augmentation."):
            result = model.augment(case.x, case.target, **fit_inputs)
            return np.column_stack(result) if case.target is not None else result
        model.fit(case.x, case.target, **fit_inputs)
        if "axis_unit" in parameters:
            verify_declared_unit(model, parameters["axis_unit"])
        if case.method in native_probe.MASK_METHODS:
            return model.get_mask(evaluation, case.evaluation_target)[:, None]
        output = model.transform(evaluation)
        if case.method.endswith(("_pca", "_svd")):
            output = canonical_scores(output)
        if case.method in AXIS_RESULTS:
            return output, np.asarray(model.fit_result_["axis"]).ravel()
        return output

    def native():
        values, milliseconds = native_probe.probe_transform(
            probe,
            library,
            native_metadata["library_revision"],
            native_metadata["library_version"],
            case.method,
            parameters,
            case.x,
            evaluation,
            case.target,
            case.axis,
            case.method in AXIS_RESULTS,
            case.evaluation_target,
            target_domain=case.target_domain,
            threads=threads,
        )
        if case.method.endswith(("_pca", "_svd")):
            values = canonical_scores(values)
        if case.method == native_probe.ENCODER_METHOD and parameters["kind"] == 0:
            values = gram_matrix(values)
        return values, milliseconds

    symbol = "n4m.roles generic fit and transform"
    if case.method == "preprocessing.orthogonalization.epo":
        op = "transform" if case.evaluation_target is None else "transform_with_d"
        symbol = f"n4m.domain_adaptation.orthogonalization.EPO.{op}"
    if case.method == native_probe.ENCODER_METHOD:
        symbol = (
            "n4m.decomposition.LVSE"
            if parameters["kind"] == 0
            else "n4m.decomposition.GCU"
        )
    if case.method.startswith("augmentation."):
        symbol = "n4m.roles generic augmentation"
    if case.method in native_probe.MASK_METHODS:
        symbol = (
            "n4m.outlier_detection.CompositeFilter"
            if case.method == "filters.composite"
            else "n4m.roles generic fit and get_mask"
        )
    if case.method in native_probe.DIAGNOSTIC_SYMBOLS:
        leaf = case.method.split(".")[-1]
        utility_bindings = {
            "moments": "n4m.lowlevel.moments.moments",
            "sweep": "n4m.model_selection.sweep.sweep_run",
            "ragged_summary": "n4m.roles.RaggedSummary",
            "transfer_metrics": "n4m.roles.TransferMetrics",
        }
        if case.method in native_probe.INTRINSIC_PROCEDURES:
            symbol = f"n4m.roles method_class({case.method}).run"
        elif leaf in utility_bindings:
            symbol = utility_bindings[leaf]
        elif case.method.startswith("utilities."):
            symbol = f"n4m.outlier_detection.{leaf}"
        elif leaf == "relative_gain":
            symbol = "n4m.ranking.paired_relative_gain"
        elif leaf == "ranking":
            symbol = "n4m.ranking.rank"
        elif leaf == "variance_components":
            symbol = "n4m.metrics.diagnostics.variance_components + variance_component_intervals"
        elif leaf == "so_pls":
            symbol = "n4m.roles.SOPLS"
        elif leaf == "missing_aware_nipals":
            symbol = "pls4all.missing_aware_nipals_fit + n4m.roles.MissingAwareNIPALS"
        elif leaf == "linear_shap":
            symbol = "n4m.explain.linear_shap"
        elif leaf == "regression_metrics":
            symbol = "n4m.metrics.scoring.nirs_metrics"
        else:
            symbol = f"n4m.metrics.diagnostics.{leaf}"
    direct_symbol = native_probe.transform_symbol(case.method, inputs)
    routes = [
        (
            "spectral_reference",
            case.reference,
            case.language,
            case.packages,
            {"symbol": case.symbol},
        ),
        (
            "python_roles",
            python_binding,
            "Python",
            (),
            {**native_metadata, "symbol": symbol},
        ),
        (
            "native_c_abi",
            native,
            "C++",
            (),
            {**native_metadata, "symbol": direct_symbol},
        ),
    ]
    if third := case.secondary:
        routes.append(
            (
                third.key,
                third.call,
                third.language,
                third.packages,
                {"symbol": third.symbol},
            )
        )
    for key, call, language, packages, metadata in routes:
        external_process = (
            key == "spectral_reference"
            and (language != "Python" or case.external_reference)
        ) or (case.secondary is not None and key == case.secondary.key and language != "Python")
        in_process_clock = case.method == BEADS and key == "spectral_reference"
        if in_process_clock:
            metadata["source_sha256"] = BEADS_TOOLBOX_SHA256
        try:
            if packages and not external_process:
                metadata["versions"] = {
                    package: version(package) for package in packages
                }
            elapsed = []
            for _ in range(2 if external_process and not in_process_clock else 4):
                started = perf_counter_ns()
                values = call()
                if in_process_clock:
                    values, versions, milliseconds = values
                    elapsed.append(milliseconds)
                elif key == "native_c_abi":
                    values, milliseconds = values
                    elapsed.append(milliseconds)
                else:
                    elapsed.append((perf_counter_ns() - started) / 1e6)
            runtime = platform.python_version()
            if key == "native_c_abi":
                runtime = native_metadata["library_version"]
            scope = (
                "Python binding fit and transform"
                if key == "python_roles"
                else metadata["symbol"]
            )
            if external_process:
                if not in_process_clock:
                    values, versions = values
                    scope += " (includes interpreter launch and CSV transfer)"
                runtime = versions[language]
                metadata["versions"] = (
                    {
                        name: value
                        for name, value in versions.items()
                        if name != "Python"
                    }
                    if case.external_reference
                    else versions
                )
            if key == "native_c_abi":
                scope = (
                    "Native augmentation and result extraction"
                    if case.method.startswith("augmentation.")
                    else native_probe.TIMING_SCOPE
                )
            elif case.method == BEADS and key != "python_roles":
                scope = BEADS_TIMING_SCOPE
            values, *axis = values if isinstance(values, tuple) else (values,)
            operands[key] = {
                **metadata,
                "language": language,
                "version": runtime,
                "status": "measured",
                "output": store_array(out, values),
                "timing": timing(elapsed, scope),
            }
            recorded = (
                case.evidence
                if key == "spectral_reference"
                else case.secondary.evidence
                if case.secondary is not None and key == case.secondary.key
                else None
            )
            if recorded:
                operands[key]["evidence"] = dict(recorded)
            if axis:
                operands[key]["axis"] = store_array(out, axis[0])
        except Exception as exc:  # noqa: BLE001
            detail = (
                exc.stderr.strip()
                if isinstance(exc, subprocess.CalledProcessError)
                else str(exc)
            )
            status = (
                "unsupported"
                if isinstance(exc, native_probe.UnsupportedProfile)
                else "execution_error"
            )
            operands[key] = {
                **metadata,
                "language": language,
                "status": status,
                "reason": f"{type(exc).__name__}: {detail}",
            }
            if (case.secondary is None or key != case.secondary.key) and (
                status == "execution_error" or "status" not in row
            ):
                row["status"] = status

    if "status" in row:
        return row
    products = [
        ("native_c_abi", "spectral_reference", "output"),
        ("python_roles", "native_c_abi", "output"),
    ]
    if "axis" in operands["spectral_reference"]:
        products.extend(
            [
                ("native_c_abi", "spectral_reference", "axis"),
                ("python_roles", "native_c_abi", "axis"),
            ]
        )
    if third := case.secondary:
        products.append((third.key, "spectral_reference", "output"))
    for key, baseline, output in products:
        edge = {
            "left": key,
            "right": baseline,
            "output": output,
            "metric": "elementwise_allclose",
            "rtol": 0 if baseline == "native_c_abi" else case.rtol,
            "atol": 0 if baseline == "native_c_abi" else case.atol,
            "status": "unmeasured",
        }
        if case.method == Q_RESIDUALS and baseline == "spectral_reference":
            edge["last_column_atol"] = Q_RESIDUALS_LIMIT_ATOL
        try:
            edge.update(replay(out, row, edge))
        except ValueError as exc:
            edge.update(status="invalid_output", reason=str(exc))
        edge.pop("recorded_status", None)
        row["comparisons"].append(edge)
    row["status"] = (
        "pass"
        if all(
            edge["status"] == "pass"
            for edge in row["comparisons"]
            if case.secondary is None or edge["left"] != case.secondary.key
        )
        else "fail"
    )
    return row


def derivative_cases(x):
    from scipy.ndimage import convolve1d, gaussian_filter1d, uniform_filter1d
    from scipy.signal import savgol_filter

    x = x.copy()
    x[0] = np.linspace(-1, 2, x.shape[1]) ** 3
    x[1] = 0
    x[1, 0] = 2
    tolerance = {"rtol": 2e-11, "atol": 2e-12}

    def case(method, variant, symbol, packages, reference, params):
        return Case(
            f"preprocessing.{method}",
            variant,
            x,
            symbol,
            packages,
            reference,
            params,
            **tolerance,
        )

    for order, delta in ((1, 1.0), (2, 0.375), (4, 1.7)):
        yield case(
            "derivatives.derivate",
            f"order-{order}",
            "numpy.diff" if delta == 1 else "Analytic finite differences at physical spacing",
            ("numpy",),
            lambda order=order, delta=delta: np.diff(x, n=order, axis=1) / delta**order,
            {"order": order, "delta": delta},
        )

    def gradients(order, delta, edge_order):
        result = x
        for _ in range(order):
            result = np.gradient(result, delta, axis=1, edge_order=edge_order)
        return result

    for order, method in ((1, "first_derivative"), (2, "second_derivative")):
        for edge_order, delta in ((1, 0.5), (2, 1.7)):
            yield case(
                f"derivatives.{method}",
                f"edge-{edge_order}",
                "numpy.gradient",
                ("numpy",),
                lambda order=order, delta=delta, edge_order=edge_order: gradients(
                    order, delta, edge_order
                ),
                {"edge_order": edge_order, "delta": delta},
            )

    def segment_gap(segment, gap, derivative_order, delta):
        stencil = np.zeros(2 * gap + 1)
        stencil[[0, -1]] = np.array([1.0, -1.0]) / (2 * gap * delta)
        result = x
        for _ in range(derivative_order):
            result = uniform_filter1d(result, size=segment, axis=1, mode="nearest")
            result = convolve1d(result, stencil, axis=1, mode="nearest")
        return result

    for segment, gap, order, delta in ((1, 1, 1, 1.0), (3, 2, 1, 0.6), (5, 3, 2, 1.3)):
        params = {
            "segment": segment,
            "gap": gap,
            "derivative_order": order,
            "delta": delta,
        }
        yield case(
            "derivatives.norris_williams",
            f"segment-{segment}",
            "scipy.ndimage.uniform_filter1d + scipy.ndimage.convolve1d",
            ("numpy", "scipy"),
            lambda params=params: segment_gap(**params),
            {**params, "formulation": "smooth_then_difference"},
        )

    for window, degree, order, delta, mode in (
        (5, 2, 0, 1.0, "mirror"),
        (7, 3, 2, 0.5, "interp"),
        (4, 2, 1, 1.7, "constant"),
        (5, 2, 1, 1.3, "nearest"),
        (6, 3, 0, 1.0, "wrap"),
    ):
        params = {
            "window_length": window,
            "polyorder": degree,
            "deriv": order,
            "delta": delta,
            "mode": mode,
            "cval": -0.25,
        }
        yield case(
            "derivatives.savitzky_golay",
            mode,
            "scipy.signal.savgol_filter",
            ("scipy",),
            lambda params=params: savgol_filter(x, axis=1, **params),
            params,
        )

    for sigma, order, mode, truncate in (
        (0.6, 0, "reflect", 4.0),
        (1.3, 1, "nearest", 2.5),
        (1.7, 2, "constant", 3.0),
        (2.1, 3, "mirror", 4.0),
        (0.9, 0, "wrap", 2.0),
    ):
        params = {
            "sigma": sigma,
            "order": order,
            "mode": mode,
            "truncate": truncate,
            "cval": -0.5,
        }
        yield case(
            "smoothing.gaussian",
            mode,
            "scipy.ndimage.gaussian_filter1d",
            ("scipy",),
            lambda params=params: gaussian_filter1d(x, axis=1, **params),
            params,
        )


def fitted_log_offset(training, offset, auto_offset, min_value):
    """Derive the offset from the calibration data under the log-domain policy."""
    if not auto_offset:
        return offset
    minimum = (training + offset).min()
    return offset + (min_value - minimum) if minimum <= 0 else offset


def log_with_offset(values, offset, base, min_value):
    """Apply a calibrated log offset, substituting the floor outside the domain."""
    shifted = values + offset
    result = np.log(np.where(shifted > 0, shifted, min_value))
    return result / np.log(base) if base else result


def scaling_cases(x, rng):
    from itertools import product

    from sklearn.preprocessing import MinMaxScaler, StandardScaler, normalize

    evaluation = rng.normal(size=(5, x.shape[1])) * x.std() + x.mean()
    train = x.copy()
    train[:, 0] = 2.0
    tolerance = {"rtol": 2e-11, "atol": 2e-12}

    def case(method, variant, symbol, packages, reference, params, **kwargs):
        return Case(
            f"preprocessing.scaling.{method}",
            variant,
            kwargs.pop("train", x),
            symbol,
            packages,
            reference,
            params,
            **({**tolerance, "evaluation": evaluation} | kwargs),
        )

    for shift in (0.0, 5.0):
        yield case(
            "baseline",
            f"shift-{shift}",
            "numpy.mean",
            ("numpy",),
            lambda shift=shift: evaluation + shift - x.mean(axis=0),
            {},
            evaluation=evaluation + shift,
        )

    train[:, 1] = 0.0
    yield case(
        "normalize",
        "column-l2",
        "sklearn.preprocessing.normalize",
        ("scikit-learn",),
        lambda: evaluation / normalize(train, axis=0, return_norm=True)[1],
        {},
        train=train,
        atol=1e-12,
        rtol=1e-10,
    )
    for lo, hi in ((0.0, 1.0), (-3.0, 6.0)):
        yield case(
            "normalize",
            f"bounds-{lo}-{hi}",
            "sklearn.preprocessing.MinMaxScaler",
            ("scikit-learn",),
            lambda lo=lo, hi=hi: MinMaxScaler(feature_range=(lo, hi)).fit(train).transform(evaluation),
            {"feature_min": lo, "feature_max": hi},
            train=train,
            atol=1e-12,
            rtol=1e-10,
        )

    yield case(
        "simple_scale",
        "training-extrema",
        "sklearn.preprocessing.MinMaxScaler",
        ("scikit-learn",),
        lambda: MinMaxScaler().fit(x).transform(evaluation),
        {},
    )
    near_constant = train.copy()
    near_constant[:, 2] = 1.0
    near_constant[1, 2] = np.nextafter(1.0, 2.0)
    yield case(
        "simple_scale",
        "constant-and-near-constant-calibration-bands",
        "sklearn.preprocessing.MinMaxScaler",
        ("scikit-learn",),
        lambda: MinMaxScaler().fit(near_constant).transform(evaluation),
        {},
        train=near_constant,
    )

    rows = np.vstack((evaluation, np.zeros(evaluation.shape[1])))
    yield case(
        "row_l2_normalize",
        "heldout-with-zero",
        "sklearn.preprocessing.normalize",
        ("scikit-learn",),
        lambda: normalize(rows, norm="l2", axis=1),
        {},
        evaluation=rows,
        rtol=0,
        atol=4e-15,
    )

    for center, scale in product((False, True), repeat=2):
        params = {"with_mean": center, "with_std": scale}
        yield case(
            "standard_scale",
            f"center-{center}-scale-{scale}",
            "sklearn.preprocessing.StandardScaler",
            ("scikit-learn",),
            lambda params=params: (
                StandardScaler(**params).fit(train).transform(evaluation)
            ),
            {"ddof": 0, **params},
            train=train,
            rtol=2e-10,
            atol=1e-10,
        )

    def fitted_log(training, query, base, auto_offset, offset, min_value):
        shift = fitted_log_offset(training, offset, auto_offset, min_value)
        return log_with_offset(query, shift, base, min_value)

    training = x - x.mean()
    query = evaluation - x.mean()
    query[0, 0] = training.min() - 3
    for base, auto in product((0.0, 10.0, 0.5), (False, True)):
        params = {"base": base, "auto_offset": auto, "offset": 0.5, "min_value": 0.125}
        yield case(
            "log_transform",
            f"base-{base}-auto-{auto}",
            FITTED_LOG_REFERENCE,
            ("numpy",),
            lambda params=params: fitted_log(training, query, **params),
            params,
            train=training,
            evaluation=query,
        )


def positional_crop(values: np.ndarray, start: int, end: int) -> np.ndarray:
    """Slice the requested columns, with -1 meaning through the end."""
    return values[:, start : None if end == -1 else end]


def discrete_resampling_cases(x):
    from scipy.interpolate import interp1d
    from sklearn.preprocessing import KBinsDiscretizer

    def case(method, variant, symbol, packages, reference, params, **kwargs):
        return Case(
            f"preprocessing.resampling.{method}",
            variant,
            kwargs.pop("train", x),
            symbol,
            packages,
            reference,
            params,
            **({"rtol": 0, "atol": 0} | kwargs),
        )

    for start, end in ((1, 5), (4, -1), (3, x.shape[1] + 25)):
        yield case(
            "crop",
            f"cols-{start}-{end}",
            POSITIONAL_CROP_REFERENCE,
            ("numpy",),
            lambda start=start, end=end: positional_crop(x, start, end),
            {"start": start, "end": end},
        )

    for edges in ([-4.0, -0.5, 0.0, 3.25], [-2.0, 1.0, 1.5], [0.0]):
        probes = np.r_[
            np.nextafter(edges, -np.inf), edges, np.nextafter(edges, np.inf), -100, 100
        ]
        query = np.resize(probes, (x.shape[0], len(probes)))
        yield case(
            "range_discretizer",
            f"edges-{len(edges)}",
            "numpy.digitize",
            ("numpy",),
            lambda query=query, edges=edges: np.digitize(query, edges, right=False),
            {"edges": edges},
            train=query,
        )

    for strategy, bins in (
        ("uniform", 3),
        ("uniform", 5),
        ("quantile", 4),
        ("quantile", 6),
    ):
        train = x.T[:, :4].copy()
        if strategy == "quantile":
            n = len(train)
            train[:, 0] = np.repeat(
                [-2.0, 1.0, 4.0], [n // 2, n // 4, n - n // 2 - n // 4]
            )
        query = np.vstack(
            (train[::7] + 0.05, train.min(axis=0) - 1, train.max(axis=0) + 1)
        )
        yield case(
            "kbins_discretizer",
            f"{strategy}-{bins}",
            "sklearn.preprocessing.KBinsDiscretizer",
            ("scikit-learn", "numpy"),
            lambda bins=bins, strategy=strategy, train=train, query=query: (
                KBinsDiscretizer(
                    n_bins=bins,
                    strategy=strategy,
                    encode="ordinal",
                    subsample=None,
                    quantile_method="linear",
                )
                .fit(train)
                .transform(query)
            ),
            {"n_bins": bins, "strategy": strategy},
            train=train,
            evaluation=query,
            description="Ordinal encoding with no subsampling and explicit linear quantiles.",
        )

    grid = np.linspace(0, 1, x.shape[1])
    for count in (13, x.shape[1] + 11, x.shape[1], -1):
        identity = count in (-1, x.shape[1])
        reference = (
            (lambda: x)
            if identity
            else (
                lambda count=count: interp1d(grid, x, axis=1, assume_sorted=True)(
                    np.linspace(0, 1, count)
                )
            )
        )
        yield case(
            "resample_transformer",
            f"samples-{count}",
            "NumPy identity" if identity else "scipy.interpolate.interp1d",
            ("numpy",) if identity else ("numpy", "scipy"),
            reference,
            {"num_samples": count},
            rtol=0 if identity else 2e-14,
            atol=0 if identity else 2e-14,
        )


def scatter_cases(x, rng):
    from itertools import product

    from numpy.lib.stride_tricks import sliding_window_view
    from scipy.integrate import trapezoid
    from scipy.linalg import lstsq
    from scipy.stats import median_abs_deviation

    center = x.mean(axis=0)
    evaluation = rng.laplace(size=(4, x.shape[1])) * x.std() + center

    def case(
        method,
        variant,
        symbol,
        reference,
        params,
        query=evaluation,
        packages=("numpy",),
        language="Python",
        secondary=None,
        description=None,
    ):
        return Case(
            f"preprocessing.scatter.{method}",
            variant,
            x,
            symbol,
            packages,
            reference,
            params,
            evaluation=query,
            rtol=2e-11,
            atol=2e-12,
            language=language,
            secondary=secondary,
            description=description,
        )

    for center_row, scale_row, ddof in (
        (True, True, 0),
        (True, True, 1),
        (True, False, 0),
        (False, True, 1),
    ):
        variant = f"center-{center_row}-scale-{scale_row}-ddof-{ddof}"
        params = {"with_mean": center_row, "with_std": scale_row, "ddof": ddof}
        # The reference of every option set is the NumPy row formula (theory); prospectr::standardNormalVariate only
        # exists for centre + scale with ddof 1 and rows with spread, and is measured beside it as a third party.
        comparator = prospectr_snv_secondary(params, evaluation)
        yield case(
            "snv",
            variant,
            SNV_REFERENCE_CALL,
            lambda params=params: standard_normal_variate(evaluation, **params, axis=1),
            params,
            secondary=comparator,
            description=PROSPECTR_SNV_DESCRIPTION if comparator else None,
        )

    weights = np.linspace(0, 1, evaluation.shape[1]) ** 2

    def weighted(ddof):
        centered = evaluation - np.average(evaluation, weights=weights, axis=1)[:, None]
        variance = np.average(centered**2, weights=weights, axis=1)
        return (
            centered
            / np.sqrt(variance * evaluation.shape[1] / (evaluation.shape[1] - ddof))[
                :, None
            ]
        )

    for ddof in (0, 1):
        yield case(
            "weighted_snv",
            f"ddof-{ddof}",
            "numpy.average",
            lambda ddof=ddof: weighted(ddof),
            {"weights": weights.tolist(), "ddof": ddof},
        )

    def local_snv(window, pad):
        half = window // 2
        kwargs = {"constant_values": -0.75} if pad == "constant" else {}
        windows = sliding_window_view(
            np.pad(evaluation, ((0, 0), (half, half)), mode=pad, **kwargs),
            window,
            axis=1,
        )
        shifted = windows - evaluation[..., None]
        scales = shifted.std(axis=-1)
        return -shifted.mean(axis=-1) / np.where(scales == 0, 1, scales)

    for window, pad in ((3, "reflect"), (7, "edge"), (5, "constant")):
        yield case(
            "local_snv",
            pad,
            "numpy.pad + numpy.lib.stride_tricks.sliding_window_view",
            lambda window=window, pad=pad: local_snv(window, pad),
            {"window": window, "pad_mode": pad, "constant_value": -0.75},
        )

    def piecewise_snv(window, ddof):
        sections = np.split(
            evaluation, np.arange(window, evaluation.shape[1], window), axis=1
        )
        return np.concatenate(
            [
                (band - band.mean(axis=1, keepdims=True))
                / np.maximum(
                    band.std(
                        axis=1, ddof=ddof if band.shape[1] > ddof else 0, keepdims=True
                    ),
                    1e-12,
                )
                for band in sections
            ],
            axis=1,
        )

    for window, ddof in ((4, 0), (5, 1)):
        yield case(
            "piecewise_snv",
            f"window-{window}",
            "numpy.split + numpy.mean + numpy.std",
            lambda window=window, ddof=ddof: piecewise_snv(window, ddof),
            {"window_size": window, "ddof": ddof},
        )

    outlier = evaluation.copy()
    outlier[1, 3] = 100
    outlier[2] = 2

    def robust_snv(center_row, scale_row):
        result = (
            outlier - np.median(outlier, axis=1, keepdims=True)
            if center_row
            else outlier
        )
        if not scale_row:
            return result
        mad = (
            median_abs_deviation(outlier, axis=1)
            if center_row
            else np.median(np.abs(outlier), axis=1)
        )
        return result / np.where(mad == 0, 1, 1.37 * mad)[:, None]

    for center_row, scale_row in product((False, True), repeat=2):
        yield case(
            "robust_snv",
            f"center-{center_row}-scale-{scale_row}",
            "scipy.stats.median_abs_deviation + numpy.median",
            lambda center_row=center_row, scale_row=scale_row: robust_snv(
                center_row, scale_row
            ),
            {"with_center": center_row, "with_scale": scale_row, "k": 1.37},
            outlier,
            ("scipy", "numpy"),
        )

    cancellation = np.zeros(evaluation.shape[1])
    cancellation[1:3] = [1, -1]
    area_query = np.vstack((evaluation, np.zeros_like(cancellation), cancellation))

    def area(method):
        areas = (
            trapezoid(area_query, axis=1)
            if method == "trapz"
            else (np.abs(area_query) if method == "abs_sum" else area_query).sum(axis=1)
        )
        return area_query / np.where(np.abs(areas) < 1e-10, 1, areas)[:, None]

    for method in ("sum", "abs_sum", "trapz"):
        yield case(
            "area_normalization",
            method,
            "scipy.integrate.trapezoid" if method == "trapz" else "numpy.sum",
            lambda method=method: area(method),
            {"method": method},
            area_query,
            ("scipy",) if method == "trapz" else ("numpy",),
        )

    coefficients = np.array([0.6, 1.25, 2.4, -0.8])[:, None]
    msc_query = (
        coefficients * center
        + 0.0005 * evaluation
        + np.array([2.0, -1.0, 3.0, 0.0])[:, None]
    )

    def msc():
        design = np.column_stack((np.ones(center.size), center))
        offset, slope = lstsq(design, msc_query.T, lapack_driver="gelsd")[0]
        return (msc_query - offset[:, None]) / slope[:, None]

    # The reference is the stable composition: the calibration column means and a LAPACK gelsd least-squares fit of
    # each row on them with an intercept. prospectr::msc is measured beside it as a third party.
    yield case(
        "msc",
        "fitted-reference",
        "scipy.linalg.lstsq (gelsd)",
        msc,
        {},
        msc_query,
        ("scipy",),
        secondary=SecondaryReference(
            "prospectr",
            "prospectr::msc",
            (),
            lambda: r_prospectr("msc", x, msc_query),
            language="R",
        ),
        description=PROSPECTR_MSC_DESCRIPTION,
    )

    def windowed_msc(localized):
        slices = []
        for channel in range(center.size):
            if localized:
                lo, hi = max(0, channel - 2), min(center.size, channel + 3)
            else:
                lo = channel // 4 * 4
                hi = min(center.size, lo + 4)
            design = np.column_stack((np.ones(hi - lo), center[lo:hi]))
            offset, slope = np.linalg.lstsq(design, msc_query[:, lo:hi].T, rcond=None)[
                0
            ]
            slices.append((msc_query[:, channel] - offset) / slope)
        return np.column_stack(slices)

    for localized in (False, True):
        yield case(
            "localized_msc" if localized else "piecewise_msc",
            "fitted-reference",
            "numpy.linalg.lstsq",
            lambda localized=localized: windowed_msc(localized),
            {"window_size": 4},
            msc_query,
        )

    def emsc(query, design):
        fitted = lstsq(design, query.T, lapack_driver="gelsd")[0]
        return (query - (design[:, 1:] @ fitted[1:]).T) / fitted[0][:, None]

    wavelengths = np.arange(center.size, dtype=np.float64)
    for degree in (1, 2, 3):
        drift = np.polynomial.polynomial.polyvander(wavelengths, degree)[:, 1:]
        drift_weights = np.outer(
            np.arange(1, 5), (0.2 / wavelengths[-1]) ** np.arange(1, degree + 1)
        )
        query = coefficients * center + drift_weights @ drift.T + 0.05 * evaluation
        # Martens and Stark include the offset in addition to the reference.
        basis = np.polynomial.polynomial.polyvander(np.linspace(-1, 1, center.size), degree)
        design = np.column_stack((center, basis))
        yield case(
            "emsc",
            f"degree-{degree}",
            "scipy.linalg.lstsq (gelsd)",
            lambda query=query, design=design: emsc(query, design),
            {"degree": degree},
            query,
            ("numpy", "scipy"),
        )


def _monotone_alignment_paths(width):
    pending = [((0, 0),)]
    while pending:
        path = pending.pop()
        i, j = path[-1]
        if (i, j) == (width - 1, width - 1):
            yield np.array(path)
        else:
            pending.extend(
                (*path, (i + di, j + dj))
                for di, dj in ((1, 0), (0, 1), (1, 1))
                if i + di < width and j + dj < width
            )

def exhaustive_dtw(reference, evaluation):
    candidates = list(_monotone_alignment_paths(len(reference)))
    aligned = []
    for row in evaluation:
        costs = np.array(
            [
                np.abs(reference[path[:, 0]] - row[path[:, 1]]).sum()
                for path in candidates
            ]
        )
        best, runner_up = np.argsort(costs)[:2]
        if costs[runner_up] - costs[best] <= 1e-10:
            raise ValueError("DTW evaluation needs a unique minimizing path")
        i, j = candidates[best].T
        aligned.append(np.bincount(i, weights=row[j]) / np.bincount(i))
    return np.stack(aligned)

def exhaustive_cow(reference, evaluation, width, slack):
    """Enumerate every warping of the authors' COW (cow.m) and keep the unique best one.

    Segments of ``width`` intervals share their boundary points (``N = (n - 1) // width``, remainder in the last
    segment); boundary i lies within ``slack * min(i, N - i)`` of its target position and every sample segment has
    ``L - slack .. L + slack`` intervals. Each sample segment is interpolated onto its target segment and scored by
    the Pearson correlation; the summed correlation must have a unique maximum.
    """
    from itertools import pairwise, product

    n = len(reference)
    segments = (n - 1) // width
    if segments == 1:
        return np.asarray(evaluation).copy()
    lengths = [width] * segments
    lengths[-1] += (n - 1) % width
    bounds = np.r_[0, np.cumsum(lengths)]
    interior = [
        range(
            bounds[i] - slack * min(i, segments - i),
            bounds[i] + slack * min(i, segments - i) + 1,
        )
        for i in range(1, segments)
    ]
    layouts = [
        np.r_[0, inner, n - 1]
        for inner in product(*interior)
        if all(
            abs((stop - start) - length) <= slack
            for (start, stop), length in zip(
                pairwise(np.r_[0, inner, n - 1]), lengths, strict=True
            )
        )
    ]
    targets = [reference[lo : hi + 1] for lo, hi in pairwise(bounds)]
    aligned = []
    for row in evaluation:
        warped = [
            [
                np.interp(
                    np.linspace(start, stop, length + 1),
                    np.arange(start, stop + 1),
                    row[start : stop + 1],
                )
                for (start, stop), length in zip(pairwise(layout), lengths, strict=True)
            ]
            for layout in layouts
        ]
        scores = np.array(
            [
                sum(
                    np.corrcoef(target, segment)[0, 1]
                    for target, segment in zip(targets, option, strict=True)
                )
                for option in warped
            ]
        )
        best, runner_up = np.argsort(scores)[-2:][::-1]
        if scores[best] - scores[runner_up] <= 1e-10:
            raise ValueError("COW evaluation needs a unique maximizing layout")
        option = warped[best]
        aligned.append(np.concatenate([option[0], *[segment[1:] for segment in option[1:]]]))
    return np.stack(aligned)

def alignment_cases(x):
    from scipy.signal import correlate

    seed = 20261203 + x.shape[1]
    rng = np.random.default_rng(seed)

    def case(method, variant, reference, evaluation, params, symbol, packages, oracle):
        return Case(
            f"preprocessing.alignment.{method}",
            variant,
            reference[None, :],
            symbol,
            packages,
            oracle,
            {"reference": reference.tolist(), **params},
            evaluation=evaluation,
            rtol=2e-11,
            atol=2e-12,
            seed=seed,
        )

    def correlation(reference, evaluation, interval):
        bands = []
        for start in range(0, reference.size, interval):
            target = reference[start : start + interval]
            rows = np.pad(
                evaluation[:, start : start + interval], ((0, 0), (2, 2)), mode="edge"
            )
            scores = [
                correlate(row, target - target.mean(), mode="valid", method="direct")
                for row in rows
            ]
            bands.append(
                np.stack(
                    [
                        row[i : i + target.size]
                        for row, i in zip(rows, np.argmax(scores, axis=1), strict=True)
                    ]
                )
            )
        return np.hstack(bands)

    width = x.shape[1] // 2 + 5
    reference = rng.normal(size=width)
    evaluation = rng.laplace(size=(4, width))
    yield case(
        "xcorr_align",
        "global-shifts",
        reference,
        evaluation,
        {"max_shift": 2},
        "scipy.signal.correlate",
        ("numpy", "scipy"),
        lambda reference=reference, evaluation=evaluation, width=width: correlation(
            reference, evaluation, width
        ),
    )
    # icoshift requires every interval, including the tail, to exceed the lag.
    # The original one-channel tails are exercised as mandatory refusals.
    interval = 8 if width % 7 in (1, 2) else 7
    yield case(
        "icoshift_align",
        "segment-shifts",
        reference,
        evaluation,
        {"interval_size": interval, "max_shift": 2},
        "scipy.signal.correlate",
        ("numpy", "scipy"),
        partial(icoshift_reference, evaluation, reference=reference, max_shift=2, interval_size=interval, axis=1),
    )

    for width in (5, 6):
        reference = rng.normal(size=width)
        evaluation = rng.normal(size=(4, width))
        yield case(
            "dtw_align",
            f"width-{width}",
            reference,
            evaluation,
            {},
            "Exhaustive monotone paths with NumPy L1 distance",
            ("numpy",),
            lambda reference=reference, evaluation=evaluation: exhaustive_dtw(
                reference, evaluation
            ),
        )

    for segments, width, slack in ((2, 6, 2), (3, 5, 1), (4, 4, 1)):
        reference = rng.normal(size=segments * width + 1)
        evaluation = rng.normal(size=(4, segments * width + 1))
        yield case(
            "cow_align",
            f"width-{width}-slack-{slack}",
            reference,
            evaluation,
            {"interval_size": width, "max_shift": slack},
            "Exhaustive layouts with NumPy linear interpolation and Pearson correlation",
            ("numpy",),
            lambda reference=reference, evaluation=evaluation, width=width, slack=slack: (
                exhaustive_cow(reference, evaluation, width, slack)
            ),
        )


def paired_calibration_offset(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Average the spectral differences of the paired calibration rows."""
    return (target - source).mean(axis=0)


def transfer_cases(x):
    seed = 20261203 + x.shape[1]
    rng = np.random.default_rng(seed)
    width = x.shape[0] // 2
    train = rng.normal(size=(32, width))
    evaluation = rng.laplace(size=(5, width))
    mapping = rng.normal(size=(width, width))
    bias = rng.normal(size=width)
    target = train @ mapping + bias
    noisy_target = target.copy()
    noisy_target[[3, 11, 23, 28]] += np.array([36, -22, 43, -30])[:, None]

    def case(
        method,
        variant,
        reference,
        params,
        calibration,
        symbol="NumPy planted affine mapping",
    ):
        return Case(
            f"preprocessing.{method}",
            variant,
            train,
            symbol,
            ("numpy",),
            reference,
            params,
            evaluation=evaluation,
            target_domain=calibration,
            seed=seed,
            rtol=1e-12,
            atol=1e-12,
        )

    yield case(
        "transfer.direct_standardization",
        "coupled-affine",
        lambda: evaluation @ mapping + bias,
        {"fit_intercept": True},
        target,
    )
    yield case(
        "transfer.robust_direct_standardization",
        "planted-paired-outliers",
        lambda: evaluation @ mapping + bias,
        {"fit_intercept": True, "trim_quantile": 0.8, "max_iter": 2},
        noisy_target,
    )

    scale = np.diag(mapping)
    yield case(
        "transfer.piecewise_direct_standardization",
        "featurewise-affine",
        lambda: evaluation * scale + bias,
        {"fit_intercept": True, "window_size": 1},
        train * scale + bias,
    )

    shifted = train * scale + bias + np.sin(train)
    yield case(
        "scatter.local_centering",
        "heldout-column-mean-offset",
        lambda: evaluation + paired_calibration_offset(train, shifted),
        {},
        shifted,
        symbol=LOCAL_CENTERING_REFERENCE,
    )

    source = train[:, :1].copy()
    query = evaluation[:, :1].copy()
    yield Case(
        "preprocessing.transfer.slope_bias",
        "heldout-affine",
        source,
        "NumPy planted affine mapping",
        ("numpy",),
        lambda: 3 * query - 2,
        target=3 * source - 2,
        evaluation=query,
        seed=seed,
        rtol=1e-12,
        atol=1e-12,
    )


def calibration_transfer_cases():
    """Use the same stock references and input precision as the SDK profiles."""
    from benchmarks.cross_binding.qualification_scenarios import SCENARIOS, generate
    from benchmarks.cross_binding.run_domain_transform_qualification import (
        PAIRED_FIXTURE_FEATURES,
        PAIRED_TRANSFER_REFERENCE,
        TransferReference,
        aligned_values,
        paired_cases,
    )
    from benchmarks.cross_binding.run_transform_qualification import SlopeBiasReference

    def paired_reference(train, target, query, parameters):
        return TransferReference(**parameters).fit(train, X_target=target).transform(query)

    for method, scenario, _, inputs, donor, reference_params, _, params in paired_cases():
        if donor != PAIRED_TRANSFER_REFERENCE:
            continue
        train = np.asarray(inputs["fit"]["x"], dtype=np.float64)
        query = np.asarray(inputs["evaluate"]["x"], dtype=np.float64)
        target = aligned_values(inputs["fit"]["sample_ids"], inputs["target_domain"], "x")
        yield Case(
            method, scenario, train, donor, ("scikit-learn",),
            partial(paired_reference, train, target, query, reference_params),
            params, evaluation=query, target_domain=target,
            seed=20261203 + PAIRED_FIXTURE_FEATURES, rtol=0.0, atol=1e-12,
            description="Fit on identity-aligned paired calibration rows and transform held-out spectra.",
            evidence={"reference_parameters": reference_params},
        )

    def slope_bias_reference(train, target, query):
        return SlopeBiasReference().fit(train, target).transform(query)

    for scenario in SCENARIOS[:3]:
        design = generate(scenario)
        # The SDK stores spectra and target values in binary32 before fitting in binary64.
        train, target, query = (
            design[key].astype(np.float32).astype(np.float64)
            for key in ("x_train", "y_train", "x_eval")
        )
        target = target[:, :1]
        yield Case(
            "preprocessing.transfer.slope_bias", scenario.id, train,
            "sklearn.linear_model.LinearRegression (per channel)", ("scikit-learn",),
            partial(slope_bias_reference, train, target[:, 0], query),
            evaluation=query, target=target, seed=scenario.seed, rtol=0.0, atol=1e-12,
            description="Fit a slope and intercept per feature against one calibration response.",
            evidence={"reference_parameters": {"fit_intercept": True}},
        )


def spectral_encoding_cases(x):
    from sklearn.decomposition import NMF

    seed = 20261203 + x.shape[1]
    rng = np.random.default_rng(seed)
    train = rng.normal(size=(45, 19))
    query = rng.laplace(size=(8, 19))

    def local_projection_gram():
        means = train.mean(axis=0)
        scales = np.maximum(train.std(axis=0), 1e-8)
        standardized = (train - means) / scales
        evaluation = (query - means) / scales
        scores = []
        for start in range(0, train.shape[1], 8):
            window = slice(start, start + 8)
            _, _, directions = np.linalg.svd(
                standardized[:, window], full_matrices=False
            )
            scores.append(evaluation[:, window] @ directions[:2].T)
        return gram_matrix(np.hstack(scores))

    yield Case(
        native_probe.ENCODER_METHOD,
        "lvse-heldout-gram",
        train,
        "numpy.linalg.svd in standardized nonoverlapping windows",
        ("numpy",),
        local_projection_gram,
        {"kind": 0, "width": 8, "rank": 2, "max_iter": 60, "tol": 1e-3},
        evaluation=query,
        seed=seed,
        rtol=1e-9,
        atol=1e-10,
    )

    gcu_train = rng.normal(loc=0.25, size=(30, 12))
    gcu_query = rng.normal(loc=-0.25, size=(7, 12))

    def nonnegative_codes(evaluation):
        minimum = gcu_train.min(axis=0)
        scale = gcu_train.std()
        model = NMF(
            n_components=1,
            init="nndsvda",
            solver="cd",
            max_iter=100,
            tol=1e-8,
            random_state=0,
        ).fit(np.maximum((gcu_train - minimum) / scale, 0))
        return model.transform(np.maximum((evaluation - minimum) / scale, 0))

    contrasts = np.vstack((gcu_query[0], gcu_query[1:] * 100))
    for variant, evaluation in (
        ("gcu-heldout", gcu_query),
        ("gcu-changed-other-rows", contrasts),
    ):
        yield Case(
            native_probe.ENCODER_METHOD,
            variant,
            gcu_train,
            "sklearn.decomposition.NMF (NNDSVDa, coordinate descent)",
            ("numpy", "scikit-learn"),
            lambda evaluation=evaluation: nonnegative_codes(evaluation),
            {"kind": 1, "width": 64, "rank": 1, "max_iter": 100, "tol": 1e-8},
            evaluation=evaluation,
            seed=seed,
            rtol=2e-5,
            atol=2e-6,
        )


def gram_matrix(values: np.ndarray) -> np.ndarray:
    return values @ values.T


_SPLINE_REFERENCE_SCRIPT = """
from importlib.metadata import version
import json
import platform
import sys

import numpy as np
from scipy.interpolate import UnivariateSpline

x = np.loadtxt(sys.stdin, delimiter=",", ndmin=2)
channels = np.arange(x.shape[1])
result = np.stack([
    UnivariateSpline(channels, row, k=3, s=1 / len(channels))(channels)
    for row in x
])
print(json.dumps({
    "Python": platform.python_version(),
    "numpy": version("numpy"),
    "scipy": version("scipy"),
}))
np.savetxt(sys.stdout, result, delimiter=",")
"""


def spline_reference(x):
    interpreter = os.environ.get("N4M_SCIPY_FITPACK_PYTHON")
    if interpreter is None:
        if any(
            version(name) != expected
            for name, expected in SPLINE_REFERENCE_PACKAGES.items()
        ):
            raise RuntimeError(
                "Set N4M_SCIPY_FITPACK_PYTHON to the NumPy 1.26.4 and SciPy 1.11.4 reference environment"
            )
        interpreter = sys.executable
    result = subprocess.run(
        [interpreter, "-c", _SPLINE_REFERENCE_SCRIPT],
        input=csv_matrix(x),
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    header, *values = result.stdout.splitlines()
    versions = json.loads(header)
    if {
        name: versions[name] for name in SPLINE_REFERENCE_PACKAGES
    } != SPLINE_REFERENCE_PACKAGES:
        raise ValueError(f"Unexpected spline reference runtime: {versions}")
    return np.loadtxt(values, delimiter=",", ndmin=2), versions


def augmentation_mixture_cases(rows, cols, seed):
    from scipy.spatial.distance import cdist

    mix_x = np.random.default_rng(921 + cols).normal(size=(rows + 9, 7))
    mix_y = np.eye(len(mix_x))
    alpha = 0.65

    def mixed(partners, weight):
        weight = np.asarray(weight)[:, None]
        return np.hstack(
            (
                weight * mix_x + (1 - weight) * mix_x[partners],
                weight * mix_y + (1 - weight) * mix_y[partners],
            )
        )

    def mix_reference(neighbor_count):
        rng = np.random.default_rng(seed)
        if neighbor_count is None:
            partners = rng.permutation(len(mix_x))
            return mixed(partners, rng.beta(alpha, alpha, len(mix_x)))
        neighbors = np.argsort(cdist(mix_x, mix_x, metric="sqeuclidean"), axis=1)
        partners, weight = [], []
        for candidates in neighbors[:, 1 : neighbor_count + 1]:
            partners.append(rng.choice(candidates))
            weight.append(rng.beta(alpha, alpha))
        return mixed(partners, weight)

    for count in (None, 2, 5):
        method = "mixup" if count is None else "local_mixup"
        params = {"alpha": alpha, "seed": seed}
        if count is not None:
            params["k_neighbors"] = count
        yield Case(
            f"augmentation.mixup.{method}",
            "global" if count is None else f"neighbors-{count}",
            mix_x,
            "NumPy PCG64 beta and permutation; SciPy squared Euclidean neighbors",
            ("numpy", "scipy"),
            lambda count=count: mix_reference(count),
            params,
            target=mix_y,
            seed=seed,
            rtol=2e-13,
            atol=2e-12,
        )


def augmentation_cases(x, *, include_mixtures=True):
    from scipy.interpolate import (
        BSpline,
        CubicSpline,
        make_interp_spline,
    )
    from scipy.ndimage import gaussian_filter1d

    x = x.copy()
    x[0] = -0.5
    x[-1, ::4] = 0
    rows, cols = x.shape
    index = np.arange(cols)
    wavelength = 900 + np.linspace(0, 27, cols) ** 1.3
    seed = 107

    def case(method, params, oracle, *, variant="seeded", axis=None, scipy=None):
        def reference():
            return oracle(np.random.Generator(np.random.PCG64(seed)))

        return Case(
            f"augmentation.{method}",
            variant,
            x,
            f"NumPy PCG64 and {scipy or 'independent augmentation equations'}",
            ("numpy", "scipy") if scipy else ("numpy",),
            reference,
            {**params, "seed": seed},
            axis=axis,
            seed=seed,
            rtol=2e-13,
            atol=2e-12,
        )

    if include_mixtures:
        yield from augmentation_mixture_cases(rows, cols, seed)

    shape = (rows, 1)
    yield case(
        "noise.gaussian_noise",
        {"sigma": 0.19},
        lambda rng: (
            x + 0.19 * x.std(axis=1, keepdims=True) * rng.standard_normal(x.shape)
        ),
    )
    yield case(
        "noise.hetero_noise",
        {"noise_base": 0.13, "noise_signal_dep": 0.07},
        lambda rng: x + (0.13 + 0.07 * np.abs(x)) * rng.standard_normal(x.shape),
    )
    yield case(
        "noise.multiplicative_noise",
        {"sigma_gain": 0.1},
        lambda rng: x * (1 + 0.1 * rng.standard_normal(shape)),
    )
    yield case(
        "drift.path_length",
        {"path_length_std": 0.5, "min_path_length": 0.9},
        lambda rng: np.maximum(0.9, rng.normal(1, 0.5, shape)) * x,
    )
    yield case(
        "drift.linear_drift",
        {"offset_min": -0.2, "offset_max": 0.5, "slope_min": -0.13, "slope_max": 0.02},
        lambda rng: (
            x
            + rng.uniform(-0.2, 0.5, shape)
            + rng.uniform(-0.13, 0.02, shape) * (index - index.mean())
        ),
    )

    lo, hi = [-0.3, -0.7, 0.1, -0.2], [0.2, -0.1, 0.5, 0.3]

    def polynomial_drift(rng):
        coefficients = rng.uniform(
            np.array(lo)[:, None], np.array(hi)[:, None], (len(lo), rows)
        )
        return x + np.polynomial.polynomial.polyval(
            np.linspace(-1, 1, cols), coefficients
        )

    yield case("drift.poly_drift", {"coeff_min": lo, "coeff_max": hi}, polynomial_drift)

    def resample(data, source, grid):
        return np.stack(
            [
                np.interp(query, source, row)
                for query, row in zip(grid, data, strict=True)
            ]
        )

    yield case(
        "wavelength.wavelength_shift",
        {"shift_lo": -2, "shift_hi": 5},
        lambda rng: resample(x, wavelength, wavelength - rng.uniform(-2, 5, shape)),
        axis=wavelength,
    )
    def stretch(rng):
        center = wavelength.mean()
        return resample(
            x, wavelength, center + (wavelength - center) / rng.uniform(0.8, 1.3, shape)
        )

    yield case(
        "wavelength.wavelength_stretch",
        {"stretch_lo": 0.8, "stretch_hi": 1.3},
        stretch,
        axis=wavelength,
    )

    def warp(rng, grid, low, high):
        knots = np.linspace(grid[0], grid[-1], 5)
        return resample(
            rng.uniform(low, high, (rows, len(knots))),
            knots,
            np.broadcast_to(grid, x.shape),
        )

    yield case(
        "wavelength.local_warp",
        {"n_control_points": 5, "max_shift": 2},
        lambda rng: resample(x, wavelength, wavelength - warp(rng, wavelength, -2, 2)),
        axis=wavelength,
    )
    yield case(
        "spectral.magnitude_warp",
        {"n_control_points": 5, "gain_lo": 0.7, "gain_hi": 1.2},
        lambda rng: x * warp(rng, index, 0.7, 1.2),
    )
    yield case(
        "spectral.gauss_jitter",
        {"sigma_lo": 0.8, "sigma_hi": 1.7, "kernel_width": 9},
        lambda rng: np.stack(
            [
                gaussian_filter1d(row, sigma, radius=4, mode="mirror")
                for row, sigma in zip(x, rng.uniform(0.8, 1.7, rows), strict=True)
            ]
        ),
        scipy="scipy.ndimage.gaussian_filter1d (mirror)",
    )
    yield case(
        "spectral.unsharp_mask",
        {"amount_lo": 0.3, "amount_hi": 0.9, "sigma": 1.4, "kernel_width": 9},
        lambda rng: (
            x
            + rng.uniform(0.3, 0.9, shape)
            * (x - gaussian_filter1d(x, 1.4, radius=4, axis=1))
        ),
        scipy="scipy.ndimage.gaussian_filter1d (reflect)",
    )
    for fwhm in (1.7, 4.2):
        yield case(
            "scattering.instrument_broaden",
            {"fwhm": fwhm},
            lambda rng, fwhm=fwhm: gaussian_filter1d(
                x, fwhm / (2 * np.sqrt(2 * np.log(2))), axis=1
            ),
            variant=f"fwhm-{fwhm}",
            scipy="scipy.ndimage.gaussian_filter1d with FWHM-to-sigma conversion",
        )

    yield case(
        "scattering.scatter_sim_msc",
        {"a_low": -0.2, "a_high": 0.17, "b_low": 0.8, "b_high": 1.3},
        lambda rng: rng.uniform(-0.2, 0.17, shape) + rng.uniform(0.8, 1.3, shape) * x,
    )
    for operation in (np.add, np.subtract, np.multiply):
        yield case(
            "random.random_x_op",
            {
                "op_kind": operation.__name__,
                "operator_range_min": 0.2,
                "operator_range_max": 1.3,
            },
            lambda rng, operation=operation: operation(
                x, rng.uniform(0.2, 1.3, x.shape)
            ),
            variant=operation.__name__,
        )

    def rotate_translate(rng):
        left, right = rng.uniform(-0.12, 0.12, (2, *shape))
        pivot, height = rng.random((2, *shape))
        dx = np.linspace(0, 1, cols) - pivot
        intercept = height / 3
        return x + (intercept + np.where(dx <= 0, left, right) * dx) * x.std(
            axis=1, keepdims=True
        )

    yield case(
        "random.rotate_translate", {"p_range": 0.6, "y_factor": 3}, rotate_translate
    )

    def dropout(rng, mode):
        dropped = rng.random(x.shape) < 0.3
        if mode == "zero":
            return np.where(dropped, 0, x)
        return np.stack(
            [
                np.interp(index, index[~mask], row[~mask])
                for mask, row in zip(dropped, x, strict=True)
            ]
        )

    for mode in ("zero", "interp"):
        yield case(
            "spectral.channel_dropout",
            {"dropout_prob": 0.3, "mode": mode},
            lambda rng, mode=mode: dropout(rng, mode),
            variant=mode,
        )

    def simplify(rng, uniform):
        knots = [
            np.linspace(0, cols - 1, 6).astype(int)
            if uniform
            else np.unique(np.r_[0, rng.choice(index, 6, replace=False), cols - 1])
            for _ in x
        ]
        return np.stack(
            [
                CubicSpline(knot, row[knot])(index)
                for row, knot in zip(x, knots, strict=True)
            ]
        )

    for method in ("spline_curve_simplification", "spline_x_simplification"):
        for uniform in (True, False):
            yield case(
                f"splines.{method}",
                {"spline_points": 6, "uniform": uniform},
                lambda rng, uniform=uniform: simplify(rng, uniform),
                variant="uniform" if uniform else "random",
                scipy="scipy.interpolate.CubicSpline",
            )

    yield Case(
        SPLINE_SMOOTHING,
        "seeded",
        x,
        "scipy.interpolate.UnivariateSpline",
        (),
        lambda: spline_reference(x),
        {"seed": seed},
        seed=seed,
        rtol=2e-13,
        atol=2e-12,
        external_reference=True,
    )

    def spline_x(rng):
        anchors = np.linspace(0, cols - 1, max(2, round((cols + 4) * 0.21)))
        expected = []
        for row in x:
            spline = make_interp_spline(index, row)
            displacement = np.interp(
                spline.t, anchors, rng.uniform(-0.2, 0.3, len(anchors))
            )
            expected.append(BSpline(spline.t + displacement, spline.c, spline.k)(index))
        return np.stack(expected)

    yield case(
        "splines.spline_x_perturbations",
        {
            "perturbation_density": 0.21,
            "perturbation_range_min": -0.2,
            "perturbation_range_max": 0.3,
        },
        spline_x,
        scipy="scipy.interpolate.make_interp_spline and BSpline",
    )

    def spline_y(rng):
        variation = x.max() * 0.08
        baseline = rng.uniform(-variation, variation)
        anchors = np.linspace(0, cols, 7)
        values = baseline + rng.uniform(-variation, variation, (rows, len(anchors)))
        return x + CubicSpline(anchors, values, axis=1)(index)

    yield case(
        "splines.spline_y_perturbations",
        {"spline_points": 7, "perturbation_intensity": 0.08},
        spline_y,
        scipy="scipy.interpolate.CubicSpline",
    )

    def batch_effect(rng, scope):
        size = shape if scope == "sample" else (1, 1)
        offset = rng.normal(0, 0.2, size)
        slope = rng.normal(0, 0.3, size)
        gain = rng.normal(1, 0.1, size)
        return (
            x * gain + offset + slope * (index - index.mean()) / (np.ptp(index) + 1e-10)
        )

    for scope in ("batch", "sample"):
        yield case(
            "scattering.batch_effect",
            {
                "offset_std": 0.2,
                "slope_std": 0.3,
                "gain_std": 0.1,
                "variation_scope": scope,
            },
            lambda rng, scope=scope: batch_effect(rng, scope),
            variant=scope,
        )

    def spike_noise(rng):
        counts = rng.integers(1, 7, rows)
        channels = rng.integers(0, cols, (rows, 6))
        heights = rng.uniform(-0.2, 0.7, channels.shape)
        expected = x.copy()
        for row, count, candidate, height in zip(
            expected, counts, channels, heights, strict=True
        ):
            positions = np.unique(candidate[:count])
            row[positions] += height[: len(positions)]
        return expected

    yield case(
        "noise.spike_noise",
        {
            "n_spikes_min": 1,
            "n_spikes_max": 6,
            "amplitude_min": -0.2,
            "amplitude_max": 0.7,
        },
        spike_noise,
    )

    def integers(rng, low, high, size):
        # The region profiles start consecutive parameter blocks on fresh words.
        result = rng.integers(low, high, size)
        state = rng.bit_generator.state
        state["has_uint32"] = 0
        rng.bit_generator.state = state
        return result

    def regions(rng):
        centers = integers(rng, 0, cols, (rows, 3))
        widths = integers(rng, 5, 12, (rows, 3))
        # Clip only after forming the full half-open interval, including odd widths.
        starts = centers - widths // 2
        return starts.clip(min=0), (starts + widths).clip(max=cols)

    def band_mask(rng, mode):
        counts = integers(rng, 1, 4, rows)
        starts, ends = regions(rng)
        expected = x.copy()
        for row, count, a, b in zip(expected, counts, starts, ends, strict=True):
            for start, end in zip(a[:count], b[:count], strict=True):
                if mode == "zero":
                    row[start:end] = 0
                else:
                    boundary = row[[max(start - 1, 0), min(end, cols - 1)]]
                    row[start:end] = np.linspace(*boundary, end - start + 2)[1:-1]
        return expected

    for mode in ("zero", "interp"):
        yield case(
            "spectral.band_mask",
            {"n_bands_lo": 1, "n_bands_hi": 3, "bw_lo": 5, "bw_hi": 12, "mode": mode},
            lambda rng, mode=mode: band_mask(rng, mode),
            variant=mode,
        )

    def band_perturb(rng):
        starts, ends = regions(rng)
        gains = rng.uniform(0.7, 1.4, starts.shape)
        offsets = rng.uniform(-0.2, 0.5, starts.shape)
        expected = x.copy()
        for row, a, b, g, o in zip(expected, starts, ends, gains, offsets, strict=True):
            for start, end, gain, offset in zip(a, b, g, o, strict=True):
                row[start:end] = gain * row[start:end] + offset
        return expected

    yield case(
        "spectral.band_perturb",
        {
            "n_bands": 3,
            "bw_lo": 5,
            "bw_hi": 12,
            "gain_lo": 0.7,
            "gain_hi": 1.4,
            "offset_lo": -0.2,
            "offset_hi": 0.5,
        },
        band_perturb,
    )

    def local_clip(rng):
        starts, ends = regions(rng)
        expected = x.copy()
        for row, a, b in zip(expected, starts, ends, strict=True):
            for start, end in zip(a, b, strict=True):
                segment = row[start:end]
                row[start:end] = np.minimum(
                    segment, np.quantile(segment, 0.9, method="linear")
                )
        return expected

    yield case(
        "spectral.local_clip",
        {"n_regions": 3, "width_lo": 5, "width_hi": 12},
        local_clip,
    )

    def dead_band(rng, scope):
        expected = x.copy()
        groups = [expected] if scope == "batch" else [row[None, :] for row in expected]
        for group in groups:
            if rng.random() < 0.85:
                for _ in range(2):
                    width = rng.integers(4, 8)
                    start = rng.integers(0, cols - width, endpoint=True)
                    group[:, start : start + width] = rng.normal(
                        0, 0.08, (len(group), width)
                    )
        return expected

    for scope in ("batch", "sample"):
        yield case(
            "scattering.dead_band",
            {
                "n_bands": 2,
                "width_low": 4,
                "width_high": 7,
                "noise_std": 0.08,
                "probability": 0.85,
                "variation_scope": scope,
            },
            lambda rng, scope=scope: dead_band(rng, scope),
            variant=scope,
        )

    corr = 0.55

    def emsc_distort(rng):
        draws = rng.standard_normal((rows, 5)).T
        gain = np.clip(1.05 + 0.175 * draws[0], 0.7, 1.4)
        offset = np.clip(
            0.1 + 0.15 * (np.sqrt(1 - corr**2) * draws[1] - corr * (gain - 1.05) / 0.175),
            -0.2,
            0.4,
        )
        polynomial = np.vstack(
            [offset, draws[2:] * (0.12 / np.sqrt(np.arange(1, 4)))[:, None]]
        )
        return gain[:, None] * x + np.polynomial.polynomial.polyval(
            2 * (wavelength - wavelength[0]) / np.ptp(wavelength) - 1, polynomial
        )

    yield case(
        "scattering.emsc_distort",
        {
            "mult_low": 0.7,
            "mult_high": 1.4,
            "add_low": -0.2,
            "add_high": 0.4,
            "polynomial_order": 3,
            "polynomial_strength": 0.12,
            "correlation": corr,
        },
        emsc_distort,
        axis=wavelength,
    )


def spectral_quality_mask(values: np.ndarray, options: dict) -> np.ndarray:
    """Apply the independent NumPy acceptance rule to each spectrum."""
    with np.errstate(invalid="ignore"):
        return (
            (np.isnan(values).mean(axis=1) <= options["max_nan_ratio"])
            & ((values == 0).mean(axis=1) <= options["max_zero_ratio"])
            & ~np.isinf(values).any(axis=1)
            & (np.nanvar(values, axis=1) >= options["min_variance"])
            & (np.nanmin(values, axis=1) >= options["min_value"])
            & (np.nanmax(values, axis=1) <= options["max_value"])
        )


def filtering_cases(x):
    from scipy.stats import median_abs_deviation, pearsonr
    from sklearn.feature_selection import VarianceThreshold

    rows, cols = x.shape
    seed = 20261203 + cols
    rng = np.random.default_rng(seed)

    def case(
        method,
        variant,
        train,
        query,
        params,
        symbol,
        oracle,
        *,
        target=None,
        query_target=None,
        packages=("numpy",),
    ):
        return Case(
            f"filters.{method}",
            variant,
            train,
            symbol,
            packages,
            oracle,
            params,
            evaluation=query,
            target=target,
            evaluation_target=query_target,
            seed=seed,
            rtol=0,
            atol=0,
        )

    width = rows
    train = rng.normal(size=(30, width)) * np.geomspace(0.1, 2, width)
    train[:, 0] = 4
    query = rng.laplace(size=(7, width))
    yield case(
        "variance",
        "population-threshold",
        train,
        query,
        {"threshold": 0.3},
        "sklearn.feature_selection.VarianceThreshold",
        lambda: VarianceThreshold(threshold=0.3).fit(train).transform(query),
        packages=("scikit-learn",),
    )

    y = -train[:, -1] + 0.3 * train[:, -2]

    def correlation_filter(threshold):
        nonconstant = np.ptp(train, axis=0) > 0
        correlations = np.zeros(width)
        correlations[nonconstant] = pearsonr(train[:, nonconstant], y[:, None], axis=0).statistic
        return query[:, np.abs(correlations) >= threshold]

    for threshold in (0.25, 0.85):
        yield case(
            "correlation",
            f"threshold-{threshold}",
            train,
            query,
            {"threshold": threshold},
            "scipy.stats.pearsonr",
            lambda threshold=threshold: correlation_filter(threshold),
            target=y,
            packages=("scipy",),
        )

    def leverage(training, held_out, center, components, absolute):
        offset = training.mean(axis=0) if center else 0
        _, singular, directions = np.linalg.svd(training - offset, full_matrices=False)
        squared = singular**2
        ridge = 1e-10 * squared.sum() / training.shape[1]

        def scores(data):
            return np.sum(
                ((data - offset) @ directions[:components].T) ** 2
                / (squared[:components] + ridge),
                axis=1,
            )

        cutoff = 2 * scores(training).mean() if absolute is None else absolute
        return scores(held_out) <= cutoff

    for center, components, absolute in (
        (True, None, None),
        (True, 4, 0.35),
        (False, None, 0.4),
    ):
        p = cols if components else width
        training = rng.normal(size=(25, p)) * np.linspace(0.5, 3, p) + 2.0
        held_out = np.vstack((training[:7], 4 * training[7:11]))
        options = {
            "method": "pca" if components else "hat",
            "center": center,
            "n_components": components or 0,
        }
        if absolute is not None:
            options["absolute_threshold"] = absolute
        yield case(
            "high_leverage",
            f"center-{center}-components-{components}",
            training,
            held_out,
            options,
            "NumPy SVD and regularized quadratic forms",
            lambda training=training, held_out=held_out, center=center, components=components, absolute=absolute: (
                leverage(training, held_out, center, components, absolute)[:, None]
            ),
        )

    options = {
        "max_nan_ratio": 0.25,
        "max_zero_ratio": 0.5,
        "min_variance": 0.02,
        "min_value": -1,
        "max_value": 3,
    }
    for p in (4, 12):
        probe = np.tile(np.linspace(0.5, 1.5, p), (9, 1))
        probe[1, 0] = np.nan
        probe[2, : p // 2] = np.nan
        probe[3, : p // 2] = 0
        probe[4, : p // 2 + 1] = 0
        probe[5] = 1
        probe[6, 0] = np.inf
        probe[7, 0] = -2
        probe[8, -1] = 4
        yield case(
            "spectral_quality",
            f"channels-{p}",
            probe[[0]],
            probe,
            options,
            SPECTRAL_QUALITY_REFERENCE,
            lambda probe=probe: spectral_quality_mask(probe, options)[:, None],
        )

    comp_train = rng.normal(size=(40, 4))
    comp_query = np.vstack(
        [comp_train[:7], np.zeros(4), [4, 1, -3, 0], np.full(4, 6.0)]
    )
    comp_quality = {
        "max_nan_ratio": 0.25,
        "max_zero_ratio": 0.5,
        "min_variance": 0.0,
        "min_value": -10,
        "max_value": 10,
    }

    def composite(mode):
        high = leverage(comp_train, comp_query, True, None, 0.4)
        checks = spectral_quality_mask(comp_query, comp_quality)
        assert np.any(high & ~checks) and np.any(checks & ~high)
        return (high & checks if mode == "any" else high | checks)[:, None]

    for mode in ("any", "all"):
        yield case(
            "composite",
            mode,
            comp_train,
            comp_query,
            {"mode": mode, "absolute_threshold": 0.4, **comp_quality},
            "NumPy SVD and boolean composition",
            lambda mode=mode: composite(mode),
        )

    mahal_train = rng.normal(size=(39, 3)) @ np.array(
        [[2, 0.5, 0], [1, 3, 2], [0, -0.5, 1]]
    )
    mahal_query = np.vstack((0.3 * mahal_train[:7], 6 * mahal_train[7:11]))

    def mahalanobis():
        centered = mahal_query - mahal_train.mean(axis=0)
        precision = np.linalg.inv(np.cov(mahal_train, rowvar=False))
        return (np.einsum("ni,ij,nj->n", centered, precision, centered) <= 4.0)[:, None]

    yield case(
        "x_outlier",
        "unequal-axis-covariance",
        mahal_train,
        mahal_query,
        {"method": "mahalanobis", "threshold": 2.0},
        "NumPy sample covariance and quadratic forms",
        mahalanobis,
    )

    # Default cutoff sqrt(chi2.ppf(0.975, p)) with the sample covariance
    # (ddof = 1): query rows at 1 -+ 1e-6 and 1 -+ 1e-7 of the cutoff separate
    # the exact quantile from an approximation and ddof 1 from ddof 0.
    from scipy.stats import chi2

    mahal_mean = mahal_train.mean(axis=0)
    mahal_precision = np.linalg.inv(np.cov(mahal_train, rowvar=False))
    mahal_cutoff = float(np.sqrt(chi2.ppf(0.975, mahal_train.shape[1])))
    directions = rng.normal(size=(6, mahal_train.shape[1]))
    factors = (1 - 1e-6, 1 + 1e-6, 1 - 1e-7, 1 + 1e-7, 0.5, 1.5)
    near_query = np.array(
        [
            mahal_mean + u * mahal_cutoff * f / np.sqrt(u @ mahal_precision @ u)
            for f, u in zip(factors, directions, strict=True)
        ]
    )

    def mahalanobis_default():
        centered = near_query - mahal_mean
        distance = np.einsum("ni,ij,nj->n", centered, mahal_precision, centered)
        return (np.sqrt(distance) <= mahal_cutoff)[:, None]

    yield case(
        "x_outlier",
        "near-exact-chi2-cutoff",
        mahal_train,
        near_query,
        {"method": "mahalanobis"},
        "NumPy sample covariance and scipy.stats.chi2.ppf(0.975, p)",
        mahalanobis_default,
        packages=("numpy", "scipy"),
    )

    y_train = rng.lognormal(mean=1.2, sigma=0.6, size=47)
    y_train[2] = np.nan
    y_query = np.r_[rng.lognormal(mean=1.2, sigma=0.8, size=13), np.nan, -20.0, 60.0]
    finite = y_train[np.isfinite(y_train)]

    def target_mask(method):
        q1, q3 = np.quantile(finite, [0.25, 0.75])
        scale = np.array([-1.5, 1.5])
        ranges = {
            "iqr": [q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)],
            "zscore": finite.mean() + scale * finite.std(),
            "percentile": np.percentile(finite, [10, 85]),
            "mad": np.median(finite) + scale * 1.4826 * median_abs_deviation(finite),
        }
        lo, hi = ranges[method]
        return ((y_query >= lo) & (y_query <= hi))[:, None]

    for method in ("iqr", "zscore", "percentile", "mad"):
        yield case(
            "y_outlier",
            method,
            np.zeros((len(y_train), 1)),
            np.zeros((len(y_query), 1)),
            {
                "method": method,
                "threshold": 1.5,
                "lower_percentile": 10,
                "upper_percentile": 85,
            },
            "NumPy quantile and standard deviation; SciPy median_abs_deviation",
            lambda method=method: target_mask(method),
            target=y_train,
            query_target=y_query,
            packages=("numpy", "scipy"),
        )


def live_spectral_results(
    out: Path,
    method: str | Collection[str] | None = None,
    *,
    scoped_preprocessing_only: bool = False,
    augmentation_only: bool = False,
    filters_only: bool = False,
    diagnostics_only: bool = False,
    calibration_transfer_only: bool = False,
) -> list[dict]:
    from n4m import version as n4m_version
    from n4m._ffi import lib, library_path

    # One run can measure several catalog IDs: ``method`` is an ID or a collection of IDs.
    selected = {method} if isinstance(method, str) else None if method is None else set(method)

    def wanted(case):
        return selected is None or case.method in selected

    native_metadata = {
        "library_revision": ctypes.string_at(lib.n4m_get_git_revision()).decode(),
        "library_sha256": digest(Path(library_path()).read_bytes()),
        "library_version": n4m_version(),
    }
    library = Path(library_path()).resolve()
    rows = []
    profiles = zip(
        spectra(),
        ("haar", "db4", "sym4"),
        ("periodization", "symmetric", "zero"),
        strict=True,
    )
    probe = native_probe.find_probe(library)
    if calibration_transfer_only:
        from threadpoolctl import threadpool_limits

        host = {**execution_host(), "threads_per_cell": 1, "concurrent_cells": 1}
        with threadpool_limits(limits=1):
            rows.extend(
                {**measure(out, "calibration", case, native_metadata, probe, library, threads=1),
                 "host": host}
                for case in calibration_transfer_cases() if wanted(case)
            )
        return rows
    if diagnostics_only or not (
        scoped_preprocessing_only or augmentation_only or filters_only
    ):
        rows.extend(
            measure(out, "diagnostic", case, native_metadata, probe, library)
            for case in diagnostic_live_cases.cases(Case)
            if wanted(case)
        )
        if diagnostics_only:
            return rows
    if not (scoped_preprocessing_only or augmentation_only or filters_only) and (selected is None or ABSORBANCE in selected):
        rows.extend(
            measure(out, name, case, native_metadata, probe, library) for name, case in absorbance_cases()
        )
        if selected == {ABSORBANCE}:
            return rows
    for (name, x, rng), family, mode in profiles:
        groups = [
            derivative_cases(x),
            spectral_encoding_cases(x),
            alignment_cases(x),
            transfer_cases(x),
            scaling_cases(x, np.random.default_rng(20261203)),
            scatter_cases(x, np.random.default_rng(20261203)),
            discrete_resampling_cases(x),
        ]
        if augmentation_only:
            groups = [augmentation_cases(x)]
        elif filters_only:
            groups = [filtering_cases(x)]
        elif not scoped_preprocessing_only:
            groups.extend((augmentation_cases(x), filtering_cases(x)))
            groups.extend(
                (
                    baseline_cases(x, name),
                    wavelet_cases(x, rng, family, mode),
                    resampling_cases(x, rng),
                    conversion_cases(x, rng),
                    fitted_preprocessing_cases(x),
                    interval_cases(x, name),
                )
            )
        for cases in groups:
            rows.extend(
                measure(out, name, case, native_metadata, probe, library)
                for case in cases
                if wanted(case)
            )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--method",
        action="append",
        help="Run only the cases for this catalog ID; repeat it to run several IDs in one grouped run",
    )
    profiles = parser.add_mutually_exclusive_group()
    profiles.add_argument(
        "--scoped-preprocessing-only",
        action="store_true",
        help="Measure only the added preprocessing cases",
    )
    profiles.add_argument(
        "--augmentation-only",
        action="store_true",
        help="Measure the augmentation cases only",
    )
    profiles.add_argument(
        "--filters-only", action="store_true", help="Measure the filter cases only"
    )
    profiles.add_argument(
        "--diagnostics-only",
        action="store_true",
        help="Measure the diagnostic cases only",
    )
    profiles.add_argument(
        "--calibration-transfer-only", action="store_true",
        help="Measure calibration transfer against the same stock references as the SDK profiles",
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    from n4m._ffi import lib, library_path

    results = live_spectral_results(
        args.out,
        args.method,
        scoped_preprocessing_only=args.scoped_preprocessing_only,
        augmentation_only=args.augmentation_only,
        filters_only=args.filters_only,
        diagnostics_only=args.diagnostics_only,
        calibration_transfer_only=args.calibration_transfer_only,
    )
    if not results:
        parser.error(f"No live spectral cases for {args.method!r}")
    release_sha = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=REPO, text=True
    )
    source_dirty = subprocess.check_output(
        ["git", "status", "--porcelain"], cwd=REPO, text=True
    )
    library_path = Path(library_path()).resolve()
    probe = native_probe.find_probe(library_path)
    payload = {
        "schema_version": 1,
        "release_sha": release_sha.strip(),
        "source_dirty": bool(source_dirty),
        "source_sha256": digest(Path(__file__).read_bytes()),
        "diagnostic_cases_source_sha256": digest(
            Path(diagnostic_live_cases.__file__).read_bytes()
        ),
        "diagnostic_reference_sources": diagnostic_live_cases.reference_source_digests(
            REPO, {row["method"] for row in results}
        ),
        "native_probe_source_sha256": digest(native_probe.SOURCE.read_bytes()),
        "native_probe_sha256": digest(probe.read_bytes()),
        "native_library_sha256": digest(library_path.read_bytes()),
        "native_library_revision": ctypes.string_at(
            lib.n4m_get_git_revision()
        ).decode(),
        "cells": results,
    }
    (args.out / "live-spectral-v1.json").write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(Counter(row["status"] for row in results))
    return int(any(row["status"] != "pass" for row in results))


if __name__ == "__main__":
    raise SystemExit(main())
