"""Measure live spectral and preprocessing references on generated spectra."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import platform
import subprocess
import tempfile
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from importlib.metadata import version
from io import BytesIO
from pathlib import Path
from time import perf_counter_ns
from typing import Literal
from zipfile import ZipFile

import numpy as np

from benchmarks.cross_binding import spectral_estimator_probe as native_probe
from benchmarks.cross_binding.qualify_predict import REPO, digest, store_array, timing
from benchmarks.cross_binding.replay_evidence import replay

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


@dataclass(frozen=True)
class ThirdParty:
    key: str
    symbol: str
    packages: tuple[str, ...]
    call: Callable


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
    third_party: ThirdParty | None = None
    description: str | None = None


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


def baseline_cases(x):
    from pybaselines import Baseline
    from scipy.ndimage import grey_opening, uniform_filter1d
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
    yield Case(
        BEADS,
        "beads",
        x,
        "BEADS toolbox.beads",
        (),
        lambda: octave_beads(x),
        BEADS_PARAMS,
        rtol=BEADS_TOLERANCE[0],
        atol=BEADS_TOLERANCE[1],
        language="Octave",
        third_party=ThirdParty(
            "pybaselines",
            "pybaselines.Baseline.beads",
            ("pybaselines", "numpy", "scipy"),
            lambda: pybaselines_beads(x, BEADS_PARAMS),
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

    def rolling_ball():
        opening = grey_opening(x, size=(1, 11), mode="nearest")
        count = uniform_filter1d(np.ones(x.shape[1]), size=7, mode="constant")
        return x - uniform_filter1d(opening, size=7, mode="constant") / count

    yield Case(
        prefix + "rolling_ball",
        "clipped-window",
        x,
        "scipy.ndimage.grey_opening + uniform_filter1d",
        ("scipy",),
        rolling_ball,
        {"half_window": 5, "smooth_half_window": 3},
    )
    for method, (params, extras) in settings.items():
        ref_params = {
            "poly_order" if k == "polyorder" else k: v for k, v in params.items()
        }
        ref_params.update(extras)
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

        def epo(centered=centered):
            fitted = LinearRegression(fit_intercept=centered).fit(
                condition[:, None], shifted
            )
            center = condition.mean() if centered else 0
            return eval_shifted - np.outer(
                eval_condition - center, fitted.coef_.ravel()
            )

        yield Case(
            "preprocessing.orthogonalization.epo",
            f"external-parameter-centered-{centered}",
            shifted,
            "sklearn.linear_model.LinearRegression",
            ("scikit-learn",),
            epo,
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
                return CubicSpline(nm, x, axis=1)(target)
            return interp1d(nm, x, axis=1, kind=mode)(target)

        yield Case(
            prefix + "resampler",
            mode,
            x,
            "scipy.interpolate." + ("CubicSpline" if mode == "cubic" else "interp1d"),
            ("scipy",),
            interpolate,
            {"target_wavelengths": target.tolist(), "method": mode},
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
            env={**os.environ, "N4M_BEADS_REFERENCE_DIR": work},
            check=True,
            text=True,
            capture_output=True,
            timeout=60,
        )
    elapsed, runtime, *values = result.stdout.splitlines()
    return (
        np.loadtxt(values, delimiter=",", ndmin=2),
        {"Octave": runtime, "BEADS toolbox": BEADS_TOOLBOX_VERSION},
        float(elapsed),
    )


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


def conversion_cases(x, rng):
    import astropy.units as u
    import pandas as pd
    from sklearn.preprocessing import MinMaxScaler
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
            prefix + "to_absorbance",
            label,
            transmittance,
            "astropy.units dimensionless to dex",
            ("astropy",),
            lambda unit=unit, transmittance=transmittance: (
                -u.Dex(transmittance * unit).to_value(u.dex(u.dimensionless_unscaled))
            ),
            params,
        )
        yield Case(
            prefix + "from_absorbance",
            label,
            absorbance,
            "astropy.units dex to dimensionless",
            ("astropy",),
            lambda unit=unit: u.Dex(-absorbance).to_value(unit),
            params,
        )
        yield Case(
            prefix + "kubelka_munk",
            label,
            transmittance,
            "mdatools::prep.ref2km",
            (),
            lambda: r_km(fraction, "forward"),
            params,
            language="R",
        )
        f = np.exp(x / max(x.max(), 0.01) * 13 - 9)
        yield Case(
            prefix + "from_kubelka_munk",
            label,
            f,
            "stats::uniroot over mdatools::prep.ref2km",
            (),
            lambda percent=percent, f=f: _inverse_km(f, percent),
            params,
            language="R",
        )

    for percent in (False, True):
        # The two calibration observations define the featurewise affine fit.
        dark = (
            rng.uniform(-0.2, 0.2, size=x.shape[1]) * x.std()
            if percent
            else np.zeros(x.shape[1])
        )
        white = dark + rng.uniform(0.7, 2.5, size=x.shape[1]) * x.std()
        radiance = dark + fraction * (white - dark)
        fit = np.stack((dark, white))
        params = {"white_reference": white.tolist(), "as_percent": percent}
        if percent:
            params["dark_reference"] = dark.tolist()
        output_range = (0, 100 if percent else 1)
        yield Case(
            prefix + "reflectance_from_references",
            f"dark-and-percent-{percent}",
            radiance,
            "sklearn.preprocessing.MinMaxScaler",
            ("scikit-learn",),
            lambda fit=fit, radiance=radiance, output_range=output_range: (
                MinMaxScaler(feature_range=output_range).fit(fit).transform(radiance)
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
            },
            axis=axis,
        )


def _inverse_km(f, percent):
    result, versions = r_km(f, "inverse")
    return result * (100 if percent else 1), versions


def measure(out, name, case, native_metadata, probe, library):
    from n4m import roles

    parameters = case.params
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
    if case.evaluation_target is not None:
        inputs["y_eval"] = store_array(out, case.evaluation_target)
    operands = {}
    row = {
        "method": case.method,
        "operation": "fit_transform",
        "source_kind": "independent_reference",
        "canonical_reference": "spectral_reference",
        "profile_id": BEADS_PROFILE
        if case.method == BEADS
        else f"live_spectral_v1/{case.method}",
        "scenario": {
            "id": f"live-spectral/{case.method}/{name}/{case.variant}",
            "parameters": parameters,
            "inputs": inputs,
            "seed": 20261203,
        },
        "operands": operands,
        "comparisons": [],
    }
    if case.description:
        row["scenario"]["description"] = case.description

    def python_binding():
        if case.method == "preprocessing.orthogonalization.epo":
            from n4m.domain_adaptation.orthogonalization import EPO

            model = EPO(**parameters).fit(case.x, case.target)
            return model.transform_with_d(evaluation, case.evaluation_target)
        model = roles.method_class(case.method)(**parameters).fit(
            case.x, case.target, **fit_inputs
        )
        output = model.transform(evaluation)
        if case.method.endswith(("_pca", "_svd")):
            output = canonical_scores(output)
        if case.method.endswith("axis_unit_conversion"):
            return output, np.asarray(model.fit_result_["axis"]).ravel()
        return output

    def native():
        if case.evaluation_target is not None:
            raise native_probe.UnsupportedProfile(
                "The generic C ABI transform has no evaluation-target input"
            )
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
            case.method.endswith("axis_unit_conversion"),
        )
        if case.method.endswith(("_pca", "_svd")):
            values = canonical_scores(values)
        return values, milliseconds

    symbol = (
        "n4m.domain_adaptation.orthogonalization.EPO.transform_with_d"
        if case.method == "preprocessing.orthogonalization.epo"
        else "n4m.roles generic fit and transform"
    )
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
            {**native_metadata, "symbol": native_probe.SYMBOL},
        ),
    ]
    if third := case.third_party:
        routes.append(
            (third.key, third.call, "Python", third.packages, {"symbol": third.symbol})
        )
    for key, call, language, packages, metadata in routes:
        external_process = key == "spectral_reference" and language != "Python"
        in_process_clock = case.method == BEADS and key == "spectral_reference"
        if in_process_clock:
            metadata["source_sha256"] = BEADS_TOOLBOX_SHA256
        try:
            if packages:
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
                metadata["versions"] = versions
                runtime = versions[language]
            if key == "native_c_abi":
                scope = native_probe.TIMING_SCOPE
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
            if (case.third_party is None or key != case.third_party.key) and (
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
    if third := case.third_party:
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
            if case.third_party is None or edge["left"] != case.third_party.key
        )
        else "fail"
    )
    return row


def live_spectral_results(out: Path, method: str | None = None) -> list[dict]:
    from n4m import version as n4m_version
    from n4m._ffi import lib, library_path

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
    with tempfile.TemporaryDirectory(prefix="n4m-spectral-probe-") as directory:
        probe = native_probe.build_probe(Path(directory), library)
        for (name, x, rng), family, mode in profiles:
            for cases in (
                baseline_cases(x),
                wavelet_cases(x, rng, family, mode),
                resampling_cases(x, rng),
                conversion_cases(x, rng),
                fitted_preprocessing_cases(x),
            ):
                rows.extend(
                    measure(out, name, case, native_metadata, probe, library)
                    for case in cases
                    if method is None or case.method == method
                )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--method", help="Run only the cases for this catalog ID")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    from n4m._ffi import lib, library_path

    results = live_spectral_results(args.out, args.method)
    if not results:
        parser.error(f"No live spectral cases for {args.method!r}")
    release_sha = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=REPO, text=True
    )
    source_dirty = subprocess.check_output(
        ["git", "status", "--porcelain"], cwd=REPO, text=True
    )
    library_path = Path(library_path())
    payload = {
        "schema_version": 1,
        "release_sha": release_sha.strip(),
        "source_dirty": bool(source_dirty),
        "source_sha256": digest(Path(__file__).read_bytes()),
        "native_probe_source_sha256": digest(native_probe.SOURCE.read_bytes()),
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
