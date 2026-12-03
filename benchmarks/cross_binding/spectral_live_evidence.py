"""Measure live spectral and preprocessing references on generated spectra."""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from importlib.metadata import version
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from benchmarks.cross_binding.qualify_predict import REPO, digest, store_array, timing
from benchmarks.cross_binding.replay_evidence import replay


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
        "beads": (
            {"lam_0": 0.15, "lam_1": 0.5, "lam_2": 0.5, "tol": 0.001},
            {"freq_cutoff": 0.005, "fit_parabola": True},
        ),
        "modpoly": ({"polyorder": 2}, {}),
        "imodpoly": ({"polyorder": 2}, {"mask_initial_peaks": False}),
        "snip": ({"max_half_window": 5}, {}),
    }
    prefix = "preprocessing.baselines."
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
            # BEADS uses the pre-existing owner fixture tolerance for the
            # independently implemented banded and sparse iterative solvers.
            rtol=1e-7 if method == "beads" else 2e-8,
            atol=1e-6 if method == "beads" else 2e-9,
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


def measure(out, name, case, native_metadata):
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
    operands = {}
    row = {
        "method": case.method,
        "operation": "fit_transform",
        "source_kind": "independent_reference",
        "canonical_reference": "spectral_reference",
        "profile_id": f"live_spectral_v1/{case.method}",
        "scenario": {
            "id": f"live-spectral/{case.method}/{name}/{case.variant}",
            "parameters": parameters,
            "inputs": inputs,
            "seed": 20261203,
        },
        "operands": operands,
        "comparisons": [],
    }

    def native():
        model = roles.method_class(case.method)(**parameters).fit(case.x, **fit_inputs)
        output = model.transform(evaluation)
        if case.method.endswith(("wavelet_pca", "wavelet_svd")):
            output = canonical_scores(output)
        if case.method.endswith("axis_unit_conversion"):
            return output, np.asarray(model.fit_result_["axis"]).ravel()
        return output

    for key, call in (("spectral_reference", case.reference), ("python_roles", native)):
        reference = key == "spectral_reference"
        language = case.language if reference else "Python"
        external_process = language != "Python"
        metadata = {"symbol": case.symbol} if reference else native_metadata
        try:
            if reference and not external_process:
                metadata["versions"] = {
                    package: version(package) for package in case.packages
                }
            elapsed = []
            for _ in range(2 if external_process else 4):
                started = perf_counter_ns()
                values = call()
                elapsed.append((perf_counter_ns() - started) / 1e6)
            runtime = platform.python_version()
            scope = "Python binding fit and transform"
            if reference:
                scope = case.symbol
            if external_process:
                values, versions = values
                metadata["versions"] = versions
                runtime = versions[language]
                scope += " (includes interpreter launch and CSV transfer)"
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
            operands[key] = {
                **metadata,
                "language": language,
                "status": "execution_error",
                "reason": f"{type(exc).__name__}: {detail}",
            }
            row["status"] = "execution_error"

    if "status" in row:
        return row
    outputs = ["output"] + (
        ["axis"] if "axis" in operands["spectral_reference"] else []
    )
    for output in outputs:
        edge = {
            "left": "python_roles",
            "right": "spectral_reference",
            "output": output,
            "metric": "elementwise_allclose",
            "rtol": case.rtol,
            "atol": case.atol,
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
        if all(edge["status"] == "pass" for edge in row["comparisons"])
        else "fail"
    )
    return row


def live_spectral_results(out: Path) -> list[dict]:
    from n4m import version as n4m_version
    from pls4all._ffi import lib

    native_metadata = {
        "library_revision": lib.n4m_get_git_revision().decode(),
        "library_sha256": digest(Path(lib._name).read_bytes()),
        "library_version": n4m_version(),
    }
    rows = []
    profiles = zip(
        spectra(),
        ("haar", "db4", "sym4"),
        ("periodization", "symmetric", "zero"),
        strict=True,
    )
    for (name, x, rng), family, mode in profiles:
        for cases in (
            baseline_cases(x),
            wavelet_cases(x, rng, family, mode),
            resampling_cases(x, rng),
            conversion_cases(x, rng),
        ):
            rows.extend(measure(out, name, case, native_metadata) for case in cases)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    from pls4all._ffi import lib

    results = live_spectral_results(args.out)
    release_sha = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=REPO, text=True
    )
    source_dirty = subprocess.check_output(
        ["git", "status", "--porcelain"], cwd=REPO, text=True
    )
    library_path = Path(lib._name)
    payload = {
        "schema_version": 1,
        "release_sha": release_sha.strip(),
        "source_dirty": bool(source_dirty),
        "source_sha256": digest(Path(__file__).read_bytes()),
        "native_library_sha256": digest(library_path.read_bytes()),
        "native_library_revision": lib.n4m_get_git_revision().decode(),
        "cells": results,
    }
    (args.out / "live-spectral-v1.json").write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(Counter(row["status"] for row in results))
    return int(any(row["status"] != "pass" for row in results))


if __name__ == "__main__":
    raise SystemExit(main())
