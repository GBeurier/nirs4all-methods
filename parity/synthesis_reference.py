#!/usr/bin/env python3
# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""References of the methods that make synthetic spectra, from SciPy, NumPy and tmm.

``reference(case)`` computes a case without ``n4m``: Voigt bands with
``scipy.special.voigt_profile``, every draw with ``numpy.random.default_rng``,
ranks and quantiles with SciPy, and the attenuated total reflection with the
Fresnel reflectance of the ``tmm`` package. To write the stored fixture again:

    python parity/synthesis_reference.py
"""

import importlib.metadata
import json
from pathlib import Path

import numpy as np

FIXTURE = Path(__file__).parent / "fixtures/synthesis_v1.json"
GRID = np.linspace(1000.0, 2500.0, 61)
AXIS = np.linspace(1100.0, 2400.0, 40) + 5.0 * np.sin(np.arange(40))
CORRELATION = [1.0, 0.8, -0.3, 0.8, 1.0, 0.1, -0.3, 0.1, 1.0]
LOGARITHMS = [[0.0, 0.3], [1.0, 0.5], [-1.0, 0.2]]
WEIGHTS = [1.0, -2.0, 0.5]


def component_mixture(X, p):
    from scipy.special import voigt_profile

    grid, centers = np.asarray(p["wavelengths"]), p["band_centers"]
    gammas = p.get("band_gammas") or [0.0] * len(centers)
    components = p.get("band_components") or [0] * len(centers)
    spectra = np.zeros((X.shape[1], grid.size))
    bands = zip(centers, p["band_sigmas"], gammas, p["band_amplitudes"], components, strict=True)
    for center, sigma, gamma, amplitude, k in bands:
        peak = 1.0 if p.get("band_scale") == "area" else voigt_profile(0.0, sigma, gamma)
        spectra[k] += amplitude * voigt_profile(grid - center, sigma, gamma) / peak
    return X @ spectra


def concentration_sampler(X, p):
    rng, size = np.random.default_rng(p.get("seed", 0)), (p["n_samples"], len(X))
    law = p.get("law", "dirichlet")
    if law == "dirichlet":
        return rng.dirichlet(X[:, 0], size[0])
    if law == "uniform":
        return rng.uniform(X[:, 0], X[:, 1], size)
    correlation = np.reshape(p.get("correlation") or np.eye(len(X)), (len(X), len(X)))
    normal = rng.standard_normal(size) @ np.linalg.cholesky(correlation).T
    abundance = np.exp(X[:, 0] + X[:, 1] * normal)
    return abundance if law == "lognormal" else abundance / abundance.sum(1, keepdims=True)


def target_sampler(X, p):
    from scipy import stats

    y, law = X @ p["coefficients"], p.get("law", "linear")
    noise = p.get("noise_std", 0.0) * np.random.default_rng(p.get("seed", 0)).standard_normal(len(X))
    if law == "classes":
        cuts = p.get("thresholds")
        if not cuts:
            shares = np.cumsum(p["class_weights"])
            cuts = np.quantile(y + noise, shares[:-1] / shares[-1])
        return np.digitize(y + noise, cuts, right=True)[:, None]
    if law != "linear":
        quantiles = stats.rankdata(y) / (len(y) + 1)
        scale = stats.lognorm(p.get("lognormal_sigma", 0.5))
        y = {"uniform": quantiles, "normal": stats.norm.ppf(quantiles), "lognormal": scale.ppf(quantiles)}[law]
    if p.get("target_range"):
        low, high = p["target_range"]
        y = low + (high - low) * (y - y.min()) / np.ptp(y)
    return (y + noise)[:, None]


def flicker(rng, shape, exponent):
    """Unit-variance noise of Timmer and Koenig (1995), by the inverse real FFT of twice the length."""
    rows, p = shape
    pairs = np.append(rng.standard_normal((rows, 2 * p - 1)), np.zeros((rows, 1)), 1).reshape(rows, p, 2)
    power = np.arange(1.0, p + 1) ** -exponent
    spectrum = np.zeros((rows, p + 1), complex)
    spectrum[:, 1:] = np.sqrt(power / power.sum()) * (pairs[..., 0] - 1j * pairs[..., 1]) * p
    spectrum[:, p] *= 2.0
    return np.fft.irfft(spectrum, 2 * p)[:, :p]


def detector_noise(X, p):
    """The linear camera model of EMVA 1288, in electrons."""
    rng, full = np.random.default_rng(p.get("seed", 0)), p.get("reference_electrons", 1e6)
    absorbance, dark = p.get("signal", "absorbance") == "absorbance", p.get("dark_electrons", 0.0)
    n = full * (10.0**-X if absorbance else X) + dark
    if p.get("shot_noise", True):
        n = rng.poisson(n).astype(float)
    n = n + p.get("read_noise", 100.0) * rng.standard_normal(X.shape) if p.get("read_noise", 100.0) else n
    if p.get("flicker_noise"):
        n = n + p["flicker_noise"] * flicker(rng, X.shape, p.get("flicker_exponent", 1.0))
    if p.get("full_well"):
        n = np.clip(n, 0.0, p["full_well"])
    if p.get("adc_bits"):
        step = p["full_well"] / (2 ** p["adc_bits"] - 1)
        n = np.rint(n / step) * step
    n = n - dark
    return -np.log10(np.maximum(n, 1.0) / full) if absorbance else n / full


def to_atr(X, p, axis):
    """Absorbance of the exact Fresnel reflectance: X and the path give the extinction coefficient.

    Unpolarized light takes the mean of both polarizations, as Harrick and du Pre (1966) define it.
    """
    from tmm import coh_tmm

    crystal, sample = p.get("crystal_index", 2.42), p.get("sample_index", 1.5)
    polarization, angle = p.get("polarization", "unpolarized"), np.radians(p.get("angle", 45.0))
    out = np.empty_like(X)
    for (i, j), absorbance in np.ndenumerate(X):
        wavelength = axis[j]
        k = np.log(10.0) * absorbance * wavelength * 1e-6 / (4.0 * np.pi * p.get("path_length", 1.0))
        waves = "sp" if polarization == "unpolarized" else polarization
        index = [crystal, sample + 1j * k]
        light = [coh_tmm(w, index, [np.inf] * 2, angle, wavelength)["R"] for w in waves]
        out[i, j] = -p.get("reflections", 1.0) * np.mean(np.log10(light))
    return out


def drift(X, p, axis):
    rng = np.random.default_rng(p.get("seed", 0))
    offset = rng.normal(p["offset_mean"], p["offset_std"], len(X))
    slope = rng.normal(p["slope_mean"], p["slope_std"], len(X))
    return X + offset[:, None] + slope[:, None] * (axis - axis.mean())


def polynomial(X, p, axis):
    std = np.asarray(p["coeff_std"])[:, None]
    draws = np.random.default_rng(p.get("seed", 0)).standard_normal((len(std), len(X))) * std
    unit = 2.0 * (axis - axis[0]) / (axis[-1] - axis[0]) - 1.0
    return X + np.polynomial.polynomial.polyval(unit, draws)


def interpolate(X, axis, queries):
    return np.array([np.interp(q, axis, row) for q, row in zip(queries, X, strict=True)])


def shift(X, p, axis):
    draws = np.random.default_rng(p.get("seed", 0)).normal(p["shift_mean"], p["shift_std"], len(X))
    return interpolate(X, axis, axis - draws[:, None])


def stretch(X, p, axis):
    draws = np.random.default_rng(p.get("seed", 0)).normal(1.0, p["stretch_std"], len(X))
    return interpolate(X, axis, axis.mean() + (axis - axis.mean()) / draws[:, None])


def warp(X, p, axis):
    draws = np.random.default_rng(p.get("seed", 0)).normal(0.0, p["shift_std"], (len(X), 5))
    knots = np.linspace(axis[0], axis[-1], 5)
    return interpolate(X, axis, [axis - np.interp(axis, knots, d) for d in draws])


# Name of the method: (function, output that holds the reference).
METHODS = {
    "component_mixture": (component_mixture, "transform"),
    "concentration_sampler": (concentration_sampler, "concentrations"),
    "target_sampler": (target_sampler, "y"),
    "detector_noise": (detector_noise, "augment"),
    "to_atr": (to_atr, "transform"),
    "linear_drift": (drift, "augment"),
    "poly_drift": (polynomial, "augment"),
    "wavelength_shift": (shift, "augment"),
    "wavelength_stretch": (stretch, "augment"),
    "local_warp": (warp, "augment"),
}


def cases():
    """name: (method, parameters, X, axis)."""
    rng = np.random.default_rng(20261225)
    mixtures = rng.dirichlet([1.0, 2.0, 3.0], 20)
    bands = {
        "wavelengths": GRID.tolist(),
        "band_centers": [1200.0, 1450.0, 1940.0, 2100.0, 2300.0],
        "band_sigmas": [20.0, 35.0, 0.0, 30.0, 15.0],
        "band_amplitudes": [0.4, 1.0, 0.7, -0.2, 0.5],
        "band_components": [0, 0, 1, 2, 2],
    }
    gammas = [0.0, 12.0, 18.0, 0.001, 400.0]
    spectra = rng.uniform(0.0, 1.0, (6, 3)) @ np.exp(
        -(((AXIS - np.array([1450.0, 1940.0, 2200.0])[:, None]) / 90.0) ** 2)
    )
    absorbance = 0.05 + 0.3 * spectra
    mixture = "preprocessing.signal_conversion.component_mixture"
    concentrations, targets = "utilities.concentration_sampler", "utilities.target_sampler"
    detector, atr = "augmentation.noise.detector_noise", "preprocessing.signal_conversion.to_atr"
    logs = {"n_samples": 12, "correlation": CORRELATION}
    score = {"coefficients": WEIGHTS}
    noiseless = {"signal": "intensity", "shot_noise": False, "read_noise": 0.0, "reference_electrons": 1000.0}
    # A path of 10 mm keeps the extinction near 1e-5: the exact reflectance is then
    # linear in the absorption to 1e-9.
    path = {"path_length": 10.0}
    normal = {"distribution": "normal", "seed": 5}
    return {
        "voigt_peak": (mixture, {**bands, "band_gammas": gammas}, mixtures, None),
        "voigt_area": (mixture, {**bands, "band_gammas": gammas, "band_scale": "area"}, mixtures, None),
        "gaussian_one_component": (
            mixture,
            {
                "wavelengths": GRID.tolist(),
                "band_centers": [1450.0, 1940.0],
                "band_sigmas": [30.0, 45.0],
                "band_amplitudes": [0.6, 1.0],
            },
            mixtures[:, :1],
            None,
        ),
        "dirichlet": (concentrations, {"n_samples": 12}, np.array([[1.5], [2.0], [7.0]]), None),
        "uniform": (concentrations, {"law": "uniform", "n_samples": 12, "seed": 3}, np.array([[0.0, 1.0], [2.0, 5.0]]), None),
        "lognormal": (concentrations, {"law": "lognormal", "seed": 3, **logs}, np.array(LOGARITHMS), None),
        "logistic_normal": (concentrations, {"law": "logistic_normal", "seed": 3, **logs}, np.array(LOGARITHMS), None),
        "linear_target": (targets, {**score, "noise_std": 0.05}, mixtures, None),
        "uniform_target": (targets, {**score, "law": "uniform", "target_range": [5.0, 15.0]}, mixtures, None),
        "normal_target": (targets, {**score, "law": "normal", "noise_std": 0.1, "seed": 9}, mixtures, None),
        "lognormal_target": (targets, {**score, "law": "lognormal", "lognormal_sigma": 0.7}, mixtures, None),
        "class_weights": (
            targets, {**score, "law": "classes", "class_weights": [1.0, 2.0, 1.0], "noise_std": 0.1}, mixtures, None,
        ),
        "class_thresholds": (targets, {**score, "law": "classes", "thresholds": [-1.0, 0.0]}, mixtures, None),
        "detector_default": (detector, {}, absorbance, None),
        "detector_few_electrons": (
            detector,
            {"reference_electrons": 20.0, "dark_electrons": 3.0, "read_noise": 5.0, "seed": 4},
            absorbance,
            None,
        ),
        "detector_flicker": (detector, {**noiseless, "flicker_noise": 20.0}, 10.0**-absorbance, None),
        "detector_converter": (
            detector, {**noiseless, "read_noise": 9.0, "full_well": 700.0, "adc_bits": 6}, 10.0**-absorbance, None,
        ),
        "atr_unpolarized": (atr, path, absorbance, AXIS),
        "atr_s": (atr, {**path, "polarization": "s", "angle": 60.0}, absorbance, AXIS),
        "atr_p": (atr, {**path, "polarization": "p", "crystal_index": 3.4, "reflections": 5.0}, absorbance, AXIS),
        "normal_linear_drift": (
            "augmentation.drift.linear_drift",
            {**normal, "offset_mean": 0.1, "offset_std": 0.05, "slope_mean": 0.0, "slope_std": 0.002},
            spectra,
            AXIS,
        ),
        "normal_poly_drift": (
            "augmentation.drift.poly_drift", {**normal, "coeff_std": [0.1, 0.2, 0.3]}, spectra, AXIS,
        ),
        "normal_shift": (
            "augmentation.wavelength.wavelength_shift", {**normal, "shift_mean": 1.0, "shift_std": 4.0}, spectra, AXIS,
        ),
        "normal_stretch": ("augmentation.wavelength.wavelength_stretch", {**normal, "stretch_std": 0.02}, spectra, AXIS),
        "normal_warp": ("augmentation.wavelength.local_warp", {**normal, "shift_std": 6.0}, spectra, AXIS),
    }


def reference(method, params, X, axis=None):
    function = METHODS[method.rsplit(".", 1)[-1]][0]
    return function(X, params) if axis is None else function(X, params, np.asarray(axis))


def output(method, params):
    """The output that holds the reference."""
    return "labels" if params.get("law") == "classes" else METHODS[method.rsplit(".", 1)[-1]][1]


def main():
    written = {
        name: {
            "method_id": method,
            "params": params,
            "X": X,
            **({} if axis is None else {"axis": axis}),
            "output": output(method, params),
            "expected": reference(method, params, X, axis),
            # (absolute, relative). ATR: the method is the first order of the exact reflectance.
            "tolerance": (0.0, 1e-8) if method.endswith("to_atr") else (1e-12, 1e-11),
        }
        for name, (method, params, X, axis) in cases().items()
    }
    document = {
        "schema": "synthesis_v1",
        "generator": "parity/synthesis_reference.py",
        "versions": {name: importlib.metadata.version(name) for name in ("numpy", "scipy", "tmm")},
        "cases": written,
    }
    text = json.dumps(document, default=lambda a: a.tolist(), separators=(",", ":"))
    FIXTURE.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
