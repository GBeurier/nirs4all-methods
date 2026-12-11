# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Independent equations for the original physical augmentation profiles."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.special import expit

from benchmarks.cross_binding.spectral_live_evidence import Case

PHYSICAL_METHODS = frozenset(
    {
        "augmentation.edge_artifacts.detector_rolloff",
        "augmentation.edge_artifacts.edge_artifacts",
        "augmentation.edge_artifacts.edge_curvature",
        "augmentation.edge_artifacts.stray_light",
        "augmentation.edge_artifacts.truncated_peak",
        "augmentation.environmental.moisture",
        "augmentation.environmental.temperature",
        "augmentation.scattering.particle_size",
    }
)


def gaussian(axis, center, width):
    return np.exp(-0.5 * ((axis - center) / width) ** 2)


def detector_response(X, rng, axis, strength, noise):
    outside = np.maximum(1000 - axis, axis - 1600).clip(min=0)
    sensitivity = 0.3 + 0.7 * np.exp(-0.008 * strength * outside)
    return (
        X
        + 0.01 * strength * (1 - sensitivity)
        + noise * rng.standard_normal(X.shape) * (1 / sensitivity - 1)
    )


def stray_absorbance(X, rng, fraction, enhancement, edge_width, truncate):
    width = int(X.shape[1] * edge_width)
    profile = np.full(X.shape[1], fraction)
    border = 1 + (enhancement - 1) * expit(np.linspace(2.5, -2.5, width))
    profile[:width] *= border
    profile[-width:] *= border[::-1]
    stray = np.clip(profile * rng.normal(1, 0.1, X.shape), 0, 0.1)
    transmittance = np.clip(10**-X, 1e-10, 1)
    observed = -np.log10((transmittance + stray) / (1 + stray))
    if truncate:
        observed *= 1 - 0.05 * np.clip(X - 1.5, 0, 2)
    return observed


def physical_cases(X):
    """Match the documented original simulators on positive absorbance spectra."""
    X = np.abs(X)
    axis = np.linspace(850, 2450, X.shape[1])
    seed = 107

    def case(method, params, equation, *, scipy=None):
        def reference():
            return equation(np.random.default_rng(seed))

        return Case(
            f"augmentation.{method}",
            "positive-absorbance",
            X,
            f"NumPy PCG64 and {scipy or 'independent physical equations'}",
            ("numpy", "scipy") if scipy else ("numpy",),
            reference,
            {**params, "seed": seed},
            axis=axis,
            seed=seed,
        )

    yield case(
        "edge_artifacts.detector_rolloff",
        {
            "detector_model": "ingaas_standard",
            "effect_strength": 1.3,
            "noise_amplification": 0.04,
            "include_baseline_distortion": True,
        },
        lambda rng: detector_response(X, rng, axis, 1.3, 0.04),
    )

    def curvature(rng):
        curve = np.abs((axis - axis[0]) / np.ptp(axis) - 0.5) ** 3.2
        return X + 0.4 * rng.normal(1, 0.1, (len(X), 1)) * curve

    yield case(
        "edge_artifacts.edge_curvature",
        {
            "curvature_strength": 0.2,
            "curvature_type": "smile",
            "edge_focus": 0.6,
        },
        curvature,
    )

    yield case(
        "edge_artifacts.stray_light",
        {
            "stray_light_fraction": 0.035,
            "edge_enhancement": 3.0,
            "edge_width": 0.25,
            "include_peak_truncation": True,
        },
        lambda rng: stray_absorbance(X, rng, 0.035, 3.0, 0.25, True),
        scipy="scipy.special.expit and the transmittance equation",
    )

    def peaks(rng):
        out = X.copy()
        for row in out:
            for edge, sign in ((axis[0], -1), (axis[-1], 1)):
                if rng.random() < 0.8:
                    height = rng.uniform(0.06, 0.17)
                    width = rng.uniform(55, 110)
                    center = edge + sign * width * rng.uniform(0.5, 1.5)
                    row += height * gaussian(axis, center, width)
        return out

    yield case(
        "edge_artifacts.truncated_peak",
        {
            "peak_probability": 0.8,
            "amplitude_min": 0.06,
            "amplitude_max": 0.17,
            "width_min": 55,
            "width_max": 110,
            "left_edge": True,
            "right_edge": True,
        },
        peaks,
    )

    def composite(rng):
        detector_seed, stray_seed = rng.integers(0, 2**31, 2)
        stray = stray_absorbance(
            X, np.random.default_rng(stray_seed), 0.0014, 2.0, 0.1, True
        )
        return detector_response(
            stray, np.random.default_rng(detector_seed), axis, 1.4, 0.02
        )

    yield case(
        "edge_artifacts.edge_artifacts",
        {
            "detector_model": "ingaas_standard",
            "overall_strength": 1.4,
            "detector_roll_off": True,
            "stray_light": True,
            "edge_curvature": False,
            "truncated_peaks": False,
        },
        composite,
        scipy="scipy.special.expit and detector/stray-light equations",
    )

    def moisture(rng):
        activity = np.clip(0.7 + rng.uniform(-0.15, 0.4, len(X)), 0, 1)
        bound = 1 - 0.35 * expit(8 * (activity - 0.5))
        shifted = np.empty_like(X)
        for i, fraction in enumerate(bound):
            first = axis + 13 * fraction * gaussian(axis, 1435, 50)
            second = axis + 10.4 * fraction * gaussian(axis, 1930, 40)
            shifted[i] = np.interp(axis, second, np.interp(axis, first, X[i]))
        bands = gaussian(axis, 1435, 40) + gaussian(axis, 1930, 35)
        return shifted + 0.08 * bands * np.abs(shifted.mean(axis=1, keepdims=True))

    yield case(
        "environmental.moisture",
        {
            "use_aw_range": True,
            "aw_low": -0.15,
            "aw_high": 0.4,
            "reference_water_activity": 0.7,
            "free_water_fraction": 0.35,
            "bound_water_shift": 13,
            "moisture_content": 0.18,
            "enable_shift": True,
            "enable_intensity": True,
        },
        moisture,
        scipy="scipy.special.expit and NumPy interpolation",
    )

    def temperature(rng):
        shift, intensity, broadening = np.array([-1.4, -0.008, 0.0063]) / 6
        shifted = np.stack([np.interp(axis - shift * 120, axis, row) for row in X])
        return gaussian_filter1d(
            shifted * (1 + intensity * 120), 5 * broadening * 120, axis=1
        )

    yield case(
        "environmental.temperature",
        {
            "temperature_delta": 120,
            "region_specific": False,
            "enable_shift": True,
            "enable_intensity": True,
            "enable_broadening": True,
        },
        temperature,
        scipy="scipy.ndimage.gaussian_filter1d and NumPy interpolation",
    )

    def particle_size(rng):
        ratio = rng.uniform(40, 130, (len(X), 1)) / 65
        wavelength_gain = (axis / 1500) ** -2.3
        scatter = 0.3 * (ratio**-0.5 - 1) * (wavelength_gain - wavelength_gain.mean())
        path_length = np.clip(1 + 0.32 * np.log(ratio), 0.7, 1.5)
        noise = gaussian_filter1d(rng.normal(0, 0.0015, X.shape), 3, axis=1)
        return (X + scatter) * path_length + noise

    yield case(
        "scattering.particle_size",
        {
            "use_size_range": True,
            "size_range_low_um": 40,
            "size_range_high_um": 130,
            "reference_size_um": 65,
            "wavelength_exponent": 2.3,
            "size_effect_strength": 0.3,
            "include_path_length": True,
            "path_length_sensitivity": 0.32,
        },
        particle_size,
        scipy="scipy.ndimage.gaussian_filter1d and scattering equation",
    )
