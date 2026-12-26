# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Mixtures, samplers, detector noise and ATR against SciPy, NumPy, HAPI, GalSim, colorednoise and tmm."""

import json
from pathlib import Path

import numpy as np
import pytest
from n4m._errors import N4MError
from n4m.roles import (
    ComponentMixture,
    ConcentrationSampler,
    DetectorNoise,
    LinearDrift,
    LocalWarp,
    PolyDrift,
    TargetSampler,
    ToAtr,
    WavelengthShift,
    WavelengthStretch,
    method_class,
)
from scipy import stats
from scipy.special import voigt_profile

SEED = 107
FIXTURE = Path(__file__).resolve().parents[3] / "parity/fixtures/synthesis_v1.json"
STORED = json.loads(FIXTURE.read_text(encoding="utf-8"))["cases"]


def close(actual, expected, atol=2e-12, rtol=2e-12):
    actual, expected = np.asarray(actual), np.asarray(expected)
    assert actual.shape == expected.shape
    error = np.abs(actual - expected)
    print(f"max absolute {error.max():.3g}, relative {(error / np.maximum(np.abs(expected), 1e-300)).max():.3g}")
    np.testing.assert_allclose(actual, expected, atol=atol, rtol=rtol)


@pytest.mark.parametrize("name", STORED)
def test_stored_reference(name):
    """The cases that every binding compares, written by parity/synthesis_reference.py."""
    case = STORED[name]
    role, X = method_class(case["method_id"])(**case["params"]), np.asarray(case["X"])
    axis = {"axis": np.asarray(case["axis"])} if "axis" in case else {}
    if case["output"] == "transform":
        actual = role.fit(X, **axis).transform(X)
    elif case["output"] == "augment":
        actual = role.augment(X, **axis)
    else:
        actual = np.reshape(role.run(X)[case["output"]], np.shape(case["expected"]))
    close(actual, case["expected"], *case["tolerance"])


# ---- component_mixture -----------------------------------------------------

GRID = np.linspace(1000.0, 2500.0, 301)
BANDS = {
    "band_centers": [1200.0, 1450.0, 1940.0, 2100.0, 2300.0],
    "band_sigmas": [20.0, 35.0, 0.0, 30.0, 15.0],
    "band_gammas": [0.0, 12.0, 18.0, 1e-3, 400.0],
    "band_amplitudes": [0.4, 1.0, 0.7, -0.2, 0.5],
    "band_components": [0, 0, 1, 2, 2],
}


def scipy_spectra(scale):
    spectra = np.zeros((3, GRID.size))
    for center, sigma, gamma, amplitude, k in zip(*BANDS.values(), strict=True):
        profile = voigt_profile(GRID - center, sigma, gamma)
        spectra[k] += amplitude * profile / (voigt_profile(0.0, sigma, gamma) if scale == "peak" else 1.0)
    return spectra


@pytest.mark.parametrize("scale", ["peak", "area"])
def test_component_mixture_scipy(scale):
    concentrations = np.random.default_rng(SEED).dirichlet([1.0, 2.0, 3.0], 20)
    model = ComponentMixture(wavelengths=GRID, band_scale=scale, **BANDS).fit(concentrations)
    spectra = scipy_spectra(scale)
    close(model.transform(concentrations), concentrations @ spectra)
    close(model.fit_result_["component_spectra"], spectra)
    np.testing.assert_array_equal(np.ravel(model.fit_result_["axis"]), GRID)
    restored = ComponentMixture.from_n4me(model.to_n4me())
    np.testing.assert_array_equal(restored.transform(concentrations), model.transform(concentrations))


def test_component_mixture_decreasing_channels():
    model = ComponentMixture(wavelengths=GRID[::-1], **BANDS).fit(np.eye(3))
    close(model.transform(np.eye(3)), scipy_spectra("peak")[:, ::-1])
    with pytest.raises(N4MError, match="strictly increasing or strictly decreasing"):
        ComponentMixture(wavelengths=[1.0, 3.0, 2.0], **BANDS).fit(np.eye(3))


def test_component_mixture_profile_range():
    x = np.concatenate([[0.0], np.logspace(-6, 4, 200)])
    for gamma in np.logspace(-6, 6, 49):
        model = ComponentMixture(
            wavelengths=x, band_centers=[0.0], band_sigmas=[1.0], band_gammas=[gamma], band_amplitudes=[1.0],
            band_scale="area",
        ).fit([[1.0]])
        np.testing.assert_allclose(model.transform([[1.0]])[0], voigt_profile(x, 1.0, gamma), rtol=2e-13)


def test_component_mixture_hapi():
    """The Voigt line shape of the HITRAN tools takes half widths at half maximum."""
    hapi = pytest.importorskip("hapi")
    axis = np.linspace(-150.0, 150.0, 401)
    model = ComponentMixture(
        wavelengths=axis, band_centers=[0.0], band_sigmas=[20.0], band_gammas=[9.0], band_amplitudes=[1.0],
        band_scale="area",
    ).fit([[1.0]])
    expected = hapi.PROFILE_VOIGT(0.0, 20.0 * np.sqrt(2.0 * np.log(2.0)), 9.0, 0.0, axis)
    # HAPI uses its own rational approximation of the Faddeeva function.
    close(model.transform([[1.0]])[0], expected, atol=0.0, rtol=1e-8)


def test_component_mixture_refusals():
    bands = {"wavelengths": GRID, "band_centers": [1200.0], "band_sigmas": [0.0], "band_amplitudes": [1.0]}
    with pytest.raises(N4MError, match="one of them > 0"):
        ComponentMixture(**bands).fit([[1.0]])
    with pytest.raises(N4MError, match="every column of X needs a band"):
        ComponentMixture(**{**bands, "band_sigmas": [5.0]}).fit([[1.0, 2.0]])


# ---- concentration_sampler -------------------------------------------------

CORRELATION = np.array([[1.0, 0.8, -0.3], [0.8, 1.0, 0.1], [-0.3, 0.1, 1.0]])
LOGARITHMS = np.array([[0.0, 0.3], [1.0, 0.5], [-1.0, 0.2]])


def draw(table, n=500, **params):
    return ConcentrationSampler(n_samples=n, seed=SEED, **params).run(np.asarray(table))["concentrations"]


def test_concentrations_numpy():
    rng = lambda: np.random.default_rng(SEED)
    alpha = np.array([1.5, 2.0, 7.0])
    close(draw(alpha[:, None]), rng().dirichlet(alpha, 500))
    bounds = np.array([[0.0, 1.0], [2.0, 5.0]])
    close(draw(bounds, law="uniform"), rng().uniform(bounds[:, 0], bounds[:, 1], (500, 2)))
    normal = rng().standard_normal((500, 3)) @ np.linalg.cholesky(CORRELATION).T
    abundance = np.exp(LOGARITHMS[:, 0] + LOGARITHMS[:, 1] * normal)
    close(draw(LOGARITHMS, law="lognormal", correlation=CORRELATION.ravel()), abundance)
    closed = draw(LOGARITHMS, law="logistic_normal", correlation=CORRELATION.ravel())
    close(closed, abundance / abundance.sum(1, keepdims=True))


def test_concentrations_laws():
    """Margins and correlation of the published laws, small alpha included."""
    alpha = np.array([0.01, 0.4, 1.0, 3.0])
    sample = draw(alpha[:, None], 20000)
    np.testing.assert_allclose(sample.sum(1), 1.0, atol=1e-15 * 8)
    for k, a in enumerate(alpha):
        assert stats.kstest(sample[:, k], stats.beta(a, alpha.sum() - a).cdf).pvalue > 1e-3
    p = alpha / alpha.sum()
    covariance = (np.diag(p) - np.outer(p, p)) / (alpha.sum() + 1.0)
    np.testing.assert_allclose(np.cov(sample.T), covariance, atol=2.5e-3)
    ratios = np.log(draw(LOGARITHMS, 20000, law="logistic_normal", correlation=CORRELATION.ravel()))
    ratio = ratios[:, 0] - ratios[:, 1]
    spread = np.sqrt(0.3**2 + 0.5**2 - 2 * 0.8 * 0.3 * 0.5)
    assert stats.kstest(ratio, stats.norm(-1.0, spread).cdf).pvalue > 1e-3
    logs = np.log(draw(LOGARITHMS, 20000, law="lognormal", correlation=CORRELATION.ravel()))
    np.testing.assert_allclose(np.corrcoef(logs.T), CORRELATION, atol=0.03)


def test_concentrations_singular_correlation():
    sample = np.log(draw(LOGARITHMS[:2], law="lognormal", correlation=[1.0, -1.0, -1.0, 1.0]))
    close((sample[:, 0] - 0.0) / 0.3, -(sample[:, 1] - 1.0) / 0.5)


def test_concentrations_refusals():
    with pytest.raises(N4MError, match="alpha must be > 0"):
        draw([[0.0], [1.0]])
    with pytest.raises(N4MError, match="not positive semidefinite"):
        draw(LOGARITHMS, law="lognormal", correlation=[1, 0.9, -0.9, 0.9, 1, 0.9, -0.9, 0.9, 1])
    with pytest.raises(N4MError, match="two columns"):
        draw([[1.0], [1.0]], law="uniform")


# ---- target_sampler --------------------------------------------------------

WEIGHTS = [1.0, -2.0, 0.5]
MIXTURES = np.random.default_rng(SEED).dirichlet([1.0, 2.0, 3.0], 200)
SCORE = MIXTURES @ WEIGHTS


def targets(X=MIXTURES, **params):
    return TargetSampler(coefficients=WEIGHTS, seed=SEED, **params).run(X)


def test_targets_scipy():
    close(targets()["y"][:, 0], SCORE)
    tied = np.vstack([MIXTURES, MIXTURES[:7]])
    quantiles = stats.rankdata(tied @ WEIGHTS) / (len(tied) + 1)
    close(targets(tied, law="uniform")["y"][:, 0], quantiles)
    close(targets(tied, law="normal")["y"][:, 0], stats.norm.ppf(quantiles))
    lognormal = targets(tied, law="lognormal", lognormal_sigma=0.7)["y"][:, 0]
    close(lognormal, stats.lognorm(0.7).ppf(quantiles))


def test_targets_range_and_noise():
    result = targets(target_range=[5.0, 15.0], noise_std=0.3)
    clean = 5.0 + 10.0 * (SCORE - SCORE.min()) / np.ptp(SCORE)
    close(result["y_noise_free"][:, 0], clean)
    close(result["y"][:, 0], clean + np.random.default_rng(SEED).normal(0.0, 0.3, len(clean)))


def test_targets_classes():
    noisy = SCORE + np.random.default_rng(SEED).normal(0.0, 0.1, len(SCORE))
    result = targets(law="classes", class_weights=[1.0, 2.0, 1.0], noise_std=0.1)
    cuts = np.quantile(noisy, [0.25, 0.75])
    close(np.ravel(result["thresholds"]), cuts)
    np.testing.assert_array_equal(np.ravel(result["labels"]), np.digitize(noisy, cuts, right=True))
    assert np.bincount(np.ravel(result["labels"])).tolist() == [50, 100, 50]
    fixed = targets(law="classes", thresholds=[-1.0, 0.0])
    np.testing.assert_array_equal(np.ravel(fixed["labels"]), np.digitize(SCORE, [-1.0, 0.0], right=True))


def test_targets_refusals():
    with pytest.raises(N4MError, match="one value for each column"):
        TargetSampler(coefficients=[1.0]).run(MIXTURES)
    with pytest.raises(N4MError, match="either thresholds or class_weights"):
        targets(law="classes")
    with pytest.raises(N4MError, match="same in every row"):
        targets(np.ones((5, 3)), law="normal")


# ---- normal law of the drift and wavelength augmenters ----------------------

SPECTRA = np.random.default_rng(3).uniform(0.1, 1.0, (7, 40)).cumsum(1) / 10
AXIS = np.linspace(1100.0, 2400.0, 40) + 5 * np.sin(np.arange(40))


def test_normal_drift_numpy():
    rng = np.random.default_rng(SEED)
    offset, slope = rng.normal(0.1, 0.05, 7), rng.normal(0.0, 0.002, 7)
    params = {"offset_mean": 0.1, "offset_std": 0.05, "slope_mean": 0.0, "slope_std": 0.002}
    actual = LinearDrift(distribution="normal", seed=SEED, **params).augment(SPECTRA, axis=AXIS)
    close(actual, SPECTRA + offset[:, None] + slope[:, None] * (AXIS - AXIS.mean()))
    coefficients = np.random.default_rng(SEED).standard_normal((3, 7)) * [[0.1], [0.2], [0.3]]
    actual = PolyDrift(distribution="normal", coeff_std=[0.1, 0.2, 0.3], seed=SEED).augment(SPECTRA)
    close(actual, SPECTRA + np.polynomial.polynomial.polyval(np.linspace(-1, 1, 40), coefficients))


def test_normal_wavelength_numpy():
    rng = lambda: np.random.default_rng(SEED)
    shift = rng().normal(1.0, 4.0, 7)
    actual = WavelengthShift(distribution="normal", shift_mean=1.0, shift_std=4.0, seed=SEED).augment(
        SPECTRA, axis=AXIS
    )
    close(actual, [np.interp(AXIS - s, AXIS, row) for s, row in zip(shift, SPECTRA, strict=True)])
    factor, center = rng().normal(1.0, 0.02, 7), AXIS.mean()
    actual = WavelengthStretch(distribution="normal", stretch_std=0.02, seed=SEED).augment(SPECTRA, axis=AXIS)
    queries = [center + (AXIS - center) / f for f in factor]
    close(actual, [np.interp(q, AXIS, row) for q, row in zip(queries, SPECTRA, strict=True)])
    controls, knots = rng().normal(0.0, 6.0, (7, 5)), np.linspace(AXIS[0], AXIS[-1], 5)
    actual = LocalWarp(distribution="normal", shift_std=6.0, seed=SEED).augment(SPECTRA, axis=AXIS)
    queries = [AXIS - np.interp(AXIS, knots, c) for c in controls]
    close(actual, [np.interp(q, AXIS, row) for q, row in zip(queries, SPECTRA, strict=True)])


def test_normal_stretch_refuses_a_factor_below_zero():
    with pytest.raises(N4MError):
        WavelengthStretch(distribution="normal", stretch_std=2.0).augment(SPECTRA)


# ---- detector_noise --------------------------------------------------------

ABSORBANCE = np.random.default_rng(5).uniform(0.0, 1.5, (40, 30))


def test_detector_noise_numpy():
    rng = np.random.default_rng(SEED)
    electrons = rng.poisson(1e6 * 10**-ABSORBANCE) + 100.0 * rng.standard_normal(ABSORBANCE.shape)
    close(DetectorNoise(seed=SEED).augment(ABSORBANCE), -np.log10(electrons / 1e6))
    # Few electrons: the Poisson law by products of uniforms, and the floor of one electron.
    rng = np.random.default_rng(SEED)
    electrons = rng.poisson(20.0 * 10**-ABSORBANCE + 3.0) + 5.0 * rng.standard_normal(ABSORBANCE.shape)
    params = {"reference_electrons": 20.0, "dark_electrons": 3.0, "read_noise": 5.0, "seed": SEED}
    close(DetectorNoise(**params).augment(ABSORBANCE), -np.log10(np.maximum(electrons - 3.0, 1.0) / 20.0))


def test_detector_quantisation_and_saturation():
    light = np.linspace(0.0, 1.2, 60)[None]
    params = {"signal": "intensity", "shot_noise": False, "read_noise": 0.0, "reference_electrons": 100.0}
    step = 100.0 / 15
    expected = np.rint(np.minimum(100.0 * light, 100.0) / step) * step / 100.0
    close(DetectorNoise(full_well=100.0, adc_bits=4, **params).augment(light), expected)
    close(DetectorNoise(full_well=100.0, **params).augment(light), np.minimum(light, 1.0))


def test_detector_noise_galsim():
    """The variance of the CCD model of GalSim, and the EMVA 1288 variance of the mean."""
    galsim = pytest.importorskip("galsim")
    light = np.repeat([[0.02], [0.2], [0.9]], 40000, axis=1)
    noisy = DetectorNoise(
        signal="intensity", reference_electrons=5000.0, dark_electrons=40.0, read_noise=12.0, seed=SEED
    ).augment(light)
    for i, level in enumerate((0.02, 0.2, 0.9)):
        image = galsim.Image(np.full((200, 200), 5000.0 * level))
        image.addNoise(galsim.CCDNoise(galsim.BaseDeviate(4), sky_level=40.0, gain=1.0, read_noise=12.0))
        assert stats.ks_2samp(5000.0 * noisy[i], image.array.ravel()).pvalue > 1e-3
        np.testing.assert_allclose(5000.0**2 * noisy[i].var(), 5000.0 * level + 40.0 + 144.0, rtol=0.03)


@pytest.mark.parametrize("exponent", [0.0, 1.0, 2.0])
def test_detector_flicker(exponent):
    """The seeded draw is the inverse FFT of the spectrum of Timmer and Koenig (1995)."""
    p, rows = 30, 40
    draws = np.append(np.random.default_rng(SEED).standard_normal((rows, 2 * p - 1)), np.zeros((rows, 1)), 1)
    pairs = draws.reshape(rows, p, 2)
    power = np.arange(1.0, p + 1) ** -exponent
    spectrum = np.zeros((rows, p + 1), complex)
    spectrum[:, 1:] = np.sqrt(power / power.sum()) * (pairs[..., 0] - 1j * pairs[..., 1]) * p
    spectrum[:, p] *= 2.0
    params = {"signal": "intensity", "shot_noise": False, "read_noise": 0.0, "reference_electrons": 1.0}
    noise = DetectorNoise(flicker_noise=50.0, flicker_exponent=exponent, seed=SEED, **params).augment(np.ones((rows, p)))
    close(noise - 1.0, 50.0 * np.fft.irfft(spectrum, 2 * p)[:, :p], atol=1e-11)


def test_detector_flicker_colorednoise():
    """Structure function of 1/f noise from the published Timmer-Koenig package."""
    colorednoise = pytest.importorskip("colorednoise")
    p, rows = 128, 20000
    params = {"signal": "intensity", "shot_noise": False, "read_noise": 0.0, "reference_electrons": 1.0}
    noise = DetectorNoise(flicker_noise=1.0, seed=SEED, **params).augment(np.zeros((rows, p)))
    expected = colorednoise.powerlaw_psd_gaussian(1.0, (rows, 2 * p), random_state=3)[:, :p]
    np.testing.assert_allclose(noise.std(), 1.0, rtol=0.02)
    for lag in (1, 4, 16, 64):
        actual = np.mean((noise[:, lag:] - noise[:, :-lag]) ** 2)
        np.testing.assert_allclose(actual, np.mean((expected[:, lag:] - expected[:, :-lag]) ** 2), rtol=0.03)


def test_detector_refusals():
    with pytest.raises(N4MError, match="adc_bits needs full_well"):
        DetectorNoise(adc_bits=8).augment(ABSORBANCE)
    with pytest.raises(N4MError, match="between 0 and 1e15 electrons"):
        DetectorNoise(signal="intensity").augment(-ABSORBANCE)


# ---- to_atr ----------------------------------------------------------------

WAVELENGTHS = np.array([1200.0, 1700.0, 2300.0])


@pytest.mark.parametrize("polarization", ["s", "p"])
def test_atr_against_exact_reflectance(polarization):
    """First order in k of the exact Fresnel reflectance, from the transfer-matrix package."""
    tmm = pytest.importorskip("tmm")
    errors = []
    for k in (1e-4, 1e-5):
        absorbance = np.array([[4 * np.pi * k / (w * 1e-6) / np.log(10.0) for w in WAVELENGTHS]])
        model = ToAtr(angle=60.0, polarization=polarization).fit(absorbance, axis=WAVELENGTHS)
        exact = [
            -np.log10(tmm.coh_tmm(polarization, [2.42, 1.5 + 1j * k], [np.inf] * 2, np.radians(60.0), w)["R"])
            for w in WAVELENGTHS
        ]
        errors.append(np.max(np.abs(model.transform(absorbance)[0] / exact - 1.0)))
    print(errors)
    assert errors[0] < 5e-8 and errors[1] < 5e-10


def test_atr_geometry():
    """Harrick: at 45 degrees the effective thickness of p light is twice that of s light."""
    X = np.random.default_rng(SEED).uniform(0.0, 1.0, (4, 3))
    out = {p: ToAtr(polarization=p, reflections=5.0).fit(X, axis=WAVELENGTHS).transform(X) for p in ("s", "p")}
    close(out["p"], 2.0 * out["s"])
    unpolarized = ToAtr(reflections=5.0).fit(X, axis=WAVELENGTHS)
    close(unpolarized.transform(X), 0.5 * (out["s"] + out["p"]))
    np.testing.assert_array_equal(ToAtr.from_n4me(unpolarized.to_n4me()).transform(X), unpolarized.transform(X))
    with pytest.raises(N4MError, match="total reflection"):
        ToAtr(angle=30.0).fit(X, axis=WAVELENGTHS)
