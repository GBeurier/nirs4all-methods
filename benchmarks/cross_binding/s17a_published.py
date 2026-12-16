# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Run the S17a published reference profiles against the portable CLI."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np

from benchmarks.cross_binding.model_references import common
from benchmarks.cross_binding.model_references.common import (
    SkipCell,
    compare,
    py_version,
)
from benchmarks.cross_binding.spectral_live_evidence import (
    derivative_cases,
    discrete_resampling_cases,
    scatter_cases,
    spectra,
    transfer_cases,
)

CLI = Path(os.environ.get(
    "N4M_STANDALONE_RUNNER", common.REPO / "build/dev-release/bench/cpp/n4m_standalone_role_runner"
))
PSNV_SHA = "fdb0a0847f46b8e02da1f629a661fdcf73cb2fdc"
PSNV_FILES = {
    "lsnv.m": "751dfdb7d2d29b0e758f68b2f4d447d03e6a31513595c5b0b7df2ef26aad41ff",
    "lmsc.m": "38f7135fc29971c9e5c296bc3d70cb571854cb0f43ec68886996ed14a93e73a2",
    "msc.m": "60fe59e24bd8d41e5e5e0547507d556ba4cd5599ff5b06be318d7eee2e0c9c01",
    "pmsc.m": "cd89041805e76e4af459cb36ed1b6532c25ad79484c4e401bdc32f7838e8a095",
    "psnv.m": "2a45b4693366fd4ae0c71fa534b2dd2c332d2e67bb3e0a19a031332f3b38c198",
    "snv.m": "e5bd151e3068dfef7340a02f1cca541ae3590774d5766291259be49127654b97",
}


@dataclass
class Profile:
    method: str
    fixture: str
    implementation: str
    fit: np.ndarray
    query: np.ndarray
    params: dict[str, Any]
    reference: Callable[[], tuple[np.ndarray, dict[str, str]]]
    role: str = "transform"
    inputs: dict[str, Any] = field(default_factory=dict)


def pinned(distribution: str, expected: str) -> str:
    version = py_version(distribution)
    if version != expected:
        raise ValueError(f"{distribution} {expected} is required (found {version})")
    return version


def verified_file(path: Path, sha256: str) -> Path:
    if not path.is_file():
        raise SkipCell(f"{path} is missing")
    if hashlib.sha256(path.read_bytes()).hexdigest() != sha256:
        raise ValueError(
            f"{path} does not match the published source at the pinned revision"
        )
    return path


def r_reference(
    call: str,
    package: str,
    version: str,
    X: np.ndarray,
    query: np.ndarray,
    *,
    arrays: dict | None = None,
    **params: Any,
) -> tuple[np.ndarray, dict[str, str]]:
    result = common.run_r(
        "s17a.R", {"X": X, "query": query, **(arrays or {})}, {"call": call, **params}
    )
    actual = result["versions"][package]
    if actual != version:
        raise ValueError(f"{package} {version} is required (found {actual})")
    return result["outputs"]["value"], result["versions"]


def octave_reference(
    call: str,
    query: np.ndarray,
    width: int,
    calibration_reference: np.ndarray,
) -> tuple[np.ndarray, dict[str, str]]:
    root = os.environ.get("N4M_S17A_PSNV_MATLAB")
    if root is None:
        raise SkipCell(
            "Set N4M_S17A_PSNV_MATLAB to Matlab/ from the pinned PSNV project"
        )
    source = Path(root).resolve()
    for name, digest in PSNV_FILES.items():
        verified_file(source / name, digest)
    with TemporaryDirectory() as work:
        work = Path(work)
        np.savetxt(work / "X.csv", query, delimiter=",")
        np.savetxt(work / "r.csv", calibration_reference[None, :], delimiter=",")
        invocation = {
            "psnv": f"psnv(X, {width})",
            "lsnv": f"lsnv(X, {width})",
            "pmsc": f"pmsc(X, {width}, r)",
            "lmsc": f"lmsc(X, {width}, r, true)",
        }[call]
        script = (
            "addpath(getenv('N4M_S17A_PSNV_MATLAB')); "
            "X = dlmread('X.csv', ','); r = dlmread('r.csv', ','); "
            f"Z = {invocation}; "
            "dlmwrite('out.csv', Z, 'delimiter', ',', 'precision', '%.17g'); disp(version());"
        )
        completed = subprocess.run(
            [common.OCTAVE, "--quiet", "--no-init-file", "--eval", script],
            cwd=work,
            text=True,
            capture_output=True,
            check=True,
            env={
                "OCTAVE_HOME": str(Path(common.OCTAVE).resolve().parent.parent),
                **os.environ,
                "N4M_S17A_PSNV_MATLAB": str(source),
            },
        )
        return np.loadtxt(work / "out.csv", delimiter=",", ndmin=2), {
            "PSNV": PSNV_SHA,
            "Octave": completed.stdout.strip().splitlines()[-1],
        }


def numpy_reference(
    call: str, query: np.ndarray, params: dict
) -> tuple[np.ndarray, dict[str, str]]:
    version = pinned("numpy", "1.26.4")
    if call == "diff":
        order = params["order"]
        if params["delta"] != 1:
            raise ValueError("NumPy differences qualify only at unit spacing")
        values = np.diff(query, n=order, axis=1)
    elif call == "gradient":
        values = np.gradient(
            query, params["delta"], axis=1, edge_order=params["edge_order"]
        )
    elif call == "digitize":
        values = np.digitize(query, params["edges"], right=False)
    elif call == "crop":
        end = params["end"]
        values = query[:, params["start"] : (None if end == -1 else end)]
    else:
        raise ValueError(call)
    return values, {"numpy": version}


def mioxpektron_reference(
    query: np.ndarray, k: float
) -> tuple[np.ndarray, dict[str, str]]:
    version = pinned("mioXpektron", "0.0.4")
    from mioXpektron.normalization import robust_snv_normalization

    values = np.stack([robust_snv_normalization(row, mad_scale=k) for row in query])
    return values, {"mioXpektron": version}


def plantcv_reference(
    query: np.ndarray, params: dict
) -> tuple[np.ndarray, dict[str, str]]:
    version = pinned("plantcv", "4.7")
    altair = pinned("altair", "5.5.0")
    from plantcv import plantcv as pcv

    def image(rows: np.ndarray) -> Any:
        # ENVI axes: scan lines, across-track samples, wavelength bands.
        cube = np.asarray(rows, dtype=np.float64).reshape(-1, 1, query.shape[1])
        wavelengths = {str(400 + i): i for i in range(cube.shape[2])}
        return pcv.Spectral_data(
            cube,
            399 + cube.shape[2],
            400,
            cube.max(),
            cube.min(),
            cube.dtype,
            wavelengths,
            1,
            cube.shape[0],
            "bip",
            "nm",
            "reflectance",
            None,
            "qualification",
            [0, cube.shape[2] // 2, cube.shape[2] - 1],
        )

    white = image(params["white_reference"])
    dark = image(params["dark_reference"])
    calibrated = pcv.hyperspectral.calibrate(image(query), white, dark)
    values = calibrated.array_data[:, 0, :]
    return values * (100 if params["as_percent"] else 1), {
        "plantcv": version,
        "altair": altair,
    }


def chemotools_reference(
    query: np.ndarray, params: dict
) -> tuple[np.ndarray, dict[str, str]]:
    pinned("chemotools", "0.0.0+c7a53094c3")
    from chemotools.derivative import NorrisWilliams

    values = NorrisWilliams(
        window_length=params["segment"],
        gap_size=params["gap"],
        deriv=params["derivative_order"],
        mode="nearest",
    ).fit_transform(query)
    return values / params["delta"] ** params["derivative_order"], {
        "chemotools": "c7a53094c3b4ec789e3e4985c5bea95870426298",
        "scipy": py_version("scipy"),
    }


def universal_soft_reference(query: np.ndarray) -> tuple[np.ndarray, dict[str, str]]:
    """Apply the documented wden sqtwolog, soft, sln rule with PyWavelets."""
    version = pinned("PyWavelets", "1.9.0")
    import pywt

    values = []
    for row in query:
        approx, *details = pywt.wavedec(row, "db4", mode="symmetric", level=2)
        sigma = np.median(np.abs(details[-1])) / 0.6745
        if not sigma > 0:
            raise ValueError("The soft threshold comparison needs positive MAD.")
        threshold = sigma * np.sqrt(2 * np.log(row.size))
        shrunk = [pywt.threshold(d, threshold, mode="soft") for d in details]
        values.append(pywt.waverec([approx, *shrunk], "db4", mode="symmetric")[: row.size])
    return np.stack(values), {"PyWavelets": version}


def skimage_reference(
    query: np.ndarray, params: dict
) -> tuple[np.ndarray, dict[str, str]]:
    version = pinned("scikit-image", "0.25.2")
    from skimage.restoration import denoise_wavelet

    values = np.stack(
        [
            denoise_wavelet(
                row,
                method="VisuShrink",
                mode=params["threshold_mode"],
                wavelet=params["family"],
                wavelet_levels=params["level"],
                rescale_sigma=False,
                channel_axis=None,
            )
            for row in query
        ]
    )
    return values, {"scikit-image": version, "PyWavelets": py_version("PyWavelets")}


def pds_reference(
    fit: np.ndarray, target: np.ndarray, query: np.ndarray, half_width: int
) -> tuple[np.ndarray, dict[str, str]]:
    module = (
        importlib.util.find_spec("spectral_predict.calibration_transfer")
        if (importlib.util.find_spec("spectral_predict") is not None)
        else None
    )
    if module is None:
        raise SkipCell("Add the pinned Spectral Predict source directory to PYTHONPATH")
    source = Path(module.origin).parent
    for name, digest in {
        "calibration_transfer.py": "f19bc11167dab93010336176aaafdfcae323bf002e83851f855a3f31d38eec02",
        "physical_match.py": "f3106ac435d0908a189fb4bc9fd0d369640400f2a7b6a0bb39044f0ffb0e439b",
        "spectral_diagnostics.py": "1e5e4c37005221212bfb1be8cdf6982418839d72743f88ab8bef56e9e01a1ed9",
    }.items():
        verified_file(source / name, digest)
    from spectral_predict import calibration_transfer as transfer

    return transfer.apply_pds(
        query, transfer.estimate_pds(target, fit, 2 * half_width + 1)
    ), {
        "Spectral Predict": "929dea86755921b5668d6f6179037465eb22e324",
        "numpy": py_version("numpy"),
    }


def chemotools_transfer(
    call: str,
    fit: np.ndarray,
    target: np.ndarray,
    query: np.ndarray,
    params: dict,
) -> tuple[np.ndarray, dict[str, str]]:
    pinned("chemotools", "0.0.0+c7a53094c3")
    from chemotools.adaptation import (
        DirectStandardization,
        PiecewiseDirectStandardization,
    )

    if call == "ds":
        model = DirectStandardization()
    else:
        model = PiecewiseDirectStandardization(
            window_length=params["window_half_width"],
            n_components=params["n_components"],
            scale=params["scale"],
        )
    return model.fit(fit, X_source=target).transform(query), {
        "chemotools": "c7a53094c3b4ec789e3e4985c5bea95870426298",
        "ikpls": py_version("ikpls"),
    }


def inverse_km(
    query: np.ndarray, as_percent: bool
) -> tuple[np.ndarray, dict[str, str]]:
    source = os.environ.get("N4M_S17A_COLOR_METRICS")
    if source is None:
        raise SkipCell("Set N4M_S17A_COLOR_METRICS to the pinned color_metrics.py")
    path = verified_file(
        Path(source), "855e4dabfab1c401cddfc951ea62780bf4a651021e57f01cc96839d25d325284"
    )
    spec = importlib.util.spec_from_file_location("published_color_metrics", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    values = module.KS_to_reflectance(query)
    return values * (100 if as_percent else 1), {
        "color-matching-ml": "7a89d494e58b84ac31f31e2ffb4c326f060aabec"
    }


def weighted_pls(
    fit: np.ndarray, y: np.ndarray, query: np.ndarray, weights: np.ndarray, params: dict
) -> tuple[np.ndarray, dict[str, str]]:
    version = pinned("ikpls", "6.3.0")
    from ikpls.sklearn import PLS

    model = PLS(
        n_components=params["n_components"],
        algorithm=1,
        center_X=params["center_x"],
        center_Y=params["center_y"],
        scale_X=params["scale_x"],
        scale_Y=params["scale_y"],
        ddof=params["ddof"],
    ).fit(fit, y, sample_weight=weights)
    return model.predict(query), {"ikpls": version}


def spectral_profiles() -> Iterator[Profile]:
    numpy_calls = {
        "derivate": ("diff", "numpy.diff (unit spacing)"),
        "first_derivative": ("gradient", "numpy.gradient"),
        "range_discretizer": ("digitize", "numpy.digitize"),
        "crop": ("crop", "numpy.ndarray.__getitem__"),
    }
    for design, x, rng in spectra():
        for case in (*derivative_cases(x), *discrete_resampling_cases(x)):
            leaf = case.method.rsplit(".", 1)[-1]
            fixture = f"{design}-{case.variant}"
            if leaf in numpy_calls:
                call, symbol = numpy_calls[leaf]
                params = case.params
                if leaf == "derivate":
                    params = {**params, "delta": 1.0}
                yield Profile(
                    case.method,
                    fixture,
                    symbol,
                    case.x,
                    case.x,
                    params,
                    partial(numpy_reference, call, case.x, params),
                )
            elif leaf == "norris_williams":
                # Both package presets fix the formulation. Preserve the paper
                # profile's parameters without forwarding its incompatible stencil.
                shared = {k: v for k, v in case.params.items() if k != "formulation"}
                trimmed = {
                    **shared,
                    "preset": "prospectr",
                    "gap": 2 * case.params["gap"] - 1,
                }
                reference = partial(
                    r_reference,
                    "gapDer",
                    "prospectr",
                    "0.2.8",
                    case.x,
                    case.x,
                    segment=trimmed["segment"],
                    gap=trimmed["gap"],
                    order=trimmed["derivative_order"],
                    delta=trimmed["delta"],
                )
                yield Profile(
                    case.method,
                    fixture + "-trimmed",
                    "prospectr::gapDer",
                    case.x,
                    case.x,
                    trimmed,
                    reference,
                )
                if case.params["segment"] == 1:
                    continue
                params = {
                    **shared,
                    "preset": "chemotools",
                    "gap": 2 * case.params["gap"] + 1,
                }
                yield Profile(
                    case.method,
                    fixture,
                    "chemotools.derivative.NorrisWilliams",
                    case.x,
                    case.x,
                    params,
                    partial(chemotools_reference, case.x, params),
                )

        for case in scatter_cases(x, rng):
            leaf = case.method.rsplit(".", 1)[-1]
            query = case.evaluation
            params = case.params
            fixture = f"{design}-{case.variant}"
            if leaf == "area_normalization" and params["method"] != "trapz":
                query = query[:4]
                kind = {"sum": "sum", "abs_sum": "area"}[params["method"]]
                reference = partial(
                    r_reference, "prep.norm", "mdatools", "0.16.0", x, query, type=kind
                )
                yield Profile(
                    case.method,
                    fixture,
                    "mdatools::prep.norm",
                    x,
                    query,
                    params,
                    reference,
                )
            elif (
                leaf == "robust_snv" and params["with_center"] and params["with_scale"]
            ):
                query = np.vstack((query, query[2]))
                # A nonconstant zero-MAD spectrum distinguishes the zero-scale policies.
                query[-1, -1] += 1
                for factor in (1.4826, params["k"]):
                    yield Profile(
                        case.method,
                        f"{fixture}-mad-{factor}",
                        "mioXpektron.normalization.robust_snv_normalization",
                        x,
                        query,
                        {**params, "k": factor, "preset": "mioxpektron"},
                        partial(mioxpektron_reference, query, factor),
                    )
            elif leaf in {
                "local_snv",
                "piecewise_snv",
                "localized_msc",
                "piecewise_msc",
            }:
                center = x.mean(axis=0)
                if leaf == "local_snv":
                    call, value = "psnv", params["window"]
                    native = {"preset": "psnv", "window": value}
                elif leaf == "localized_msc":
                    call, value = "pmsc", 5
                    native = {
                        "window_size": value,
                        "reference": center.tolist(),
                        "preset": "psnv",
                    }
                else:
                    call = "lsnv" if leaf == "piecewise_snv" else "lmsc"
                    value = 4 if x.shape[1] == 63 else 3
                    native = {"segments": value}
                    native |= (
                        {"preset": "psnv"}
                        if leaf == "piecewise_snv"
                        else {"reference": center.tolist()}
                    )
                yield Profile(
                    case.method,
                    fixture,
                    f"PSNV {call}",
                    x,
                    query,
                    native,
                    partial(octave_reference, call, query, value, center),
                )
                if call != "pmsc":
                    extra = partial(
                        r_reference,
                        call,
                        "PSNV",
                        "0.1.0",
                        x,
                        query,
                        arrays={"reference": center},
                        size=value,
                    )
                    yield Profile(
                        case.method,
                        fixture + "-R",
                        f"PSNV::{call}",
                        x,
                        query,
                        native,
                        extra,
                    )

        fraction = np.exp(-x / max(x.max(), 0.01) * 7)
        km_inputs = np.exp(x / max(x.max(), 0.01) * 13 - 9)
        for as_percent in (False, True):
            unit = 100 if as_percent else 1
            query = fraction * unit
            yield Profile(
                "preprocessing.signal_conversion.kubelka_munk",
                f"{design}-{unit}",
                "mdatools::prep.ref2km",
                query,
                query,
                {"is_percent": as_percent},
                partial(
                    r_reference, "prep.ref2km", "mdatools", "0.16.0", fraction, fraction
                ),
            )
            yield Profile(
                "preprocessing.signal_conversion.from_kubelka_munk",
                f"{design}-{unit}",
                "color_metrics.KS_to_reflectance",
                km_inputs,
                km_inputs,
                {"is_percent": as_percent},
                partial(inverse_km, km_inputs, as_percent),
            )
            dark = x.min(axis=0) - 0.02
            white = x.max(axis=0) + 0.01
            params = {
                "dark_reference": dark.tolist(),
                "white_reference": white.tolist(),
                "as_percent": as_percent,
                "preset": "plantcv",
            }
            yield Profile(
                "preprocessing.signal_conversion.reflectance_from_references",
                f"{design}-{unit}",
                "plantcv.hyperspectral.calibrate",
                x,
                x,
                params,
                partial(plantcv_reference, x, params),
            )
            if not as_percent:
                query = x.copy()
                query[0, :2] = dark[:2] - 1
                query[1, :2] = white[:2] + 1
                yield Profile(
                    "preprocessing.signal_conversion.reflectance_from_references",
                    f"{design}-clipping",
                    "plantcv.hyperspectral.calibrate",
                    x,
                    query,
                    params,
                    partial(plantcv_reference, query, params),
                )
        yield Profile(
            "preprocessing.wavelets.wavelet_denoise",
            f"{design}-db4-universal-soft",
            "pywt.threshold (universal soft, finest-level MAD)",
            x,
            x,
            dict(family="db4", level=2, mode="symmetric", threshold_mode="soft"),
            partial(universal_soft_reference, x),
        )
        for family in ("haar", "db4", "sym4", "coif1"):
            params = {
                "preset": "skimage",
                "family": family,
                "level": 2,
                "threshold_mode": "soft",
            }
            yield Profile(
                "preprocessing.wavelets.wavelet_denoise",
                f"{design}-{family}",
                "skimage.restoration.denoise_wavelet",
                x,
                x,
                params,
                partial(skimage_reference, x, params),
            )


def pds_coupled_profiles() -> Iterator[Profile]:
    rng = np.random.default_rng(1905)
    fit = rng.normal(size=(40, 9))
    query = rng.normal(size=(13, 9))
    method = "models.transfer.pds"
    for half_width in (1, 2):
        target = fit * np.linspace(0.7, 1.4, fit.shape[1]) + np.linspace(
            -1, 2, fit.shape[1]
        )
        target[:, 1:] += 0.41 * fit[:, :-1]
        target[:, :-1] -= 0.16 * fit[:, 1:]
        if half_width == 2:
            target[:, 2:] += 0.2 * fit[:, :-2]
        params = {
            "preset": "chemotools",
            "window_half_width": half_width,
            "n_components": 2,
            "scale": True,
        }
        for rank_deficient in (False, True):
            training, held_out = fit.copy(), query.copy()
            if rank_deficient:
                # Duplicate neighboring columns in both slave calibration and query.
                training[:, 4] = training[:, 3]
                held_out[:, 4] = held_out[:, 3]
            label = f"coupled-offset-h{half_width}-" + (
                "rank-deficient" if rank_deficient else "full-rank"
            )
            yield Profile(
                method,
                label,
                "chemotools.adaptation.PiecewiseDirectStandardization",
                training,
                held_out,
                params,
                partial(chemotools_transfer, "pds", training, target, held_out, params),
                inputs={"X_target": target},
            )
        params = {
            "preset": "specproc",
            "window_half_width": half_width,
            "n_components": 2,
            "blend": 0.0,
        }
        yield Profile(
            method,
            f"coupled-offset-h{half_width}-local-only",
            "specProc::pds",
            fit,
            query,
            params,
            partial(
                r_reference,
                "pds",
                "specProc",
                "0.9.0",
                fit,
                query,
                arrays={"target": target},
                ncomp=2,
                win=half_width,
                alpha=0.0,
            ),
            inputs={"X_target": target},
        )


def model_profiles() -> Iterator[Profile]:
    # Identity alignment restores the source order. The campaign stores the
    # matched standards and queries in binary32 before handing them to the CLI.
    def binary32(values: np.ndarray) -> np.ndarray:
        return values.astype(np.float32).astype(np.float64)

    for width in (4, 9):
        for case in transfer_cases(np.empty((2 * width, 8))):
            fit, query = binary32(case.x), binary32(case.evaluation)
            if case.method == "preprocessing.transfer.direct_standardization":
                method = "models.transfer.ds"
                params = {}
                target = binary32(case.target_domain)
            elif (
                case.method == "preprocessing.transfer.piecewise_direct_standardization"
            ):
                method = "models.transfer.pds"
                params = {"window_half_width": 1}
                target = binary32(case.x * np.linspace(0.6, 1.4, width))
                reference = partial(pds_reference, fit, target, query, 1)
                name = "spectral_predict.calibration_transfer.estimate_pds/apply_pds"
            else:
                continue
            if method == "models.transfer.pds":
                yield Profile(
                    method,
                    f"{case.variant}-width{width}",
                    name,
                    fit,
                    query,
                    params,
                    reference,
                    inputs={"X_target": target},
                )
            operation = method.rsplit(".", 1)[-1]
            ct_params = {"preset": "chemotools"} if operation == "pds" else {}
            if operation == "pds":
                ct_params |= {"window_half_width": 1, "n_components": 2, "scale": True}
            symbol = (
                "DirectStandardization"
                if operation == "ds"
                else "PiecewiseDirectStandardization"
            )
            yield Profile(
                method,
                f"{case.variant}-width{width}-chemotools",
                f"chemotools.adaptation.{symbol}",
                fit,
                query,
                ct_params,
                partial(chemotools_transfer, operation, fit, target, query, ct_params),
                inputs={"X_target": target},
            )
            if operation == "ds":
                sp_params = {
                    "preset": "specproc",
                    "n_components": min(3, width),
                    "tol": 1e-8,
                }
                extra = {"ncomp": sp_params["n_components"], "tol": sp_params["tol"]}
            else:
                sp_params = {
                    "preset": "specproc",
                    "window_half_width": 1,
                    "n_components": 2,
                    "blend": 0.3,
                }
                extra = {
                    "ncomp": sp_params["n_components"],
                    "win": 1,
                    "alpha": sp_params["blend"],
                }
            yield Profile(
                method,
                f"{case.variant}-width{width}-specproc",
                f"specProc::{operation}",
                fit,
                query,
                sp_params,
                partial(
                    r_reference,
                    operation,
                    "specProc",
                    "0.9.0",
                    fit,
                    query,
                    arrays={"target": target},
                    **extra,
                ),
                inputs={"X_target": target},
            )
    yield from pds_coupled_profiles()
    for seed in (91, 92):
        X, y, scores = common.spectra(seed, 65, 14, k=3)
        fit, query, train_y = X[:50], X[50:], np.asarray(y[:50]).reshape(-1, 1)
        for count, nu, center, offset in (
            (10, 0.3, True, None),
            (30, 0.1, True, None),
            (30, 0.1, False, 0.5),
            (10, 0.3, True, 0.5),
        ):
            boost_x = (
                fit
                if offset is None or not center
                else np.column_stack((fit, np.ones(len(fit))))
            )
            boost_query = (
                query
                if boost_x is fit
                else np.column_stack((query, np.ones(len(query))))
            )
            both = np.concatenate((boost_x, boost_query))
            params = {
                **({"preset": "mboost"} if center else {"zero_scale": "unit"}),
                "mstop": count,
                "nu": nu,
                "center": center,
                "offset": [] if offset is None else [offset],
            }
            reference = partial(
                r_reference,
                "glmboost",
                "mboost",
                "2.9-11",
                boost_x,
                both,
                arrays={"Y": train_y},
                mstop=count,
                nu=nu,
                center=center,
                offset=offset,
            )
            yield Profile(
                "models.ensembles.componentwise_boosting",
                f"seed-{seed}-m{count}-center-{center}-offset-{offset}",
                "mboost::glmboost",
                boost_x,
                both,
                params,
                reference,
                "predict",
                {"Y": train_y},
            )
        for count in (1, 2, 3):
            for center, scale, targets in (
                (True, False, train_y),
                (True, True, np.column_stack((train_y, scores[:50, 0]))),
                (False, True, np.column_stack((train_y, scores[:50, 0]))),
            ):
                weights = np.linspace(0.1, 3.0, len(fit))
                if scale:
                    weights[::5] = 0.0
                params = {
                    "n_components": count,
                    "preset": "ikpls",
                    "ddof": int(scale),
                    "center_x": center,
                    "center_y": center,
                    "scale_x": scale,
                    "scale_y": scale,
                }
                yield Profile(
                    "models.regularized.weighted_pls",
                    f"seed-{seed}-k{count}-center-{center}-scale-{scale}",
                    "ikpls.sklearn.PLS",
                    fit,
                    query,
                    params,
                    partial(weighted_pls, fit, targets, query, weights, params),
                    "predict",
                    {"Y": targets, "sample_weight": weights.tolist()},
                )

            labels = np.tile([0, 0, 1, 1, 2], 10)
            cls_fit = fit + labels[:, None] * np.linspace(-0.15, 0.3, fit.shape[1])
            for call, role in (
                ("plslda", "predict_labels"),
                ("plsqda", "predict_proba"),
            ):
                method = {"plslda": "pls_lda", "plsqda": "pls_qda"}[call]
                params = {"n_components": count, "preset": "rchemo"}
                reference = partial(
                    r_reference,
                    call,
                    "rchemo",
                    "0.1-4",
                    cls_fit,
                    query,
                    arrays={"labels": labels},
                    nlv=count,
                )
                yield Profile(
                    f"models.classification.{method}",
                    f"seed-{seed}-k{count}",
                    f"rchemo::{call}",
                    cls_fit,
                    query,
                    params,
                    reference,
                    role,
                    {"labels": labels.tolist()},
                )

            for kernel, fn in (
                ("rbf", "krbf"),
                ("linear", "kpol"),
                ("polynomial", "kpol"),
                ("sigmoid", "ktanh"),
            ):
                degree = 1 if kernel == "linear" else 2
                gamma = 0.2
                coef0 = 0.35
                fit_y = (
                    train_y
                    if count == 1
                    else np.column_stack((train_y, scores[:50, 0]))
                )
                params = {
                    "n_components": count,
                    "kernel": kernel,
                    "gamma": gamma,
                    "coef0": coef0,
                    "degree": degree,
                    "preset": "rchemo",
                }
                reference = partial(
                    r_reference,
                    "dkplsr",
                    "rchemo",
                    "0.1-4",
                    fit,
                    query,
                    arrays={"Y": fit_y},
                    nlv=count,
                    kernel=fn,
                    degree=degree,
                    gamma=1 if kernel == "linear" else gamma,
                    coef0=0 if kernel == "linear" else coef0,
                )
                yield Profile(
                    "models.pls.kernel",
                    f"seed-{seed}-{kernel}-k{count}",
                    "rchemo::dkplsr",
                    fit,
                    query,
                    params,
                    reference,
                    "predict",
                    {"Y": fit_y},
                )


def cases() -> Iterator[Profile]:
    yield from spectral_profiles()
    yield from model_profiles()


def matrix(values: np.ndarray) -> dict:
    return {
        "rows": values.shape[0],
        "cols": values.shape[1],
        "data": values.ravel().tolist(),
    }


def native_request(case: Profile) -> dict:
    return {
        "id": case.fixture,
        "op": "fit",
        "method_id": case.method,
        "params": case.params,
        "inputs": {
            "X": matrix(case.fit),
            **{
                name: matrix(value) if isinstance(value, np.ndarray) else value
                for name, value in case.inputs.items()
            },
        },
        "eval": {"X": matrix(case.query)},
        "roles": [case.role],
    }


def native(case: Profile, cli: Path) -> np.ndarray:
    request = native_request(case)
    completed = subprocess.run(
        [str(cli)],
        input=json.dumps(request) + "\n",
        text=True,
        capture_output=True,
        check=True,
    )
    response = json.loads(completed.stdout.splitlines()[1])
    if "outputs" not in response:
        raise RuntimeError(f"{case.method} {case.fixture}: {response}")
    result = response["outputs"][case.role]
    return (
        np.asarray(result["data"]).reshape(result["rows"], result["cols"])
        if isinstance(result, dict)
        else np.asarray(result)
    )


def measure(case: Profile, cli: Path = CLI) -> dict:
    row = {
        "method": case.method,
        "fixture": case.fixture,
        "implementation": case.implementation,
        "parameters": case.params,
        "role": case.role,
    }
    try:
        values, versions = case.reference()
        observed = native(case, cli)
        if os.getenv("N4M_FAMILY_INPUTS") and case.method.endswith("componentwise_boosting") and case.fixture == "seed-91-m10-center-True-offset-None":
            from benchmarks.cross_binding.family_primaries import record

            record(case.method, values, native_request(case))
        result = {**row, "versions": versions, **compare(values, observed)}
        if case.method == "models.pls.kernel" and case.fixture in {
            "seed-91-sigmoid-k2",
            "seed-91-sigmoid-k3",
        }:
            from benchmarks.campaign.model_precision import sigmoid_control

            proof = sigmoid_control(native_request(case), observed, values)
            result["control"] = proof
            result["qualified"] = (
                proof["state"] == "faulty" and proof["reference_less_accurate"]
            )
        return result
    except SkipCell as error:
        return {**row, "unavailable": str(error)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli", type=Path, default=CLI)
    parser.add_argument("--method", action="append", default=[])
    parser.add_argument("--implementation", action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    matched = False
    passed = True
    with args.output.open("w") as stream:
        for case in cases():
            if args.method and case.method not in args.method:
                continue
            if args.implementation and case.implementation not in args.implementation:
                continue
            matched = True
            try:
                result = measure(case, args.cli)
            except (
                RuntimeError,
                ValueError,
                TypeError,
                subprocess.SubprocessError,
            ) as error:
                result = {
                    "method": case.method,
                    "fixture": case.fixture,
                    "error": str(error),
                }
            print(json.dumps(result), file=stream, flush=True)
            passed = passed and result.get(
                "qualified", result.get("within_budget", False)
            )
    if not matched:
        parser.error("no published reference profiles match the selection")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
