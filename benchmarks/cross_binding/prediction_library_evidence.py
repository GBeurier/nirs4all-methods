# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Project third-party prediction comparisons against the archived canonical control."""

import numpy as np

from benchmarks.cross_binding.pipeline_qualification import graph_shape, read_archive
from benchmarks.cross_binding.qualify_predict import REFERENCE_TOLERANCE
from benchmarks.parity_timing._comparator import (
    NEAR_ZERO_REFERENCE_RMSE,
    reference_parity,
    rms,
)

PROFILES = {
    "models.pls.pls_regression": (
        "r_reference.PairedPLS",
        "pls",
        "2.8.5",
        "pls::plsr (SIMPLS)",
        None,
    ),
    "models.pls.pcr": (
        "r_reference.PairedPCR",
        "pls",
        "2.8.5",
        "pls::pcr",
        None,
    ),
    "models.multiblock.mb_pls": (
        "r_reference.CovarianceMBPLS",
        "multiblock",
        "0.8.10",
        "multiblock::mbpls (SIMPLS)",
        (
            "R multiblock uses unscaled covariance-based SIMPLS. "
            "The canonical control gives equal weight to normalized block scores."
        ),
    ),
}


PLS_METHOD = "models.pls.pls_regression"
PLS_ALTERNATIVES = {
    "python-third-party-ikpls": (
        "ikpls_reference.ColumnwisePLS",
        "ikpls",
        "6.1.2",
        "ikpls.numpy.PLS (algorithm 1)",
        None,
    ),
    "python-third-party-mixomics": (
        "r_reference.MixOmicsPLS",
        "mixOmics",
        "6.26.0",
        "mixOmics::pls (regression)",
        None,
    ),
}
IKPLS_SYMBOL = PLS_ALTERNATIVES["python-third-party-ikpls"][0]
IKPLS_NUMPY = "2.4.6"
# Superseded IKPLS profile, accepted only to audit archives that record it.
ARCHIVED_IKPLS_PROFILES = {
    ("1.2.2.post1", "1.26.4"): "ikpls.numpy_ikpls.PLS (algorithm 1)",
}


def library_profiles(method: str) -> dict:
    profiles = {"python-third-party": PROFILES[method]} if method in PROFILES else {}
    if method == PLS_METHOD:
        profiles.update(PLS_ALTERNATIVES)
    return profiles


def library_profile(method: str, symbol: str | None):
    if symbol is None:
        return PROFILES[method]
    for profile in library_profiles(method).values():
        if profile[0] == symbol:
            return profile
    raise ValueError(f"{method}: unexpected alternate learner {symbol}")


def library_warning(profile, output):
    if profile[0] == IKPLS_SYMBOL and np.shape(output["values"])[1] > 1:
        return (
            "The IKPLS adapter fits one centered model per response using no scaling. "
            "The canonical control fits one joint PLS2 model with shared latent scores."
        )
    return profile[-1]


def library_implementation(
    method: str, canonical: dict, symbol: str | None = None
) -> dict:
    symbol, *_ = library_profile(method, symbol)
    learner = canonical["pipeline"][-1]
    expected = {
        "models.pls.pls_regression": "sklearn.cross_decomposition.PLSRegression",
        "models.pls.pcr": "sklearn.pipeline.Pipeline",
        "models.multiblock.mb_pls": "numpy_reference.EqualBlockMBPLS",
    }
    if learner["id"] != "learner" or learner["operator"] != expected[method]:
        raise ValueError(f"{method}: unexpected canonical prediction recipe")
    params = learner["params"]
    if method == "models.pls.pls_regression" and (
        set(params) != {"n_components", "scale"} or params["scale"] is not False
    ):
        raise ValueError("The matched R SIMPLS profile requires unscaled inputs")
    if method == "models.pls.pcr":
        if (
            set(params) != {"pca", "linear_regression"}
            or set(params["pca"]) != {"n_components", "svd_solver"}
            or params["pca"]["svd_solver"] != "full"
            or params["linear_regression"] != {"fit_intercept": True}
        ):
            raise ValueError(
                "The matched R PCR profile requires centered PCA and least squares"
            )
        params = {"n_components": params["pca"]["n_components"]}
    elif method == "models.multiblock.mb_pls" and set(params) != {
        "n_components",
        "n_blocks",
    }:
        raise ValueError(
            "The equal-block reference requires a component count and block count"
        )
    else:
        params = {
            name: params[name]
            for name in ("n_components", "n_blocks")
            if name in params
        }
    return {"operator": symbol, "params": params}


def compare_library(
    method: str, left: dict, right: dict, symbol: str | None = None
) -> tuple[dict, str]:
    if (
        left["name"] != "prediction"
        or {key: value for key, value in left.items() if key != "values"}
        != {key: value for key, value in right.items() if key != "values"}
        or np.shape(left["values"]) != np.shape(right["values"])
    ):
        raise ValueError(f"{method}: third-party prediction axes differ")
    parity = reference_parity(left["values"], right["values"], REFERENCE_TOLERANCE)
    if parity.note:
        raise ValueError(f"{method}: {parity.note}")
    near_zero = rms(np.asarray(right["values"])) <= NEAR_ZERO_REFERENCE_RMSE
    metric, value, tolerance = (
        ("RMSE", parity.rmse_abs, NEAR_ZERO_REFERENCE_RMSE)
        if near_zero
        else ("Relative RMSE", parity.rmse_rel, REFERENCE_TOLERANCE)
    )
    warning = library_warning(library_profile(method, symbol), right)
    delta = {"metric": metric, "value": value}
    if not warning:
        delta["tolerance"] = tolerance
    return delta, "informational" if warning else "pass" if parity.ok else "fail"


def library_row(
    method: str, archive: dict, canonical: dict, symbol: str | None = None
) -> dict:
    """Derive the external library identity and scope from verified SDK records."""
    profile = library_profile(method, symbol)
    symbol, package, version, call, _ = profile
    recipe = archive["recipe"]
    reference_recipe = canonical["recipe"]
    expected = library_implementation(method, reference_recipe, symbol)
    if (
        graph_shape(recipe, "learner") != graph_shape(reference_recipe, "learner")
        or any(
            recipe["pipeline"][-1].get(key) != value for key, value in expected.items()
        )
        or archive["datasetSha256"] != canonical["datasetSha256"]
        or archive["run"]["mode"] != "in-n4a"
        or archive["run"]["role"] != "third_party"
    ):
        raise ValueError(f"{method}: unpaired third-party prediction archive")
    runtime = archive["run"]["runtime"]
    if symbol == IKPLS_SYMBOL:
        pins = (runtime.get("ikpls"), runtime.get("numpy"))
        if pins in ARCHIVED_IKPLS_PROFILES:
            version, call = pins[0], ARCHIVED_IKPLS_PROFILES[pins]
        elif pins != (version, IKPLS_NUMPY):
            raise ValueError(
                f"{method}: expected ikpls {version} with NumPy {IKPLS_NUMPY}"
            )
    elif runtime.get("r_latent_reference", {}).get(package) != version or (
        runtime.get("r_latent_reference", {}).get("r") != "4.3.3"
    ):
        raise ValueError(f"{method}: expected R 4.3.3 and {package} {version}")
    (left,), (right,) = (record["result"]["outputs"] for record in (archive, canonical))
    warning = library_warning(profile, right)
    delta, status = compare_library(method, left, right, symbol)
    return {
        "name": package,
        "symbol": call,
        "version": version,
        "language": "Python" if symbol == IKPLS_SYMBOL else "R",
        "status": "measured",
        "referenceDelta": delta,
        "referenceCheck": status,
        "externalWarning": warning is not None,
        "note": warning
        or f"{symbol} ran through the Python SDK and refit on the same calibration rows.",
    }


def prediction_libraries(source, method, directory, canonical, sdk, node):
    """Read declared third-party archive slots and derive comparisons and links."""
    rows, links = [], []
    for route, (symbol, *_) in library_profiles(method).items():
        relative = directory / f"{route}.n4a"
        if not (source / relative).is_file():
            continue
        archive = read_archive(source / relative, sdk, node)
        if (archive["run"]["method"], archive["run"]["scenario"]) != (
            method,
            canonical["run"]["scenario"],
        ):
            raise ValueError(f"{relative}: third-party prediction identity differs")
        if (
            archive["run"]["runtime"]["sdk_version"]
            != canonical["run"]["runtime"]["sdk_version"]
        ):
            raise ValueError(f"{relative}: third-party prediction SDK version differs")
        row = library_row(method, archive, canonical, symbol)
        rows.append(row)
        links.append(
            {
                "label": f"{row['name']} SDK archive",
                "path": relative.as_posix(),
                "sha256": archive["sha256"],
            }
        )
    return rows, links
