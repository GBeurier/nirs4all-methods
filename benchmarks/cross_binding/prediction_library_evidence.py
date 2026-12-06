# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Project third-party prediction comparisons against the archived canonical control."""

import math
from pathlib import Path

import numpy as np

from benchmarks.cross_binding.pipeline_qualification import graph_shape, read_archive
from benchmarks.cross_binding.qualify_predict import REFERENCE_TOLERANCE
from benchmarks.parity_timing._comparator import (
    NEAR_ZERO_REFERENCE_RMSE,
    reference_parity,
    rms,
)

BAGGING_SKLEARN = "sklearn_reference.BaggingPLS"
SUBSPACE_SKLEARN = "sklearn_reference.RandomSubspacePLS"
BOOSTING_MBOOST = "r_reference.ComponentwiseL2Boost"
O2PLS_OMICS = "r_reference.OmicsPLS"
SOFTIMPUTE_SIMPLS = "r_reference.SoftImputeSIMPLS"
CONTINUUM_JICO = "r_reference.JICOContinuum"
TENSORLY_HOLDOUT = "tensorly_reference.PARAFAC"
R_SLOT_DEPENDENCIES = {
    SOFTIMPUTE_SIMPLS: {"pls": "2.8.5"},
    CONTINUUM_JICO: {"MASS": "7.3.60.0.1"},
}
SKLEARN_ENSEMBLES = (BAGGING_SKLEARN, SUBSPACE_SKLEARN)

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
    "models.ensembles.bagging_pls": (
        BAGGING_SKLEARN, "scikit-learn", "1.9.1", "sklearn.ensemble.BaggingRegressor",
        ("With a matched seed, scikit-learn generates its own bootstrap draws and centers each sampled training set. "
         "The reference uses recorded n4m draws and one shared calibration center."),
    ),
    "models.ensembles.random_subspace_pls": (
        SUBSPACE_SKLEARN, "scikit-learn", "1.9.1", "sklearn.ensemble.BaggingRegressor",
        "With a matched seed, scikit-learn generates its own feature subsets. The reference uses recorded n4m subsets.",
    ),
    "models.ensembles.boosting_pls": (
        BOOSTING_MBOOST, "mboost", "2.9.11", "mboost::glmboost (Gaussian)",
        "mboost fits componentwise univariate linear weak learners. The reference fits multivariate PLS weak learners.",
    ),
    "models.multiblock.o2pls": (
        O2PLS_OMICS, "OmicsPLS", "2.1.0", "OmicsPLS::o2m",
        ("OmicsPLS forms the residual block by explicit subtraction. The full-basis reference retains orthogonal "
         "complement coordinates for blocks close to their predictive subspace."),
    ),
    "models.specialized.missing_aware_nipals": (
        SOFTIMPUTE_SIMPLS, "softImpute", "1.4.3", "softImpute::softImpute + pls::plsr",
        ("softImpute completes the training matrix with a rank-two SVD before the same unscaled SIMPLS fit. "
         "The canonical control fills training values with column means. Both use the training column means "
         "for missing held-out values."),
    ),
    "models.regularized.continuum_regression": (
        CONTINUUM_JICO, "JICO", "0.1", "JICO::continuum",
        ("JICO's gamma parameterizes a different continuum. The nominal tau is passed as gamma and the "
         "response is regressed on JICO's latent scores, so this measures a published alternative profile."),
    ),
    "models.specialized.tensor_pls": (
        TENSORLY_HOLDOUT, "tensorly", "0.9.0", "tensorly.decomposition.parafac",
        ("PARAFAC fits an unsupervised tensor decomposition. Its fixed calibration factors project the "
         "held-out samples by least squares, while supervised N-PLS chooses directions using the response."),
    ),
}


EQUAL_BLOCK_METHOD = "models.multiblock.mb_pls"
STANDARDIZED_BLOCK_METHOD = "models.multiblock.mb_pls_standardized_simpls"
MBPLS_SYMBOL = "mbpls_reference.MBPLS"
MBPLS_VERSION = "1.0.4"
MBPLS_CALL = "mbpls.MBPLS (NIPALS)"


def mbpls_warning(standardized: bool):
    """The external warning of Python mbpls for one MB-PLS profile, given the block widths of the scope.

    mbpls has regression-derived superweights: with one response it is the PLS of the concatenated blocks.
    That is not the equal-block-score operation. It is the standardized SIMPLS profile only while every block
    has the same width, because its column standardization applies no block weight.
    """

    def warning(widths):
        if not standardized:
            return (
                "Python mbpls (NIPALS, unscaled) derives regression-derived superweights: with one response it fits "
                "the PLS of the concatenated centered blocks instead of averaging the normalized per-block weights "
                "of the equal-block-score operation. Its delta is a measured external variant, not a defect of "
                "either implementation."
            )
        if widths is not None and len(set(widths)) == 1:
            return None
        return (
            "Python mbpls standardizes every column but applies no 1/sqrt(variables) block weight. The blocks of "
            f"this scope have unequal widths {list(widths) if widths else 'unknown'}, so the contributions differ "
            "from the canonical block scaling (equal widths make the weight a common scalar). Its delta is a "
            "measured external variant, not a defect of either implementation."
        )

    return warning


MBPLS_ALTERNATIVES = {
    standardized: {
        "python-third-party-mbpls": (
            MBPLS_SYMBOL,
            "mbpls",
            MBPLS_VERSION,
            MBPLS_CALL,
            mbpls_warning(standardized),
        )
    }
    for standardized in (False, True)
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
PYTHON_SYMBOLS = (IKPLS_SYMBOL, MBPLS_SYMBOL, TENSORLY_HOLDOUT, *SKLEARN_ENSEMBLES)
MATCHED_LIBRARY_OPTIONS = {
    BAGGING_SKLEARN: ("r_reference.BaggingPLS", {"n_components", "n_estimators", "seed"}),
    SUBSPACE_SKLEARN: ("r_reference.RandomSubspacePLS", {"n_components", "n_estimators", "seed", "features_per_subspace"}),
    BOOSTING_MBOOST: ("r_reference.BoostingPLS", {"n_components", "n_estimators", "learning_rate"}),
    O2PLS_OMICS: ("numpy_reference.O2PLS", {"n_predictive", "n_x_orthogonal", "n_y_orthogonal"}),
    SOFTIMPUTE_SIMPLS: ("r_reference.MeanFilledSIMPLS", {"n_components"}),
    CONTINUUM_JICO: ("numpy_reference.ContinuumRegression", {"n_components", "tau"}),
    TENSORLY_HOLDOUT: ("numpy_reference.NPLS", {"n_components", "mode_j", "mode_k"}),
}
IKPLS_NUMPY = "2.4.6"
# Superseded IKPLS profile, accepted only to audit archives that record it.
ARCHIVED_IKPLS_PROFILES = {
    ("1.2.2.post1", "1.26.4"): "ikpls.numpy_ikpls.PLS (algorithm 1)",
}


def library_profiles(method: str) -> dict:
    profiles = {"python-third-party": PROFILES[method]} if method in PROFILES else {}
    if method == PLS_METHOD:
        profiles.update(PLS_ALTERNATIVES)
    if method == EQUAL_BLOCK_METHOD:
        profiles.update(MBPLS_ALTERNATIVES[False])
    if method == STANDARDIZED_BLOCK_METHOD:
        profiles.update(MBPLS_ALTERNATIVES[True])
    return profiles


def library_profile(method: str, symbol: str | None):
    if symbol is None:
        return PROFILES[method]
    for profile in library_profiles(method).values():
        if profile[0] == symbol:
            return profile
    raise ValueError(f"{method}: unexpected alternate learner {symbol}")


def block_widths(recipe: dict, dataset: dict | None):
    """The block widths a block-count reference recipe splits the archived spectra into, or None."""
    count = recipe["pipeline"][-1]["params"].get("n_blocks")
    if count is None or not dataset:
        return None
    features = len(dataset["fit"]["x"][0])
    width = features // count
    return [width] * (count - 1) + [features - width * (count - 1)]


def library_warning(profile, output, widths=None):
    if profile[0] == IKPLS_SYMBOL and np.shape(output["values"])[1] > 1:
        return (
            "The IKPLS adapter fits one centered model per response using no scaling. "
            "The canonical control fits one joint PLS2 model with shared latent scores."
        )
    warning = profile[-1]
    return warning(widths) if callable(warning) else warning


def library_implementation(
    method: str, canonical: dict, symbol: str | None = None
) -> dict:
    symbol, *_ = library_profile(method, symbol)
    learner = canonical["pipeline"][-1]
    if symbol in MATCHED_LIBRARY_OPTIONS:
        expected_operator, options = MATCHED_LIBRARY_OPTIONS[symbol]
        if learner["id"] != "learner" or learner["operator"] != expected_operator or set(learner["params"]) != options:
            raise ValueError(f"{method}: unexpected canonical recipe for {symbol}")
        shared = options - {"n_components"} if symbol == BOOSTING_MBOOST else options
        return {"operator": symbol, "params": {name: learner["params"][name] for name in sorted(shared)}}
    expected = {
        "models.pls.pls_regression": "sklearn.cross_decomposition.PLSRegression",
        "models.pls.pcr": "sklearn.pipeline.Pipeline",
        "models.multiblock.mb_pls": "numpy_reference.EqualBlockMBPLS",
        STANDARDIZED_BLOCK_METHOD: "r_reference.StandardizedMBPLS",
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
    elif method == EQUAL_BLOCK_METHOD and set(params) != {
        "n_components",
        "n_blocks",
    }:
        raise ValueError(
            "The equal-block reference requires a component count and block count"
        )
    elif method == STANDARDIZED_BLOCK_METHOD and (
        set(params) != {"n_components", "n_blocks", "standardized"}
        or params["standardized"] is not True
    ):
        raise ValueError(
            "The standardized reference requires a component count, block count and standardization"
        )
    else:
        params = {
            name: params[name]
            for name in (
                "n_components",
                "n_blocks",
                *(("standardized",) if method == STANDARDIZED_BLOCK_METHOD else ()),
            )
            if name in params
        }
    return {"operator": symbol, "params": params}


def compare_library(
    method: str, left: dict, right: dict, symbol: str | None = None, widths=None, warned: bool | None = None
) -> tuple[dict, str]:
    """Compare a library prediction with its reference: ``warned`` overrides the profile warning of the row."""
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
    warning = (library_warning(library_profile(method, symbol), right, widths) if warned is None else warned)
    if symbol in MATCHED_LIBRARY_OPTIONS and parity.ok:
        warning = None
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
    elif symbol == MBPLS_SYMBOL:
        if runtime.get("mbpls") != version:
            raise ValueError(f"{method}: expected {package} {version}")
    elif symbol in SKLEARN_ENSEMBLES:
        if runtime.get("scikit_learn") != version:
            raise ValueError(f"{method}: expected {package} {version}")
    elif symbol == TENSORLY_HOLDOUT:
        if runtime.get("tensorly") != version or not runtime.get("scikit_learn"):
            raise ValueError(f"{method}: expected {package} {version} and a recorded scikit-learn version")
    elif runtime.get("r_latent_reference", {}).get(package) != version or (
        runtime.get("r_latent_reference", {}).get("r") != "4.3.3"
    ):
        raise ValueError(f"{method}: expected R 4.3.3 and {package} {version}")
    for dependency, pinned in R_SLOT_DEPENDENCIES.get(symbol, {}).items():
        if runtime["r_latent_reference"].get(dependency) != pinned:
            raise ValueError(f"{method}: expected {dependency} {pinned} with {package}")
    (left,), (right,) = (record["result"]["outputs"] for record in (archive, canonical))
    widths = block_widths(reference_recipe, canonical.get("dataset"))
    warning = library_warning(profile, right, widths)
    delta, status = compare_library(method, left, right, symbol, widths)
    row = {
        "name": package,
        "symbol": call,
        "version": version,
        "language": "Python" if symbol in PYTHON_SYMBOLS else "R",
        "status": "measured",
        "referenceDelta": delta,
        "referenceCheck": status,
        "externalWarning": warning is not None and status == "informational",
        "note": warning
        or f"{symbol} ran through the Python SDK and refit on the same calibration rows.",
    }
    host = runtime.get("timing_host") or {}
    duration, scope = runtime.get("elapsed_ms"), runtime.get("timing_scope")
    if (host.get("measurement_source") == "local" and host.get("cpu") and scope
            and type(duration) in (float, int) and math.isfinite(duration) and duration > 0):
        row.update(milliseconds=duration, timingScope=scope, statistic="single run", samples=1, timingComparable=False)
        row["note"] += f" Timing measured on {host['cpu']} under {host['os']}."
    return row


def prediction_libraries(source, method, directory, canonical, sdk, node, *, case=None):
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
    if case is not None and method in {EQUAL_BLOCK_METHOD, STANDARDIZED_BLOCK_METHOD}:
        from benchmarks.cross_binding.run_r_matched_libraries import (
            MBPLS_LIBRARIES,
            slot_library_row,
        )

        for library in MBPLS_LIBRARIES:
            relative = directory / f"{library.run_id}.n4a"
            if not (source / relative).is_file():
                continue
            archive = read_archive(source / relative, sdk, node)
            row = slot_library_row(source, method, case, archive, sdk, node, library)
            old = next((index for index, previous in enumerate(rows) if previous["name"] == library.package), len(rows))
            rows[old:old + 1] = [row]
            links[old:old + 1] = [{"label": f"{library.package} R SDK archive", "path": relative.as_posix(),
                                   "sha256": archive["sha256"]}]
    return rows, links


def project_matched_prediction_slots(source, method, case, scenario, sdk, node):
    """Add separately sealed slots against a matched case's existing reference operand."""
    reference = Path(case["reference"])
    directory = reference.parent
    if not any((source / directory / f"{route}.n4a").is_file()
               for route in library_profiles(method)):
        return 0
    canonical = read_archive(source / reference, sdk, node)
    rows, links = prediction_libraries(source, method, directory, canonical, sdk, node)
    existing = {link["path"] for link in case.get("libraryArchives", ())}
    added = 0
    for row, link in zip(rows, links, strict=True):
        if link["path"] not in existing:
            case.setdefault("libraryArchives", []).append(link)
            scenario.setdefault("libraries", []).append(row)
            added += 1
    return added
