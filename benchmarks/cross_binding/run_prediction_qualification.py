# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Fit paired regression recipes in the Python SDK and seal measured results with Core."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import platform
import subprocess
import sys
import warnings
from collections import Counter, defaultdict
from collections.abc import Callable
from contextlib import redirect_stdout
from contextvars import ContextVar
from dataclasses import replace
from functools import cache
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import n4m
import nirs4all
import numpy as np
from n4m import roles
from n4m._ffi import lib, library_path
from nirs4all.data import SpectroDataset
from nirs4all.pipeline.config.component_serialization import serialize_component
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline

from benchmarks.cross_binding.pipeline_qualification import (
    CPP_PREDICTION_OPERATOR,
    collect,
    prediction_runtime_identity,
    read_archive,
    recipe_alternatives,
)
from benchmarks.cross_binding.prediction_library_evidence import (
    BAGGING_SKLEARN,
    BOOSTING_MBOOST,
    CONTINUUM_JICO,
    IKPLS_NUMPY,
    IKPLS_SYMBOL,
    MBPLS_SYMBOL,
    O2PLS_OMICS,
    PLS_ALTERNATIVES,
    PYTHON_SYMBOLS,
    R_SLOT_DEPENDENCIES,
    SKLEARN_ENSEMBLES,
    SOFTIMPUTE_SIMPLS,
    SUBSPACE_SKLEARN,
    TENSORLY_HOLDOUT,
    compare_library,
    library_implementation,
    library_profile,
    library_profiles,
    prediction_libraries,
)
from benchmarks.cross_binding.prediction_library_evidence import (
    PROFILES as PREDICTION_LIBRARIES,
)
from benchmarks.cross_binding.qualification_scenarios import (
    SCENARIOS,
    Scenario,
    generate,
)
from benchmarks.cross_binding.qualify_model_observations import (
    SoftImputePrediction,
)
from benchmarks.cross_binding.qualify_model_observations import (
    cases as model_observation_cases,
)
from benchmarks.cross_binding.qualify_predict import CATALOG_IDS, REFERENCE_TOLERANCE
from benchmarks.cross_binding.qualify_registry_predictions import (
    transfer_and_specialized_cases,
)
from benchmarks.parity_timing import registry as reference_registry
from benchmarks.parity_timing._comparator import reference_parity
from benchmarks.parity_timing.registry import (
    ContinuumPyReference,
    GprPlsSklearnReference,
    LwPlsSklearnReference,
    MatchedEnsemblePlsRReference,
    MbPlsEqualBlockNumPyReference,
    MbPlsMultiblockRReference,
    MbPlsPackageReference,
    NPlsNumPyReference,
    O2PlsNumPyReference,
    O2PlsRReference,
    PcrRReference,
    PlsIkplsReference,
    PlsMixomicsReference,
    PlsRReference,
    RidgePlsSklearnReference,
    RosaNumPyReference,
    SparseSimplsRReference,
    WeightedPlsSklearnReference,
    _BaggingPlsSklearnReference,
    _BoostingPlsMboostReference,
    _BoostingPlsRReference,
    _ContinuumJicoReference,
    _CpplsRReference,
    _DiPlsLibReference,
    _EcrLibPlsReference,
    _FusedPlsRReference,
    _GroupShrinkPlsRReference,
    _KernelPlsKernlabReference,
    _MirPlsRReference,
    _NplsTensorlyReference,
    _OplsRoplsReference,
    _PlsRglmReference,
    _RandomSubspacePlsSklearnReference,
    _RobustPlsChemometricsReference,
    mbpls_scikit_learn_compat,
)

EXTENDED_MODELS = {
    "ridge_pls": {
        "id": "models.regularized.ridge_pls",
        "binding": "RidgePLS",
        "reference": "sklearn_reference.RidgePLS",
        "reference_label": "scikit-learn PLSRegression on a ridge-augmented design",
        "settings": ({"ridge_lambda": 0.1}, {"ridge_lambda": 0.45}),
    },
    "lw_pls": {
        "id": "models.local.lw_pls",
        "binding": "LWPLS",
        "reference": "sklearn_reference.WeightedLocalPLS",
        "reference_label": "Query-local weighted scikit-learn PLSRegression",
        "settings": ({"n_neighbors": 7}, {"n_neighbors": 13}),
    },
    "gpr_pls": {
        "id": "models.specialized.gpr_pls",
        "binding": "GPRPLS",
        "reference": "sklearn_reference.GaussianProcessPLS",
        "reference_label": "scikit-learn PLSRegression and GaussianProcessRegressor",
        "settings": (
            {"length_scale": 0.5, "noise_level": 0.02},
            {"length_scale": 0.9, "noise_level": 0.06},
        ),
    },
    "recursive_pls": {
        "id": "models.specialized.recursive",
        "binding": "RecursivePLS",
        "reference": "sklearn_reference.FinalWindowPLS",
        "reference_label": "scikit-learn scaled PLSRegression on the final calibration window",
        "settings": ({"window_size": 12}, {"window_size": 16}),
    },
}

KERNEL_CONTINUUM_MODELS = {
    "kernel_pls": {
        "id": "models.pls.kernel",
        "binding": "KernelPLS",
        "reference": "kernlab_pls_reference.KernelPLS",
        "reference_label": "kernlab kernelMatrix and pls::plsr on the centered Gram design",
        "settings": (
            {"kernel": "rbf", "gamma": 0.06, "coef0": 0.0, "degree": 3},
            {"kernel": "polynomial", "gamma": 0.03, "coef0": 1.0, "degree": 2},
        ),
    },
    "continuum": {
        "id": "models.regularized.continuum_regression",
        "binding": "ContinuumRegression",
        "reference": "numpy_reference.ContinuumRegression",
        "reference_label": "Stone–Brooks NumPy SVD witness",
        "settings": ({"tau": 0.2}, {"tau": 0.65}),
    },
}

R_LATENT_MODELS = {
    "cppls": {
        "id": "models.pls.cppls",
        "binding": "CPPLS",
        "reference": "r_reference.CPPLS",
        "reference_label": "R pls::cppls at default gamma",
        "settings": ({}, {}),
    },
    "sparse_simpls": {
        "id": "models.sparse.sparse_simpls",
        "binding": "SparseSIMPLS",
        "reference": "r_reference.SparseSIMPLS",
        "reference_label": "R spls::spls with SIMPLS",
        "settings": ({"sparsity_lambda": 0.1}, {"sparsity_lambda": 0.25}),
    },
    "opls": {
        "id": "models.pls.opls",
        "binding": "OPLS",
        "reference": "r_reference.OPLS",
        "reference_label": "R ropls::opls with one predictive and one orthogonal component",
        "settings": ({}, {}),
    },
    "bagging_pls": {
        "id": "models.ensembles.bagging_pls",
        "binding": "BaggingPLS",
        "reference": "r_reference.BaggingPLS",
        "reference_label": "R pls::simpls.fit on matched bootstrap draws",
        "settings": (
            {"n_estimators": 9, "seed": 813},
            {"n_estimators": 13, "seed": 1427},
        ),
    },
    "random_subspace_pls": {
        "id": "models.ensembles.random_subspace_pls",
        "binding": "RandomSubspacePLS",
        "reference": "r_reference.RandomSubspacePLS",
        "reference_label": "R pls::simpls.fit on matched feature draws",
        "settings": (
            {"n_estimators": 9, "seed": 813, "features_per_subspace": 6},
            {"n_estimators": 13, "seed": 1427, "features_per_subspace": 8},
        ),
    },
    "boosting_pls": {
        "id": "models.ensembles.boosting_pls",
        "binding": "BoostingPLS",
        "reference": "r_reference.BoostingPLS",
        "reference_label": "R pls::simpls.fit on centered successive residuals",
        "settings": (
            {"n_estimators": 9, "learning_rate": 0.15},
            {"n_estimators": 13, "learning_rate": 0.3},
        ),
    },
    "mb_pls_equal": {
        "id": "models.multiblock.mb_pls",
        "binding": "MBPLS",
        "reference": "numpy_reference.EqualBlockMBPLS",
        "reference_label": "NumPy calibrated orthogonal projection with equal block scores",
        "settings": ({"n_blocks": 2}, {"n_blocks": 3}),
    },
    "mb_pls_standardized": {
        "id": "models.multiblock.mb_pls_standardized_simpls",
        "binding": "MBPLSStandardizedSIMPLS",
        "reference": "r_reference.StandardizedMBPLS",
        "reference_label": "R multiblock::mbpls with calibration-only scaling and sqrtnvar block weights",
        "settings": (
            {"n_blocks": 2, "standardized": True},
            {"n_blocks": 3, "standardized": True},
        ),
    },
    "rosa": {
        "id": "models.multiblock.rosa",
        "binding": "ROSA",
        "reference": "numpy_reference.ROSA",
        "reference_label": "NumPy canonical ROSA block selection and score deflation",
        "settings": ({"n_blocks": 2}, {"n_blocks": 3}),
    },
    "mir_pls": {
        "id": "models.multiblock.mir_pls",
        "binding": "MIRPLS",
        "reference": "r_reference.MIRPLS",
        "reference_label": "R pls::simpls.fit and regularized inverse regression",
        "settings": ({}, {}),
    },
    "o2pls": {
        "id": "models.multiblock.o2pls",
        "binding": "O2PLS",
        "reference": "numpy_reference.O2PLS",
        "reference_label": "NumPy joint SVD and orthogonal score correction",
        "settings": (
            {"n_x_orthogonal": 1, "n_y_orthogonal": 1},
            {"n_x_orthogonal": 1, "n_y_orthogonal": 1},
        ),
    },
}

ADDITIONAL_MODELS = {
    "ecr": {
        "id": "models.specialized.ecr",
        "binding": "ECR",
        "reference": "octave_reference.ECR",
        "reference_label": "libPLS::ecr (center)",
        "settings": ({"alpha": 0.4}, {"alpha": 0.6}),
    },
    "tensor_pls": {
        "id": "models.specialized.tensor_pls",
        "binding": "NPLS",
        "reference": "numpy_reference.NPLS",
        "reference_label": "NumPy supervised tensor SVD and deflation",
        "settings": ({}, {}),
    },
    "pls_glm": {
        "id": "models.heads.pls_glm",
        "binding": "PLSGLM",
        "reference": "r_reference.PLSGLM",
        "reference_label": "plsRglm::plsRglm",
        "settings": ({"family": "gaussian"}, {"family": "poisson"}),
    },
    "fused_sparse_pls": {
        "id": "models.sparse.fused_sparse_pls",
        "binding": "FusedSparsePLS",
        "reference": "r_reference.FusedSparsePLS",
        "reference_label": "pls::simpls.fit and affine coefficient smoothing",
        "settings": (
            {"l1_lambda": 0.01, "fusion_lambda": 0.05},
            {"l1_lambda": 0.03, "fusion_lambda": 0.2},
        ),
    },
    "group_sparse_pls": {
        "id": "models.sparse.group_sparse_pls",
        "binding": "GroupSparsePLS",
        "reference": "r_reference.GroupSparsePLS",
        "reference_label": "pls::simpls.fit and group coefficient shrinkage",
        "settings": ({"group_lambda": 0.05}, {"group_lambda": 0.1}),
    },
}

_WEIGHT_RECEIPTS: ContextVar[list[tuple[float, ...]] | None] = ContextVar(
    "weight_receipts", default=None
)
WEIGHT_POLICY = {
    "mode": "equal_sample_influence",
    "strict_weight_support": True,
    "allowed_fallbacks": [],
}
ADDITIONAL_MODELS.update(
    {
        "weighted_pls": {
            "id": "models.regularized.weighted_pls",
            "binding": "WeightedPLS",
            "reference": "sklearn_reference.WeightedPLS",
            "reference_label": "sklearn PLSRegression on the square-root-weighted design",
            "settings": ({}, {}),
        },
        "robust_pls": {
            "id": "models.regularized.robust_pls",
            "binding": "RobustPLS",
            "reference": "r_reference.RobustPLS",
            "reference_label": "chemometrics::prm",
            "settings": ({}, {}, {}),
        },
    }
)

ADDITIONAL_MODELS.update(
    {
        "di_pls": {
            "id": "models.transfer.di_pls",
            "binding": "DIPLS",
            "reference": "diplslib.DIPLS",
            "reference_label": "diPLSlib.models.DIPLS (Target rescaling)",
            "settings": ({"di_lambda": 0.3}, {"di_lambda": 0.3}),
        },
        "missing_nipals": {
            "id": "models.specialized.missing_aware_nipals",
            "binding": "MissingAwareNIPALS",
            "reference": "r_reference.MeanFilledSIMPLS",
            "reference_label": "scikit-learn SimpleImputer + pls::plsr",
            "settings": ({}, {}, {}),
        },
    }
)

R_LATENT_PACKAGES = {
    "r_reference.PairedPLS": "pls",
    "r_reference.PairedPCR": "pls",
    "r_reference.CovarianceMBPLS": "multiblock",
    "r_reference.CPPLS": "pls",
    "r_reference.SparseSIMPLS": "spls",
    "r_reference.OPLS": "ropls",
    "r_reference.BaggingPLS": "pls",
    "r_reference.RandomSubspacePLS": "pls",
    "r_reference.BoostingPLS": "pls",
    "r_reference.StandardizedMBPLS": "multiblock",
    "r_reference.MIRPLS": "pls",
    "r_reference.PLSGLM": "plsRglm",
    "r_reference.FusedSparsePLS": "pls",
    "r_reference.GroupSparsePLS": "pls",
    "r_reference.RobustPLS": "chemometrics",
    "r_reference.MeanFilledSIMPLS": "pls",
}

MATCHED_MODELS = (
    EXTENDED_MODELS | KERNEL_CONTINUUM_MODELS | R_LATENT_MODELS | ADDITIONAL_MODELS
)

REFERENCE_LABELS = {
    spec["reference"]: spec["reference_label"] for spec in MATCHED_MODELS.values()
}
REFERENCE_LABELS["sklearn.linear_model.LinearRegression"] = (
    "scikit-learn SVD least squares"
)


METHOD_IDS = {
    **CATALOG_IDS,
    "ridge": "models.regularized.ridge",
    "simple_pls": "models.pls.pls_fit_simple",
    **{key: spec["id"] for key, spec in MATCHED_MODELS.items()},
}
PLS_SOLVER_WITNESSES = {
    f"{case.id.removesuffix('-v1')}-{solver.replace('_', '-')}-solver-v1": (
        case,
        solver,
    )
    for case in SCENARIOS
    if case.id in {"pls-normal-tall-v1", "pls-normal-wide-v1"}
    for solver in (
        "nipals",
        "orthogonal_scores",
        "kernel_algorithm",
        "wide_kernel",
        "power",
        "randomized_svd",
    )
}
KERNEL_WITNESSES = {
    f"kernel_pls-{shape}-{kernel}-v1": (
        Scenario("", "kernel_pls", rows, cols, 1, 2, distribution, seed),
        {"kernel": kernel, "gamma": 0.03, "coef0": 0.1, "degree": 2},
    )
    for shape, rows, cols, distribution, seed in (
        ("tall", 72, 12, "normal", 7001),
        ("wide", 48, 64, "student_t", 7007),
    )
    for kernel in ("linear", "sigmoid")
}
ZERO_RIDGE_WITNESSES = {
    f"ridge-zero-penalty-{shape}-v1": Scenario(
        f"ridge-zero-penalty-{shape}-v1",
        "ridge",
        rows,
        cols,
        2,
        1,
        "normal",
        3112,
        profiles=("zero-ridge",),
    )
    for shape, rows, cols in (("tall", 72, 12), ("wide-rank-deficient", 32, 80))
}
SDK_SCENARIOS = (
    *SCENARIOS,
    *ZERO_RIDGE_WITNESSES.values(),
    *(
        replace(case, id=label, profiles=("explicit-solvers",))
        for label, (case, _) in (PLS_SOLVER_WITNESSES | KERNEL_WITNESSES).items()
    ),
    *(
        replace(case, method=method, id=f"{method}-{case.id.removeprefix('pls-')}")
        for method in ("ridge", "simple_pls")
        for case in SCENARIOS
        if case.method == "pls"
    ),
    *(
        Scenario(
            f"{method}-{shape}-{distribution}-seed{seed}-components{components}-v1",
            method,
            rows,
            features,
            2 * components + 1 if method == "o2pls" else 1,
            components,
            distribution,
            seed,
            profiles=(
                "extended"
                if method in EXTENDED_MODELS
                else "r-latent"
                if method in R_LATENT_MODELS
                else "additional-models"
                if method in ADDITIONAL_MODELS
                else "kernel-continuum",
            ),
        )
        for method in MATCHED_MODELS
        if method not in {"pls_glm", "robust_pls", "di_pls", "missing_nipals"}
        for shape, rows, features, distribution, seed in (
            ("tall", 72, 12, "normal", 7001),
            ("wide", 48, 64, "student_t", 7007),
        )
        for components in ((2,) if method == "opls" else (1, 2))
    ),
    *(
        Scenario(
            case.scenario.replace("/", "-"),
            "pls_glm",
            *case.train.shape,
            1,
            2,
            case.params["family"],
            case.seed,
            profiles=("additional-models",),
        )
        for case in transfer_and_specialized_cases()
        if case.method == "models.heads.pls_glm"
    ),
    *(
        Scenario(
            f"robust-pls-outliers-seed{case.seed}-v1",
            "robust_pls",
            *case.inputs["X"].shape,
            1,
            case.parameters["n_components"],
            "contaminated_normal",
            case.seed,
            profiles=("additional-models",),
        )
        for case in model_observation_cases()
        if case.method == "models.regularized.robust_pls"
    ),
    *(
        Scenario(
            case.scenario.replace("/", "-"),
            "di_pls",
            *case.train.shape,
            1,
            2,
            "unpaired_target_domain",
            case.seed,
            profiles=("additional-models",),
        )
        for case in transfer_and_specialized_cases()
        if case.method == "models.transfer.di_pls"
    ),
    *(
        Scenario(
            f"missing-nipals-seed{case.seed}-v1",
            "missing_nipals",
            *case.inputs["X"].shape,
            1,
            case.parameters["n_components"],
            "missing_features",
            case.seed,
            profiles=("additional-models",),
        )
        for case in model_observation_cases()
        if case.method == "models.specialized.missing_aware_nipals"
    ),
)

THIRD_PARTY_WITNESSES = {
    f"{case.id.removesuffix('-v1')}-libraries-v1": case
    for case in SDK_SCENARIOS
    if case.id
    in {
        "pls-normal-tall-v1",
        "pls-normal-wide-v1",
        "pcr-heavy-tall-v1",
        "pcr-collinear-wide-v1",
        "mb_pls_equal-tall-normal-seed7001-components1-v1",
        "mb_pls_equal-wide-student_t-seed7007-components2-v1",
    }
}
SDK_SCENARIOS += tuple(
    replace(case, id=label, profiles=("third-party",))
    for label, case in THIRD_PARTY_WITNESSES.items()
)


def apply_witness_parameters(scenario_id: str, alternatives: list[dict]) -> None:
    """Apply the parameters of a witness scenario to its reference and binding recipes in place.

    A witness keeps the structure of its base scenario and changes declared learner
    parameters: the PLS solver (binding only, the sklearn reference has no such choice),
    the kernel settings (both routes) or a zero ridge penalty. The campaign and the
    matched routes build their recipes through this function so they cannot differ.
    """
    reference, binding = alternatives
    if scenario_id in ZERO_RIDGE_WITNESSES:
        reference["recipe"]["pipeline"][-1].update(
            operator="sklearn.linear_model.LinearRegression",
            params={"fit_intercept": True},
        )
        binding["recipe"]["pipeline"][-1]["params"]["alpha"] = 0.0
    if scenario_id in PLS_SOLVER_WITNESSES:
        binding["recipe"]["pipeline"][-1]["params"]["solver"] = PLS_SOLVER_WITNESSES[scenario_id][1]
    if scenario_id in KERNEL_WITNESSES:
        for route in alternatives:
            route["recipe"]["pipeline"][-1]["params"].update(KERNEL_WITNESSES[scenario_id][1])


def prediction_recipes(
    method: str, components: int, features: int, distribution: str | None = None
) -> list[dict]:
    template = {
        "language": "Python",
        "engine": "legacy",
        "compute_dtype": "float64",
        "pipeline": [
            {
                "id": "folds",
                "operator": "sklearn.model_selection.KFold",
                "params": {"n_splits": 2},
            },
            {"id": "learner"},
        ],
    }
    if method in MATCHED_MODELS:
        spec = MATCHED_MODELS[method]
        params = {"n_components": components, **spec["settings"][components - 1]}
        if method == "pls_glm" and distribution in {"gaussian", "poisson"}:
            params["family"] = distribution
        reference = {"operator": spec["reference"], "params": params}
        binding = {"operator": f"n4m.roles.{spec['binding']}", "params": dict(params)}
        if "n_blocks" in params:
            count = params["n_blocks"]
            width, remainder = divmod(features, count)
            binding["params"] = {
                "n_components": components,
                "blocks": [width] * (count - 1) + [width + remainder],
            }
        if method == "o2pls":
            params["n_predictive"] = params.pop("n_components")
            binding["params"] = dict(params)
        if method == "tensor_pls":
            mode_j = 4 if features == 12 else 8
            params.update(mode_j=mode_j, mode_k=features // mode_j)
            binding["params"] = dict(params)
        if method == "group_sparse_pls":
            params["feature_groups"] = [
                index // (features // 4) for index in range(features)
            ]
            binding["params"] = dict(params)
        if method == "di_pls":
            template["target_domain"] = "calibration_sidecar"
        if method == "missing_nipals":
            template["na_policy"] = "ignore"
        if method == "weighted_pls":
            template["fit_influence"] = WEIGHT_POLICY
            binding["params"].update(scale_x=False, scale_y=False)
        if method == "robust_pls":
            binding["params"].update(huber_k=4.0, max_irls_iter=30)
        if method == "ridge_pls":
            binding["params"].update(scale_x=False, scale_y=False)
        if method == "opls":
            reference["params"] = {"n_components": 1, "n_orthogonal": components - 1}
            binding["params"].update(scale_x=False, scale_y=False)
    elif method == "ridge":
        reference = {
            "operator": "sklearn.linear_model.Ridge",
            "params": {"alpha": 0.75, "solver": "svd"},
        }
        binding = {
            "operator": "n4m.roles.Ridge",
            "params": {"alpha": 0.75, "scale_x": False},
        }
    elif method in {"pls", "simple_pls"}:
        reference = {
            "operator": "sklearn.cross_decomposition.PLSRegression",
            "params": {"n_components": components, "scale": method == "simple_pls"},
        }
        binding = {
            "operator": "n4m.roles.PLSRegression",
            "params": {
                "n_components": components,
                "solver": "simpls",
                "center_x": True,
                "scale_x": False,
                "center_y": True,
                "scale_y": False,
            },
        }
        if method == "simple_pls":
            binding = {
                "operator": "n4m.roles.SimplePLS",
                "params": {"n_components": components},
            }
    else:
        reference = {
            "operator": "sklearn.pipeline.Pipeline",
            "params": {
                "pca": {"n_components": components, "svd_solver": "full"},
                "linear_regression": {"fit_intercept": True},
            },
        }
        binding = {
            "operator": "n4m.roles.PCR",
            "params": {
                "n_components": components,
                "center_x": True,
                "scale_x": False,
                "center_y": True,
                "scale_y": False,
            },
        }
    return recipe_alternatives(
        template,
        "learner",
        [
            {
                "id": "python-reference",
                "role": "reference",
                "implementation": reference,
            },
            {"id": "python-binding", "role": "binding", "implementation": binding},
        ],
    )


class LatentReference(RegressorMixin, BaseEstimator):
    """Expose the independently fitted profiles as cloneable SDK learners."""

    def __init__(self, symbol, parameters):
        self.symbol = symbol
        self.parameters = parameters

    def fit(self, X, y, *, sample_weight=None, X_target=None):
        if self.symbol == "sklearn_reference.FinalWindowPLS":
            size = self.parameters["window_size"]
            if size > len(X):
                raise ValueError(
                    "Final-window PLS requires a complete calibration window"
                )
            self.estimator_ = PLSRegression(
                n_components=self.parameters["n_components"], scale=True
            ).fit(X[-size:], y[-size:])
        else:
            factory = {
                "numpy_reference.ContinuumRegression": ContinuumPyReference,
                CONTINUUM_JICO: _ContinuumJicoReference,
                "kernlab_pls_reference.KernelPLS": _KernelPlsKernlabReference,
                "r_reference.CPPLS": _CpplsRReference,
                "r_reference.PairedPLS": PlsRReference,
                "r_reference.MixOmicsPLS": PlsMixomicsReference,
                IKPLS_SYMBOL: PlsIkplsReference,
                "r_reference.PairedPCR": PcrRReference,
                "r_reference.CovarianceMBPLS": MbPlsMultiblockRReference,
                "r_reference.SparseSIMPLS": SparseSimplsRReference,
                "r_reference.OPLS": _OplsRoplsReference,
                "r_reference.BaggingPLS": MatchedEnsemblePlsRReference,
                "r_reference.RandomSubspacePLS": MatchedEnsemblePlsRReference,
                "r_reference.BoostingPLS": _BoostingPlsRReference,
                BAGGING_SKLEARN: _BaggingPlsSklearnReference,
                SUBSPACE_SKLEARN: _RandomSubspacePlsSklearnReference,
                BOOSTING_MBOOST: _BoostingPlsMboostReference,
                "numpy_reference.EqualBlockMBPLS": MbPlsEqualBlockNumPyReference,
                "r_reference.StandardizedMBPLS": MbPlsMultiblockRReference,
                MBPLS_SYMBOL: MbPlsPackageReference,
                "numpy_reference.ROSA": RosaNumPyReference,
                "r_reference.MIRPLS": _MirPlsRReference,
                "numpy_reference.O2PLS": O2PlsNumPyReference,
                O2PLS_OMICS: O2PlsRReference,
                "numpy_reference.NPLS": NPlsNumPyReference,
                TENSORLY_HOLDOUT: _NplsTensorlyReference,
                "octave_reference.ECR": _EcrLibPlsReference,
                "r_reference.PLSGLM": _PlsRglmReference,
                "r_reference.RobustPLS": _RobustPlsChemometricsReference,
                "r_reference.MeanFilledSIMPLS": PlsRReference,
                SOFTIMPUTE_SIMPLS: SoftImputePrediction,
                "diplslib.DIPLS": _DiPlsLibReference,
                "sklearn_reference.WeightedPLS": WeightedPlsSklearnReference,
                "r_reference.FusedSparsePLS": _FusedPlsRReference,
                "r_reference.GroupSparsePLS": _GroupShrinkPlsRReference,
                "sklearn_reference.RidgePLS": RidgePlsSklearnReference,
                "sklearn_reference.WeightedLocalPLS": LwPlsSklearnReference,
                "sklearn_reference.GaussianProcessPLS": GprPlsSklearnReference,
            }[self.symbol]
            parameters = dict(self.parameters)
            if self.symbol == "kernlab_pls_reference.KernelPLS":
                parameters["kernel_type"] = {
                    "linear": 0,
                    "rbf": 1,
                    "polynomial": 2,
                    "sigmoid": 3,
                }[parameters.pop("kernel")]
            fit_inputs = {}
            if self.symbol == "r_reference.PLSGLM":
                parameters["poisson"] = parameters.pop("family") == "poisson"
            if self.symbol == "sklearn_reference.WeightedPLS":
                if sample_weight is None:
                    raise ValueError(
                        "The weighted reference requires SDK-projected row weights"
                    )
                fit_inputs["sample_weights"] = sample_weight
            if self.symbol == "r_reference.GroupSparsePLS":
                fit_inputs["group_assignment"] = parameters.pop("feature_groups")
            if self.symbol in {"r_reference.MeanFilledSIMPLS", SOFTIMPUTE_SIMPLS}:
                self.imputer_ = SimpleImputer(strategy="mean").fit(X)
                if self.symbol == SOFTIMPUTE_SIMPLS:
                    parameters["components"] = parameters.pop("n_components")
                else:
                    X = self.imputer_.transform(X)
            if self.symbol == "diplslib.DIPLS":
                fit_inputs["X_target"] = X_target
            self.estimator_ = factory(**parameters)
            self.estimator_.fit(X, y, **fit_inputs)
        return self

    def predict(self, X):
        if self.symbol == TENSORLY_HOLDOUT:
            return self.estimator_.predict_heldout(X)
        if self.symbol in {"r_reference.MeanFilledSIMPLS", SOFTIMPUTE_SIMPLS}:
            X = self.imputer_.transform(X)
        return self.estimator_.predict(X)


def sdk_model(step: dict):
    operator, parameters = step["operator"], step["params"]
    if operator.startswith(
        (
            "sklearn_reference.",
            "numpy_reference.",
            "kernlab_pls_reference.",
            "ikpls_reference.",
            "mbpls_reference.",
            "r_reference.",
            "tensorly_reference.",
            "octave_reference.",
            "diplslib.",
        )
    ):
        return LatentReference(operator, parameters)
    if operator == "sklearn.pipeline.Pipeline":
        return make_pipeline(
            PCA(**parameters["pca"]),
            LinearRegression(**parameters["linear_regression"]),
        )
    model = {
        "sklearn.cross_decomposition.PLSRegression": PLSRegression,
        "sklearn.linear_model.Ridge": Ridge,
        "sklearn.linear_model.LinearRegression": LinearRegression,
        "n4m.roles.PLSRegression": roles.PLSRegression,
        "n4m.roles.PCR": roles.PCR,
        "n4m.roles.Ridge": roles.Ridge,
        "n4m.roles.SimplePLS": roles.SimplePLS,
        "n4m.roles.RidgePLS": roles.RidgePLS,
        "n4m.roles.LWPLS": roles.LWPLS,
        "n4m.roles.GPRPLS": roles.GPRPLS,
        "n4m.roles.RecursivePLS": roles.RecursivePLS,
        "n4m.roles.KernelPLS": roles.KernelPLS,
        "n4m.roles.ContinuumRegression": roles.ContinuumRegression,
        "n4m.roles.CPPLS": roles.CPPLS,
        "n4m.roles.SparseSIMPLS": roles.SparseSIMPLS,
        "n4m.roles.OPLS": roles.OPLS,
        "n4m.roles.BaggingPLS": roles.BaggingPLS,
        "n4m.roles.RandomSubspacePLS": roles.RandomSubspacePLS,
        "n4m.roles.BoostingPLS": roles.BoostingPLS,
        "n4m.roles.MBPLS": roles.MBPLS,
        "n4m.roles.MBPLSStandardizedSIMPLS": roles.MBPLSStandardizedSIMPLS,
        "n4m.roles.ROSA": roles.ROSA,
        "n4m.roles.MIRPLS": roles.MIRPLS,
        "n4m.roles.O2PLS": roles.O2PLS,
        "n4m.roles.NPLS": roles.NPLS,
        "n4m.roles.ECR": roles.ECR,
        "n4m.roles.PLSGLM": roles.PLSGLM,
        "n4m.roles.FusedSparsePLS": roles.FusedSparsePLS,
        "n4m.roles.GroupSparsePLS": roles.GroupSparsePLS,
        "n4m.roles.WeightedPLS": roles.WeightedPLS,
        "n4m.roles.RobustPLS": roles.RobustPLS,
        "n4m.roles.DIPLS": roles.DIPLS,
        "n4m.roles.MissingAwareNIPALS": roles.MissingAwareNIPALS,
    }[operator]
    return model(
        **{
            name: value
            for name, value in parameters.items()
            if name not in {"blocks", "feature_groups"}
        }
    )


class Float64Regressor(RegressorMixin, BaseEstimator):
    """Run both estimators with binary64 arithmetic on the same SDK input."""

    def __init__(self, estimator, fit_inputs=None):
        self.estimator = estimator
        self.fit_inputs = fit_inputs

    def fit(self, X, y, *, sample_weight=None):
        fit_inputs = dict(self.fit_inputs or {})
        if sample_weight is not None:
            fit_inputs["sample_weight"] = sample_weight
            receipts = _WEIGHT_RECEIPTS.get()
            if receipts is not None:
                receipts.append(tuple(np.asarray(sample_weight, dtype=float)))
        x_fit, y_fit = (np.asarray(array, dtype=np.float64) for array in (X, y))
        receipt = _REFIT_RECEIPT.get()
        if receipt is not None and len(x_fit) == receipt["fit_rows"]:
            if "estimator" in receipt:
                raise ValueError("Expected one full-calibration estimator fit")
            receipt["estimator"] = self
            if sample_weight is not None:
                receipt["sample_weight"] = np.asarray(sample_weight, dtype="<f8").tolist()
            receipt["inputs"].update(
                prediction_fit_fingerprints(
                    {
                        "x_train": x_fit,
                        "y_train": y_fit.reshape(len(x_fit), -1),
                    }
                )
            )
        self.estimator_ = clone(self.estimator).fit(x_fit, y_fit, **fit_inputs)
        return self

    def predict(self, X):
        x_eval = np.asarray(X, dtype=np.float64)
        receipt = _REFIT_RECEIPT.get()
        if (
            receipt is not None
            and receipt.get("estimator") is self
            and len(x_eval) == receipt["eval_rows"]
        ):
            fingerprint = prediction_fit_fingerprints({"x_eval": x_eval})["x_eval"]
            values = self.estimator_.predict(x_eval)
            receipt["predictions"].append((fingerprint, values.copy()))
            return values
        return self.estimator_.predict(x_eval)


_REFIT_RECEIPT: ContextVar[dict | None] = ContextVar(
    "prediction_refit_receipt", default=None
)


def materialize_prediction_dataset(
    case: str, inputs: dict, recipe: dict
) -> tuple[SpectroDataset, list[str]]:
    """Materialize the recorded fit and evaluation partitions in the SDK."""
    data = SpectroDataset(case)
    sample_ids: list[str] = []
    for role, partition in (("fit", "train"), ("evaluate", "test")):
        block = inputs[role]
        if block["x_dtype"] != "float32":
            raise ValueError(f"{case}: this SDK protocol requires float32 storage")
        values = np.asarray(block["x"], dtype=np.float32)
        data.add_samples(values, indexes={"partition": partition})
        data.add_targets(np.asarray(block["y"]))
        metadata = {"sample_id": block["sample_ids"]}
        if recipe.get("fit_influence"):
            metadata.update(
                physical_sample_id=block["physical_sample_ids"],
                representation=["observation"] * len(block["sample_ids"]),
            )
        data.add_metadata(np.column_stack(list(metadata.values())), list(metadata))
        sample_ids.extend(block["sample_ids"])
        stored = data.x({"partition": partition})
        if stored.dtype != values.dtype or not np.array_equal(
            stored, values, equal_nan=True
        ):
            raise ValueError(f"{case}: SDK changed the {role} input values or dtype")

    data.set_task_type("regression")
    return data, sample_ids


def prediction_fit_arrays(data: SpectroDataset) -> dict[str, np.ndarray]:
    """Record the complete calibration and held-out estimator inputs."""
    train, test = {"partition": "train"}, {"partition": "test"}
    return {
        "x_train": np.asarray(data.x(train), dtype=np.float64),
        "y_train": np.asarray(data.y(train), dtype=np.float64),
        "x_eval": np.asarray(data.x(test), dtype=np.float64),
    }


def prediction_fit_fingerprints(arrays: dict[str, np.ndarray]) -> dict[str, str]:
    from benchmarks.cross_binding.qualify_predict import digest, encode_array

    return {key: digest(encode_array(matrix)) for key, matrix in arrays.items()}


def sdk_predictions(
    case: str,
    inputs: dict,
    recipe: dict,
    *,
    model_factory: Callable = sdk_model,
    record_refit_inputs: bool = False,
    sdk_archive_path: Path | None = None,
    require_recipe_file: bool = False,
) -> dict:
    """Return only the full-calibration refit prediction, joined by recorded sample IDs."""
    if sdk_archive_path is not None and recipe["engine"] != "dag-ml":
        raise ValueError(f"{case}: SDK archive requires DAG-ML execution")
    data, sample_ids = materialize_prediction_dataset(case, inputs, recipe)
    refit = None
    if record_refit_inputs:
        refit = {
            "fit_rows": len(inputs["fit"]["sample_ids"]),
            "eval_rows": len(inputs["evaluate"]["sample_ids"]),
            "inputs": {},
            "predictions": [],
        }
    folds, learner = recipe["pipeline"]
    if recipe["compute_dtype"] != "float64":
        raise ValueError(
            f"{case}: this SDK protocol requires binary64 estimator arithmetic"
        )
    fit_inputs = {
        key: learner["params"][key]
        for key in ("blocks", "feature_groups")
        if (learner["operator"].startswith("n4m.roles.") or learner["operator"] == CPP_PREDICTION_OPERATOR)
        and key in learner["params"]
    }
    if recipe.get("target_domain"):
        domain = inputs["target_domain"]
        ids = domain["sample_ids"]
        if len(set(ids)) != len(domain["x"]) or set(ids) & set(sample_ids):
            raise ValueError(
                f"{case}: target-domain calibration rows have invalid identities"
            )
        fit_inputs["X_target"] = domain["x"]
    model_config = {"model": Float64Regressor(model_factory(learner), fit_inputs)}
    if recipe.get("na_policy"):
        model_config["na_policy"] = recipe["na_policy"]
    if recipe.get("fit_influence"):
        model_config["fit_influence"] = recipe["fit_influence"]
    steps = [KFold(**folds["params"]), model_config]
    sdk_execution = {}
    with (
        TemporaryDirectory() as work,
        warnings.catch_warnings(record=True) as caught,
        redirect_stdout(sys.stderr),
    ):
        warnings.simplefilter("always")
        pipeline: list | str = steps
        pipeline_path = (
            sdk_archive_path.with_suffix(".pipeline.json")
            if sdk_archive_path is not None else Path(work) / "pipeline.json"
        )
        if require_recipe_file or recipe["engine"] == "dag-ml":
            executed_recipe = json.dumps(serialize_component(steps), allow_nan=False)
            pipeline_path.parent.mkdir(parents=True, exist_ok=True)
            pipeline_path.write_text(executed_recipe, encoding="utf-8")
            pipeline = str(pipeline_path)
            sdk_execution = {
                "entry_point": "nirs4all.run",
                "recipe_format": "json",
                "recipe": executed_recipe,
                "recipe_sha256": hashlib.sha256(executed_recipe.encode("utf-8")).hexdigest(),
            }
        started = perf_counter()
        weights = [] if recipe.get("fit_influence") else None
        token = _WEIGHT_RECEIPTS.set(weights)
        refit_token = _REFIT_RECEIPT.set(refit)
        try:
            result = nirs4all.run(
                pipeline,
                data,
                engine=recipe["engine"],
                workspace_path=work,
                save_artifacts=sdk_archive_path is not None,
                save_charts=False,
                refit=True,
                verbose=0,
            )
        finally:
            _WEIGHT_RECEIPTS.reset(token)
            _REFIT_RECEIPT.reset(refit_token)
        elapsed_ms = (perf_counter() - started) * 1000
        records = result.predictions.filter_predictions(
            partition="test", fold_id="final"
        )
        if sdk_archive_path is not None:
            if result.execution_engine != "dag-ml":
                raise ValueError(f"{case}: SDK archive requires DAG-ML execution")
            result.export(sdk_archive_path)
            sdk_execution["recipe_file"] = pipeline_path.name
            with sdk_archive_path.open("rb") as archive:
                sdk_execution["archive_sha256"] = hashlib.file_digest(archive, "sha256").hexdigest()
    engine_receipts = [
        json.loads(str(warning.message))
        for warning in caught
        if warning.category.__name__ == "LegacyEngineUsageWarning"
    ]
    if recipe["engine"] == "dag-ml":
        if result.execution_engine != "dag-ml" or engine_receipts:
            raise ValueError(f"{case}: SDK did not attest strict DAG-ML execution")
        engine_receipt = {"engine": result.execution_engine, "lane": result.execution_lane}
    elif (
        recipe["engine"] == "legacy"
        and len(engine_receipts) == 1
        and engine_receipts[0]["engine"] == "legacy"
    ):
        engine_receipt = engine_receipts[0]
    else:
        raise ValueError(f"{case}: SDK did not attest the requested engine")
    if len(records) != 1:
        raise ValueError(
            f"{case}: expected one full-calibration refit from the requested SDK route"
        )
    record = records[0]
    if weights is not None:
        fit_ids = inputs["fit"]["physical_sample_ids"]
        expected = []
        for subset in (
            fit_ids[: len(fit_ids) // 2],
            fit_ids[len(fit_ids) // 2 :],
            fit_ids,
        ):
            counts = Counter(subset)
            expected.append(tuple(1.0 / counts[key] for key in subset))
        if Counter(weights) != Counter(expected):
            raise ValueError(
                f"{case}: observed fit weights differ from the recorded physical sample groups"
            )
    indices = record["sample_indices"]
    expected_ids = inputs["evaluate"]["sample_ids"]
    if (
        len(indices) != len(expected_ids)
        or len(set(indices)) != len(indices)
        or any(index < 0 or index >= len(sample_ids) for index in indices)
    ):
        raise ValueError(f"{case}: the SDK returned invalid evaluation indices")
    mapped_ids = [sample_ids[index] for index in indices]
    if set(mapped_ids) != set(expected_ids):
        raise ValueError(
            f"{case}: the SDK returned rows outside the evaluation partition"
        )
    row_by_id = {key: position for position, key in enumerate(mapped_ids)}
    values = np.asarray(record["y_pred"]).reshape(len(mapped_ids), -1)
    ordered = values[[row_by_id[key] for key in expected_ids]]
    expected = np.asarray(inputs["evaluate"]["y"])
    if ordered.shape != expected.shape or not np.isfinite(ordered).all():
        raise ValueError(f"{case}: unusable SDK prediction shape or values")
    receipt = {}
    if refit is not None:
        fingerprints = {
            fingerprint
            for fingerprint, prediction in refit["predictions"]
            if np.array_equal(prediction.reshape(values.shape), values)
        }
        if len(fingerprints) != 1 or "estimator" not in refit:
            raise ValueError(
                f"{case}: no unique estimator input for the SDK's final prediction"
            )
        receipt["effective_input_sha256"] = {
            **refit["inputs"],
            "x_eval": fingerprints.pop(),
        }
        if "sample_weight" in refit:
            receipt["effective_refit_sample_weight"] = refit["sample_weight"]
    residuals = ordered - expected
    return {
        **receipt,
        "outputs": [
            {
                "name": "prediction",
                "sample_ids": expected_ids,
                "values": ordered.tolist(),
            }
        ],
        "metrics": {"heldout_rmse": float(np.sqrt(np.mean(np.square(residuals))))},
        "engine_receipt": engine_receipt,
        **({"sdk_execution": sdk_execution} if sdk_execution else {}),
        "elapsed_ms": elapsed_ms,
    }


def archived_refit_sample_weight(source: dict, data: dict) -> tuple[list[float], dict]:
    """Reproduce the sealed Python run and record what the final estimator received."""
    from benchmarks.cross_binding.run_transform_qualification import runtime_versions

    case = source["run"]["scenario"]
    runtime = prediction_runtime_identity(source["run"]["runtime"])
    native, sdk = runtime_versions(Path(library_path()).resolve())
    versions = {**native, **sdk}
    keys = ("library_revision", "native_library_sha256", "sdk_git_commit", "sdk_version",
            "sdk_source_dirty", "python", "numpy")
    current = {key: versions.get(key) for key in keys}
    recorded = {key: runtime.get(key) for key in keys}
    if "sdk_source_dirty" not in runtime and source["run"]["runtime"].get("sdk") == "nirs4all.run":
        recorded["sdk_source_dirty"] = False
    if current != recorded or not current["sdk_git_commit"] or current["sdk_source_dirty"] is not False:
        raise ValueError(f"{case}: use the clean Python SDK and binary recorded by the weighted archive")
    if runtime.get("effective_input_sha256") is None:
        from benchmarks.cross_binding.cpp_pipeline_prediction import (
            replay_sdk_prediction_source,
        )

        replay = replay_sdk_prediction_source(source, data, sdk)
    else:
        replay = sdk_predictions(case, data, source["recipe"], record_refit_inputs=True)
        if (replay["effective_input_sha256"] != runtime["effective_input_sha256"]
                or replay["outputs"] != source["result"]["outputs"]):
            raise ValueError(f"{case}: the weighted Python SDK replay differs from its sealed archive")
    weights = replay.get("effective_refit_sample_weight")
    if weights is None or len(weights) != len(data["fit"]["sample_ids"]):
        raise ValueError(f"{case}: the archived Python SDK refit did not supply aligned sample weights")
    weight_sha256 = hashlib.sha256(np.asarray(weights, dtype="<f8").tobytes()).hexdigest()
    return weights, {**current, "archive_sha256": source["sha256"], "sample_weight_sha256": weight_sha256,
                     "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


def evaluate_scenario(scenario: Scenario, runtime: dict, *, engine: str = "legacy") -> dict:
    if scenario.method == "pls_glm":
        case = next(
            case
            for case in transfer_and_specialized_cases()
            if case.method == "models.heads.pls_glm"
            and case.scenario.replace("/", "-") == scenario.id
        )
        rng = np.random.default_rng(scenario.seed + 11)
        response = (
            np.sin(case.evaluate[:, 0])
            + 0.7 * case.evaluate[:, 1]
            + 0.4 * rng.standard_normal(len(case.evaluate))
        )[:, None]
        if scenario.distribution == "poisson":
            response = rng.poisson(np.exp(0.6 + 0.25 * response)).astype(np.float64)
        arrays = {
            "x_train": case.train,
            "x_eval": case.evaluate,
            "y_train": case.target,
            "y_eval": response,
        }
    elif scenario.method == "di_pls":
        case = next(
            case
            for case in transfer_and_specialized_cases()
            if case.method == METHOD_IDS[scenario.method] and case.seed == scenario.seed
        )
        rng = np.random.default_rng(scenario.seed + 11)
        response = (
            np.sin(case.evaluate[:, 0])
            + 0.7 * case.evaluate[:, 1]
            + 0.4 * rng.standard_normal(len(case.evaluate))
        )[:, None]
        arrays = {
            "x_train": case.train,
            "x_eval": case.evaluate,
            "y_train": case.target,
            "y_eval": response,
        }
    elif scenario.method == "missing_nipals":
        case = next(
            case
            for case in model_observation_cases()
            if case.method == METHOD_IDS[scenario.method] and case.seed == scenario.seed
        )
        x, query = (case.inputs[key] for key in ("X", "X_eval"))
        rng = np.random.default_rng(scenario.seed)
        latent = rng.normal(size=(len(x) + len(query), 3))
        response = (
            latent[:, 0] + 0.3 * latent[:, 1] + 0.3 * rng.normal(size=len(latent))
        )[:, None]
        arrays = {
            "x_train": x,
            "x_eval": query,
            "y_train": response[: len(x)],
            "y_eval": response[len(x) :],
        }
    elif scenario.method == "robust_pls":
        case = next(
            case
            for case in model_observation_cases()
            if case.method == METHOD_IDS[scenario.method] and case.seed == scenario.seed
        )
        x, y, query = (case.inputs[key] for key in ("X", "y", "X_eval"))
        rng = np.random.default_rng(scenario.seed + 11)
        response = (
            0.7 * query[:, 0]
            - 1.1 * query[:, 1]
            + query[:, 3]
            + 0.3 * rng.normal(size=len(query))
        )[:, None]
        arrays = {"x_train": x, "x_eval": query, "y_train": y, "y_eval": response}
    else:
        arrays = generate(scenario)
    if scenario.id == "ridge-zero-penalty-wide-rank-deficient-v1":
        # Repeated columns survive binary32 storage exactly. The new design
        # remains rank deficient even after calibration centering.
        for key in ("x_train", "x_eval"):
            arrays[key][:, scenario.features // 2 :] = arrays[key][
                :, : scenario.features // 2
            ]
    if scenario.method == "weighted_pls":
        n = scenario.train_rows
        even, odd = np.arange(n // 4), np.arange(n // 4, n // 2)
        order = np.column_stack((even, odd)).ravel()
        rows = np.repeat(order, np.tile((2, 6), len(even)))
        pair_signs = np.tile((1, -1), len(rows) // 2)[:, None]
        arrays["x_train"] = arrays["x_train"][rows] * pair_signs
        arrays["y_train"] = arrays["y_train"][rows] * pair_signs
    inputs = {
        role: {
            "x": [
                [None if np.isnan(v) else float(v) for v in row]
                for row in arrays[f"x_{suffix}"].astype(np.float32)
            ],
            "x_dtype": "float32",
            "y": arrays[f"y_{suffix}"].tolist(),
            "sample_ids": [
                f"{scenario.id}-{role}-{i + 1}"
                for i in range(len(arrays[f"x_{suffix}"]))
            ],
        }
        for role, suffix in (("fit", "train"), ("evaluate", "eval"))
    }
    if scenario.method == "di_pls":
        inputs["target_domain"] = {
            "sample_ids": [
                f"{scenario.id}-calibration-target-{i + 1}"
                for i in range(len(case.target_domain))
            ],
            "x": case.target_domain.astype(np.float32).tolist(),
        }
    if scenario.method == "weighted_pls":
        inputs["fit"]["physical_sample_ids"] = [
            f"{scenario.id}-sample-{i}" for i in rows
        ]
        inputs["evaluate"]["physical_sample_ids"] = inputs["evaluate"]["sample_ids"]
    runs = []
    recipes = prediction_recipes(
        scenario.method, scenario.components, scenario.features, scenario.distribution
    )
    apply_witness_parameters(scenario.id, recipes)
    reference, binding = recipes
    method = METHOD_IDS[scenario.method]
    if scenario.id in THIRD_PARTY_WITNESSES:
        recipes.extend(
            recipe_alternatives(
                reference["recipe"],
                "learner",
                [
                    {
                        "id": route,
                        "role": "third_party",
                        "implementation": library_implementation(
                            method, reference["recipe"], symbol
                        ),
                    }
                    for route, (symbol, *_) in library_profiles(method).items()
                    if symbol != MBPLS_SYMBOL
                ],
            )
        )
    for route in recipes:
        route["recipe"]["engine"] = engine
        result = sdk_predictions(scenario.id, inputs, route["recipe"])
        receipt = result.pop("engine_receipt")
        elapsed_ms = result.pop("elapsed_ms")
        runs.append(
            {
                **route,
                **result,
                "mode": "in-n4a",
                "runtime": {
                    **runtime,
                    "engine_receipt": receipt,
                    "elapsed_ms": elapsed_ms,
                    "timing_scope": "One nirs4all.run call including CV, calibration refit and prediction",
                },
            }
        )
    reference, binding = (np.asarray(run["outputs"][0]["values"]) for run in runs[:2])
    comparison = reference_parity(binding, reference, REFERENCE_TOLERANCE)
    return {
        "id": scenario.id,
        "inputs": inputs,
        "runs": runs,
        "comparisons": [
            {
                "left": "python-binding",
                "right": "python-reference",
                "metric": "rmse_rel",
                "value": comparison.rmse_rel,
                "tolerance": REFERENCE_TOLERANCE,
                "status": "pass" if comparison.ok else "fail",
                "max_absolute_difference": float(np.max(np.abs(binding - reference))),
            }
        ]
        + [
            {"left": library["id"], "right": runs[0]["id"], "status": status, **delta}
            for library in runs[2:]
            for delta, status in (
                compare_library(
                    method,
                    library["outputs"][0],
                    runs[0]["outputs"][0],
                    library["recipe"]["pipeline"][-1]["operator"],
                ),
            )
        ],
    }


def replay_archive(archive: Path, core_sdk: Path, node: str) -> dict:
    """Verify all archived members with Core and rerun the recorded SDK recipe."""
    evidence = read_archive(archive, core_sdk, node)
    run = evidence["run"]
    if "r_kernel_reference" in run["runtime"] and r_kernel_runtime() != run["runtime"]["r_kernel_reference"]:
        raise ValueError(
            f"{archive.name}: the R reference runtime differs from the original run"
        )
    if run["role"] == "third_party":
        symbol = evidence["recipe"]["pipeline"][-1]["operator"]
        _, package, pinned, *_ = library_profile(run["method"], symbol)
        if symbol == IKPLS_SYMBOL:
            matched = run["runtime"]["ikpls"] == version("ikpls") and run["runtime"][
                "numpy"
            ] == version("numpy")
        elif symbol == MBPLS_SYMBOL:
            matched = run["runtime"]["mbpls"] == version("mbpls") and run["runtime"][
                "mbpls_scikit_learn"
            ] == mbpls_scikit_learn_compat()
        elif symbol in SKLEARN_ENSEMBLES:
            matched = run["runtime"].get("scikit_learn") == version("scikit-learn") == pinned
        elif symbol == TENSORLY_HOLDOUT:
            matched = (run["runtime"].get("tensorly") == version("tensorly") == pinned
                       and run["runtime"].get("scikit_learn") == version("scikit-learn"))
        else:
            matched = all(
                run["runtime"]["r_latent_reference"][key] == value
                for key, value in r_latent_runtime({package, *R_SLOT_DEPENDENCIES.get(symbol, {})}).items()
            )
        if not matched:
            raise ValueError(
                f"{archive.name}: third-party runtime differs from the original run"
            )
    recipe = evidence["recipe"]
    if recipe["pipeline"][-1].get("operator") == CPP_PREDICTION_OPERATOR:
        from benchmarks.cross_binding.cpp_pipeline_prediction import replay_prediction
        from benchmarks.cross_binding.run_transform_qualification import (
            runtime_versions,
        )

        location = os.environ.get("N4M_LIB_PATH")
        if not location:
            raise ValueError("Set N4M_LIB_PATH to the recorded portable Methods build for C++ replay")
        library = Path(location).resolve(strict=True)
        _, current = runtime_versions(library)
        result = replay_prediction(run["scenario"], evidence["dataset"], recipe, run["runtime"], current, library)
        if result["metrics"] != evidence["result"]["metrics"]:
            raise ValueError(f"{archive.name}: replayed C++ scores differ from the archive")
    else:
        result = sdk_predictions(run["scenario"], evidence["dataset"], recipe)
    (fresh,) = result["outputs"]
    (saved,) = evidence["result"]["outputs"]
    if saved["name"] != fresh["name"] or saved["sample_ids"] != fresh["sample_ids"]:
        raise ValueError(
            f"{archive.name}: saved and replayed predictions have different identities"
        )
    saved_values = np.asarray(saved["values"])
    fresh_values = np.asarray(fresh["values"])
    if saved_values.shape != fresh_values.shape or not np.isfinite(saved_values).all():
        raise ValueError(f"{archive.name}: invalid stored prediction matrix")
    delta = float(np.max(np.abs(fresh_values - saved_values)))
    return {
        "method": run["method"],
        "scenario": run["scenario"],
        "role": run["role"],
        "archive_sha256": evidence["sha256"],
        "sample_count": len(fresh["sample_ids"]),
        "max_absolute_difference": delta,
        "exact_replay": delta == 0,
    }


@cache
def r_kernel_runtime() -> dict:
    versions = subprocess.check_output(
        [
            reference_registry.RSCRIPT,
            "--vanilla",
            "-e",
            (
                'cat(getRversion() |> as.character(), packageVersion("kernlab") |> as.character(), '
                'packageVersion("pls") |> as.character(), sep = "\n")'
            ),
        ],
        text=True,
        env=reference_registry.R_ENV,
    ).splitlines()
    return dict(zip(("r", "kernlab", "pls"), versions, strict=True))


def octave_runtime() -> str:
    """Return the version of the GNU Octave that runs the libPLS ECR reference."""
    octave, environment = reference_registry._resolve_octave()
    if octave is None:
        raise ValueError("libPLS ECR requires GNU Octave")
    return subprocess.check_output(
        [octave, "--no-gui", "--quiet", "--norc", "--eval", "disp(version())"],
        env=environment,
        text=True,
    ).strip()


def r_latent_runtime(packages: set[str]) -> dict:
    versions = subprocess.check_output(
        [
            reference_registry.RSCRIPT,
            "--vanilla",
            "-e",
            (
                "cat(getRversion() |> as.character(), vapply(commandArgs(TRUE), "
                'function(pkg) as.character(packageVersion(pkg)), character(1)), sep = "\n")'
            ),
            *sorted(packages),
        ],
        text=True,
        env=reference_registry.R_ENV,
    ).splitlines()
    return dict(zip(("r", *sorted(packages)), versions, strict=True))


def reference_identity(symbol: str, runtime: dict) -> tuple[str, str]:
    if symbol in R_LATENT_PACKAGES:
        package = R_LATENT_PACKAGES[symbol]
        return "R", runtime["r_latent_reference"][package]
    if symbol == "kernlab_pls_reference.KernelPLS":
        pins = runtime["r_kernel_reference"]
        return "R", f"kernlab {pins['kernlab']} + pls {pins['pls']}"
    if symbol == "diplslib.DIPLS":
        return "Python", runtime["diplslib"]
    if symbol == "octave_reference.ECR":
        return "Octave", f"libPLS 1.95 / Octave {runtime['octave']}"
    if symbol.startswith("numpy_reference."):
        return "Python", f"NumPy {runtime['numpy']}"
    return "Python", runtime["scikit_learn"]


def preview_index(by_method: dict, runtime: dict) -> dict:
    """Project the paired receipts to the local catalog without copying result arrays."""
    catalog = {}
    for method, runs in by_method.items():
        scenarios, archives = [], []
        for case in runs:
            comparison = case["comparisons"][0]
            reference, binding = case["runs"][:2]
            label = case["id"]
            reference_symbol = reference["recipe"]["pipeline"][-1]["operator"]
            archive_dir = f"{method}/{label}"
            reference_language, reference_version = reference_identity(
                reference_symbol, runtime
            )
            learner = binding["recipe"]["pipeline"][-1]
            explicit = (
                f" Methods selects the {learner['params']['solver']} solver."
                if label in PLS_SOLVER_WITNESSES
                else f" Both recipes use the {learner['params']['kernel']} kernel."
                if label in KERNEL_WITNESSES
                else " Methods Ridge uses its zero-penalty minimum-norm solver."
                if label in ZERO_RIDGE_WITNESSES
                else ""
            )
            scenarios.append(
                {
                    "id": label,
                    "label": label,
                    "comparisonProtocol": "python-sdk-prediction-v1",
                    "reference": {
                        "name": REFERENCE_LABELS.get(
                            reference_symbol, reference_symbol
                        ),
                        "language": reference_language,
                        "symbol": reference_symbol,
                        "version": reference_version,
                        "status": "measured",
                        "score": {
                            "value": reference["metrics"]["heldout_rmse"],
                            "metric": "Held-out RMSE",
                        },
                    },
                    "native": {
                        "name": "n4m (Python SDK)",
                        "language": "Python",
                        "version": runtime["methods_version"],
                        "status": "measured",
                        "referenceCheck": comparison["status"],
                        "referenceDelta": {
                            "metric": "Relative RMSE",
                            "value": comparison["value"],
                            "tolerance": comparison["tolerance"],
                        },
                        "score": {
                            "value": binding["metrics"]["heldout_rmse"],
                            "metric": "Held-out RMSE",
                        },
                    },
                    "libraries": [],
                    "variants": [],
                    "basisNote": (
                        "The SDK resolves nonuniform weights from shared physical sample IDs for each calibration fold and the final refit. Both estimators receive the exact weights."
                        if binding["recipe"].get("fit_influence")
                        else "Both Python SDK recipes refit on the same calibration rows using binary64 estimator arithmetic. The difference covers all held-out outputs."
                        + explicit
                    ),
                }
            )
            archives.append(
                {
                    "id": label,
                    "label": label,
                    "native": f"{archive_dir}/python-binding.n4a",
                    "reference": f"{archive_dir}/python-reference.n4a",
                    "language": "Python",
                    "tolerance": comparison["tolerance"],
                    "comparison": comparison,
                }
            )
        catalog[method] = {"name": method, "scenarios": scenarios, "cases": archives}
    return catalog


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    operation = parser.add_mutually_exclusive_group(required=True)
    operation.add_argument("--out", type=Path)
    operation.add_argument(
        "--replay",
        type=Path,
        action="append",
        help="Repeat to verify several archives.",
    )
    parser.add_argument("--core-sdk", type=Path, required=True)
    parser.add_argument("--node", default="node")
    parser.add_argument(
        "--engine", choices=("dag-ml", "legacy"),
        help="Select the engine for fresh runs (default DAG-ML). Replays use the archive's engine.",
    )
    parser.add_argument(
        "--scenario", action="append", choices=[s.id for s in SDK_SCENARIOS]
    )
    parser.add_argument(
        "--extended-models",
        action="store_true",
        help="Measure the matched RidgePLS, LWPLS, GPRPLS and recursive PLS profiles",
    )
    parser.add_argument(
        "--kernel-continuum",
        action="store_true",
        help="Measure the independent kernel PLS and continuum regression profiles",
    )
    parser.add_argument(
        "--r-latent",
        action="store_true",
        help="Measure the independent R latent model profiles",
    )
    parser.add_argument(
        "--additional-models",
        action="store_true",
        help="Measure tensor, ECR, GLM and sparse regressors",
    )
    parser.add_argument(
        "--explicit-solvers",
        action="store_true",
        help="Measure explicit PLS solvers and linear and sigmoid KernelPLS",
    )
    parser.add_argument(
        "--third-party",
        action="store_true",
        help="Measure independent R and Python libraries in paired SDK recipes",
    )
    args = parser.parse_args()
    if args.third_party and (
        args.additional_models
        or args.r_latent
        or args.kernel_continuum
        or args.extended_models
        or args.explicit_solvers
        or args.scenario
        or args.replay
    ):
        parser.error("--third-party selects its own fresh campaign")
    if args.explicit_solvers and (
        args.additional_models
        or args.r_latent
        or args.kernel_continuum
        or args.extended_models
        or args.scenario
        or args.replay
    ):
        parser.error("--explicit-solvers selects its own fresh campaign")
    if args.additional_models and (
        args.r_latent
        or args.kernel_continuum
        or args.extended_models
        or args.scenario
        or args.replay
    ):
        parser.error("--additional-models selects its own fresh campaign")
    if args.r_latent and (
        args.extended_models or args.kernel_continuum or args.scenario or args.replay
    ):
        parser.error(
            "--r-latent selects a fresh campaign and cannot be combined with other selections"
        )
    if args.kernel_continuum and (args.extended_models or args.scenario or args.replay):
        parser.error(
            "--kernel-continuum selects a fresh campaign and cannot be combined with other selections"
        )
    if args.extended_models and (args.scenario or args.replay):
        parser.error(
            "--extended-models selects a fresh campaign and cannot be combined with --scenario or --replay"
        )
    if args.replay:
        if args.engine:
            parser.error("--engine applies to fresh runs only")
        if args.scenario:
            parser.error(
                "--scenario selects fresh runs. An archive already identifies its scenario."
            )
        outcomes = [
            replay_archive(archive, args.core_sdk, args.node) for archive in args.replay
        ]
        print(json.dumps(outcomes[0] if len(outcomes) == 1 else outcomes, indent=2))
        return int(any(not item["exact_replay"] for item in outcomes))
    args.out.mkdir(parents=True, exist_ok=False)

    sdk_root = Path(nirs4all.__file__).resolve().parents[1]
    head = subprocess.run(
        ["git", "-C", str(sdk_root), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    runner_path = Path(__file__).resolve()
    runner_git = ["git", "-C", str(runner_path.parent)]
    runtime = {
        "python": platform.python_version(),
        "sdk": "nirs4all.run",
        "sdk_version": nirs4all.__version__,
        "sdk_source_revision": head.stdout.strip() if head.returncode == 0 else None,
        "scikit_learn": version("scikit-learn"),
        "scipy": version("scipy"),
        "numpy": version("numpy"),
        "methods_version": n4m.version(),
        "methods_revision": ctypes.string_at(lib.n4m_get_git_revision()).decode(),
        "methods_library_sha256": hashlib.sha256(
            Path(library_path()).read_bytes()
        ).hexdigest(),
        "runner_sha256": hashlib.sha256(runner_path.read_bytes()).hexdigest(),
        "runner_revision": subprocess.check_output(
            [*runner_git, "rev-parse", "HEAD"], text=True
        ).strip(),
        "runner_source_dirty": bool(
            subprocess.check_output([*runner_git, "status", "--porcelain"], text=True)
        ),
        "reference_adapter_sha256": hashlib.sha256(
            Path(reference_registry.__file__).read_bytes()
        ).hexdigest(),
        "core_archive_module_sha256": hashlib.sha256(
            args.core_sdk.read_bytes()
        ).hexdigest(),
    }
    by_method = defaultdict(list)
    observations = []
    active_profile = (
        "third-party"
        if args.third_party
        else "explicit-solvers"
        if args.explicit_solvers
        else "kernel-continuum"
        if args.kernel_continuum
        else "extended"
        if args.extended_models
        else "additional-models"
        if args.additional_models
        else "r-latent"
        if args.r_latent
        else "release"
    )
    if (
        args.explicit_solvers
        or args.kernel_continuum
        or any(item.startswith("kernel_pls-") for item in (args.scenario or []))
    ):
        runtime["r_kernel_reference"] = r_kernel_runtime()
    if args.additional_models or any(
        item.startswith("ecr-") for item in (args.scenario or [])
    ):
        try:
            runtime["octave"] = octave_runtime()
        except ValueError as error:
            parser.error(str(error))
    if args.additional_models or any(
        item.startswith("unpaired_target_domain_holdout")
        for item in (args.scenario or [])
    ):
        runtime["diplslib"] = version("diPLSlib")
    r_methods = {
        case.method
        for case in SDK_SCENARIOS
        if case.method in MATCHED_MODELS
        and MATCHED_MODELS[case.method]["reference"] in R_LATENT_PACKAGES
        and (
            active_profile in case.profiles
            if not args.scenario
            else case.id in args.scenario
        )
    }
    if args.third_party:
        runtime["ikpls"] = version("ikpls")
        ikpls_pin = library_profile("models.pls.pls_regression", IKPLS_SYMBOL)[2]
        if runtime["ikpls"] != ikpls_pin or runtime["numpy"] != IKPLS_NUMPY:
            parser.error(
                f"--third-party requires ikpls {ikpls_pin} with NumPy {IKPLS_NUMPY}"
            )
    if r_methods or args.third_party:
        runtime["r_latent_reference"] = r_latent_runtime(
            {
                R_LATENT_PACKAGES[MATCHED_MODELS[method]["reference"]]
                for method in r_methods
            }
            | (
                {
                    spec[1]
                    for spec in (
                        *PREDICTION_LIBRARIES.values(),
                        *PLS_ALTERNATIVES.values(),
                    )
                    if spec[0] not in PYTHON_SYMBOLS
                }
                if args.third_party
                else set()
            )
        )
    for scenario in SDK_SCENARIOS:
        if (args.scenario and scenario.id not in args.scenario) or (
            not args.scenario and active_profile not in scenario.profiles
        ):
            continue
        method_id = METHOD_IDS[scenario.method]
        observation = {"method": method_id, "scenario": scenario.id}
        if scenario.refusal or scenario.train_rows // 2 < 2:
            observation.update(
                status="outside_profile",
                reason="The SDK profile requires a valid learner and two nontrivial calibration folds.",
            )
        else:
            try:
                details = evaluate_scenario(scenario, runtime, engine=args.engine or "dag-ml")
                by_method[method_id].append(details)
                observation.update(details["comparisons"][0])
            except (ArithmeticError, RuntimeError, TypeError, ValueError) as error:
                observation.update(
                    status="execution_error", reason=f"{type(error).__name__}: {error}"
                )
        observations.append(observation)
        print(f"{scenario.id}: {observation['status']}", file=sys.stderr, flush=True)

    for method, cases in by_method.items():
        collect(
            {"method_id": method, "cases": cases},
            "learner",
            args.out / method,
            args.core_sdk,
            args.node,
        )
    counts = dict(Counter(row["status"] for row in observations))
    index = preview_index(by_method, runtime)
    for method, entry in index.items():
        for case, scenario in zip(entry["cases"], entry["scenarios"], strict=True):
            if case["id"] in THIRD_PARTY_WITNESSES:
                reference = read_archive(
                    args.out / case["reference"], args.core_sdk, args.node
                )
                scenario["libraries"], case["libraryArchives"] = prediction_libraries(
                    args.out,
                    method,
                    Path(case["native"]).parent,
                    reference,
                    args.core_sdk,
                    args.node,
                )
    (args.out / "index.json").write_text(json.dumps(index, allow_nan=False) + "\n")
    (args.out / "sdk-prediction-campaign-v1.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "runtime": runtime,
                "status_counts": counts,
                "methods_with_archives": sorted(by_method),
                "observations": observations,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    print(counts)
    return int(
        any(row["status"] in {"fail", "execution_error"} for row in observations)
        or any(
            edge["status"] == "fail"
            for cases in by_method.values()
            for case in cases
            for edge in case["comparisons"]
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
