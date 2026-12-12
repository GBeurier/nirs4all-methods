"""Measure standalone C ABI predictions against independent fitted references."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from benchmarks.cross_binding.qualification_scenarios import geometric_scales
from benchmarks.cross_binding.qualify_predict import (
    REFERENCE_VERSIONS,
    REPO,
    digest,
    store_array,
)
from benchmarks.cross_binding.spectral_estimator_probe import (
    SOURCE,
    find_probe,
    probe_transform,
)
from benchmarks.parity_timing import registry
from benchmarks.parity_timing._comparator import reference_parity
from benchmarks.parity_timing.registry import (
    R_ENV,
    R_PACKAGE_VERSIONS,
    RSCRIPT,
    ContinuumPyReference,
    GprPlsSklearnReference,
    LwPlsSklearnReference,
    MatchedEnsemblePlsRReference,
    MbPlsMultiblockRReference,
    MissingAwareNipalsMixOmicsReference,
    NPlsNumPyReference,
    O2PlsNumPyReference,
    PlsCoxSurvivalReference,
    PlsLdaMassReference,
    PlsLogisticScipyReference,
    PlsQdaMassReference,
    PlsrRReference,
    RidgePlsSklearnReference,
    RosaNumPyReference,
    SparsePlsDaPythonReference,
    SparseSimplsPythonReference,
    SparseSimplsRReference,
    WeightedPlsSklearnReference,
    _BoostingPlsRReference,
    _CpplsRReference,
    _DiPlsLibReference,
    _EcrLibPlsReference,
    _GroupSparseSgplsReference,
    _KernelPlsKernlabReference,
    _OplsRoplsReference,
    _PdsBaseReference,
    _PlsRglmReference,
    _resolve_octave,
    _RobustPlsChemometricsReference,
)

ARTIFACT = "registry-heldout-evidence-v1.json"
PROFILE = "direct-c-abi-registry-heldout-v1"
R_PINS = {
    "pls": "2.8-5",
    "mass": "7.3-60.0.1",
    "kernlab": "0.9-33",
    "ropls": "1.34.0",
    "spls": "2.3-2",
    "mixomics": "6.26.0",
    "multiblock": "0.8.10",
    "chemometrics": "1.4.4",
    "sgpls": "1.8.1",
}
# Campaign budget of the extended model parity scenarios, elementwise:
# |native - reference| <= BUDGET_ATOL + BUDGET_RTOL * |reference|.
BUDGET_RTOL = 1e-10
BUDGET_ATOL = 1e-12
EXTENDED_R_PINS = {
    "spls": "2.3-2",
    "plsrglm": "1.7.0",
    "survival": "3.8-3",
    "quadprog": "1.5-8",
    "base": "4.3.3",
}
PROFILE_IDS = {
    "models.regularized.ridge": "linear_witness_v1",
    "models.pls.pls_fit_simple": "scaled_pls1_held_out_v1",
}


def source_hashes() -> dict:
    return {
        path.relative_to(REPO).as_posix(): digest(path.read_bytes())
        for path in (
            Path(__file__).resolve(),
            SOURCE,
            Path(registry.__file__).resolve(),
        )
    }


@dataclass(frozen=True)
class Case:
    method: str
    scenario: str
    seed: int
    params: dict
    train: np.ndarray
    evaluate: np.ndarray
    target: np.ndarray | None
    reference: Callable[[], np.ndarray]
    reference_name: str
    package: str
    tolerance: float
    role: str = "predict"
    labels: np.ndarray | None = None
    elementwise: bool = False
    sample_weights: np.ndarray | None = None
    target_domain: np.ndarray | None = None
    feature_groups: np.ndarray | None = None
    block_sizes: np.ndarray | None = None
    # Absolute tolerance of an elementwise comparison; None uses `tolerance`.
    atol: float | None = None
    compare_coefficients: bool = False


def linear_cases():
    """Reproduce the two existing tall/wide catalog regression witnesses."""
    for rows, features in [(24, 6), (8, 24)]:
        seed = 2027
        rng = np.random.default_rng(seed)
        x = rng.normal(size=(rows, features)) + 2.0
        y = (5 + x[:, 1] - x[:, 2] + rng.normal(size=rows)).reshape(-1, 1)
        query = rng.normal(size=(5, features))

        def ridge(x=x, y=y, query=query):
            return Ridge(alpha=0.75, solver="svd").fit(x, y).predict(query)

        yield Case(
            "models.regularized.ridge",
            f"linear_witness_v1/{rows}x{features}",
            seed,
            {"alpha": 0.75, "scale_x": False},
            x,
            query,
            y,
            ridge,
            "sklearn.linear_model.Ridge(solver=svd)",
            "scikit-learn",
            2e-10,
            elementwise=True,
        )

    for seed, rows, features, components in [(2381, 63, 12, 1), (1042, 42, 57, 4)]:
        rng = np.random.default_rng(seed)
        scales = geometric_scales("pls-fit-simple", features)
        offset = np.linspace(-12, 19, features)
        x = rng.standard_t(7, (rows, features)) * scales + offset
        query = rng.standard_t(7, (17, features)) * scales + offset
        y = (17 + x[:, 2] - 3 * x[:, 4] + rng.normal(size=rows)).reshape(-1, 1)

        def simple(x=x, y=y, query=query, components=components):
            return (
                PLSRegression(n_components=components, scale=True)
                .fit(x, y)
                .predict(query)
            )

        yield Case(
            "models.pls.pls_fit_simple",
            f"scaled_pls1_held_out_v1/{rows}x{features}",
            seed,
            {"n_components": components},
            x,
            query,
            y,
            simple,
            "sklearn.cross_decomposition.PLSRegression(scale=True)",
            "scikit-learn",
            2e-10,
            elementwise=True,
        )


def latent_regression_cases():
    """Evaluate scalar-response latent regressors on independently drawn queries."""
    for seed, rows, features in [(7001, 75, 12), (7007, 45, 28)]:
        rng = np.random.default_rng(seed)
        x = rng.normal(size=(rows, features))
        query = rng.normal(size=(19, features))
        y = (np.sin(x[:, 0]) + x[:, 1] - 0.7 * x[:, 2] + 0.2 * rng.normal(size=rows))[
            :, None
        ]
        definitions = [
            (
                "models.local.lw_pls",
                {"n_neighbors": 9},
                LwPlsSklearnReference,
                {"n_neighbors": 9},
                "query-local weighted sklearn PLSRegression",
                "scikit-learn",
                1e-8,
            ),
            (
                "models.specialized.gpr_pls",
                {"length_scale": 0.5, "noise_level": 0.02},
                GprPlsSklearnReference,
                {"length_scale": 0.5, "noise_level": 0.02},
                "sklearn PLSRegression + GaussianProcessRegressor",
                "scikit-learn",
                1e-8,
            ),
            (
                "models.pls.cppls",
                {"gamma": 0.5},
                _CpplsRReference,
                {},
                "pls::cppls(lower=upper=0.5)",
                "pls",
                1e-8,
            ),
            (
                "models.pls.kernel",
                {"kernel": "rbf", "gamma": 0.06},
                _KernelPlsKernlabReference,
                {"kernel_type": 1, "gamma": 0.06, "coef0": 0.0, "degree": 3},
                "kernlab::kernelMatrix + pls::plsr",
                "kernlab+pls",
                1e-8,
            ),
            (
                "models.regularized.continuum_regression",
                {"tau": 0.35},
                ContinuumPyReference,
                {"tau": 0.35},
                "Stone and Brooks continuum regression (NumPy SVD)",
                "numpy",
                1e-6,
            ),
            (
                "models.regularized.ridge_pls",
                {"ridge_lambda": 0.1, "scale_x": False, "scale_y": False},
                RidgePlsSklearnReference,
                {"ridge_lambda": 0.1},
                "ridge-augmented sklearn PLSRegression",
                "scikit-learn",
                1e-8,
            ),
            (
                "models.ensembles.bagging_pls",
                {"n_estimators": 9, "seed": 813},
                MatchedEnsemblePlsRReference,
                {"n_estimators": 9, "seed": 813},
                "pls::simpls.fit on matched row draws",
                "pls",
                1e-6,
            ),
            (
                "models.ensembles.random_subspace_pls",
                {"n_estimators": 9, "seed": 813, "features_per_subspace": 6},
                MatchedEnsemblePlsRReference,
                {"n_estimators": 9, "seed": 813, "features_per_subspace": 6},
                "pls::simpls.fit on matched feature draws",
                "pls",
                1e-6,
            ),
            (
                "models.ensembles.boosting_pls",
                {"n_estimators": 9, "learning_rate": 0.15},
                _BoostingPlsRReference,
                {"n_estimators": 9, "learning_rate": 0.15},
                "pls::simpls.fit on centered residuals",
                "pls",
                1e-10,
            ),
        ]
        for (
            method,
            params,
            adapter,
            ref_params,
            symbol,
            package,
            tolerance,
        ) in definitions:
            params = {"n_components": 2, **params}

            def reference(
                adapter=adapter, ref_params=ref_params, x=x, y=y, query=query
            ):
                model = adapter(n_components=2, **ref_params)
                model.fit(x, y)
                return model.predict(query)

            yield Case(
                method,
                f"latent_pls1_held_out_v1/{rows}x{features}",
                seed,
                params,
                x,
                query,
                y,
                reference,
                symbol,
                package,
                tolerance,
            )

        def opls(x=x, y=y, query=query):
            model = _OplsRoplsReference(n_components=1, n_orthogonal=1)
            model.fit(x, y)
            return model.predict(query)

        yield Case(
            "models.pls.opls",
            f"latent_pls1_held_out_v1/{rows}x{features}",
            seed,
            {"n_components": 2, "scale_x": False, "scale_y": False},
            x,
            query,
            y,
            opls,
            "ropls::opls(predI=1, orthoI=1, scaleC=center)",
            "ropls",
            1e-8,
        )

        def recursive(x=x, y=y, query=query):
            return (
                PLSRegression(n_components=2, scale=True)
                .fit(x[-25:], y[-25:])
                .predict(query)
            )

        yield Case(
            "models.specialized.recursive",
            f"final_window_heldout_v1/{rows}x{features}",
            seed,
            {"n_components": 2, "window_size": 25},
            x,
            query,
            y,
            recursive,
            "sklearn PLSRegression(scale=True) on the last 25 calibration rows",
            "scikit-learn",
            1e-8,
        )

        # Paired rows with equal partner weights: the weighted means of the
        # square-root-weighted design are zero, so the unweighted and weighted
        # centring coincide (`extended_parity_cases` covers unequal weights).
        weights = rng.uniform(0.1, 2.0, rows)
        weighted_x = np.concatenate((x, -x)) + 0.7
        weighted_y = np.concatenate((y, -y)) + 1.2
        weights = np.tile(weights, 2)

        def weighted(x=weighted_x, y=weighted_y, weights=weights, query=query):
            model = WeightedPlsSklearnReference(2)
            model.fit(x, y, sample_weights=weights)
            return model.predict(query)

        yield Case(
            "models.regularized.weighted_pls",
            f"paired_weighted_pls1_holdout_v1/{rows * 2}x{features}",
            seed,
            {"n_components": 2, "scale_x": False, "scale_y": False},
            weighted_x,
            query,
            weighted_y,
            weighted,
            "square-root weighted sklearn PLSRegression",
            "scikit-learn",
            1e-8,
            sample_weights=weights,
        )


def classification_cases():
    """Evaluate centered one-hot SIMPLS classifiers across two class balances."""
    for seed, counts, components in [(1735, (25, 34, 41), 2), (1799, (50, 25, 13), 1)]:
        rng = np.random.default_rng(seed)
        n_classes = len(counts)
        labels = np.repeat(np.arange(len(counts), dtype=np.int64), counts)
        centers = rng.normal(scale=0.4, size=(len(counts), 10))
        x = rng.normal(size=(len(labels), 10)) + centers[labels]
        query = rng.normal(size=(23, x.shape[1]))
        names = [
            (
                "pls_lda",
                PlsLdaMassReference,
                "pls::simpls.fit + MASS::lda",
                "pls+MASS",
                1e-8,
                "decision_function",
            ),
            (
                "pls_qda",
                PlsQdaMassReference,
                "pls::simpls.fit + MASS::qda",
                "pls+MASS",
                1e-6,
                "predict_proba",
            ),
            (
                "pls_logistic",
                PlsLogisticScipyReference,
                "SIMPLS + scipy.optimize.root",
                "scipy",
                1e-8,
                "decision_function",
            ),
        ]
        for method, adapter, symbol, package, tolerance, role in names:

            def reference(
                adapter=adapter,
                x=x,
                query=query,
                labels=labels,
                components=components,
                n_classes=n_classes,
            ):
                model = adapter(components, n_classes)
                model.fit(x, np.eye(n_classes)[labels], y_labels=labels)
                return model.predict(query)

            yield Case(
                f"models.classification.{method}",
                f"multiclass_holdout_v1/{seed}",
                seed,
                {"n_components": components},
                x,
                query,
                None,
                reference,
                symbol,
                package,
                tolerance,
                role,
                labels,
            )


def transfer_and_specialized_cases():
    """Generate the paired transfer and matched held-out latent model profiles."""
    for seed, n, p, mode_j in [(2418, 63, 12, 4), (2451, 44, 28, 7)]:
        rng = np.random.default_rng(seed)
        x = rng.normal(size=(n, p)) + 0.4
        query = rng.normal(size=(17, p)) + 0.7
        paired = x * np.linspace(0.7, 1.4, p) + 0.2 * np.roll(x, 1, axis=1)
        shifted = paired + np.linspace(-0.2, 0.3, p)
        y = (np.sin(x[:, 0]) + 0.7 * x[:, 1] + 0.4 * rng.normal(size=n))[:, None]
        for short, target, half_width in (("ds", shifted, None), ("pds", paired, 2)):

            def standardize(x=x, query=query, target=target, half_width=half_width):
                oracle = _PdsBaseReference(half_width)
                oracle.fit(x, None, X_target=target)
                return oracle.predict(query)

            params = {} if half_width is None else {"window_half_width": half_width}
            yield Case(
                f"models.transfer.{short}",
                f"paired_ridge_holdout_v1/{n}x{p}",
                seed,
                params,
                x,
                query,
                None,
                standardize,
                "base R regularized QR",
                "r_base",
                1e-8,
                role="transform",
                target_domain=target,
            )

        domain_source = rng.normal(size=(n - 7, p)) + 0.4
        domain = (
            domain_source * np.linspace(0.7, 1.4, p)
            + 0.2 * np.roll(domain_source, 1, axis=1)
            + np.linspace(-0.2, 0.3, p)
        )
        domain_query = query + np.linspace(-0.2, 0.3, p)

        def di_pls(x=x, y=y, domain=domain, query=domain_query):
            oracle = _DiPlsLibReference(2, 0.3)
            oracle.fit(x, y, X_target=domain)
            return oracle.predict(query)

        yield Case(
            "models.transfer.di_pls",
            f"unpaired_target_domain_holdout_v1/{n}x{p}",
            seed,
            {"n_components": 2, "di_lambda": 0.3},
            x,
            domain_query,
            y,
            di_pls,
            "diPLSlib.models.DIPLS(rescale=Target)",
            "diplslib",
            1e-6,
            target_domain=domain,
        )

        labels = np.tile(np.arange(3, dtype=np.int64), n // 3 + 1)[:n]
        discriminants = x + np.eye(3, p)[labels] * 0.9

        def sparse_da(x=discriminants, query=query, labels=labels):
            oracle = SparsePlsDaPythonReference(2, 0.25, 3)
            oracle.fit(x, None, y_labels=labels)
            return np.argmax(oracle.predict(query), axis=1).reshape(-1, 1)

        yield Case(
            "models.sparse.sparse_pls_da",
            f"sparse_argmax_holdout_v1/{n}x{p}",
            seed,
            {"n_components": 2, "sparsity_lambda": 0.25},
            discriminants,
            query,
            None,
            sparse_da,
            "NumPy Chun–Keles sparse SIMPLS and class argmax",
            "numpy_splsda",
            0.0,
            role="predict_labels",
            labels=labels,
            elementwise=True,
        )

        paired_response = np.column_stack((y, x[:, :4] + rng.normal(size=(n, 4)) * 0.7))
        o2_params = {"n_predictive": 2, "n_x_orthogonal": 1, "n_y_orthogonal": 1}

        def o2pls(x=x, y=paired_response, query=query, params=o2_params):
            oracle = O2PlsNumPyReference(**params)
            oracle.fit(x, y)
            return oracle.predict(query)

        yield Case(
            "models.multiblock.o2pls",
            f"joint_svd_holdout_v1/{n}x{p}",
            seed,
            o2_params,
            x,
            query,
            paired_response,
            o2pls,
            "NumPy full-basis joint SVD",
            "numpy_o2pls",
            1e-10,
        )

        def sparse(x=x, y=y, query=query):
            oracle = SparseSimplsRReference(2, 0.25)
            oracle.fit(x, y)
            return oracle.predict(query)

        yield Case(
            "models.sparse.sparse_simpls",
            f"sparse_simpls_holdout_v1/{n}x{p}",
            seed,
            {"n_components": 2, "sparsity_lambda": 0.25},
            x,
            query,
            y,
            sparse,
            "spls::spls with SIMPLS",
            "spls",
            1e-8,
        )

        def ecr(x=x, y=y, query=query):
            oracle = _EcrLibPlsReference(2, 0.6)
            oracle.fit(x, y)
            return oracle.predict(query)

        yield Case(
            "models.specialized.ecr",
            f"elastic_component_holdout_v1/{n}x{p}",
            seed,
            {"n_components": 2, "alpha": 0.6},
            x,
            query,
            y,
            ecr,
            "Octave libPLS ecr(center)",
            "libpls",
            1e-8,
        )

        def npls(x=x, y=y, query=query, mode_j=mode_j, mode_k=p // mode_j):
            oracle = NPlsNumPyReference(2, mode_j, mode_k)
            oracle.fit(x, y)
            return oracle.predict(query)

        yield Case(
            "models.specialized.tensor_pls",
            f"supervised_tensor_holdout_v1/{n}x{p}",
            seed,
            {"n_components": 2, "mode_j": mode_j, "mode_k": p // mode_j},
            x,
            query,
            y,
            npls,
            "NumPy supervised rank-one SVD and residual deflation",
            "numpy_tensor",
            1e-6,
        )

        groups = np.arange(p, dtype=np.int64) // (p // 4)

        def group_sparse(x=x, y=y, query=query, groups=groups):
            oracle = _GroupSparseSgplsReference(2, keep_groups=2)
            oracle.fit(x, y, group_assignment=groups)
            return oracle.predict(query)

        yield Case(
            "models.sparse.group_sparse_pls",
            f"group_pls_holdout_v1/{n}x{p}",
            seed,
            {"n_components": 2, "keep_groups": [2]},
            x,
            query,
            y,
            group_sparse,
            "sgPLS::gPLS and predict.gPLS",
            "sgPLS",
            1e-8,
            feature_groups=groups,
        )

        def rosa(x=x, y=y, query=query):
            oracle = RosaNumPyReference(3, 2)
            oracle.fit(x, y)
            return oracle.predict(query)

        widths = np.array([p // 3, p // 3, p - 2 * (p // 3)], dtype=np.int64)
        yield Case(
            "models.multiblock.rosa",
            f"canonical_rosa_holdout_v1/{n}x{p}",
            seed,
            {"n_components": 2},
            x,
            query,
            y,
            rosa,
            "canonical ROSA in NumPy",
            "numpy_rosa",
            1e-6,
            block_sizes=widths,
        )

        for family in ("gaussian", "poisson"):
            response = (
                y
                if family == "gaussian"
                else rng.poisson(np.exp(0.6 + 0.25 * y)).astype(float)
            )

            def glm(x=x, y=response, query=query, poisson=family == "poisson"):
                oracle = _PlsRglmReference(2, poisson)
                oracle.fit(x, y)
                return oracle.predict(query)

            yield Case(
                "models.heads.pls_glm",
                f"{family}_glm_holdout_v1/{n}x{p}",
                seed,
                {"n_components": 2, "family": family},
                x,
                query,
                response,
                glm,
                "plsRglm::plsRglm response prediction",
                "plsrglm",
                1e-6,
            )

        times = rng.exponential(scale=np.exp(-0.25 * y.ravel())) + 0.1
        events = (rng.random(n) < 0.72).astype(np.int64)
        survival_target = np.column_stack((times, events))

        def cox(x=x, query=query, target=survival_target, times=times, events=events):
            oracle = PlsCoxSurvivalReference(2)
            oracle.fit(x, target, sample_weights=times, y_labels=events)
            return oracle.predict(query)

        yield Case(
            "models.heads.pls_cox",
            f"breslow_linear_risk_holdout_v1/{n}x{p}",
            seed,
            {"n_components": 2},
            x,
            query,
            survival_target,
            cox,
            "R survival::coxph Breslow on orthogonal PLS scores",
            "pls_survival",
            1e-6,
        )


def extended_parity_cases():
    """Discriminating model fixtures at the campaign budget.

    Each scenario separates a declared estimator from a near variant that the
    usual fixtures cannot tell apart: non-mirrored unequal weights, declared
    centring/scaling flags, missing values, several responses, response
    order and the ridge-augmented design.
    """
    budget = {"tolerance": BUDGET_RTOL, "atol": BUDGET_ATOL, "elementwise": True}

    def latent(seed, rows, queries, features, targets):
        rng = np.random.default_rng(seed)
        scores = rng.normal(size=(rows + queries, 3))
        x = scores @ rng.normal(size=(3, features)) + 0.3 * rng.normal(
            size=(rows + queries, features)
        )
        y = scores @ rng.normal(size=(3, targets)) + 0.1 * rng.normal(
            size=(rows + queries, targets)
        )
        return rng, x[:rows] + 2.0, x[rows:] + 2.0, y[:rows] + 1.0

    def weighted_moments(x, weights):
        mean = weights @ x / weights.sum()
        spread = np.sqrt(weights @ (x - mean) ** 2 / weights.sum())
        return mean, spread

    # Weighted PLS on non-mirrored rows with unequal weights: weighted
    # centring and sqrt(w) row scaling, no unweighted re-centring.
    rng, x, query, y = latent(8101, 40, 11, 12, 1)
    weights = rng.uniform(0.1, 3.0, len(x))

    def weighted(x=x, y=y, weights=weights, query=query):
        model = WeightedPlsSklearnReference(2)
        model.fit(x, y, sample_weights=weights)
        return model.predict(query)

    yield Case(
        "models.regularized.weighted_pls",
        "unequal_weights_unmirrored_v1/40x12",
        8101,
        {"n_components": 2, "scale_x": False, "scale_y": False},
        x, query, y, weighted,
        "weighted-centred sqrt(w) sklearn PLSRegression without re-centring",
        "scikit-learn",
        sample_weights=weights,
        **budget,
    )

    rng, x, query, y = latent(8102, 45, 9, 14, 3)
    weights = rng.uniform(0.1, 3.0, len(x))

    def weighted_pls2(x=x, y=y, weights=weights, query=query):
        x_mean, _ = weighted_moments(x, weights)
        y_mean, _ = weighted_moments(y, weights)
        root = np.sqrt(weights)[:, None]
        oracle = PlsrRReference(3, "kernelpls", center=False)
        oracle.fit((x - x_mean) * root, (y - y_mean) * root)
        return y_mean + oracle.predict(query - x_mean)

    yield Case(
        "models.regularized.weighted_pls",
        "unequal_weights_three_responses_v1/45x14",
        8102,
        {"n_components": 3, "scale_x": False, "scale_y": False},
        x, query, y, weighted_pls2,
        "pls::plsr(kernelpls, center=FALSE) on the weighted design",
        "pls",
        sample_weights=weights,
        **budget,
    )

    # Declared centring and scaling flags.
    rng, x, query, y = latent(8111, 50, 10, 10, 1)
    x = x * np.geomspace(1e-2, 1e2, x.shape[1])
    query = query * np.geomspace(1e-2, 1e2, x.shape[1])

    def ridge_scaled(x=x, y=y, query=query):
        x_mean, x_scale = x.mean(axis=0), x.std(axis=0, ddof=1)
        y_mean, y_scale = y.mean(axis=0), y.std(axis=0, ddof=1)
        model = RidgePlsSklearnReference(n_components=2, ridge_lambda=0.45)
        model.fit((x - x_mean) / x_scale, (y - y_mean) / y_scale)
        return y_mean + y_scale * model.predict((query - x_mean) / x_scale)

    yield Case(
        "models.regularized.ridge_pls",
        "standardized_flags_v1/50x10",
        8111,
        {"n_components": 2, "ridge_lambda": 0.45, "scale_x": True, "scale_y": True},
        x, query, y, ridge_scaled,
        "ridge-augmented sklearn PLSRegression on standardised X and y",
        "scikit-learn",
        **budget,
    )

    def ridge_uncentred(x=x, y=y, query=query, penalty=0.45):
        augmented = np.vstack((x, np.sqrt(penalty) * np.eye(x.shape[1])))
        response = np.vstack((y, np.zeros((x.shape[1], y.shape[1]))))
        oracle = PlsrRReference(2, "simpls", center=False)
        oracle.fit(augmented, response)
        return oracle.predict(query)

    yield Case(
        "models.regularized.ridge_pls",
        "uncentred_flags_v1/50x10",
        8111,
        {
            "n_components": 2,
            "ridge_lambda": 0.45,
            "center_x": False,
            "center_y": False,
            "scale_x": False,
            "scale_y": False,
        },
        x, query, y, ridge_uncentred,
        "pls::plsr(simpls, center=FALSE) on the augmented raw design",
        "pls",
        **budget,
    )

    weights = rng.uniform(0.1, 3.0, len(x))

    def weighted_scaled(x=x, y=y, weights=weights, query=query):
        _, x_scale = weighted_moments(x, weights)
        model = WeightedPlsSklearnReference(2)
        model.fit(x / x_scale, y, sample_weights=weights)
        return model.predict(query / x_scale)

    yield Case(
        "models.regularized.weighted_pls",
        "weighted_standardized_x_v1/50x10",
        8111,
        {"n_components": 2, "scale_x": True, "scale_y": False},
        x, query, y, weighted_scaled,
        "sqrt(w) sklearn PLSRegression on weighted-standardised X",
        "scikit-learn",
        sample_weights=weights,
        **budget,
    )

    prm_defaults = {"n_components": 2, "huber_k": 4.0, "max_irls_iter": 30}
    for scenario, flags, description in (
        ("default_flags_v1", {}, " using its default preprocessing"),
        ("mad_scaled_x_v1", {"scale_x": True}, " after scaling X by training R mad()"),
        (
            "mad_scaled_x_y_v1",
            {"scale_x": True, "scale_y": True},
            " after scaling X and y by training R mad()",
        ),
    ):

        def prm(x=x, y=y, query=query, flags=flags):
            oracle = _RobustPlsChemometricsReference(2, include_coefficients=True, **flags)
            oracle.fit(x, y)
            return oracle.predict(query)

        yield Case(
            "models.regularized.robust_pls",
            f"{scenario}/50x10",
            8111,
            {**prm_defaults, **flags},
            x, query, y, prm,
            'chemometrics::prm(opt="median")' + description,
            "chemometrics",
            compare_coefficients=True,
            **budget,
        )

    # Missing values: NIPALS skips missing X cells; rows with a missing
    # response are not targets.
    for scenario, seed, missing_y in (
        ("missing_x_v1/60x12", 8201, 0.0),
        ("missing_x_and_y_v1/60x12", 8202, 0.08),
    ):
        rng, x, query, y = latent(seed, 60, 12, 12, 1)
        x = np.where(rng.random(x.shape) < 0.1, np.nan, x)
        if missing_y:
            y = np.where(rng.random(y.shape) < missing_y, np.nan, y)

        def mixomics(x=x, y=y, query=query):
            oracle = MissingAwareNipalsMixOmicsReference(2)
            oracle.fit(x, y)
            return oracle.predict(query)

        yield Case(
            "models.specialized.missing_aware_nipals",
            scenario,
            seed,
            {"n_components": 2},
            x, query, y, mixomics,
            "mixOmics::pls NIPALS with missing X, complete-case responses",
            "mixOmics",
            **budget,
        )

    # Several responses: every PLS regression solver against the exact
    # NIPALS PLS2 (kernelpls) or SIMPLS fit.
    _, x, query, y = latent(8301, 60, 12, 30, 3)
    for solver in (
        "nipals",
        "simpls",
        "orthogonal_scores",
        "kernel_algorithm",
        "wide_kernel",
        "svd",
        "power",
        "randomized_svd",
    ):
        method = "simpls" if solver == "simpls" else "kernelpls"

        def plsr(x=x, y=y, query=query, method=method):
            oracle = PlsrRReference(3, method)
            oracle.fit(x, y)
            return oracle.predict(query)

        yield Case(
            "models.pls.pls_regression",
            f"three_responses_{solver}_v1/60x30",
            8301,
            {"n_components": 3, "solver": solver, "scale_x": False, "scale_y": False},
            x, query, y, plsr,
            f"pls::plsr(method={method}, scale=FALSE)",
            "pls",
            **budget,
        )

    # Kernel PLS with several responses is SIMPLS on the centred Gram matrix.
    _, x, query, y = latent(8302, 50, 10, 8, 3)

    def kernel(x=x, y=y, query=query):
        oracle = _KernelPlsKernlabReference(3, 1, 0.05, 0.0, 3)
        oracle.fit(x, y)
        return oracle.predict(query)

    yield Case(
        "models.pls.kernel",
        "rbf_three_responses_v1/50x8",
        8302,
        {"n_components": 3, "kernel": "rbf", "gamma": 0.05},
        x, query, y, kernel,
        "kernlab::kernelMatrix + pls::plsr(method=simpls) on the centred Gram matrix",
        "kernlab+pls",
        **budget,
    )

    # Ridge PLS: PLS on the augmented design without re-centring it.
    _, x, query, y = latent(8401, 40, 10, 12, 2)
    for targets in (1, 2):
        response = y[:, :targets]
        method = "simpls" if targets == 1 else "kernelpls"

        def ridge(x=x, y=response, query=query, method=method, penalty=0.6):
            x_mean, y_mean = x.mean(axis=0), y.mean(axis=0)
            augmented = np.vstack((x - x_mean, np.sqrt(penalty) * np.eye(x.shape[1])))
            zeros = np.zeros((x.shape[1], y.shape[1]))
            oracle = PlsrRReference(2, method, center=False)
            oracle.fit(augmented, np.vstack((y - y_mean, zeros)))
            return y_mean + oracle.predict(query - x_mean)

        yield Case(
            "models.regularized.ridge_pls",
            f"augmented_uncentred_q{targets}_v1/40x12",
            8401,
            {"n_components": 2, "ridge_lambda": 0.6, "scale_x": False, "scale_y": False},
            x, query, response, ridge,
            f"pls::plsr({method}, center=FALSE) on the centred augmented design",
            "pls",
            **budget,
        )

    # MB-PLS: Westerhuis MB-PLS as multiblock::mbpls, all responses, in
    # either response order.
    rng, x, query, y = latent(8501, 50, 10, 31, 2)
    x = x * np.repeat([1.0, 0.2, 3.0], [10, 10, 11])
    query = query * np.repeat([1.0, 0.2, 3.0], [10, 10, 11])
    blocks = np.array([10, 10, 11], dtype=np.int64)
    for method, standardized in (
        ("models.multiblock.mb_pls", False),
        ("models.multiblock.mb_pls_standardized_simpls", True),
    ):
        for order in ((0, 1), (1, 0)):
            response = y[:, list(order)]

            def mbpls(x=x, y=y, query=query, order=order, standardized=standardized):
                oracle = MbPlsMultiblockRReference(2, 3, standardized=standardized)
                oracle.fit(x, y)
                return oracle.predict(query)[:, list(order)]

            yield Case(
                method,
                f"responses_{order[0]}{order[1]}_v1/50x31",
                8501,
                {"n_components": 2},
                x, query, response, mbpls,
                "multiblock::mbpls(blockScale=sqrtnvar)"
                + (" scale=TRUE, method=simpls" if standardized else " defaults"),
                "multiblock",
                block_sizes=blocks,
                **budget,
            )

    # Sparse PLS-DA decision scores: stock spls::spls on dummy-coded classes.
    rng, x, query, _ = latent(8601, 60, 12, 15, 1)
    labels = np.tile(np.arange(3, dtype=np.int64), 20)
    x = x + np.eye(3, x.shape[1])[labels] * 0.9
    dummy = np.eye(3)[labels]
    for eta, components in ((0.25, 2), (0.5, 3)):

        def spls_r(x=x, dummy=dummy, query=query, eta=eta, components=components):
            oracle = SparseSimplsRReference(components, eta)
            oracle.fit(x, dummy)
            return oracle.predict(query)

        def spls_numpy(x=x, dummy=dummy, query=query, eta=eta, components=components):
            oracle = SparseSimplsPythonReference(components, eta, inner="simpls")
            oracle.fit(x, dummy)
            return oracle.predict(query)

        for scenario, reference, name, package in (
            ("stock_spls", spls_r, "spls::spls(K, eta) on dummy-coded classes", "spls"),
            (
                "numpy_spls",
                spls_numpy,
                "NumPy Chun–Keles sparse PLS (SIMPLS inner) on dummy-coded classes",
                "numpy_splsda",
            ),
        ):
            yield Case(
                "models.sparse.sparse_pls_da",
                f"{scenario}_decision_eta{eta}_k{components}_v1/60x15",
                8601,
                {"n_components": components, "sparsity_lambda": eta},
                x, query, None, reference, name, package,
                role="decision_function",
                labels=labels,
                **budget,
            )


def cases(extended_models: bool = False):
    yield from linear_cases()
    yield from latent_regression_cases()
    yield from classification_cases()
    yield from extended_parity_cases()
    if extended_models:
        yield from transfer_and_specialized_cases()


def case_inputs(case: Case) -> dict:
    inputs = {"x_train": case.train, "x_eval": case.evaluate}
    if case.target is not None:
        inputs["y_train"] = case.target
    if case.labels is not None:
        inputs["labels_train"] = case.labels
    if case.sample_weights is not None:
        inputs["sample_weights_train"] = case.sample_weights
    for name in ("target_domain", "feature_groups", "block_sizes"):
        values = getattr(case, name)
        if values is not None:
            inputs[name] = values
    return inputs


def case_id(case: Case) -> str:
    return f"{case.method}/{case.scenario}"


def case_atol(case: Case) -> float:
    return case.tolerance if case.atol is None else case.atol


def comparison(case: Case) -> dict:
    rule = {"metric": "rmse_rel", "tolerance": case.tolerance}
    if case.elementwise:
        rule = {
            "metric": "elementwise_allclose",
            "rtol": case.tolerance,
            "atol": case_atol(case),
        }
    return {"left": "native_c_abi", "right": "reference", **rule}


def coefficient_budget_ratio(case: Case, actual: np.ndarray, expected: np.ndarray) -> float:
    shape = (case.train.shape[1], case.target.shape[1])
    if any(
        values.shape != shape or not np.isfinite(values).all()
        for values in (actual, expected)
    ):
        return float("inf")
    budget = case_atol(case) + case.tolerance * np.abs(expected)
    return float(np.max(np.abs(actual - expected) / budget))


def native_symbols(case: Case) -> list[str]:
    symbols = ["n4m_estimator_fit", f"n4m_estimator_{case.role}"]
    if case.compare_coefficients:
        symbols.extend(["n4m_estimator_fit_result", "n4m_method_result_get_double_matrix"])
    return symbols


def run_case(
    case: Case,
    probe: Path,
    library: Path,
    revision: str,
    version: str,
    versions: dict,
    out: Path,
    library_sha256: str,
) -> dict:
    inputs = case_inputs(case)
    cell = {
        "method": case.method,
        "operation": f"fit_{case.role}",
        "source_kind": "independent_reference",
        "canonical_reference": "reference",
        "profile_id": PROFILE_IDS.get(case.method),
        "scenario": {
            "id": case_id(case),
            "seed": case.seed,
            "generator": "numpy PCG64",
            "fit_scope": "training rows only",
            "evaluation_scope": "independent held-out rows",
            "parameters": case.params,
            "inputs": {
                name: store_array(out, values) for name, values in inputs.items()
            },
        },
        "operands": {
            "native_c_abi": {
                "language": "C++",
                "kind": "standalone_c_abi",
                "library_revision": revision,
                "library_sha256": library_sha256,
                "symbols": native_symbols(case),
            },
            "reference": {
                "kind": "external",
                **({"library": case.package} if case.package in versions[case.package] else {}),
                "implementation": case.reference_name,
                "versions": versions[case.package],
            },
        },
    }
    native = cell["operands"]["native_c_abi"]
    reference = cell["operands"]["reference"]
    def predict(query, target_domain=case.target_domain, *, include_coefficients=False):
        return probe_transform(
            probe,
            library,
            revision,
            version,
            case.method,
            case.params,
            case.train,
            query,
            case.target,
            None,
            False,
            threads=1,
            role="predict_with_coefficients" if include_coefficients else case.role,
            labels=case.labels,
            sample_weights=case.sample_weights,
            target_domain=target_domain,
            feature_groups=case.feature_groups,
            block_sizes=case.block_sizes,
        )

    try:
        actual, elapsed = predict(
            case.evaluate, include_coefficients=case.compare_coefficients
        )
        if case.compare_coefficients:
            actual, actual_coef = np.split(actual, [len(case.evaluate)])
            native["coefficients"] = store_array(out, actual_coef)
        native.update(
            status="measured", output=store_array(out, actual), fit_and_role_ms=elapsed
        )
    except (RuntimeError, subprocess.SubprocessError) as error:
        native.update(
            status="error", reason=getattr(error, "stderr", None) or str(error)
        )

    try:
        with threadpool_limits(limits=1):
            expected = case.reference()
        if case.compare_coefficients:
            expected, expected_coef = np.split(expected, [len(case.evaluate)])
            reference["coefficients"] = store_array(out, expected_coef)
        reference.update(status="measured", output=store_array(out, expected))
    except (RuntimeError, ValueError, subprocess.SubprocessError) as error:
        reference.update(status="error", reason=str(error))

    if any(operand["status"] != "measured" for operand in (native, reference)):
        return {**cell, "status": "error"}
    if (
        actual.shape != expected.shape
        or not np.isfinite(actual).all()
        or not np.isfinite(expected).all()
    ):
        return {
            **cell,
            "status": "fail",
            "reason": "inconsistent output shape or nonfinite values",
        }

    metrics = reference_parity(actual, expected, case.tolerance)
    max_abs = float(np.max(np.abs(actual - expected)))
    passed = metrics.ok
    if case.elementwise:
        passed = bool(
            np.allclose(actual, expected, rtol=case.tolerance, atol=case_atol(case))
        )
    coefficients_ok = True
    if case.compare_coefficients:
        ratio = coefficient_budget_ratio(case, actual_coef, expected_coef)
        coefficients_ok = ratio <= 1
        cell["coefficients"] = {
            "status": "pass" if coefficients_ok else "divergence",
            "worst_budget_ratio": ratio if np.isfinite(ratio) else None,
        }

    try:
        predict(case.evaluate[:, :-1])
        refusal = {"status": "fail", "reason": "wrong-width prediction succeeded"}
    except subprocess.CalledProcessError as error:
        detail = error.stderr.strip()
        correct = error.returncode == 1 and detail.startswith(
            f"n4m_estimator_{case.role} returned status 3:"
        )
        refusal = {
            "status": "pass" if correct else "fail",
            "reason": detail,
            "returncode": error.returncode,
            "expected_abi_status": "N4M_ERR_SHAPE_MISMATCH (3)",
            "query": store_array(out, case.evaluate[:, :-1]),
        }
    pairing_ok = True
    if case.role == "transform" and case.target_domain is not None:
        truncated_domain = case.target_domain[:-1]
        pairing = {"status": "fail", "reason": "unpaired calibration rows accepted"}
        try:
            predict(case.evaluate, truncated_domain)
        except subprocess.CalledProcessError as error:
            reason = error.stderr.strip()
            pairing = {
                "status": "pass"
                if error.returncode == 1
                and reason.startswith("n4m_estimator_fit returned status 3:")
                else "fail",
                "returncode": error.returncode,
                "reason": reason,
                "target_domain": store_array(out, truncated_domain),
            }
        cell["unequal_calibration_rows_refusal"] = pairing
        pairing_ok = pairing["status"] == "pass"
    return {
        **cell,
        "status": "pass"
        if passed and coefficients_ok and pairing_ok and refusal["status"] == "pass"
        else "fail",
        "metrics": {
            "rmse_abs": metrics.rmse_abs,
            "rmse_rel": metrics.rmse_rel,
            "max_abs": max_abs,
        },
        "comparisons": [
            {**comparison(case), "status": "pass" if passed else "divergence"}
        ],
        "wrong_width_refusal": refusal,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", required=True, type=Path)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--extended-models",
        action="store_true",
        help="include paired transfer and matched specialized models",
    )
    args = parser.parse_args()
    library = args.library.resolve()
    probe = find_probe(library)
    identity = subprocess.check_output(
        [probe, "--identity"], text=True, timeout=30
    ).splitlines()
    loaded, revision, version, *build = identity
    if library != Path(loaded).resolve() or revision != args.revision:
        parser.error(
            "The loaded library path or its embedded revision differs from the requested build"
        )

    git = ["git", "-C", str(REPO)]
    source_revision = subprocess.check_output(
        [*git, "rev-parse", "HEAD"], text=True, timeout=30
    ).strip()
    if source_revision != revision:
        parser.error("The checkout and native library revisions differ")
    source_dirty = bool(
        subprocess.check_output([*git, "status", "--porcelain"], timeout=30)
    )

    versions = {name: importlib.metadata.version(name) for name in REFERENCE_VERSIONS}
    if versions != REFERENCE_VERSIONS:
        parser.error(
            f"The Python reference environment differs from the lock: {versions}"
        )
    r_pins = {**R_PINS, **EXTENDED_R_PINS} if args.extended_models else R_PINS
    r_packages = {name: R_PACKAGE_VERSIONS.get(name) for name in r_pins}
    if r_packages != r_pins:
        parser.error(
            f"The R reference environment differs from the catalog pins: {r_packages}"
        )
    r_version = subprocess.check_output(
        [RSCRIPT, "--vanilla", "-e", "cat(as.character(getRversion()))"],
        text=True,
        env=R_ENV,
        timeout=30,
    )
    case_versions = {
        "scikit-learn": {**versions, "python": platform.python_version()},
        "scipy": {**versions, "python": platform.python_version()},
        "numpy": {
            "numpy": versions["numpy"],
            "adapter": "stone-brooks-1990-py 1.0",
            "python": platform.python_version(),
        },
        "pls": {"pls": r_packages["pls"], "R": r_version},
        "kernlab+pls": {
            "kernlab": r_packages["kernlab"],
            "pls": r_packages["pls"],
            "R": r_version,
        },
        "ropls": {"ropls": r_packages["ropls"], "R": r_version},
        "pls+MASS": {
            "pls": r_packages["pls"],
            "MASS": r_packages["mass"],
            "R": r_version,
        },
        "spls": {"spls": r_packages["spls"], "R": r_version},
        "mixOmics": {"mixOmics": r_packages["mixomics"], "R": r_version},
        "multiblock": {"multiblock": r_packages["multiblock"], "R": r_version},
        "chemometrics": {"chemometrics": r_packages["chemometrics"], "R": r_version},
        "sgPLS": {"sgPLS": r_packages["sgpls"], "R": r_version},
        "numpy_splsda": {
            "numpy": versions["numpy"],
            "adapter": "chun_keles_splsda 1.0",
        },
    }
    if args.extended_models:
        dipls_version = importlib.metadata.version("diPLSlib")
        octave, octave_env = _resolve_octave()
        if octave is None:
            parser.error("Octave is required for the extended ECR profile")
        octave_version = subprocess.check_output(
            [octave, "--quiet", "--eval", "disp(version)"],
            text=True,
            env=octave_env,
            timeout=30,
        ).strip()
        if dipls_version != "2.5.0" or octave_version != "10.3.0":
            parser.error("Expected diPLSlib 2.5.0 and Octave 10.3.0")
        case_versions.update(
            {
                "r_base": {"R": r_version},
                "diplslib": {"diPLSlib": dipls_version, **versions},
                "spls": {"spls": r_packages["spls"], "R": r_version},
                "libpls": {
                    "libPLS": "1.95",
                    "Octave": octave_version,
                    "ecr_sha256": digest(
                        (REPO / "bindings/octave/libPLS_1.95/ecr.m").read_bytes()
                    ),
                },
                "numpy_tensor": {"numpy": versions["numpy"]},
                "numpy_rosa": {"numpy": versions["numpy"]},
                "numpy_o2pls": {"numpy": versions["numpy"]},
                "numpy_splsda": {
                    "numpy": versions["numpy"],
                    "adapter": "chun_keles_splsda 1.0",
                },
                "plsrglm": {"plsRglm": r_packages["plsrglm"], "R": r_version},
                "pls_survival": {
                    "R": r_version,
                    **{key: r_packages[key] for key in ("pls", "survival", "quadprog")},
                },
            }
        )
    library_sha256 = digest(library.read_bytes())
    cells = [
        run_case(
            case,
            probe,
            library,
            revision,
            version,
            case_versions,
            args.out,
            library_sha256,
        )
        for case in cases(args.extended_models)
    ]
    report = {
        "schema_version": 1,
        "profile": PROFILE,
        "extended_models": args.extended_models,
        "release_sha": revision,
        "source_dirty": source_dirty,
        "source_sha256": source_hashes(),
        "native_build": {
            "platform": platform.platform(),
            "library": str(library),
            "library_sha256": library_sha256,
            "binary": str(probe),
            "binary_sha256": digest(probe.read_bytes()),
            "version": version,
            "build_info": "\n".join(build).strip(),
            "threads": 1,
        },
        "cells": cells,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / ARTIFACT
    path.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(path)
    return 0 if all(cell["status"] == "pass" for cell in cells) else 1


if __name__ == "__main__":
    raise SystemExit(main())
