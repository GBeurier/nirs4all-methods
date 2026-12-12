"""sklearn-compatible variable-selection wrappers.

Selectors are MethodResult-based on the C side: the C ABI returns a
scoring + selection report, not a re-fittable ``n4m_model_t``. Persistence
therefore uses plain NumPy state (mask + scores) rather than the raw N4MM
payload path used by Model-based regressors.

Hybrid contract for every class:
    * ``support_`` (bool[n_features_in_]) — sklearn SelectorMixin mask
    * ``selected_indices_`` (int64[n_selected]) — selection-order indices
    * ``scores_`` (float64[n_features_in_]) — per-feature score from the
      underlying selector (VIP, coef, RC, RMSE drop, etc.). May be empty
      for selectors that don't expose a per-feature score.

Each class hand-rolls its own ``fit(X, y)`` so the signature, docstring
and parameter semantics stay readable; common machinery lives in
:class:`_BasePls4allSelector`.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.feature_selection import SelectorMixin
from sklearn.utils.validation import check_is_fitted

from .. import _methods
from .._aom import ValidationPlan
from .._context import Context
from .._model import Model
from .._types import Algorithm, Deflation
from ._base import _check_X_y_p4a, _config_from_params, _resolve_solver


def _default_plan(n_samples: int, *, n_folds: int = 3, seed: int = 0) -> ValidationPlan:
    """Deterministic k-fold ValidationPlan with **contiguous** folds.

    Contiguous (non-shuffled) so the plan matches what the R + MATLAB
    binding-side helpers (`make_default_plan` in
    `bindings/r/pls4all/src/r_dispatch.c` and
    `bindings/matlab/mex/n4m_method_fit_mex.c`) produce. With identical
    folds + the same per-selector `seed` (used only by the algorithm's
    own RNG, not the plan), every selector returns bit-identical masks
    across every binding. The `seed` argument is accepted for API
    compatibility but no longer affects the plan composition.
    """
    plan = ValidationPlan()
    plan.n_samples = int(n_samples)
    fold_size = max(1, n_samples // n_folds)
    for f in range(n_folds):
        start = f * fold_size
        end = (f + 1) * fold_size if f < n_folds - 1 else n_samples
        test = list(range(start, end))
        train = list(range(0, start)) + list(range(end, n_samples))
        plan.add_fold(train, test)
    return plan


class _BasePls4allSelector(SelectorMixin, BaseEstimator):
    """Common machinery for every pls4all SelectorMixin wrapper.

    Subclasses override ``_run`` to call the tier-1 selector function
    and return a tuple ``(selected_indices, scores_or_None)``. The base
    handles validation, fitted state and the SelectorMixin contract.
    """

    # Subclass-tunable defaults — most selectors fit a PLS regression on
    # (X, y) under the hood and don't care about the solver / centering
    # knobs; expose them anyway so power users can tune.

    def _resolve_solver_(self):
        return _resolve_solver(getattr(self, "solver", "simpls"))

    def _make_config(self, *, store_scores: bool = False):
        return _config_from_params(
            n_components=int(getattr(self, "n_components", 2)),
            algorithm=Algorithm.PLS_REGRESSION,
            solver=self._resolve_solver_(),
            deflation=Deflation.REGRESSION,
            center_x=bool(getattr(self, "center_x", True)),
            scale_x=bool(getattr(self, "scale_x", False)),
            center_y=True,
            scale_y=False,
            tol=float(getattr(self, "tol", 1e-6)),
            max_iter=int(getattr(self, "max_iter", 500)),
            store_scores=store_scores,
        )

    # SelectorMixin hook.
    def _get_support_mask(self) -> np.ndarray:
        check_is_fitted(self)
        return self.support_

    def _commit_fit(
        self, *, indices: np.ndarray, scores: np.ndarray | None = None
    ) -> None:
        indices = np.asarray(indices, dtype=np.int64)
        mask = np.zeros(self.n_features_in_, dtype=bool)
        mask[indices] = True
        self.support_ = mask
        self.selected_indices_ = indices.copy()
        if scores is None:
            self.scores_ = np.empty(self.n_features_in_, dtype=np.float64)
        else:
            self.scores_ = np.asarray(scores, dtype=np.float64).ravel().copy()


# ----------------------------------------------------------------------
# Scoring-then-top-k selectors (variable_select_rank)
# ----------------------------------------------------------------------


class _RankerSelector(_BasePls4allSelector):
    """Common machinery for VIP / |coef| / SR top-k selectors."""

    _rank_method: int  # 0=VIP, 1=|coef|, 2=SR (see variable_selection.cpp)

    def fit(self, X: Any, y: Any):
        X_arr, y_arr, _ = _check_X_y_p4a(self, X, y)
        top_k = int(self.top_k)
        if top_k < 1 or top_k > self.n_features_in_:
            raise ValueError(
                f"top_k must be in [1, n_features_in_={self.n_features_in_}]; "
                f"got {self.top_k!r}"
            )
        ctx = Context()
        cfg = self._make_config(store_scores=True)
        try:
            model = Model.fit(ctx, cfg, X_arr, y_arr)
        finally:
            cfg.close()
        try:
            res = _methods.variable_select_rank(
                ctx, model, X_arr, method=self._rank_method, top_k=top_k
            )
            scores = res.matrix("scores").ravel()
            indices = np.asarray(res.vector_int64("selected_indices"), dtype=np.int64)
        finally:
            model.close()
        self._commit_fit(indices=indices, scores=scores)
        return self


class VIPSelector(_RankerSelector):
    """Variable Importance in Projection top-k selector (Favilla 2013).

    Parameters
    ----------
    top_k : int
        Number of features to keep.
    n_components, solver, center_x, scale_x, tol, max_iter
        Underlying PLS hyperparameters used for VIP scoring.

    Notes
    -----
    Exposes ``vip_scores_`` as an alias for the generic ``scores_``
    attribute, for callers used to the chemometrics naming convention.
    """

    _rank_method = 0

    def __init__(
        self,
        top_k: int,
        *,
        n_components: int = 2,
        solver: str = "simpls",
        center_x: bool = True,
        scale_x: bool = True,
        tol: float = 1e-6,
        max_iter: int = 500,
    ) -> None:
        self.top_k = top_k
        self.n_components = n_components
        self.solver = solver
        self.center_x = center_x
        self.scale_x = scale_x
        self.tol = tol
        self.max_iter = max_iter

    def fit(self, X, y):
        super().fit(X, y)
        # Domain alias for chemometricians.
        self.vip_scores_ = self.scores_
        return self


class CoefficientSelector(_RankerSelector):
    """|coef| top-k selector. Ranks features by the magnitude of their
    PLS regression coefficient on Y."""

    _rank_method = 1

    def __init__(
        self,
        top_k: int,
        *,
        n_components: int = 2,
        solver: str = "simpls",
        center_x: bool = True,
        scale_x: bool = True,
        tol: float = 1e-6,
        max_iter: int = 500,
    ) -> None:
        self.top_k = top_k
        self.n_components = n_components
        self.solver = solver
        self.center_x = center_x
        self.scale_x = scale_x
        self.tol = tol
        self.max_iter = max_iter


class SelectivityRatioSelector(_RankerSelector):
    """Selectivity Ratio top-k selector (Rajalahti 2009)."""

    _rank_method = 2

    def __init__(
        self,
        top_k: int,
        *,
        n_components: int = 2,
        solver: str = "simpls",
        center_x: bool = True,
        scale_x: bool = True,
        tol: float = 1e-6,
        max_iter: int = 500,
    ) -> None:
        self.top_k = top_k
        self.n_components = n_components
        self.solver = solver
        self.center_x = center_x
        self.scale_x = scale_x
        self.tol = tol
        self.max_iter = max_iter


# ----------------------------------------------------------------------
# Plan-based selectors (need a ValidationPlan)
# ----------------------------------------------------------------------


def _open_plan(n_samples: int, n_folds: int, seed: int) -> ValidationPlan:
    return _default_plan(n_samples, n_folds=n_folds, seed=seed)


class SPASelector(_BasePls4allSelector):
    """Successive Projections Algorithm selector (Araujo 2001)."""

    def __init__(self, top_k: int, *, n_components: int = 2) -> None:
        self.top_k = top_k
        self.n_components = n_components

    def fit(self, X, y):
        X_arr, y_arr, _ = _check_X_y_p4a(self, X, y)
        ctx = Context()
        cfg = self._make_config()
        try:
            res = _methods.spa_select(ctx, cfg, X_arr, y_arr, top_k=int(self.top_k))
            scores = res.matrix("coefficient_scores").ravel()
            indices = np.asarray(res.vector_int64("selected_indices"), dtype=np.int64)
        finally:
            cfg.close()
        self._commit_fit(indices=indices, scores=scores)
        return self


class StabilitySelector(_BasePls4allSelector):
    """MCUVE-style stability selector via Monte-Carlo subsampling."""

    def __init__(
        self,
        top_k: int,
        *,
        n_components: int = 2,
        n_iterations: int = 50,
        seed: int = 0,
        n_folds: int = 3,
    ) -> None:
        self.top_k = top_k
        self.n_components = n_components
        self.n_iterations = n_iterations
        self.seed = seed
        self.n_folds = n_folds

    def fit(self, X, y):
        X_arr, y_arr, _ = _check_X_y_p4a(self, X, y)
        ctx = Context()
        cfg = self._make_config()
        plan = _open_plan(X_arr.shape[0], int(self.n_folds), int(self.seed))
        try:
            res = _methods.stability_select(
                ctx, cfg, X_arr, y_arr, plan, top_k=int(self.top_k)
            )
            scores = res.matrix("stability_scores").ravel()
            indices = np.asarray(res.vector_int64("selected_indices"), dtype=np.int64)
        finally:
            cfg.close()
            plan.close()
        self._commit_fit(indices=indices, scores=scores)
        return self


class UVESelector(_BasePls4allSelector):
    """Uninformative Variable Elimination (Centner 1996) with artificial
    noise variables for the threshold; ``noise_features=0`` adds as many
    noise variables as X has columns."""

    def __init__(
        self,
        *,
        n_components: int = 2,
        noise_features: int = 0,
        noise_scale: float = 1e-10,
        noise_seed: int = 0,
        min_features: int | None = None,
    ) -> None:
        self.n_components = n_components
        self.noise_features = noise_features
        self.noise_scale = noise_scale
        self.noise_seed = noise_seed
        self.min_features = min_features

    def fit(self, X, y):
        X_arr, y_arr, _ = _check_X_y_p4a(self, X, y)
        min_features = int(
            self.min_features if self.min_features is not None else self.n_components
        )
        if min_features < 0 or min_features > self.n_features_in_:
            raise ValueError(
                "min_features must be in "
                f"[0, n_features_in_={self.n_features_in_}]; "
                f"got {self.min_features!r}"
            )
        ctx = Context()
        cfg = self._make_config()
        plan = _open_plan(X_arr.shape[0], 3, int(self.noise_seed))
        try:
            res = _methods.uve_select(
                ctx,
                cfg,
                X_arr,
                y_arr,
                plan,
                noise_features=int(self.noise_features),
                noise_scale=float(self.noise_scale),
                noise_seed=int(self.noise_seed),
            )
            indices = np.asarray(res.vector_int64("selected_indices"), dtype=np.int64)
            try:
                scores = res.matrix("real_stability_scores").ravel()
            except Exception:
                scores = None
        finally:
            cfg.close()
            plan.close()
        if indices.size < min_features:
            if scores is None or np.asarray(scores).size != self.n_features_in_:
                raise RuntimeError(
                    "UVESelector selected fewer than min_features, but "
                    "real_stability_scores are unavailable for deterministic "
                    "fallback. Set min_features=0 to allow an empty support."
                )
            score_arr = np.asarray(scores, dtype=np.float64).ravel()
            score_arr = np.where(np.isfinite(score_arr), score_arr, -np.inf)
            order = sorted(
                range(self.n_features_in_),
                key=lambda index: (-float(score_arr[index]), int(index)),
            )
            existing = set(int(i) for i in indices)
            needed = min_features - indices.size
            additions = [i for i in order if i not in existing][:needed]
            indices = np.concatenate([indices, np.asarray(additions, dtype=np.int64)])
            warnings.warn(
                "UVESelector selected fewer than min_features; added the "
                "highest real_stability_scores deterministically. Set "
                "min_features=0 to preserve the raw UVE empty selection.",
                UserWarning,
                stacklevel=2,
            )
        self._commit_fit(indices=indices, scores=scores)
        return self


_PRETREATMENT = {"center": 0, "autoscaling": 1}
_LV_RULE = {"one_sd": 0, "minimum": 1}
_CV_ORDER = {"sorted": 0, "random": 1, "original": 2}
_GA_SCALING = {"raw": 0, "center": 1, "autoscaling": 2}


def _code(name: str, value: str, codes: dict[str, int]) -> int:
    if value not in codes:
        raise ValueError(f"{name} must be one of {sorted(codes)}; got {value!r}")
    return codes[value]


def _fit_direct(selector, X, y, select, scores_entry: str | None = None, **params):
    """Fit a selector whose C function takes its parameters directly."""
    X_arr, y_arr, _ = _check_X_y_p4a(selector, X, y)
    res = select(Context(), X_arr, y_arr, **params)
    indices = np.asarray(res.vector_int64("selected_indices"), dtype=np.int64)
    scores = res.matrix(scores_entry).ravel() if scores_entry else None
    selector._commit_fit(indices=indices, scores=scores)
    return selector


class CARSSelector(_BasePls4allSelector):
    """Competitive Adaptive Reweighted Sampling (Li 2009), libPLS ``carspls``."""

    def __init__(
        self,
        *,
        n_components: int = 2,
        n_folds: int = 5,
        pretreatment: str = "center",
        n_runs: int = 50,
        lv_rule: str = "one_sd",
        cv_order: str = "sorted",
        seed: int = 0,
    ) -> None:
        self.n_components = n_components
        self.n_folds = n_folds
        self.pretreatment = pretreatment
        self.n_runs = n_runs
        self.lv_rule = lv_rule
        self.cv_order = cv_order
        self.seed = seed

    def fit(self, X, y):
        return _fit_direct(
            self, X, y, _methods.cars_select,
            n_components=int(self.n_components),
            n_folds=int(self.n_folds),
            pretreatment=_code("pretreatment", self.pretreatment, _PRETREATMENT),
            n_runs=int(self.n_runs),
            lv_rule=_code("lv_rule", self.lv_rule, _LV_RULE),
            cv_order=_code("cv_order", self.cv_order, _CV_ORDER),
            seed=int(self.seed),
        )


class RandomFrogSelector(_BasePls4allSelector):
    """Random Frog feature selection (Li 2012), libPLS ``randomfrog_pls``."""

    def __init__(
        self,
        top_k: int,
        *,
        n_components: int = 10,
        pretreatment: str = "center",
        n_iterations: int = 10000,
        initial_size: int = 2,
        seed: int = 0,
    ) -> None:
        self.top_k = top_k
        self.n_components = n_components
        self.pretreatment = pretreatment
        self.n_iterations = n_iterations
        self.initial_size = initial_size
        self.seed = seed

    def fit(self, X, y):
        return _fit_direct(
            self, X, y, _methods.random_frog_select, "probability",
            n_components=int(self.n_components),
            pretreatment=_code("pretreatment", self.pretreatment, _PRETREATMENT),
            n_iterations=int(self.n_iterations),
            initial_size=int(self.initial_size),
            top_k=int(self.top_k),
            seed=int(self.seed),
        )


class SCARSSelector(_BasePls4allSelector):
    """Stability competitive adaptive reweighted sampling (Zheng 2012)."""

    def __init__(
        self,
        *,
        n_components: int = 2,
        n_folds: int = 5,
        pretreatment: str = "center",
        n_loops: int = 50,
        n_monte_carlo: int = 100,
        sample_ratio: float = 0.7,
        lv_rule: str = "one_sd",
        cv_order: str = "sorted",
        seed: int = 0,
    ) -> None:
        self.n_components = n_components
        self.n_folds = n_folds
        self.pretreatment = pretreatment
        self.n_loops = n_loops
        self.n_monte_carlo = n_monte_carlo
        self.sample_ratio = sample_ratio
        self.lv_rule = lv_rule
        self.cv_order = cv_order
        self.seed = seed

    def fit(self, X, y):
        return _fit_direct(
            self, X, y, _methods.scars_select,
            n_components=int(self.n_components),
            n_folds=int(self.n_folds),
            pretreatment=_code("pretreatment", self.pretreatment, _PRETREATMENT),
            n_loops=int(self.n_loops),
            n_monte_carlo=int(self.n_monte_carlo),
            sample_ratio=float(self.sample_ratio),
            lv_rule=_code("lv_rule", self.lv_rule, _LV_RULE),
            cv_order=_code("cv_order", self.cv_order, _CV_ORDER),
            seed=int(self.seed),
        )


class GASelector(_BasePls4allSelector):
    """GA-PLS (Leardi 2000), the authors' ``gapls.m`` algorithm."""

    def __init__(
        self,
        *,
        autoscaling: str = "autoscaling",
        n_deletion_groups: int = 5,
        population_size: int = 30,
        initial_variables_mean: float = 5.0,
        max_variables: int = 30,
        mutation_probability: float = 0.01,
        crossover_probability: float = 0.5,
        backward_frequency: int = 100,
        n_runs: int = 100,
        max_components: int = 15,
        n_evaluations: int = 200,
        seed: int = 0,
    ) -> None:
        self.autoscaling = autoscaling
        self.n_deletion_groups = n_deletion_groups
        self.population_size = population_size
        self.initial_variables_mean = initial_variables_mean
        self.max_variables = max_variables
        self.mutation_probability = mutation_probability
        self.crossover_probability = crossover_probability
        self.backward_frequency = backward_frequency
        self.n_runs = n_runs
        self.max_components = max_components
        self.n_evaluations = n_evaluations
        self.seed = seed

    def fit(self, X, y):
        return _fit_direct(
            self, X, y, _methods.ga_select, "selection_frequency",
            autoscaling=_code("autoscaling", self.autoscaling, _GA_SCALING),
            n_deletion_groups=int(self.n_deletion_groups),
            population_size=int(self.population_size),
            initial_variables_mean=float(self.initial_variables_mean),
            max_variables=int(self.max_variables),
            mutation_probability=float(self.mutation_probability),
            crossover_probability=float(self.crossover_probability),
            backward_frequency=int(self.backward_frequency),
            n_runs=int(self.n_runs),
            max_components=int(self.max_components),
            n_evaluations=int(self.n_evaluations),
            seed=int(self.seed),
        )


class PSOSelector(_BasePls4allSelector):
    """Binary Particle Swarm Optimization selector."""

    def __init__(
        self,
        *,
        n_components: int = 2,
        n_swarm: int = 30,
        n_iterations: int = 50,
        w: float = 0.729,
        c1: float = 1.494,
        c2: float = 1.494,
        v_max: float = 4.0,
        n_folds: int = 3,
        seed: int = 0,
    ) -> None:
        self.n_components = n_components
        self.n_swarm = n_swarm
        self.n_iterations = n_iterations
        self.w = w
        self.c1 = c1
        self.c2 = c2
        self.v_max = v_max
        self.n_folds = n_folds
        self.seed = seed

    def fit(self, X, y):
        X_arr, y_arr, _ = _check_X_y_p4a(self, X, y)
        ctx = Context()
        cfg = self._make_config()
        plan = _open_plan(X_arr.shape[0], int(self.n_folds), int(self.seed))
        try:
            res = _methods.pso_select(
                ctx,
                cfg,
                X_arr,
                y_arr,
                plan,
                n_swarm=int(self.n_swarm),
                n_iterations=int(self.n_iterations),
                w=float(self.w),
                c1=float(self.c1),
                c2=float(self.c2),
                v_max=float(self.v_max),
                seed=int(self.seed),
            )
            indices = np.asarray(res.vector_int64("selected_indices"), dtype=np.int64)
            try:
                scores = res.matrix("inclusion_frequencies").ravel()
            except Exception:
                scores = None
        finally:
            cfg.close()
            plan.close()
        self._commit_fit(indices=indices, scores=scores)
        return self


class VISSASelector(_BasePls4allSelector):
    """Variable Iterative Space Shrinkage Approach (Deng 2014), libPLS ``vissa``."""

    def __init__(
        self,
        *,
        n_components: int = 10,
        n_folds: int = 5,
        pretreatment: str = "center",
        n_submodels: int = 5000,
        ratio: float = 0.05,
        seed: int = 0,
    ) -> None:
        self.n_components = n_components
        self.n_folds = n_folds
        self.pretreatment = pretreatment
        self.n_submodels = n_submodels
        self.ratio = ratio
        self.seed = seed

    def fit(self, X, y):
        return _fit_direct(
            self, X, y, _methods.vissa_select,
            n_components=int(self.n_components),
            n_folds=int(self.n_folds),
            pretreatment=_code("pretreatment", self.pretreatment, _PRETREATMENT),
            n_submodels=int(self.n_submodels),
            ratio=float(self.ratio),
            seed=int(self.seed),
        )


class ShavingSelector(_BasePls4allSelector):
    """Iterative SR-shaving variable elimination."""

    def __init__(
        self,
        *,
        n_components: int = 2,
        n_steps: int = 10,
        min_features: int | None = None,
        shave_fraction: float = 0.2,
        n_folds: int = 3,
    ) -> None:
        self.n_components = n_components
        self.n_steps = n_steps
        self.min_features = min_features
        self.shave_fraction = shave_fraction
        self.n_folds = n_folds

    def fit(self, X, y):
        X_arr, y_arr, _ = _check_X_y_p4a(self, X, y)
        ctx = Context()
        cfg = self._make_config()
        plan = _open_plan(X_arr.shape[0], int(self.n_folds), 0)
        min_features = int(
            self.min_features if self.min_features is not None else self.n_components
        )
        try:
            res = _methods.shaving_select(
                ctx,
                cfg,
                X_arr,
                y_arr,
                plan,
                n_steps=int(self.n_steps),
                min_features=min_features,
                shave_fraction=float(self.shave_fraction),
            )
            indices = np.asarray(res.vector_int64("selected_indices"), dtype=np.int64)
        finally:
            cfg.close()
            plan.close()
        self._commit_fit(indices=indices, scores=None)
        return self


class BVESelector(_BasePls4allSelector):
    """Backward variable elimination PLS, the R plsVarSel ``bve_pls`` algorithm."""

    def __init__(
        self,
        *,
        n_components: int = 10,
        ratio: float = 0.75,
        vip_threshold: float = 1.0,
        seed: int = 0,
    ) -> None:
        self.n_components = n_components
        self.ratio = ratio
        self.vip_threshold = vip_threshold
        self.seed = seed

    def fit(self, X, y):
        return _fit_direct(
            self, X, y, _methods.bve_select,
            n_components=int(self.n_components),
            ratio=float(self.ratio),
            vip_threshold=float(self.vip_threshold),
            seed=int(self.seed),
        )


class REPSelector(_BasePls4allSelector):
    """Regularized elimination procedure PLS, the R plsVarSel ``rep_pls`` algorithm."""

    def __init__(
        self,
        *,
        n_components: int = 10,
        ratio: float = 0.75,
        vip_threshold: float = 1.0,
        n_repeats: int = 3,
        seed: int = 0,
    ) -> None:
        self.n_components = n_components
        self.ratio = ratio
        self.vip_threshold = vip_threshold
        self.n_repeats = n_repeats
        self.seed = seed

    def fit(self, X, y):
        return _fit_direct(
            self, X, y, _methods.rep_select, "selection_frequency",
            n_components=int(self.n_components),
            ratio=float(self.ratio),
            vip_threshold=float(self.vip_threshold),
            n_repeats=int(self.n_repeats),
            seed=int(self.seed),
        )


class IPWSelector(_BasePls4allSelector):
    """IPW-PLS (Forina 1999), the R plsVarSel ``ipw_pls`` algorithm."""

    def __init__(
        self,
        *,
        n_components: int = 10,
        n_iterations: int = 10,
        threshold: float = 0.01,
        scale: bool = True,
        seed: int = 0,
    ) -> None:
        self.n_components = n_components
        self.n_iterations = n_iterations
        self.threshold = threshold
        self.scale = scale
        self.seed = seed

    def fit(self, X, y):
        return _fit_direct(
            self, X, y, _methods.ipw_select,
            n_components=int(self.n_components),
            n_iterations=int(self.n_iterations),
            threshold=float(self.threshold),
            scale=bool(self.scale),
            seed=int(self.seed),
        )


class STSelector(_BasePls4allSelector):
    """ST-PLS, soft-threshold PLS (Saebo 2008), the R plsVarSel ``stpls`` model.

    The (components, shrinkage) pair of least ``n_segments``-fold CV PRESS
    over ``shrink`` selects the variables of nonzero coefficient.
    """

    def __init__(
        self,
        *,
        n_components: int = 5,
        shrink=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9),
        n_segments: int = 10,
        seed: int = 0,
    ) -> None:
        self.n_components = n_components
        self.shrink = shrink
        self.n_segments = n_segments
        self.seed = seed

    def fit(self, X, y):
        return _fit_direct(
            self, X, y, _methods.st_select,
            n_components=int(self.n_components),
            shrink=np.asarray(self.shrink, dtype=np.float64).ravel(),
            n_segments=int(self.n_segments),
            seed=int(self.seed),
        )


# ----------------------------------------------------------------------
# Interval-family selectors
# ----------------------------------------------------------------------


class IntervalSelector(_BasePls4allSelector):
    """Forward interval PLS (iPLS, Nørgaard 2000)."""

    def __init__(
        self,
        *,
        n_components: int = 2,
        interval_width: int = 10,
        step: int = 5,
        n_folds: int = 3,
    ) -> None:
        self.n_components = n_components
        self.interval_width = interval_width
        self.step = step
        self.n_folds = n_folds

    def fit(self, X, y):
        X_arr, y_arr, _ = _check_X_y_p4a(self, X, y)
        ctx = Context()
        cfg = self._make_config()
        plan = _open_plan(X_arr.shape[0], int(self.n_folds), 0)
        try:
            res = _methods.interval_select(
                ctx,
                cfg,
                X_arr,
                y_arr,
                plan,
                interval_width=int(self.interval_width),
                step=int(self.step),
            )
            indices = np.asarray(res.vector_int64("selected_indices"), dtype=np.int64)
        finally:
            cfg.close()
            plan.close()
        self._commit_fit(indices=indices, scores=None)
        return self


class BiPLSSelector(_BasePls4allSelector):
    """biPLS — backward interval elimination (Nørgaard 2000)."""

    def __init__(
        self,
        *,
        n_components: int = 2,
        interval_width: int = 10,
        min_intervals: int = 2,
        n_folds: int = 3,
    ) -> None:
        self.n_components = n_components
        self.interval_width = interval_width
        self.min_intervals = min_intervals
        self.n_folds = n_folds

    def fit(self, X, y):
        X_arr, y_arr, _ = _check_X_y_p4a(self, X, y)
        ctx = Context()
        cfg = self._make_config()
        plan = _open_plan(X_arr.shape[0], int(self.n_folds), 0)
        try:
            res = _methods.bipls_select(
                ctx,
                cfg,
                X_arr,
                y_arr,
                plan,
                interval_width=int(self.interval_width),
                min_intervals=int(self.min_intervals),
            )
            indices = np.asarray(res.vector_int64("selected_indices"), dtype=np.int64)
        finally:
            cfg.close()
            plan.close()
        self._commit_fit(indices=indices, scores=None)
        return self


class SiPLSSelector(_BasePls4allSelector):
    """siPLS — synergistic interval combinations (Nørgaard 2000)."""

    def __init__(
        self,
        *,
        n_components: int = 2,
        interval_width: int = 10,
        combination_size: int = 2,
        n_folds: int = 3,
    ) -> None:
        self.n_components = n_components
        self.interval_width = interval_width
        self.combination_size = combination_size
        self.n_folds = n_folds

    def fit(self, X, y):
        X_arr, y_arr, _ = _check_X_y_p4a(self, X, y)
        ctx = Context()
        cfg = self._make_config()
        plan = _open_plan(X_arr.shape[0], int(self.n_folds), 0)
        try:
            res = _methods.sipls_select(
                ctx,
                cfg,
                X_arr,
                y_arr,
                plan,
                interval_width=int(self.interval_width),
                combination_size=int(self.combination_size),
            )
            indices = np.asarray(res.vector_int64("selected_indices"), dtype=np.int64)
        finally:
            cfg.close()
            plan.close()
        self._commit_fit(indices=indices, scores=None)
        return self


# ----------------------------------------------------------------------
# T² / WVC / threshold-based selectors
# ----------------------------------------------------------------------


class T2Selector(_BasePls4allSelector):
    """T²-PLS loading-weight selection (plsVarSel::T2_pls style)."""

    def __init__(
        self,
        alpha_thresholds,
        *,
        n_components: int = 2,
        min_selected: int | None = None,
    ) -> None:
        self.alpha_thresholds = alpha_thresholds
        self.n_components = n_components
        self.min_selected = min_selected

    def fit(self, X, y):
        X_arr, y_arr, _ = _check_X_y_p4a(self, X, y)
        ctx = Context()
        cfg = self._make_config()
        plan = _open_plan(X_arr.shape[0], 3, 0)
        alpha = np.asarray(self.alpha_thresholds, dtype=np.float64).ravel()
        min_selected = int(
            self.min_selected if self.min_selected is not None else self.n_components
        )
        try:
            res = _methods.t2_select(
                ctx,
                cfg,
                X_arr,
                y_arr,
                plan,
                alpha_thresholds=alpha,
                min_selected=min_selected,
            )
            indices = np.asarray(res.vector_int64("selected_indices"), dtype=np.int64)
            try:
                scores = res.matrix("t2_scores").ravel()
            except Exception:
                scores = None
        finally:
            cfg.close()
            plan.close()
        self._commit_fit(indices=indices, scores=scores)
        return self


class WVCSelector(_BasePls4allSelector):
    """WVC-PLS — weighted variable contribution top-k selector."""

    def __init__(
        self, top_k: int, *, n_components: int = 2, normalize: bool = True
    ) -> None:
        self.top_k = top_k
        self.n_components = n_components
        self.normalize = normalize

    def fit(self, X, y):
        X_arr, y_arr, _ = _check_X_y_p4a(self, X, y)
        ctx = Context()
        res = _methods.wvc_select(
            ctx,
            X_arr,
            y_arr,
            n_components=int(self.n_components),
            top_k=int(self.top_k),
            normalize=bool(self.normalize),
        )
        scores = res.matrix("final_scores").ravel()
        indices = np.asarray(res.vector_int64("selected_indices"), dtype=np.int64)
        self._commit_fit(indices=indices, scores=scores)
        return self


class WVCThresholdSelector(_BasePls4allSelector):
    """Threshold-/factor-based WVC-PLS selector."""

    def __init__(
        self,
        *,
        n_components: int = 2,
        normalize: bool = True,
        score_threshold: float = 0.0,
        threshold_factor: float = 1.0,
        min_selected: int | None = None,
    ) -> None:
        self.n_components = n_components
        self.normalize = normalize
        self.score_threshold = score_threshold
        self.threshold_factor = threshold_factor
        self.min_selected = min_selected

    def fit(self, X, y):
        X_arr, y_arr, _ = _check_X_y_p4a(self, X, y)
        ctx = Context()
        min_selected = int(
            self.min_selected if self.min_selected is not None else self.n_components
        )
        res = _methods.wvc_threshold_select(
            ctx,
            X_arr,
            y_arr,
            n_components=int(self.n_components),
            normalize=bool(self.normalize),
            score_threshold=float(self.score_threshold),
            threshold_factor=float(self.threshold_factor),
            min_selected=min_selected,
        )
        scores = res.matrix("final_scores").ravel()
        indices = np.asarray(res.vector_int64("selected_indices"), dtype=np.int64)
        self._commit_fit(indices=indices, scores=scores)
        return self


class EMCUVESelector(_BasePls4allSelector):
    """Ensemble Monte-Carlo UVE selector; ``noise_features=0`` adds as many
    noise variables as X has columns."""

    def __init__(
        self,
        *,
        n_components: int = 2,
        noise_features: int = 0,
        noise_scale: float = 1e-10,
        noise_seed: int = 0,
        n_ensembles: int = 10,
        vote_threshold: float = 0.5,
        n_folds: int = 3,
    ) -> None:
        self.n_components = n_components
        self.noise_features = noise_features
        self.noise_scale = noise_scale
        self.noise_seed = noise_seed
        self.n_ensembles = n_ensembles
        self.vote_threshold = vote_threshold
        self.n_folds = n_folds

    def fit(self, X, y):
        X_arr, y_arr, _ = _check_X_y_p4a(self, X, y)
        ctx = Context()
        cfg = self._make_config()
        plan = _open_plan(X_arr.shape[0], int(self.n_folds), int(self.noise_seed))
        try:
            res = _methods.emcuve_select(
                ctx,
                cfg,
                X_arr,
                y_arr,
                plan,
                noise_features=int(self.noise_features),
                noise_scale=float(self.noise_scale),
                noise_seed=int(self.noise_seed),
                n_ensembles=int(self.n_ensembles),
                vote_threshold=float(self.vote_threshold),
            )
            indices = np.asarray(res.vector_int64("selected_indices"), dtype=np.int64)
        finally:
            cfg.close()
            plan.close()
        self._commit_fit(indices=indices, scores=None)
        return self


class RandomizationSelector(_BasePls4allSelector):
    """Randomization-test PLS selector (Y-permutation p-values)."""

    def __init__(
        self,
        *,
        n_components: int = 2,
        n_permutations: int = 200,
        randomization_seed: int = 0,
        alpha: float = 0.05,
    ) -> None:
        self.n_components = n_components
        self.n_permutations = n_permutations
        self.randomization_seed = randomization_seed
        self.alpha = alpha

    def fit(self, X, y):
        X_arr, y_arr, _ = _check_X_y_p4a(self, X, y)
        ctx = Context()
        cfg = self._make_config()
        try:
            res = _methods.randomization_select(
                ctx,
                cfg,
                X_arr,
                y_arr,
                n_permutations=int(self.n_permutations),
                randomization_seed=int(self.randomization_seed),
                alpha=float(self.alpha),
            )
            indices = np.asarray(res.vector_int64("selected_indices"), dtype=np.int64)
            try:
                scores = res.matrix("p_values").ravel()
            except Exception:
                scores = None
        finally:
            cfg.close()
        self._commit_fit(indices=indices, scores=scores)
        return self


# ----------------------------------------------------------------------
# Phase 50+ selectors (IRIV, IRF, VIPSPA)
# ----------------------------------------------------------------------


class IRIVSelector(_BasePls4allSelector):
    """IRIV — Iteratively Retains Informative Variables (Yun 2014)."""

    def __init__(
        self,
        *,
        n_components: int = 2,
        max_rounds: int = 5,
        n_folds: int = 5,
        seed: int = 0,
    ) -> None:
        self.n_components = n_components
        self.max_rounds = max_rounds
        self.n_folds = n_folds
        self.seed = seed

    def fit(self, X, y):
        X_arr, y_arr, _ = _check_X_y_p4a(self, X, y)
        ctx = Context()
        cfg = self._make_config()
        plan = _open_plan(X_arr.shape[0], int(self.n_folds), int(self.seed))
        try:
            res = _methods.iriv_select(
                ctx,
                cfg,
                X_arr,
                y_arr,
                plan,
                max_rounds=int(self.max_rounds),
                seed=int(self.seed),
            )
            indices = np.asarray(res.vector_int64("selected_indices"), dtype=np.int64)
        finally:
            cfg.close()
            plan.close()
        self._commit_fit(indices=indices, scores=None)
        return self


class IRFSelector(_BasePls4allSelector):
    """IRF — Interval Random Frog (Yun 2013)."""

    def __init__(
        self,
        top_k: int,
        *,
        n_components: int = 2,
        n_iterations: int = 100,
        window_size: int = 5,
        initial_intervals: int = 5,
        seed: int = 0,
    ) -> None:
        self.top_k = top_k
        self.n_components = n_components
        self.n_iterations = n_iterations
        self.window_size = window_size
        self.initial_intervals = initial_intervals
        self.seed = seed

    def fit(self, X, y):
        X_arr, y_arr, _ = _check_X_y_p4a(self, X, y)
        ctx = Context()
        cfg = self._make_config()
        plan = _open_plan(X_arr.shape[0], 3, int(self.seed))
        try:
            res = _methods.irf_select(
                ctx,
                cfg,
                X_arr,
                y_arr,
                plan,
                n_iterations=int(self.n_iterations),
                window_size=int(self.window_size),
                initial_intervals=int(self.initial_intervals),
                top_k=int(self.top_k),
                seed=int(self.seed),
            )
            indices = np.asarray(res.vector_int64("selected_indices"), dtype=np.int64)
            try:
                scores = res.matrix("probability").ravel()
            except Exception:
                scores = None
        finally:
            cfg.close()
            plan.close()
        # IRF scores are per-interval; expand to per-feature is non-trivial,
        # so we leave scores_ as-is (NaN-fill).
        self._commit_fit(indices=indices, scores=None)
        if scores is not None:
            self.interval_probability_ = scores
        return self


class VIPSPASelector(_BasePls4allSelector):
    """VIP_SPA — VIP-mask + SPA greedy (Phase 53)."""

    def __init__(
        self, top_k: int, *, n_components: int = 2, vip_threshold: float = 0.3
    ) -> None:
        self.top_k = top_k
        self.n_components = n_components
        self.vip_threshold = vip_threshold

    def fit(self, X, y):
        X_arr, y_arr, _ = _check_X_y_p4a(self, X, y)
        ctx = Context()
        cfg = self._make_config()
        try:
            res = _methods.vip_spa_select(
                ctx,
                cfg,
                X_arr,
                y_arr,
                vip_threshold=float(self.vip_threshold),
                top_k=int(self.top_k),
            )
            scores = res.matrix("vip_scores").ravel()
            indices = np.asarray(res.vector_int64("selected_indices"), dtype=np.int64)
        finally:
            cfg.close()
        self._commit_fit(indices=indices, scores=scores)
        return self


__all__ = [
    "VIPSelector",
    "CoefficientSelector",
    "SelectivityRatioSelector",
    "SPASelector",
    "StabilitySelector",
    "UVESelector",
    "CARSSelector",
    "RandomFrogSelector",
    "SCARSSelector",
    "GASelector",
    "PSOSelector",
    "VISSASelector",
    "ShavingSelector",
    "BVESelector",
    "REPSelector",
    "IPWSelector",
    "STSelector",
    "IntervalSelector",
    "BiPLSSelector",
    "SiPLSSelector",
    "T2Selector",
    "WVCSelector",
    "WVCThresholdSelector",
    "EMCUVESelector",
    "RandomizationSelector",
    "IRIVSelector",
    "IRFSelector",
    "VIPSPASelector",
]
