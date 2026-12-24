# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Feature-selection wrappers over the tier-1 ``n4m_feature_selection_*`` ABI.

Public role names live in ``n4m.feature_selection.{wrapper,ranking}``; these
implementation classes are imported and re-exported there under their canonical
names (``CARS``, ``UVE``, ``VariableSelect``, ...). They are scikit-learn
``SelectorMixin`` estimators backed entirely by the libn4m C ABI through
``n4m._impl.native``.
"""
from __future__ import annotations

import warnings
from typing import Any

import numpy as np

from . import native as _native

try:  # scikit-learn is an optional runtime dependency.
    from sklearn.base import BaseEstimator
    from sklearn.feature_selection import SelectorMixin
    from sklearn.utils.validation import check_is_fitted
except Exception:  # pragma: no cover - keep the binding dependency-light
    from .compat import BaseEstimator

    class SelectorMixin:  # minimal fallback
        def get_support(self, indices: bool = False):
            mask = self._get_support_mask()
            return np.where(mask)[0] if indices else mask

        def transform(self, X):
            X = np.asarray(X, dtype=np.float64)
            return X[:, self._get_support_mask()]

    def check_is_fitted(estimator) -> None:
        if not hasattr(estimator, "support_"):
            raise RuntimeError(f"{type(estimator).__name__} is not fitted")


def _check_X_y(estimator, X, y):
    X_arr = np.ascontiguousarray(np.asarray(X, dtype=np.float64))
    if X_arr.ndim != 2:
        raise ValueError("X must be 2-D")
    y_arr = np.ascontiguousarray(np.asarray(y, dtype=np.float64))
    estimator.n_features_in_ = int(X_arr.shape[1])
    return X_arr, y_arr


class _BaseSelector(SelectorMixin, BaseEstimator):
    """Common machinery for every libn4m SelectorMixin wrapper.

    ``scores_`` holds one value for each column. It is NaN for the methods
    that give no score for a column: SPA, CARS, SCARS, VISSA, Shaving, BVE,
    IRIV, IRF, BiPLS and SiPLS.
    """

    def _get_support_mask(self) -> np.ndarray:
        check_is_fitted(self)
        return self.support_

    def _commit_fit(self, *, indices: np.ndarray, scores: np.ndarray | None = None) -> None:
        indices = np.asarray(indices, dtype=np.int64)
        mask = np.zeros(self.n_features_in_, dtype=bool)
        mask[indices] = True
        self.support_ = mask
        self.selected_indices_ = indices.copy()
        if scores is None:
            self.scores_ = np.full(self.n_features_in_, np.nan)
        else:
            self.scores_ = np.asarray(scores, dtype=np.float64).ravel().copy()


# ----------------------------------------------------------------------
# Scoring-then-top-k ranking selector (variable_select_rank).
# ----------------------------------------------------------------------

class _Ranker(_BaseSelector):
    _rank_method: int  # 0=VIP, 1=|coef|, 2=SR

    def __init__(self, top_k: int, *, n_components: int = 2) -> None:
        self.top_k = top_k
        self.n_components = n_components

    def fit(self, X: Any, y: Any):
        X_arr, y_arr = _check_X_y(self, X, y)
        top_k = int(self.top_k)
        if top_k < 1 or top_k > self.n_features_in_:
            raise ValueError(
                f"top_k must be in [1, n_features_in_={self.n_features_in_}]; got {self.top_k!r}"
            )
        indices, scores = _native.variable_select_rank(
            X_arr, y_arr, method=self._rank_method, top_k=top_k, n_components=int(self.n_components)
        )
        self._commit_fit(indices=indices, scores=scores)
        return self


class VariableSelect(_Ranker):
    """VIP-ranked top-k variable selection (default rank by VIP)."""

    def __init__(self, top_k: int, *, n_components: int = 2, rank_method: int = 0) -> None:
        super().__init__(top_k, n_components=n_components)
        self.rank_method = rank_method

    @property
    def _rank_method(self) -> int:  # type: ignore[override]
        return int(self.rank_method)


# ----------------------------------------------------------------------
# Plan-driven wrapper selectors.
# ----------------------------------------------------------------------

def _spa_validation(X_val, y_val, n_features: int):
    """Optional validation set of the SPA family (None: leave-one-out)."""
    if (X_val is None) != (y_val is None):
        raise ValueError("X_val and y_val must be given together")
    if X_val is None:
        return None, None, ()
    Xv = _native.as_f64_2d(X_val)
    yv = _native._as_y_matrix(y_val, Xv.shape[0])
    if Xv.shape[1] != n_features:
        raise ValueError("X_val must have the columns of X")
    views = (_native.numpy_to_view(Xv), _native.numpy_to_view(yv))
    import ctypes
    return ctypes.byref(views[0]), ctypes.byref(views[1]), (Xv, yv, views)


class SPA(_BaseSelector):
    """Successive Projections Algorithm (Araujo et al. 2001) with the variable
    elimination of Galvao et al. 2008, the algorithm of the authors' spa.m.

    ``fit(X, y)`` scores the chains by leave-one-out cross-validation;
    ``fit(X, y, X_val=..., y_val=...)`` on the separate validation set.
    """

    def __init__(self, *, m_min: int = 1, m_max: int = 0, autoscaling: bool = False,
                 elimination: bool = True) -> None:
        self.m_min = m_min
        self.m_max = m_max
        self.autoscaling = autoscaling
        self.elimination = elimination

    def fit(self, X, y, X_val=None, y_val=None):
        import ctypes
        X_arr, y_arr = _check_X_y(self, X, y)
        xv, yv, keep = _spa_validation(X_val, y_val, X_arr.shape[1])
        fields = _native._run_select(
            "n4m_feature_selection_spa_select_v2", X_arr, y_arr, xv, yv,
            ctypes.c_int32(int(self.m_min)), ctypes.c_int32(int(self.m_max)),
            ctypes.c_int32(int(bool(self.autoscaling))),
            ctypes.c_int32(int(bool(self.elimination))),
            n_components=1, with_config=False,
        )
        del keep
        self._commit_fit(indices=_native._selected_indices(fields), scores=None)
        return self


class Stability(_BaseSelector):
    """MC-UVE (Cai et al. 2008), libPLS ``mcuvepls``: top_k variables of largest |mean/sd|."""

    def __init__(self, top_k: int, *, n_components: int = 2, pretreatment: str = "center",
                 n_runs: int = 1000, ratio: float = 0.75, seed: int = 0) -> None:
        self.top_k = top_k
        self.n_components = n_components
        self.pretreatment = pretreatment
        self.n_runs = n_runs
        self.ratio = ratio
        self.seed = seed

    def fit(self, X, y):
        import ctypes
        X_arr, y_arr = _check_X_y(self, X, y)
        fields = _native._run_select(
            "n4m_feature_selection_stability_select_v2", X_arr, y_arr,
            ctypes.c_int32(int(self.n_components)),
            ctypes.c_int32(_code("pretreatment", self.pretreatment, _PRETREATMENT)),
            ctypes.c_int32(int(self.n_runs)),
            ctypes.c_double(float(self.ratio)),
            ctypes.c_int32(int(self.top_k)),
            ctypes.c_uint64(int(self.seed)),
            n_components=int(self.n_components), with_config=False,
        )
        self._commit_fit(indices=_native._selected_indices(fields),
                         scores=fields.get("stability_scores"))
        return self


_PRETREATMENT = {"center": 0, "autoscaling": 1}
_LV_RULE = {"one_sd": 0, "minimum": 1}
_CV_ORDER = {"sorted": 0, "random": 1, "original": 2}
_GA_SCALING = {"raw": 0, "center": 1, "autoscaling": 2}
_SHAVING_FILTER = {"SR": 0, "VIP": 1, "sMC": 2, "LW": 3, "RC": 4}
_SHAVING_COMPONENTS = {"CV": 0, "max": 1}


def _code(name: str, value: str, codes: dict[str, int]) -> int:
    if value not in codes:
        raise ValueError(f"{name} must be one of {sorted(codes)}; got {value!r}")
    return codes[value]


class UVE(_BaseSelector):
    """Uninformative Variable Elimination (Centner 1996).

    ``noise_features=0`` adds as many noise variables as X has columns;
    ``n_folds=0`` validates leave-one-out, as the role's ``cv=0``.
    """

    def __init__(self, *, n_components: int = 2, noise_features: int = 0,
                 noise_scale: float = 1e-10, noise_seed: int = 0,
                 min_features: int | None = None, n_folds: int = 0) -> None:
        self.n_components = n_components
        self.noise_features = noise_features
        self.noise_scale = noise_scale
        self.noise_seed = noise_seed
        self.min_features = min_features
        self.n_folds = n_folds

    def fit(self, X, y):
        import ctypes
        X_arr, y_arr = _check_X_y(self, X, y)
        min_features = int(self.min_features if self.min_features is not None else self.n_components)
        fields = _native._run_select(
            "n4m_feature_selection_uve_select_v2", X_arr, y_arr,
            ctypes.c_int32(int(self.noise_features)),
            ctypes.c_double(float(self.noise_scale)),
            ctypes.c_uint64(int(self.noise_seed)),
            n_components=int(self.n_components),
            plan_folds=int(self.n_folds) or X_arr.shape[0], plan_seed=int(self.noise_seed),
        )
        indices = _native._selected_indices(fields)
        scores = fields.get("real_stability_scores")
        if indices.size < min_features:
            if scores is None or np.asarray(scores).size != self.n_features_in_:
                raise RuntimeError(
                    "UVE selected fewer than min_features and real_stability_scores "
                    "are unavailable for a deterministic fallback; set min_features=0."
                )
            score_arr = np.where(np.isfinite(scores), scores, -np.inf).ravel()
            order = sorted(range(self.n_features_in_), key=lambda i: (-float(score_arr[i]), int(i)))
            existing = {int(i) for i in indices}
            needed = min_features - indices.size
            additions = [i for i in order if i not in existing][:needed]
            indices = np.concatenate([indices, np.asarray(additions, dtype=np.int64)])
            warnings.warn(
                "UVE selected fewer than min_features; added the highest "
                "real_stability_scores deterministically.", UserWarning, stacklevel=2,
            )
        self._commit_fit(indices=indices, scores=scores)
        return self


class CARS(_BaseSelector):
    """Competitive Adaptive Reweighted Sampling (Li 2009), libPLS ``carspls``."""

    def __init__(self, *, n_components: int = 2, n_folds: int = 5,
                 pretreatment: str = "center", n_runs: int = 50,
                 lv_rule: str = "one_sd", cv_order: str = "sorted", seed: int = 0) -> None:
        self.n_components = n_components
        self.n_folds = n_folds
        self.pretreatment = pretreatment
        self.n_runs = n_runs
        self.lv_rule = lv_rule
        self.cv_order = cv_order
        self.seed = seed

    def fit(self, X, y):
        import ctypes
        X_arr, y_arr = _check_X_y(self, X, y)
        fields = _native._run_select(
            "n4m_feature_selection_cars_select_v2", X_arr, y_arr,
            ctypes.c_int32(int(self.n_components)),
            ctypes.c_int32(int(self.n_folds)),
            ctypes.c_int32(_code("pretreatment", self.pretreatment, _PRETREATMENT)),
            ctypes.c_int32(int(self.n_runs)),
            ctypes.c_int32(_code("lv_rule", self.lv_rule, _LV_RULE)),
            ctypes.c_int32(_code("cv_order", self.cv_order, _CV_ORDER)),
            ctypes.c_uint64(int(self.seed)),
            n_components=int(self.n_components), with_config=False,
        )
        self._commit_fit(indices=_native._selected_indices(fields), scores=None)
        return self


class RandomFrog(_BaseSelector):
    """Random Frog feature selection (Li 2012), libPLS ``randomfrog_pls``."""

    def __init__(self, top_k: int, *, n_components: int = 10, pretreatment: str = "center",
                 n_iterations: int = 10000, initial_size: int = 2, seed: int = 0) -> None:
        self.top_k = top_k
        self.n_components = n_components
        self.pretreatment = pretreatment
        self.n_iterations = n_iterations
        self.initial_size = initial_size
        self.seed = seed

    def fit(self, X, y):
        import ctypes
        X_arr, y_arr = _check_X_y(self, X, y)
        fields = _native._run_select(
            "n4m_feature_selection_random_frog_select_v2", X_arr, y_arr,
            ctypes.c_int32(int(self.n_components)),
            ctypes.c_int32(_code("pretreatment", self.pretreatment, _PRETREATMENT)),
            ctypes.c_int32(int(self.n_iterations)),
            ctypes.c_int32(int(self.initial_size)),
            ctypes.c_int32(int(self.top_k)),
            ctypes.c_uint64(int(self.seed)),
            n_components=int(self.n_components), with_config=False,
        )
        self._commit_fit(indices=_native._selected_indices(fields),
                         scores=fields.get("probability"))
        return self


class SCARS(_BaseSelector):
    """Stability competitive adaptive reweighted sampling (Zheng 2012)."""

    def __init__(self, *, n_components: int = 2, n_folds: int = 5,
                 pretreatment: str = "center", n_loops: int = 50, n_monte_carlo: int = 100,
                 sample_ratio: float = 0.7, lv_rule: str = "one_sd",
                 cv_order: str = "sorted", seed: int = 0) -> None:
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
        import ctypes
        X_arr, y_arr = _check_X_y(self, X, y)
        fields = _native._run_select(
            "n4m_feature_selection_scars_select_v2", X_arr, y_arr,
            ctypes.c_int32(int(self.n_components)),
            ctypes.c_int32(int(self.n_folds)),
            ctypes.c_int32(_code("pretreatment", self.pretreatment, _PRETREATMENT)),
            ctypes.c_int32(int(self.n_loops)),
            ctypes.c_int32(int(self.n_monte_carlo)),
            ctypes.c_double(float(self.sample_ratio)),
            ctypes.c_int32(_code("lv_rule", self.lv_rule, _LV_RULE)),
            ctypes.c_int32(_code("cv_order", self.cv_order, _CV_ORDER)),
            ctypes.c_uint64(int(self.seed)),
            n_components=int(self.n_components), with_config=False,
        )
        self._commit_fit(indices=_native._selected_indices(fields), scores=None)
        return self


class GA(_BaseSelector):
    """GA-PLS (Leardi 2000), the authors' ``gapls.m`` algorithm."""

    def __init__(self, *, autoscaling: str = "autoscaling", n_deletion_groups: int = 5,
                 population_size: int = 30, initial_variables_mean: float = 5.0,
                 max_variables: int = 30, mutation_probability: float = 0.01,
                 crossover_probability: float = 0.5, backward_frequency: int = 100,
                 n_runs: int = 100, max_components: int = 15, n_evaluations: int = 200,
                 seed: int = 0) -> None:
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
        import ctypes
        X_arr, y_arr = _check_X_y(self, X, y)
        fields = _native._run_select(
            "n4m_feature_selection_ga_select_v2", X_arr, y_arr,
            ctypes.c_int32(_code("autoscaling", self.autoscaling, _GA_SCALING)),
            ctypes.c_int32(int(self.n_deletion_groups)),
            ctypes.c_int32(int(self.population_size)),
            ctypes.c_double(float(self.initial_variables_mean)),
            ctypes.c_int32(int(self.max_variables)),
            ctypes.c_double(float(self.mutation_probability)),
            ctypes.c_double(float(self.crossover_probability)),
            ctypes.c_int32(int(self.backward_frequency)),
            ctypes.c_int32(int(self.n_runs)),
            ctypes.c_int32(int(self.max_components)),
            ctypes.c_int32(int(self.n_evaluations)),
            ctypes.c_uint64(int(self.seed)),
            n_components=int(self.max_components), with_config=False,
        )
        self._commit_fit(indices=_native._selected_indices(fields),
                         scores=fields.get("selection_frequency"))
        return self


class PSO(_BaseSelector):
    """Binary Particle Swarm Optimization selector."""

    def __init__(self, *, n_components: int = 2, n_swarm: int = 30, n_iterations: int = 50,
                 w: float = 0.729, c1: float = 1.494, c2: float = 1.494, v_max: float = 4.0,
                 n_folds: int = 3, seed: int = 0) -> None:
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
        import ctypes
        X_arr, y_arr = _check_X_y(self, X, y)
        fields = _native._run_select(
            "n4m_feature_selection_pso_select", X_arr, y_arr,
            ctypes.c_int32(int(self.n_swarm)),
            ctypes.c_int32(int(self.n_iterations)),
            ctypes.c_double(float(self.w)),
            ctypes.c_double(float(self.c1)),
            ctypes.c_double(float(self.c2)),
            ctypes.c_double(float(self.v_max)),
            ctypes.c_uint64(int(self.seed)),
            n_components=int(self.n_components),
            plan_folds=int(self.n_folds), plan_seed=int(self.seed),
        )
        self._commit_fit(indices=_native._selected_indices(fields),
                         scores=fields.get("inclusion_frequencies"))
        return self


class VISSA(_BaseSelector):
    """Variable Iterative Space Shrinkage Approach (Deng 2014), libPLS ``vissa``."""

    def __init__(self, *, n_components: int = 10, n_folds: int = 5,
                 pretreatment: str = "center", n_submodels: int = 5000,
                 ratio: float = 0.05, seed: int = 0) -> None:
        self.n_components = n_components
        self.n_folds = n_folds
        self.pretreatment = pretreatment
        self.n_submodels = n_submodels
        self.ratio = ratio
        self.seed = seed

    def fit(self, X, y):
        import ctypes
        X_arr, y_arr = _check_X_y(self, X, y)
        fields = _native._run_select(
            "n4m_feature_selection_vissa_select_v2", X_arr, y_arr,
            ctypes.c_int32(int(self.n_components)),
            ctypes.c_int32(int(self.n_folds)),
            ctypes.c_int32(_code("pretreatment", self.pretreatment, _PRETREATMENT)),
            ctypes.c_int32(int(self.n_submodels)),
            ctypes.c_double(float(self.ratio)),
            ctypes.c_uint64(int(self.seed)),
            n_components=int(self.n_components), with_config=False,
        )
        self._commit_fit(indices=_native._selected_indices(fields), scores=None)
        return self


class Shaving(_BaseSelector):
    """Repeated shaving of variables, the R plsVarSel ``shaving`` algorithm.

    ``method`` is the filter (``"SR"``, ``"VIP"``, ``"LW"`` or ``"RC"``; ``"sMC"``
    is refused), ``comp_type`` ``"CV"`` or ``"max"``. The cross-validation
    segments are random, drawn from ``seed``.
    """

    def __init__(self, *, n_components: int = 10, method: str = "SR", prop: float = 0.2,
                 min_left: float = 2.0, comp_type: str = "CV", n_segments: int = 10,
                 seed: int = 0) -> None:
        self.n_components = n_components
        self.method = method
        self.prop = prop
        self.min_left = min_left
        self.comp_type = comp_type
        self.n_segments = n_segments
        self.seed = seed

    def fit(self, X, y):
        import ctypes
        X_arr, y_arr = _check_X_y(self, X, y)
        fields = _native._run_select(
            "n4m_feature_selection_shaving_select_v2", X_arr, y_arr,
            ctypes.c_int32(int(self.n_components)),
            ctypes.c_int32(_code("method", self.method, _SHAVING_FILTER)),
            ctypes.c_double(float(self.prop)),
            ctypes.c_double(float(self.min_left)),
            ctypes.c_int32(_code("comp_type", self.comp_type, _SHAVING_COMPONENTS)),
            ctypes.c_int32(int(self.n_segments)),
            ctypes.c_uint64(int(self.seed)),
            n_components=int(self.n_components), with_config=False,
        )
        self._commit_fit(indices=_native._selected_indices(fields), scores=None)
        return self


class BVE(_BaseSelector):
    """Backward variable elimination PLS, the R plsVarSel ``bve_pls`` algorithm."""

    def __init__(self, *, n_components: int = 10, ratio: float = 0.75,
                 vip_threshold: float = 1.0, seed: int = 0) -> None:
        self.n_components = n_components
        self.ratio = ratio
        self.vip_threshold = vip_threshold
        self.seed = seed

    def fit(self, X, y):
        import ctypes
        X_arr, y_arr = _check_X_y(self, X, y)
        fields = _native._run_select(
            "n4m_feature_selection_bve_select_v2", X_arr, y_arr,
            ctypes.c_int32(int(self.n_components)),
            ctypes.c_double(float(self.ratio)),
            ctypes.c_double(float(self.vip_threshold)),
            ctypes.c_uint64(int(self.seed)),
            n_components=int(self.n_components), with_config=False,
        )
        self._commit_fit(indices=_native._selected_indices(fields), scores=None)
        return self


class REP(_BaseSelector):
    """Regularized elimination procedure PLS, the R plsVarSel ``rep_pls`` algorithm."""

    def __init__(self, *, n_components: int = 10, ratio: float = 0.75,
                 vip_threshold: float = 1.0, n_repeats: int = 3, seed: int = 0) -> None:
        self.n_components = n_components
        self.ratio = ratio
        self.vip_threshold = vip_threshold
        self.n_repeats = n_repeats
        self.seed = seed

    def fit(self, X, y):
        import ctypes
        X_arr, y_arr = _check_X_y(self, X, y)
        fields = _native._run_select(
            "n4m_feature_selection_rep_select_v2", X_arr, y_arr,
            ctypes.c_int32(int(self.n_components)),
            ctypes.c_double(float(self.ratio)),
            ctypes.c_double(float(self.vip_threshold)),
            ctypes.c_int32(int(self.n_repeats)),
            ctypes.c_uint64(int(self.seed)),
            n_components=int(self.n_components), with_config=False,
        )
        self._commit_fit(indices=_native._selected_indices(fields),
                         scores=fields.get("selection_frequency"))
        return self


class IPW(_BaseSelector):
    """IPW-PLS (Forina 1999), the R plsVarSel ``ipw_pls`` algorithm."""

    def __init__(self, *, n_components: int = 10, n_iterations: int = 10,
                 threshold: float = 0.01, scale: bool = True, seed: int = 0) -> None:
        self.n_components = n_components
        self.n_iterations = n_iterations
        self.threshold = threshold
        self.scale = scale
        self.seed = seed

    def fit(self, X, y):
        import ctypes
        X_arr, y_arr = _check_X_y(self, X, y)
        fields = _native._run_select(
            "n4m_feature_selection_ipw_select_v2", X_arr, y_arr,
            ctypes.c_int32(int(self.n_components)),
            ctypes.c_int32(int(self.n_iterations)),
            ctypes.c_double(float(self.threshold)),
            ctypes.c_int32(1 if self.scale else 0),
            ctypes.c_uint64(int(self.seed)),
            n_components=int(self.n_components), with_config=False,
        )
        self._commit_fit(indices=_native._selected_indices(fields),
                         scores=fields.get("importance"))
        return self


class ST(_BaseSelector):
    """ST-PLS, soft-threshold PLS (Saebo 2008), the R plsVarSel ``stpls`` model."""

    def __init__(self, *, n_components: int = 5,
                 shrink=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9),
                 n_segments: int = 10, seed: int = 0) -> None:
        self.n_components = n_components
        self.shrink = shrink
        self.n_segments = n_segments
        self.seed = seed

    def fit(self, X, y):
        import ctypes
        X_arr, y_arr = _check_X_y(self, X, y)
        shrink = np.ascontiguousarray(self.shrink, dtype=np.float64).reshape(-1)
        fields = _native._run_select(
            "n4m_feature_selection_st_select_v2", X_arr, y_arr,
            ctypes.c_int32(int(self.n_components)),
            shrink.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.c_int64(int(shrink.size)),
            ctypes.c_int32(int(self.n_segments)),
            ctypes.c_uint64(int(self.seed)),
            n_components=int(self.n_components), with_config=False,
        )
        coefficients = fields["coefficients"]
        # One score for each column exists with one target only.
        scores = coefficients if coefficients.shape[1] == 1 else None
        self._commit_fit(indices=_native._selected_indices(fields), scores=scores)
        return self


# ----------------------------------------------------------------------
# Interval-family selectors.
# ----------------------------------------------------------------------

class BiPLS(_BaseSelector):
    """biPLS — backward interval elimination (Leardi & Nørgaard 2004, iToolbox bipls).

    ``n_components`` is the largest number of components, lowered when a model
    has fewer columns or a fold few rows; each model uses the first local
    minimum of its RMSECV.
    """

    def __init__(self, *, n_components: int = 10, n_intervals: int = 10,
                 min_intervals: int = 1, n_folds: int = 3) -> None:
        self.n_components = n_components
        self.n_intervals = n_intervals
        self.min_intervals = min_intervals
        self.n_folds = n_folds

    def fit(self, X, y):
        import ctypes
        X_arr, y_arr = _check_X_y(self, X, y)
        fields = _native._run_select(
            "n4m_feature_selection_bipls_select_v2", X_arr, y_arr,
            ctypes.c_int32(int(self.n_intervals)),
            ctypes.c_int32(int(self.min_intervals)),
            n_components=int(self.n_components),
            plan_folds=int(self.n_folds),
        )
        self._commit_fit(indices=_native._selected_indices(fields), scores=None)
        return self


class SiPLS(_BaseSelector):
    """siPLS — synergistic interval combinations (Nørgaard 2000)."""

    def __init__(self, *, n_components: int = 2, interval_width: int = 10,
                 combination_size: int = 2, n_folds: int = 3) -> None:
        self.n_components = n_components
        self.interval_width = interval_width
        self.combination_size = combination_size
        self.n_folds = n_folds

    def fit(self, X, y):
        import ctypes
        X_arr, y_arr = _check_X_y(self, X, y)
        fields = _native._run_select(
            "n4m_feature_selection_sipls_select", X_arr, y_arr,
            ctypes.c_int32(int(self.interval_width)),
            ctypes.c_int32(int(self.combination_size)),
            n_components=int(self.n_components),
            plan_folds=int(self.n_folds),
        )
        self._commit_fit(indices=_native._selected_indices(fields), scores=None)
        return self


# ----------------------------------------------------------------------
# T² / WVC / threshold-based selectors.
# ----------------------------------------------------------------------

class T2(_BaseSelector):
    """Hotelling T2-based selection, the R plsVarSel ``T2_pls`` algorithm.

    The first ``floor(n ratio)`` rows of a random permutation calibrate, the
    others test; the selection at the alpha of minimum test RMSE is kept.
    """

    def __init__(self, alpha_thresholds=(0.2, 0.15, 0.1, 0.05, 0.01), *,
                 n_components: int = 10, ratio: float = 0.75, seed: int = 0) -> None:
        self.alpha_thresholds = alpha_thresholds
        self.n_components = n_components
        self.ratio = ratio
        self.seed = seed

    def fit(self, X, y):
        import ctypes
        X_arr, y_arr = _check_X_y(self, X, y)
        alpha = np.ascontiguousarray(self.alpha_thresholds, dtype=np.float64).reshape(-1)
        fields = _native._run_select(
            "n4m_feature_selection_t2_select_v2", X_arr, y_arr,
            ctypes.c_int32(int(self.n_components)),
            alpha.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.c_int64(int(alpha.size)),
            ctypes.c_double(float(self.ratio)),
            ctypes.c_uint64(int(self.seed)),
            n_components=int(self.n_components), with_config=False,
        )
        self._commit_fit(indices=_native._selected_indices(fields),
                         scores=fields.get("t2_scores"))
        return self


class WVC(_BaseSelector):
    """WVC-PLS — weighted variable contribution top-k selector (no plan)."""

    def __init__(self, top_k: int, *, n_components: int = 2, normalize: bool = True) -> None:
        self.top_k = top_k
        self.n_components = n_components
        self.normalize = normalize

    def fit(self, X, y):
        import ctypes
        X_arr, y_arr = _check_X_y(self, X, y)
        fields = _native._run_select(
            "n4m_feature_selection_wvc_select", X_arr, y_arr,
            ctypes.c_int32(int(self.n_components)),
            ctypes.c_int32(int(self.top_k)),
            ctypes.c_int32(1 if self.normalize else 0),
            n_components=int(self.n_components),
            plan_folds=None, with_config=False,
        )
        self._commit_fit(indices=_native._selected_indices(fields),
                         scores=fields.get("final_scores"))
        return self


class WVCThreshold(_BaseSelector):
    """Thresholded WVC-PLS, the R plsVarSel ``WVC_pls(threshold)`` algorithm.

    At each component, loading weights whose WVC is below ``threshold`` are
    set to zero before deflation; variables with a nonzero weight are selected.
    """

    def __init__(self, *, n_components: int = 2, normalize: bool = True,
                 threshold: float = 0.5) -> None:
        self.n_components = n_components
        self.normalize = normalize
        self.threshold = threshold

    def fit(self, X, y):
        import ctypes
        X_arr, y_arr = _check_X_y(self, X, y)
        fields = _native._run_select(
            "n4m_feature_selection_wvc_threshold_select_v2", X_arr, y_arr,
            ctypes.c_int32(int(self.n_components)),
            ctypes.c_int32(1 if self.normalize else 0),
            ctypes.c_double(float(self.threshold)),
            n_components=int(self.n_components),
            plan_folds=None, with_config=False,
        )
        self._commit_fit(indices=_native._selected_indices(fields),
                         scores=fields.get("final_scores"))
        return self


class EMCUVE(_BaseSelector):
    """Ensemble Monte-Carlo UVE selector.

    ``noise_features=0`` adds one artificial variable per input column.
    ``threshold_mode`` is 0 for abs(max(noise scores)) or 1 for max(abs(noise scores)).
    """

    def __init__(self, *, n_components: int = 2, noise_features: int = 0,
                 noise_scale: float = 1e-10, noise_seed: int = 0,
                 n_ensembles: int = 10, vote_threshold: float = 0.5,
                 sample_size: int = 0, n_runs: int = 100, threshold_mode: int = 0) -> None:
        self.n_components = n_components
        self.noise_features = noise_features
        self.noise_scale = noise_scale
        self.noise_seed = noise_seed
        self.n_ensembles = n_ensembles
        self.vote_threshold = vote_threshold
        self.sample_size = sample_size
        self.n_runs = n_runs
        self.threshold_mode = threshold_mode

    def fit(self, X, y):
        import ctypes
        X_arr, y_arr = _check_X_y(self, X, y)
        fields = _native._run_select(
            "n4m_feature_selection_emcuve_select_v2", X_arr, y_arr,
            ctypes.c_int32(int(self.sample_size)),
            ctypes.c_int32(int(self.n_runs)),
            ctypes.c_int32(int(self.noise_features)),
            ctypes.c_double(float(self.noise_scale)),
            ctypes.c_uint64(int(self.noise_seed)),
            ctypes.c_int32(int(self.n_ensembles)),
            ctypes.c_double(float(self.vote_threshold)),
            ctypes.c_int32(int(self.threshold_mode)),
            n_components=int(self.n_components),
            plan_folds=None,
        )
        self._commit_fit(
            indices=_native._selected_indices(fields), scores=fields["mean_real_stability_scores"]
        )
        return self


class Randomization(_BaseSelector):
    """Randomization-test PLS selector (Y-permutation p-values, no plan)."""

    def __init__(self, *, n_components: int = 2, n_permutations: int = 200,
                 randomization_seed: int = 0, alpha: float = 0.05) -> None:
        self.n_components = n_components
        self.n_permutations = n_permutations
        self.randomization_seed = randomization_seed
        self.alpha = alpha

    def fit(self, X, y):
        import ctypes
        X_arr, y_arr = _check_X_y(self, X, y)
        fields = _native._run_select(
            "n4m_feature_selection_randomization_select", X_arr, y_arr,
            ctypes.c_int32(int(self.n_permutations)),
            ctypes.c_uint64(int(self.randomization_seed)),
            ctypes.c_double(float(self.alpha)),
            n_components=int(self.n_components),
            plan_folds=None,
        )
        self._commit_fit(indices=_native._selected_indices(fields),
                         scores=fields.get("p_values"))
        return self


class IRIV(_BaseSelector):
    """IRIV — Iteratively Retaining Informative Variables (Yun 2014), libPLS ``iriv``."""

    def __init__(self, *, n_components: int = 10, n_folds: int = 5,
                 pretreatment: str = "center", seed: int = 0) -> None:
        self.n_components = n_components
        self.n_folds = n_folds
        self.pretreatment = pretreatment
        self.seed = seed

    def fit(self, X, y):
        import ctypes
        X_arr, y_arr = _check_X_y(self, X, y)
        fields = _native._run_select(
            "n4m_feature_selection_iriv_select_v2", X_arr, y_arr,
            ctypes.c_int32(int(self.n_components)),
            ctypes.c_int32(int(self.n_folds)),
            ctypes.c_int32(_code("pretreatment", self.pretreatment, _PRETREATMENT)),
            ctypes.c_uint64(int(self.seed)),
            n_components=int(self.n_components), with_config=False,
        )
        self._commit_fit(indices=_native._selected_indices(fields), scores=None)
        return self


class IRF(_BaseSelector):
    """Interval Random Frog (Yun 2013), libPLS ``irf``: the selection is the union of the
    leading ranked windows with the lowest RMSECV."""

    def __init__(self, *, n_components: int = 10, pretreatment: str = "center",
                 n_iterations: int = 1000, window_size: int = 10, initial_intervals: int = 20,
                 seed: int = 0) -> None:
        self.n_components = n_components
        self.pretreatment = pretreatment
        self.n_iterations = n_iterations
        self.window_size = window_size
        self.initial_intervals = initial_intervals
        self.seed = seed

    def fit(self, X, y):
        import ctypes
        X_arr, y_arr = _check_X_y(self, X, y)
        fields = _native._run_select(
            "n4m_feature_selection_irf_select_v2", X_arr, y_arr,
            ctypes.c_int32(int(self.n_components)),
            ctypes.c_int32(_code("pretreatment", self.pretreatment, _PRETREATMENT)),
            ctypes.c_int32(int(self.n_iterations)),
            ctypes.c_int32(int(self.window_size)),
            ctypes.c_int32(int(self.initial_intervals)),
            ctypes.c_uint64(int(self.seed)),
            n_components=int(self.n_components), with_config=False,
        )
        self._commit_fit(indices=_native._selected_indices(fields), scores=None)
        probability = fields.get("probability")
        if probability is not None:
            self.interval_probability_ = probability
        return self


class VIPSPA(_BaseSelector):
    """VIP filter (Wold et al. 2001) followed by the SPA of :class:`SPA` on the
    columns with VIP above ``vip_threshold``."""

    def __init__(self, *, n_components: int = 2, vip_threshold: float = 1.0, m_min: int = 1,
                 m_max: int = 0, autoscaling: bool = False, elimination: bool = True) -> None:
        self.n_components = n_components
        self.vip_threshold = vip_threshold
        self.m_min = m_min
        self.m_max = m_max
        self.autoscaling = autoscaling
        self.elimination = elimination

    def fit(self, X, y, X_val=None, y_val=None):
        import ctypes
        X_arr, y_arr = _check_X_y(self, X, y)
        xv, yv, keep = _spa_validation(X_val, y_val, X_arr.shape[1])
        fields = _native._run_select(
            "n4m_feature_selection_vip_spa_select_v2", X_arr, y_arr, xv, yv,
            ctypes.c_int32(int(self.n_components)),
            ctypes.c_double(float(self.vip_threshold)),
            ctypes.c_int32(int(self.m_min)), ctypes.c_int32(int(self.m_max)),
            ctypes.c_int32(int(bool(self.autoscaling))),
            ctypes.c_int32(int(bool(self.elimination))),
            n_components=int(self.n_components), with_config=False,
        )
        del keep
        self._commit_fit(indices=_native._selected_indices(fields),
                         scores=fields.get("vip_scores"))
        return self


__all__ = [
    "VariableSelect",
    "SPA", "Stability", "UVE", "CARS", "RandomFrog", "SCARS", "GA", "PSO",
    "VISSA", "Shaving", "BVE", "REP", "IPW", "ST", "BiPLS", "SiPLS", "T2",
    "WVC", "WVCThreshold", "EMCUVE", "Randomization", "IRIV", "IRF", "VIPSPA",
]
