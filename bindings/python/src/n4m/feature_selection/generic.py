# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Closed, native selector dispatcher for portable n4m recipes.

The argument order and defaults mirror the R ``n4m_method`` C dispatcher.
Each fit calls the public libn4m C ABI; no sklearn selector fallback or
host-language numerical selection is involved.
"""

from __future__ import annotations

import ctypes
import math
from typing import Any

import numpy as np

from n4m._impl import native as _native
from n4m._impl.selection import _BaseSelector, _check_X_y

_WIDTH = "input_width"
_REQUIRED = "required"

# Ordered ABI arguments: (name, scalar type, native dispatcher default).
# ``required`` is stricter than the C API for top_k and stochastic seeds:
# portable recipes must state these values explicitly.
_SPECS: dict[str, tuple[tuple[str, str, Any], ...]] = {
    "spa_select": (
        ("m_min", "int", 1),
        ("m_max", "code", 0),
        ("autoscaling", "bool", False),
        ("elimination", "bool", True),
    ),
    "cars_select": (
        ("n_folds", "int", 5),
        ("pretreatment", "code", 0),
        ("n_runs", "int", 50),
        ("lv_rule", "code", 0),
        ("cv_order", "code", 0),
        ("seed", "seed", _REQUIRED),
    ),
    "interval_select": (("interval_width", "int", 10), ("step", "int", 1)),
    "stability_select": (
        ("pretreatment", "code", 0),
        ("n_runs", "int", 1000),
        ("ratio", "float", 0.75),
        ("top_k", "int", _REQUIRED),
        ("seed", "seed", _REQUIRED),
    ),
    "uve_select": (
        ("noise_features", "int", _WIDTH),
        ("noise_scale", "float", 1e-10),
        ("noise_seed", "seed", _REQUIRED),
    ),
    "random_frog_select": (
        ("pretreatment", "code", 0),
        ("n_iterations", "int", 10000),
        ("initial_size", "int", 2),
        ("top_k", "int", _REQUIRED),
        ("seed", "seed", _REQUIRED),
    ),
    "scars_select": (
        ("n_folds", "int", 5),
        ("pretreatment", "code", 0),
        ("n_loops", "int", 50),
        ("n_monte_carlo", "int", 100),
        ("sample_ratio", "float", 0.7),
        ("lv_rule", "code", 0),
        ("cv_order", "code", 0),
        ("seed", "seed", _REQUIRED),
    ),
    "ga_select": (
        ("autoscaling", "code", 2),
        ("n_deletion_groups", "int", 5),
        ("population_size", "int", 30),
        ("initial_variables_mean", "float", 5.0),
        ("max_variables", "int", 30),
        ("mutation_probability", "float", 0.01),
        ("crossover_probability", "float", 0.5),
        ("backward_frequency", "int", 100),
        ("n_runs", "int", 100),
        ("max_components", "int", 15),
        ("n_evaluations", "int", 200),
        ("seed", "seed", _REQUIRED),
    ),
    "pso_select": (
        ("n_swarm", "int", 30),
        ("n_iterations", "int", 50),
        ("w", "float", 0.729),
        ("c1", "float", 1.494),
        ("c2", "float", 1.494),
        ("v_max", "float", 4.0),
        ("seed", "seed", _REQUIRED),
    ),
    "vissa_select": (
        ("n_folds", "int", 5),
        ("pretreatment", "code", 0),
        ("n_submodels", "int", 5000),
        ("ratio", "float", 0.05),
        ("seed", "seed", _REQUIRED),
    ),
    "shaving_select": (
        ("method", "code", 0),
        ("prop", "float", 0.2),
        ("min_left", "float", 2.0),
        ("comp_type", "code", 0),
        ("n_segments", "int", 10),
        ("seed", "seed", _REQUIRED),
    ),
    "bve_select": (
        ("ratio", "float", 0.75),
        ("vip_threshold", "float", 1.0),
        ("seed", "seed", _REQUIRED),
    ),
    "t2_select": (
        ("alpha_thresholds", "vector", [0.2, 0.15, 0.1, 0.05, 0.01]),
        ("ratio", "float", 0.75),
        ("seed", "seed", _REQUIRED),
    ),
    "wvc_select": (("top_k", "int", _REQUIRED), ("normalize", "bool", True)),
    "wvc_threshold_select": (
        ("normalize", "bool", True),
        ("threshold", "float", 0.5),
    ),
    "emcuve_select": (
        ("sample_size", "code", 0),
        ("n_runs", "int", 100),
        ("noise_features", "code", 0),
        ("noise_scale", "float", 1e-10),
        ("noise_seed", "seed", _REQUIRED),
        ("n_ensembles", "int", 10),
        ("vote_threshold", "float", 0.5),
        ("threshold_mode", "code", 0),
    ),
    "randomization_select": (
        ("n_permutations", "int", 100),
        ("randomization_seed", "seed", _REQUIRED),
        ("alpha", "float", 0.05),
    ),
    "bipls_select": (("n_intervals", "int", 10), ("min_intervals", "int", 1)),
    "sipls_select": (("interval_width", "int", 10), ("combination_size", "int", 2)),
    "rep_select": (
        ("ratio", "float", 0.75),
        ("vip_threshold", "float", 1.0),
        ("n_repeats", "int", 3),
        ("seed", "seed", _REQUIRED),
    ),
    "ipw_select": (
        ("n_iterations", "int", 10),
        ("threshold", "float", 0.01),
        ("scale", "bool", True),
        ("seed", "seed", _REQUIRED),
    ),
    "st_select": (
        ("shrink", "vector", [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]),
        ("n_segments", "int", 10),
        ("seed", "seed", _REQUIRED),
    ),
    "iriv_select": (
        ("n_folds", "int", 5),
        ("pretreatment", "code", 0),
        ("seed", "seed", _REQUIRED),
    ),
    "irf_select": (
        ("pretreatment", "code", 0),
        ("n_iterations", "int", 1000),
        ("window_size", "int", 10),
        ("initial_intervals", "int", 20),
        ("seed", "seed", _REQUIRED),
    ),
    "vip_spa_select": (
        ("vip_threshold", "float", 1.0),
        ("m_min", "int", 1),
        ("m_max", "code", 0),
        ("autoscaling", "bool", False),
        ("elimination", "bool", True),
    ),
}

# The selectors following a published implementation take their parameters
# directly, without a config or a validation plan.
_PUBLISHED = {
    "bve_select",
    "rep_select",
    "ipw_select",
    "st_select",
    "cars_select",
    "random_frog_select",
    "stability_select",
    "irf_select",
    "iriv_select",
    "scars_select",
    "ga_select",
    "vissa_select",
    "shaving_select",
    "t2_select",
    "wvc_threshold_select",
}
_NO_PLAN = {
    "emcuve_select",
    "spa_select",
    "wvc_select",
    "randomization_select",
    "vip_spa_select",
} | _PUBLISHED
# SPA family: no config, and null X_val / Y_val (leave-one-out cross-validation).
_SPA = {"spa_select", "vip_spa_select"}
_NO_CONFIG = {"wvc_select"} | _PUBLISHED | _SPA
# No-config selectors whose first ABI argument is not n_components.
_NO_COMPONENTS_ARGUMENT = {"ga_select", "spa_select"}
# Selectors whose ABI 2.29 entry point carries the suffix _v2 (the unsuffixed
# ABI <= 2.28 symbol refuses).
_V2 = _PUBLISHED | _SPA | {"uve_select", "emcuve_select", "bipls_select"}
_SEED_MAX = 2**31 - 1  # R's current public constructor stores signed integers.


def _validate_value(name: str, kind: str, value: Any) -> Any:
    if kind in {"int", "seed", "code"}:
        if (
            type(value) is not int
            or value < (1 if kind == "int" else 0)
            or value > _SEED_MAX
        ):
            raise ValueError(
                f"{name} must be a bounded {'positive' if kind == 'int' else 'nonnegative'} integer"
            )
        return value
    if kind == "bool":
        if type(value) is not bool:
            raise ValueError(f"{name} must be a boolean")
        return value
    if kind == "float":
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f"{name} must be finite numeric")
        return float(value)
    if kind == "vector":
        if not isinstance(value, (list, tuple)) or not value:
            raise ValueError(f"{name} must be a nonempty numeric array")
        return [_validate_value(name, "float", item) for item in value]
    raise RuntimeError(f"unrecognized selector parameter type {kind}")


def _catalog_selector(method: str):
    from n4m.roles import method_class
    from n4m.roles._base import NativeSelector

    cls = method_class(method)
    if not issubclass(cls, NativeSelector):
        raise ValueError(f"unsupported n4m selector method: {method!r}")
    return cls


class Selector(_BaseSelector):
    """Native n4m selector with a closed, portable method vocabulary.

    Catalog method IDs accept the parameters and fit inputs of their native
    selector role. An explicit ``method_params["n_components"]`` overrides the
    convenience argument and follows the active profile.

    For legacy ``*_select`` names, ``method_params`` keys match the C ABI
    argument names. Every stochastic seed and top-k/threshold input is explicit; omitted optional arguments
    use the same C dispatcher defaults as the R ``n4m_method`` binding.
    Up to three contiguous native validation folds are used where required;
    small datasets use the same ``min(3, floor(n_samples / 2))`` rule as R.
    """

    def __init__(
        self,
        method: str,
        n_components: int = 2,
        method_params: dict[str, Any] | None = None,
    ) -> None:
        self.method = method
        self.n_components = n_components
        self.method_params = method_params

    def _arguments(
        self, width: int
    ) -> tuple[dict[str, Any], list[Any], list[np.ndarray]]:
        if type(self.method) is not str:
            raise ValueError(f"unsupported n4m selector method: {self.method!r}")
        params = {} if self.method_params is None else self.method_params
        if not isinstance(params, dict) or any(type(key) is not str for key in params):
            raise ValueError("method_params must be a named mapping")
        if self.method not in _SPECS:
            if "." not in self.method:
                raise ValueError(f"unsupported n4m selector method: {self.method!r}")
            cls = _catalog_selector(self.method)
            parameter_types = cls._param_types
            if unknown := set(params) - parameter_types.keys():
                raise ValueError(f"unsupported n4m selector parameters: {', '.join(sorted(unknown))}")
            resolved = dict(params)
            if self.n_components != 2 and "n_components" in parameter_types:
                resolved.setdefault("n_components", self.n_components)
            return resolved, [], []
        if (
            type(self.n_components) is not int
            or self.n_components < 1
            or self.n_components > min(width, _SEED_MAX)
        ):
            raise ValueError("n_components exceeds the input width")
        spec = _SPECS[self.method]
        allowed = {name for name, _, _ in spec}
        if set(params) - allowed:
            raise ValueError("unsupported n4m selector parameter")
        resolved: dict[str, Any] = {}
        arguments: list[Any] = []
        buffers: list[np.ndarray] = []
        for name, kind, default in spec:
            if name in params:
                value = params[name]
            elif default == _REQUIRED:
                raise ValueError(f"{self.method} requires explicit {name}")
            elif default == _WIDTH:
                value = width
            else:
                value = default
            value = _validate_value(name, kind, value)
            resolved[name] = value
            if kind == "vector":
                buffer = np.ascontiguousarray(value, dtype=np.float64)
                buffers.append(buffer)
                arguments.extend(
                    (
                        buffer.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                        ctypes.c_int64(buffer.size),
                    )
                )
            elif kind == "float":
                arguments.append(ctypes.c_double(value))
            elif kind == "seed":
                arguments.append(ctypes.c_uint64(value))
            else:
                arguments.append(ctypes.c_int32(int(value)))
        if self.method in _NO_CONFIG and self.method not in _NO_COMPONENTS_ARGUMENT:
            arguments.insert(0, ctypes.c_int32(self.n_components))
        for key in (
            "top_k",
            "min_features",
            "min_size",
            "max_size",
            "max_features",
            "initial_size",
            "min_selected",
            "interval_width",
        ):
            if key in resolved and resolved[key] > width:
                raise ValueError(f"{key} exceeds input width")
        if (
            "min_size" in resolved
            and "max_size" in resolved
            and resolved["min_size"] > resolved["max_size"]
        ):
            raise ValueError("min_size exceeds max_size")
        if (
            "min_features" in resolved
            and "max_features" in resolved
            and resolved["min_features"] > resolved["max_features"]
        ):
            raise ValueError("min_features exceeds max_features")
        return resolved, arguments, buffers

    def fit(self, X: Any, y: Any = None, **fit_inputs: Any) -> Selector:
        if isinstance(self.method, str) and "." in self.method:
            x = _native.as_f64_2d(X)
            params, _, _ = self._arguments(x.shape[1])
            fitted = _catalog_selector(self.method)(**params).fit(X, y, **fit_inputs)
            self.n_features_in_ = fitted.n_features_in_
            self._commit_fit(indices=fitted.selected_indices_)
            return self
        if fit_inputs:
            raise ValueError("named fit inputs require a catalog selector method ID")
        X_arr, y_arr = _check_X_y(self, X, y)
        if (
            y_arr.ndim != 1
            or y_arr.shape[0] != X_arr.shape[0]
            or not np.isfinite(X_arr).all()
            or not np.isfinite(y_arr).all()
        ):
            raise ValueError("selector requires finite aligned one-dimensional targets")
        if self.method not in _NO_PLAN and X_arr.shape[0] < 4:
            raise ValueError("selector validation plan requires at least 4 samples")
        _, arguments, buffers = self._arguments(X_arr.shape[1])
        if self.method in _SPA:
            arguments[:0] = [None, None]
        fields = _native._run_select(
            f"n4m_feature_selection_{self.method}"
            + ("_v2" if self.method in _V2 else ""),
            X_arr,
            y_arr,
            *arguments,
            n_components=self.n_components,
            plan_folds=(
                None if self.method in _NO_PLAN else min(3, X_arr.shape[0] // 2)
            ),
            with_config=self.method not in _NO_CONFIG,
        )
        del buffers  # Keep vector argument backing arrays alive through the ABI call.
        indices = _native._selected_indices(fields)
        if (
            indices.ndim != 1
            or (indices.size == 0 and self.method != "emcuve_select")
            or len(np.unique(indices)) != indices.size
            or np.any(indices < 0)
            or np.any(indices >= X_arr.shape[1])
        ):
            raise ValueError("native selector returned invalid selected_indices")
        self._commit_fit(indices=indices)
        return self


SELECTOR_METHODS = tuple(_SPECS)

__all__ = ["SELECTOR_METHODS", "Selector"]
