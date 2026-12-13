# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Closed, native selector dispatcher for portable n4m recipes.

Catalog method IDs and the portable ``*_select`` names of the historical
selector entry points both fit the catalog selector role through the public
libn4m C ABI. The ``*_select`` vocabulary is generated from the catalog and
the public header (``_legacy_generated.py``); no sklearn selector fallback or
host-language numerical selection is involved.
"""

from __future__ import annotations

import math
from typing import Any

from n4m._impl import native as _native
from n4m._impl.selection import _BaseSelector

from ._legacy_generated import LEGACY_SELECTORS


def _portable_value(name: str, kind: str, choices: tuple[str, ...], value: Any) -> Any:
    """Check a portable recipe value against the role parameter type.

    Booleans, integers and enum codes keep their exact JSON types; an enum
    accepts its label or the integer code of the historical entry point
    (the position of the label in the role's choice list).
    """
    if kind == "bool":
        if type(value) is not bool:
            raise ValueError(f"{name} must be a boolean")
        return value
    if kind == "int":
        if type(value) is not int:
            raise ValueError(f"{name} must be an integer")
        return value
    if kind == "enum":
        if type(value) is int and 0 <= value < len(choices):
            return choices[value]
        if value in choices:
            return value
        raise ValueError(
            f"{name} must be one of {', '.join(choices)} or its integer code"
        )
    if kind == "double":
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f"{name} must be finite numeric")
        return float(value)
    if kind.endswith("_array"):
        if not isinstance(value, (list, tuple)) or not value:
            raise ValueError(f"{name} must be a nonempty numeric array")
        return tuple(
            _portable_value(name, kind[: -len("_array")], (), v) for v in value
        )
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

    ``method`` is a catalog selector ID or a portable ``*_select`` name
    (``SELECTOR_METHODS``). Both fit the native catalog role, whose defaults
    apply to every omitted parameter.

    Catalog IDs accept the parameters and fit inputs of their role. A
    ``*_select`` name accepts the arguments of its historical C entry point,
    with enum arguments as labels or integer codes. Arguments without a
    published default (top-k and stochastic seeds of some selectors) must be
    explicit. ``n_components`` sets the role's component count where the
    entry point took one; ``None`` keeps the historical value 2 for a
    ``*_select`` name and the role default for a catalog ID. An explicit
    ``method_params["n_components"]`` takes precedence. Entry points with an
    internal-CV plan use ``min(3, n_samples // 2)`` contiguous folds, as R.
    """

    def __init__(
        self,
        method: str,
        n_components: int | None = None,
        method_params: dict[str, Any] | None = None,
    ) -> None:
        self.method = method
        self.n_components = n_components
        self.method_params = method_params

    def _arguments(self, n_samples: int) -> tuple[str, dict[str, Any]]:
        """Catalog role ID and role parameters for ``n_samples`` training rows."""
        if type(self.method) is not str:
            raise ValueError(f"unsupported n4m selector method: {self.method!r}")
        params = {} if self.method_params is None else self.method_params
        if not isinstance(params, dict) or any(type(key) is not str for key in params):
            raise ValueError("method_params must be a named mapping")
        if self.n_components is not None and (
            type(self.n_components) is not int or self.n_components < 1
        ):
            raise ValueError("n_components must be a positive integer")
        if self.method in LEGACY_SELECTORS:
            method_id, arguments, required, components, plan = LEGACY_SELECTORS[
                self.method
            ]
            if unknown := set(params) - arguments.keys():
                raise ValueError(
                    f"unsupported n4m selector parameters: {', '.join(sorted(unknown))}"
                )
            if missing := [name for name in required if name not in params]:
                raise ValueError(
                    f"{self.method} requires explicit {', '.join(missing)}"
                )
            cls = _catalog_selector(method_id)
            resolved = {
                arguments[name]: _portable_value(
                    name,
                    cls._param_types[arguments[name]],
                    getattr(cls, "_enum_choices", {}).get(arguments[name], ()),
                    value,
                )
                for name, value in params.items()
            }
            if components:
                resolved["n_components"] = (
                    2 if self.n_components is None else self.n_components
                )
            if plan:
                if n_samples < 4:
                    raise ValueError(
                        "selector validation plan requires at least 4 samples"
                    )
                resolved["cv"] = min(3, n_samples // 2)
            return method_id, resolved
        if "." not in self.method:
            raise ValueError(f"unsupported n4m selector method: {self.method!r}")
        cls = _catalog_selector(self.method)
        if unknown := set(params) - cls._param_types.keys():
            raise ValueError(
                f"unsupported n4m selector parameters: {', '.join(sorted(unknown))}"
            )
        resolved = dict(params)
        if self.n_components is not None and "n_components" in cls._param_types:
            resolved.setdefault("n_components", self.n_components)
        return self.method, resolved

    def fit(self, X: Any, y: Any = None, **fit_inputs: Any) -> Selector:
        if self.method in LEGACY_SELECTORS and fit_inputs:
            raise ValueError("named fit inputs require a catalog selector method ID")
        x = _native.as_f64_2d(X)
        method_id, params = self._arguments(x.shape[0])
        fitted = _catalog_selector(method_id)(**params).fit(X, y, **fit_inputs)
        self.n_features_in_ = fitted.n_features_in_
        self._commit_fit(indices=fitted.selected_indices_)
        return self


SELECTOR_METHODS = tuple(LEGACY_SELECTORS)

__all__ = ["SELECTOR_METHODS", "Selector"]
