# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Clock only the operator calls of a direct typed diagnostic evaluation.

The direct diagnostic route decodes the fixture, dispatches to the Methods
binding or to the stock reference and encodes the fields it returns. Some
reference generators also rebuild every earlier scenario before they reach the
requested one. This module patches the callables that perform the operation
for one arm, so a clock covers those calls only: fixture decoding, other
scenarios, scientific controls and output encoding stay outside it.
"""

from __future__ import annotations

import importlib
from contextlib import contextmanager
from functools import partial, wraps
from time import perf_counter

BOUNDARY = (
    "Direct Python operator calls on decoded fixture arrays, excluding fixture "
    "decoding, other reference scenarios, controls and output encoding"
)
_DIAGNOSTIC = "benchmarks.cross_binding.run_diagnostic_qualification"
_SUPPLEMENTS = "benchmarks.cross_binding.sdk_diagnostic_supplements"
_LIVE = "benchmarks.cross_binding.diagnostic_live_cases"
# (module, attribute, starts_case): a call that starts a case discards the
# calls clocked for earlier scenarios of the same generator.
NATIVE = {
    "diagnostics.correlation_test": [(_LIVE, "binding", False)],
    "model_selection.relative_gain": [(_LIVE, "binding", False)],
    "diagnostics.explain.model_agnostic": [(_SUPPLEMENTS, "shap_outputs", False)],
    "diagnostics.hdbscan": [(_SUPPLEMENTS, "hdbscan_outputs", False)],
    "diagnostics.pca_monitor": [(_LIVE, "binding", False)],
    "diagnostics.explain.tree_shap": [(_DIAGNOSTIC, "binding", False)],
    "model_selection.fanova": [(_DIAGNOSTIC, "binding", False)],
    "model_selection.mixed_effects": [(_DIAGNOSTIC, "binding", False)],
}
REFERENCE = {
    "diagnostics.correlation_test": "live profile reference",
    "model_selection.relative_gain": [(_LIVE, "relative_gain_array", False)],
    "diagnostics.explain.model_agnostic": [(_SUPPLEMENTS, "shap_outputs", False)],
    "diagnostics.hdbscan": [(_SUPPLEMENTS, "hdbscan_outputs", False)],
    "diagnostics.pca_monitor": [("parity.generators.domain_shift_v1", "monitor_values", False)],
    "diagnostics.explain.tree_shap": "SHAP TreeExplainer",
    "model_selection.fanova": [("benchmarks.cross_binding.stock_fanova", "reference", False)],
    "model_selection.mixed_effects": [
        ("parity.generate_mixed_effects_reference", "live_mixed_effects_reference", True)
    ],
}


def supported(method: str) -> bool:
    """Whether both arms of this diagnostic have a declared operator boundary."""
    return method in NATIVE and method in REFERENCE


def _tree_shap_targets():
    from shap import TreeExplainer
    from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
    from sklearn.tree import DecisionTreeRegressor

    # The generator fits each model and derives its boosting offset first; the
    # reference operation starts when the explainer is built for that model and
    # includes its held-out predictions.
    predictors = {
        next(c for c in kind.__mro__ if "predict" in c.__dict__)
        for kind in (DecisionTreeRegressor, RandomForestRegressor, GradientBoostingRegressor)
    }
    return [
        (TreeExplainer, "__init__", True),
        (TreeExplainer, "shap_values", False),
        *((owner, "predict", False) for owner in predictors),
    ]


class OperatorClock:
    """Accumulate the outermost operator calls of the scenario being evaluated."""

    def __init__(self):
        self.elapsed_ms = 0.0
        self.calls = 0
        self._depth = 0

    def wrap(self, function, *, starts_case=False):
        @wraps(function)
        def clocked(*args, **kwargs):
            if self._depth:
                return function(*args, **kwargs)
            if starts_case:
                self.elapsed_ms, self.calls = 0.0, 0
            self._depth += 1
            started = perf_counter()
            try:
                return function(*args, **kwargs)
            finally:
                self.elapsed_ms += (perf_counter() - started) * 1000
                self.calls += 1
                self._depth -= 1

        return clocked

    @contextmanager
    def patch(self, method: str, arm: str, *, timing_reference=None):
        """Clock the declared operator calls of one arm while the context is active."""
        declared = (NATIVE if arm == "native" else REFERENCE).get(method)
        if declared is None:
            raise ValueError(f"No operator clock boundary is declared for {method}")
        restore = []
        if declared == "live profile reference":
            # The live profile builds its scenarios lazily and calls only the
            # requested scenario's reference closure.
            profiles = importlib.import_module(
                "benchmarks.cross_binding.sdk_diagnostic_profiles"
            )
            original = profiles.make_profile

            def make_profile(profile_method, label, x, implementation, packages, reference, params, **options):
                if timing_reference is not None and profile_method == method:
                    reference = partial(timing_reference, x.ravel(), options["target"], params)
                return original(
                    profile_method, label, x, implementation, packages,
                    self.wrap(reference), params, **options,
                )

            targets = []
            profiles.make_profile = make_profile
            restore.append((profiles, "make_profile", original))
        elif declared == "SHAP TreeExplainer":
            targets = _tree_shap_targets()
        else:
            targets = [
                (importlib.import_module(module), name, starts)
                for module, name, starts in declared
            ]
        for owner, name, starts_case in targets:
            original = owner.__dict__[name] if isinstance(owner, type) else getattr(owner, name)
            setattr(owner, name, self.wrap(original, starts_case=starts_case))
            restore.append((owner, name, original))
        try:
            yield self
        finally:
            for owner, name, original in reversed(restore):
                setattr(owner, name, original)
