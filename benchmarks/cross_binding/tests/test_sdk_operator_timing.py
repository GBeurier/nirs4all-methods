# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Operator boundaries and receipt merging of the cross-driver SDK operator timings."""

import subprocess
import sys
from types import SimpleNamespace

import pytest

pytest.importorskip("sklearn")

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline

from benchmarks.cross_binding import profile_sdk_operator_timing as timing


@pytest.fixture(autouse=True)
def sdk(monkeypatch):
    monkeypatch.setitem(sys.modules, "nirs4all", SimpleNamespace(run=lambda: None))


class Operator(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        self.transform(X)  # nested call stays inside the outer clock
        return self

    def transform(self, X):
        return X


class Other(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X


class Adapter(BaseEstimator):
    def __init__(self, inner):
        self.inner = inner

    def fit(self, X, y=None):
        self.inner.fit(X)
        return self


def _clocked(spec, action):
    clock = timing.Clock()
    with timing.instrumented(clock, spec):
        action()
    return {name.split(".", 1)[1]: len(rows) for name, rows in clock.calls.items() if name.startswith("operator.")}


def test_estimator_clock_counts_outermost_calls_of_the_operator_type_only():
    spec = timing._estimator([Operator], operator="op")
    calls = _clocked(spec, lambda: (Operator().fit_transform([[1.0]]), Other().fit([[1.0]])))
    # fit_transform calls fit, which calls transform: one outer call is clocked.
    assert calls == {"fit_transform": 1}


def test_adapter_gate_ignores_calls_made_outside_the_declared_adapter():
    spec = timing._estimator([Operator], [Adapter], operator="op")
    calls = _clocked(spec, lambda: (Operator().fit([[1.0]]), Adapter(Operator()).fit([[1.0]])))
    assert calls == {"fit": 1}


def test_conditional_scikit_learn_methods_are_clocked_and_restored():
    pipeline = make_pipeline(PCA(n_components=1), LinearRegression())
    pipeline.fit([[0.0, 1.0], [1.0, 0.0], [2.0, 2.0]], [0.0, 1.0, 2.0])
    original = type(pipeline).__dict__["predict"].fn
    calls = _clocked(timing._estimator([type(pipeline)], operator="pipeline"),
                     lambda: pipeline.predict([[1.0, 1.0]]))
    assert calls == {"predict": 1}
    assert type(pipeline).__dict__["predict"].fn is original


def test_function_clock_restarts_at_a_case_start_and_flags_processes():
    module = type(sys)("generator")
    module.start = lambda: None
    module.compute = lambda: subprocess.run([sys.executable, "-c", "pass"], check=True)
    clock = timing.Clock()
    spec = timing._function([(module, "start", True), (module, "compute", False)], operator="f")
    with timing.instrumented(clock, spec):
        module.compute()  # an earlier scenario of the generator
        module.start()
        module.compute()
    assert len(clock.calls["operator.call"]) == 2
    assert clock.spawned  # a separate process ran inside the operator clock


def test_reference_closures_returning_stored_values_are_recognized():
    expected = [[1.0]]

    def compute(x):
        return x

    assert timing.precomputed(lambda expected=expected: expected)
    assert not timing.precomputed(lambda x=expected: compute(x))


def test_equal_work_accepts_one_augment_call_for_fit_then_transform():
    assert timing._work("augmentation", "binding", {"augment": 2}) == {"fit": 2, "transform": 2}
    assert timing._work("classification", "binding", {"fit": 1, "predict": 2, "decision_function": 1}) == {
        "fit": 1, "predict": 2,
    }
    assert timing._work("prediction", "binding", {"fit": 1, "decision_function": 1}) == {
        "fit": 1, "decision_function": 1,
    }


def _bundle(library, cases):
    return {
        "schema": timing.SCHEMA, "campaign_sha256": "c", "sdk_timings_sha256": "s",
        "nirs4all_version": "v", "native_library_sha256": library, "host": {}, "timing_scope": "t",
        "cases": cases,
    }


def _case(method, ms):
    return {"method": method, "fixture": "f", "fixture_sha256": "h", "binding": "b", "reference": "r",
            "samples": 3, "arms": {"binding": {"operator_ms": ms}}}


def test_merge_keeps_earlier_cases_and_binds_other_libraries():
    merged = timing.merge([
        _bundle("lib-a", [_case("m", 1.0)]),
        _bundle("lib-b", [_case("m", 2.0), _case("n", 3.0)]),
    ])
    cases = {case["method"]: case for case in merged["cases"]}
    assert cases["m"]["arms"]["binding"]["operator_ms"] == 1.0
    assert cases["n"]["native_library_sha256"] == "lib-b"
    assert "native_library_sha256" not in cases["m"]
    with pytest.raises(ValueError, match="other campaigns"):
        timing.merge([_bundle("lib-a", []), {**_bundle("lib-a", []), "sdk_timings_sha256": "x"}])
