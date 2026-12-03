"""Replay the frozen external conversion cases through Python estimator roles."""
from __future__ import annotations

import numpy as np


def _unhex(values):
    if isinstance(values, list) and values and isinstance(values[0], list):
        return np.array([[float.fromhex(v) for v in row] for row in values])
    return np.array([float.fromhex(v) for v in values])


def _params(raw):
    return {
        key: [float.fromhex(v) for v in value] if isinstance(value, list) else value
        for key, value in raw.items()
    }



def prepare_replay(case: dict):
    """Prepare a fresh fit/transform call with the fixture already decoded."""
    from n4m.roles._base import _REGISTRY

    estimator = _REGISTRY[case["method_id"]]
    params = _params(case["params"])
    X = _unhex(case["X"])
    fit = {} if case["axis"] is None else {"axis": _unhex(case["axis"])}

    def run() -> tuple[np.ndarray, np.ndarray | None]:
        model = estimator(**params)
        got = model.fit(X, **fit).transform(X)
        axis = np.asarray(model.fit_result_["axis"]).ravel() if "expected_axis" in case else None
        return got, axis

    return run


def replay(case: dict) -> tuple[np.ndarray, np.ndarray | None]:
    return prepare_replay(case)()
