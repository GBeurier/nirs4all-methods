"""Record and match public C ABI operands from live reference cohorts."""

from collections import defaultdict

import numpy as np
from measure import elapsed

from benchmarks.cross_binding import standalone_originals_capture as capture
from benchmarks.cross_binding.run_standalone_originals import matrix_of

SUPPORTED = {
    "X",
    "Y",
    "X_target",
    "sample_weight",
    "axis",
    "labels",
    "groups",
    "feature_groups",
    "blocks",
    "fold_ids",
    "draws",
}


def measured(method, callback):
    """Time the original callback and record a reproducible second observation."""
    actual, ms = elapsed(callback)
    from n4m import _ffi

    capture.EVENTS.clear()
    capture.ESTIMATORS.clear()
    restore = capture.install(_ffi.lib, {method})
    try:
        try:
            callback()
        except (
            ArithmeticError,
            AttributeError,
            KeyError,
            OSError,
            RuntimeError,
            TypeError,
            ValueError,
        ):
            return actual, ms, []
        return actual, ms, list(capture.EVENTS)
    finally:
        restore()
        capture.EVENTS.clear()
        capture.ESTIMATORS.clear()


def candidates(events):
    for event in events:
        if (
            event["status"]
            or not event.get("inputs")
            or not set(event["inputs"]) <= SUPPORTED
        ):
            continue
        if event["kind"] == "estimator_role" and event["op"] == "fit":
            if event["role"] not in ("transform", "predict"):
                continue
            request = {
                name: event[name]
                for name in ("method_id", "op", "params", "inputs", "eval")
            }
            request["roles"] = [event["role"]]
            yield request, {event["role"]: matrix_of(event["output"])}
        if event["kind"] == "procedure" and "folds" not in event:
            if "sample_weight" in event["inputs"] or "blocks" in event["inputs"]:
                continue
            request = {
                "op": "procedure",
                **{name: event[name] for name in ("method_id", "params", "inputs")},
            }
            yield (
                request,
                {
                    name: matrix_of(value["value"])
                    if value["kind"] == "double_matrix"
                    else np.asarray(value["value"])
                    for name, value in event["result"].items()
                    if value["kind"] != "string_vector"
                },
            )


def plan(events, observed, projected):
    """Choose actual ABI outputs that reproduce every reported field of this fixture."""
    requests = list(candidates(events))
    by_request = defaultdict(list)
    for name, actual in projected.items():
        actual = np.asarray(actual)
        original = np.asarray(observed[name]).reshape(actual.shape)
        multiplier = None
        if not np.array_equal(actual, original, equal_nan=True):
            same = np.array_equal(actual, -original, equal_nan=True)
            if same:
                multiplier = -1
            elif actual.ndim == 2:
                column_sign = np.where(np.sum(actual * original, axis=0) < 0, -1, 1)
                if np.array_equal(actual, original * column_sign, equal_nan=True):
                    multiplier = column_sign.tolist()
            if multiplier is None:
                return None
        matches = [
            (key != name, index, key)
            for index, (_, fields) in enumerate(requests)
            for key, value in fields.items()
            if value.size == original.size
            and np.array_equal(value.ravel(), original.ravel(), equal_nan=True)
        ]
        if not matches:
            return None
        _, index, key = min(matches)
        by_request[index].append(
            {
                "name": name,
                "source": key,
                "shape": list(actual.shape),
                "dtype": actual.dtype.name,
                **({"multiplier": multiplier} if multiplier is not None else {}),
            }
        )
    return [
        {"request": requests[index][0], "fields": fields}
        for index, fields in by_request.items()
    ]
