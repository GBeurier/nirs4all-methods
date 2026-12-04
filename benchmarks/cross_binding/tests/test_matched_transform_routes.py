"""Check the input scope and comparisons of the matched spectral transform routes."""

import numpy as np
import pytest

pytest.importorskip("nirs4all")

from benchmarks.cross_binding import run_matched_transform_routes
from benchmarks.cross_binding.run_matched_transform_routes import (
    BINARY32_TOLERANCE,
    EXACT,
    cohort,
    digest,
    edge,
    run_workers,
    sdk_run,
)
from benchmarks.cross_binding.run_transform_qualification import (
    Float64Transformer,
    transform_estimator,
)

FIT = np.arange(12.0).reshape(4, 3)
EVALUATE = np.arange(6.0).reshape(2, 3) + 0.5


def observed(*calls):
    return {
        "output": {},
        "route": {},
        "elapsed_ms": 1.0,
        "inputs": [
            {
                "call": call,
                "shape": list(values.shape),
                "raw_f64le_sha256": digest(values),
            }
            for call, values in calls
        ],
    }


@pytest.mark.parametrize(
    "calls",
    [
        (("fit", FIT), ("transform", np.vstack([FIT, EVALUATE]))),
        (("fit", FIT), ("transform", EVALUATE)),
    ],
)
def test_sdk_run_accepts_calibration_fit(calls):
    run = sdk_run(
        {"id": "python-binding", "role": "binding"},
        observed(*calls),
        {},
        "dev-release",
        FIT,
        EVALUATE,
        "case",
    )
    assert run["id"] == "python-binding-dev-release"
    assert [entry["call"] for entry in run["runtime"]["estimator_calls"]] == [
        call for call, _ in calls
    ]


@pytest.mark.parametrize(
    "calls",
    [
        # Fitting on held-out rows leaks the evaluation partition.
        (("fit", np.vstack([FIT, EVALUATE])), ("transform", EVALUATE)),
        (("fit", FIT),),
        (("fit", FIT), ("transform", EVALUATE[::-1])),
        (("fit", FIT), ("fit", FIT), ("transform", EVALUATE)),
    ],
)
def test_sdk_run_rejects_other_estimator_inputs(calls):
    with pytest.raises(ValueError, match="estimator inputs differ"):
        sdk_run(
            {"id": "python-reference", "role": "reference"},
            observed(*calls),
            {},
            None,
            FIT,
            EVALUATE,
            "case",
        )


def test_timed_workers_run_one_build_at_a_time(monkeypatch):
    order = []

    def worker(_work, label, build, items, _args):
        order.append(label)
        return {"runtime": build, "results": list(items)}

    monkeypatch.setattr(run_matched_transform_routes, "run_worker", worker)
    items = {"dev-release": [1, 2], "blas-on": [3]}
    results = run_workers(
        None, "sdk", {build: build for build in items}, items, None, parallel=False
    )
    assert order == ["sdk-dev-release", "sdk-blas-on"]
    assert [next(results["dev-release"]["results"]) for _ in range(2)] == [1, 2]
    assert results["blas-on"]["runtime"] == "blas-on"


def spectra(values, ids=("a", "b")):
    return {
        "outputs": [
            {
                "sample_ids": list(ids),
                "axis": [1.0, 2.0],
                "axis_unit": "cm-1",
                "values": np.asarray(values).tolist(),
            }
        ]
    }


def test_edge_rounds_binary64_operands_to_sdk_storage():
    exact = np.array([[0.1, 1.0 / 3.0], [2.0, -7.25]])
    stored = exact.astype(np.float32).astype(np.float64)
    runs = {"sdk": spectra(stored), "direct": spectra(exact)}
    assert edge(runs, "sdk", "direct", "k", EXACT)["status"] == "fail"
    assert (
        edge(runs, "sdk", "direct", "k", EXACT, binary32_right=True)["status"] == "pass"
    )

    adjacent = stored.astype(np.float32)
    adjacent[0, 1] = np.nextafter(adjacent[0, 1], np.float32(1))
    runs["neighbor"] = spectra(adjacent.astype(np.float64))
    assert edge(runs, "neighbor", "sdk", "k", BINARY32_TOLERANCE)["status"] == "pass"
    assert edge(runs, "neighbor", "sdk", "k", EXACT)["status"] == "fail"
    runs["shifted"] = spectra(stored * (1 + 4 * 2.0**-23))
    assert edge(runs, "shifted", "sdk", "k", BINARY32_TOLERANCE)["status"] == "fail"


def test_edge_requires_identical_sample_identities():
    runs = {"a": spectra([[1, 2], [3, 4]]), "b": spectra([[1, 2], [3, 4]], ("b", "a"))}
    with pytest.raises(ValueError, match="sample_ids"):
        edge(runs, "a", "b", "k", EXACT)


def test_float64_transformer_records_inputs_and_archived_ranges():
    Float64Transformer.input_digests = []
    try:
        scaler = transform_estimator(
            "sklearn.preprocessing.MinMaxScaler", {"feature_range": [-1, 2]}
        )
        Float64Transformer(scaler).fit(FIT.astype(np.float32)).transform(EVALUATE)
        records = Float64Transformer.input_digests
    finally:
        Float64Transformer.input_digests = None
    assert [(r["call"], r["raw_f64le_sha256"]) for r in records] == [
        ("fit", digest(FIT)),
        ("transform", digest(EVALUATE)),
    ]
    assert scaler.feature_range == (-1, 2)


def test_cohort_only_matches_supported_options():
    profiles = cohort()
    keys = [(profile.method, profile.variant) for profile in profiles]
    assert len(keys) == len(set(keys)) == 25
    for profile in profiles:
        assert profile.reference.startswith(("scipy.", "sklearn.", "numpy."))
        assert profile.binding_params.get("ddof", 0) == 0
        if profile.method.endswith("detrend"):
            order = profile.binding_params["polyorder"]
            assert profile.reference_params == {"type": ("constant", "linear")[order]}
