"""Unit checks for the matched diagnostic host collector (no native runtime needed)."""

import numpy as np

from benchmarks.cross_binding import run_matched_diagnostic_hosts as matched


def test_host_wire_round_trips_binary64_and_int64_extremes():
    entry = matched.host_case({
        "id": "case", "method": matched.ARI, "x": np.array([[np.nextafter(0.0, 1.0)], [-np.inf]]),
        "params": {"labels_a": [-(2**63), 2**63 - 1], "labels_b": [0, 1]},
    })
    assert matched.from_hex(entry["x"]["data"])[0] == np.nextafter(0.0, 1.0)
    assert entry["labels_a"] == ["8000000000000000", "7fffffffffffffff"]
    assert entry["labels_a_decimal"] == [str(-(2**63)), str(2**63 - 1)]


def test_comparison_reports_bit_identity_and_tolerance():
    native = np.array([[1.0, np.nan, 3.0]])
    same = matched.compare(native.copy(), native, 0.0, 0.0)
    assert same["pass"] and same["bitwise_identical"] and same["max_abs"] == 0.0
    off = matched.compare(np.array([[1.0, np.nan, 3.0 + 4e-16]]), native, 0.0, 1e-16)
    assert not off["pass"] and not off["bitwise_identical"]
    assert not matched.compare(np.ones((1, 2)), native, 1.0, 1.0)["pass"]


def test_route_refusal_never_counts_as_agreement():
    native = {"status": "ok"}
    assert matched.outcome({"status": "refused"}, native, False) == "route_refused"
    assert matched.outcome({"status": "missing"}, native, False) == "fail"
    passing = {"status": "ok", "vs_native": {"pass": True}, "vs_reference": {"pass": False}}
    assert matched.outcome(passing, native, False) == "fail"
    # An input every route must refuse passes only when C++ and the host both refuse.
    assert matched.outcome({"status": "refused"}, {"status": "refused"}, True) == "refusal_matched"
    assert matched.outcome({"status": "ok"}, {"status": "refused"}, True) == "fail"


def test_compare_equal_infinities_differ_by_zero():
    inf = np.array([[np.inf, -np.inf, 1.0]])
    result = matched.compare(inf, inf.copy(), 0.0, 0.0)
    assert result["pass"] and result["bitwise_identical"] and result["max_abs"] == 0.0
    assert not matched.compare(np.array([[np.inf]]), np.array([[1e308]]), 0.0, 0.0)["pass"]
