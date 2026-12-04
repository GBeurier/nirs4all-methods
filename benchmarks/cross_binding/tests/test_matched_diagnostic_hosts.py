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
    assert matched.outcome(passing, native, False) == "pass"
    # An input every route must refuse passes only when C++ and the host both refuse.
    assert matched.outcome({"status": "refused"}, {"status": "refused"}, True) == "refusal_matched"
    assert matched.outcome({"status": "ok"}, {"status": "refused"}, True) == "fail"


def test_compare_equal_infinities_differ_by_zero():
    inf = np.array([[np.inf, -np.inf, 1.0]])
    result = matched.compare(inf, inf.copy(), 0.0, 0.0)
    assert result["pass"] and result["bitwise_identical"] and result["max_abs"] == 0.0
    assert not matched.compare(np.array([[np.inf]]), np.array([[1e308]]), 0.0, 0.0)["pass"]


def _fanova_row(p: int, pairs: np.ndarray) -> np.ndarray:
    summary = np.array([0, 32, p, 12, 12, 40, 4.1, 1e-17, 0, 0, 1], float)
    return np.concatenate([np.arange(2 * p, dtype=float) / 10, pairs.ravel(), summary])


def test_fanova_canonical_form_is_reversible_and_checks_the_mirror():
    from benchmarks.cross_binding import matched_witness_replays as replays

    p = 3
    full = np.full((p, p, 2), np.nan)
    upper = np.triu_indices(p, 1)
    full[upper] = full[upper[1], upper[0]] = np.array([[0.1, 0.01], [0.2, 0.02], [0.3, 0.03]])
    canonical, check = replays.canonical_fanova(_fanova_row(p, full))
    assert check["layout"] == "full_pair_array" and check["valid"]
    assert canonical.size == 2 * p + p * (p - 1) + 11
    np.testing.assert_array_equal(canonical[2 * p:2 * p + 6], [0.1, 0.01, 0.2, 0.02, 0.3, 0.03])
    # The unique-pair listing of the bindings is canonical as printed, with the same values.
    listed, listed_check = replays.canonical_fanova(canonical)
    assert listed_check == {"form": replays.FANOVA_FORM, "layout": "unique_pairs", "valid": True}
    assert listed.view("<u8").tolist() == canonical.view("<u8").tolist()
    # A mirrored cell one ulp off, a value on the diagonal or a padded listing is not reducible.
    for i, j in ((1, 0), (2, 2)):
        broken = full.copy()
        broken[i, j, 0] = np.nextafter(0.1, 1.0) if i != j else 0.0
        assert not replays.canonical_fanova(_fanova_row(p, broken))[1]["valid"]
    padded = np.full((p, p, 2), np.nan)
    padded[upper] = full[upper]
    assert not replays.canonical_fanova(_fanova_row(p, padded))[1]["mirror_bitwise_equal"]
    assert replays.canonical_fanova(np.ones(12))[1]["layout"] == "unrecognized"


def test_canonical_rows_rewrite_the_compared_row_and_keep_the_raw_one():
    from benchmarks.cross_binding import matched_witness_replays as replays

    full = np.full((2, 2, 2), np.nan)
    full[0, 1] = full[1, 0] = [0.25, 0.5]
    hexes = " ".join(np.float64(v).byteswap().tobytes().hex() for v in _fanova_row(2, full))
    rows = replays.canonical_rows(replays.parse_rows(
        f"FANOVA interaction {hexes}\nFANOVA backend_off 0000000000000000\n", "FANOVA "), "FANOVA ")
    row = rows["interaction"]
    assert row["raw_values"].shape == (1, 23) and row["values"].shape == (1, 17)
    assert row["parsed"][0] == "interaction" and len(row["parsed"]) == 18
    assert row["parsed"][5] == np.float64(0.25).byteswap().tobytes().hex()
    assert "canonicalization" not in rows["backend_off"]


def test_documented_limits_are_never_agreement():
    native = {"status": "ok"}
    differs = {"status": "ok", "vs_native": {"pass": False}, "exact_row_match": False}
    assert matched.outcome(differs, native, False) == "fail"
    assert matched.outcome({**differs, "runtime_limit": "rng"}, native, False) == "runtime_limit"
    assert matched.outcome({**differs, "api_limit": "api"}, native, False) == "api_limit"
