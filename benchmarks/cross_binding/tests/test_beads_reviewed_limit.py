"""The documented high-amplitude BEADS limit is recognized only for the exact measured configuration."""

from __future__ import annotations

import copy

import pytest

from benchmarks.cross_binding import spectral_live_evidence as live
from benchmarks.cross_binding import validation_limits as limits
from benchmarks.cross_binding.qualify_predict import store_array

UNIFORM = f"live-spectral/{limits.BEADS_ID}/uniform/beads"
# Exact maxima of the fresh e1168a37 receipt (live-baseline-limits/beads, SciPy 1.18.1, pybaselines 1.2.1).
NATIVE_DELTA = 0.001314889202831182
PYBASELINES_DELTA = 0.001631533025886256


def edge(left, right, status, delta, rtol=1e-7, atol=1e-6):
    return {"left": left, "right": right, "output": "output", "metric": "elementwise_allclose",
            "status": status, "rtol": rtol, "atol": atol, "max_absolute_delta": delta}


def uniform_row(**overrides):
    row = {
        "method": limits.BEADS_ID, "status": "fail", "canonical_reference": "spectral_reference",
        "scenario": {"id": UNIFORM, "parameters": dict(limits.BEADS_PARAMS),
                     "inputs": {"X": {"sha256": limits.BEADS_INPUT_SHA256["uniform"]}}},
        "operands": {
            "spectral_reference": {"symbol": "BEADS toolbox.beads", "status": "measured",
                                   "source_sha256": limits.BEADS_TOOLBOX_SHA256,
                                   "versions": dict(limits.BEADS_REFERENCE_VERSIONS)},
            "pybaselines": {"symbol": "pybaselines.Baseline.beads", "status": "measured",
                            "versions": dict(limits.BEADS_PYBASELINES_VERSIONS)},
        },
        "comparisons": [
            edge("native_c_abi", "spectral_reference", "divergence", NATIVE_DELTA),
            edge("python_roles", "native_c_abi", "pass", 0.0, rtol=0, atol=0),
            edge("pybaselines", "spectral_reference", "divergence", PYBASELINES_DELTA),
        ],
    }
    row.update(overrides)
    return row


def test_pinned_protocol_equals_the_producer_and_the_verified_receipt_protocol(tmp_path):
    assert limits.BEADS_PARAMS == live.BEADS_PARAMS
    assert limits.BEADS_TOLERANCE == live.BEADS_TOLERANCE
    assert limits.BEADS_TOOLBOX_SHA256 == live.BEADS_TOOLBOX_SHA256
    assert limits.BEADS_REFERENCE_VERSIONS["BEADS toolbox"] == live.BEADS_TOOLBOX_VERSION
    assert {name: store_array(tmp_path, live.beads_input(name))["sha256"] for name in limits.BEADS_INPUT_SHA256} \
        == limits.BEADS_INPUT_SHA256


def test_documented_uniform_cell_matches_for_n4m_and_for_pybaselines_with_one_shared_text():
    row = uniform_row()
    assert limits.native_numerical_limit(row) == limits.BEADS_LIMIT_NOTE
    assert limits.pybaselines_numerical_limit(row) == limits.BEADS_LIMIT_NOTE
    assert limits.library_numerical_limit(row, "pybaselines") == (limits.BEADS_LIMIT_NOTE, limits.BEADS_PYBASELINES_NOTE)
    # The measured deltas sit inside the documented windows with margin; they are not the windows' upper bounds.
    assert NATIVE_DELTA < limits.BEADS_NATIVE_DELTA_LIMIT and PYBASELINES_DELTA < limits.BEADS_PYBASELINES_DELTA_LIMIT


def test_recognition_never_edits_the_row_it_inspects():
    row = uniform_row()
    before = copy.deepcopy(row)
    limits.native_numerical_limit(row)
    limits.pybaselines_numerical_limit(row)
    assert row == before


def mutate(path, value):
    def apply(row):
        target = row
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = value
    return apply


def edge_delta(index, value):
    def apply(row):
        row["comparisons"][index]["max_absolute_delta"] = value
    return apply


def edge_tolerance(index):
    def apply(row):
        row["comparisons"][index].update(rtol=1e-5, atol=1e-3)
    return apply


SHARED_BREAKS = {
    "another dataset": mutate(("scenario", "id"), f"live-spectral/{limits.BEADS_ID}/gaussian/beads"),
    "a perturbed input": mutate(("scenario", "inputs", "X", "sha256"), "0" * 64),
    "another parameter": mutate(("scenario", "parameters", "max_iter"), 49),
    "another Octave": mutate(("operands", "spectral_reference", "versions", "Octave"), "9.2.0"),
    "another toolbox revision": mutate(("operands", "spectral_reference", "versions", "BEADS toolbox"), "2015-01-01"),
    "another toolbox archive": mutate(("operands", "spectral_reference", "source_sha256"), "1" * 64),
    "an unmeasured reference": mutate(("operands", "spectral_reference", "status"), "unmeasured"),
    "another method": mutate(("method",), "preprocessing.baselines.airpls"),
}


@pytest.mark.parametrize("name", SHARED_BREAKS)
def test_any_other_scenario_input_parameter_or_reference_version_gets_no_pointer(name):
    row = uniform_row()
    SHARED_BREAKS[name](row)
    assert limits.native_numerical_limit(row) is None
    assert limits.pybaselines_numerical_limit(row) is None


def test_native_pointer_requires_a_failure_inside_the_documented_window_at_the_strict_tolerance():
    for change in (edge_delta(0, limits.BEADS_NATIVE_DELTA_LIMIT * 1.001),   # a larger difference than studied
                   edge_delta(0, 0.0),                                         # no difference is not this limit
                   edge_tolerance(0)):                                         # a loosened tolerance is no evidence
        row = uniform_row()
        change(row)
        assert limits.native_numerical_limit(row) is None
    row = uniform_row(status="pass")
    assert limits.native_numerical_limit(row) is None
    row = uniform_row()
    row["comparisons"][0]["status"] = "pass"
    assert limits.native_numerical_limit(row) is None
    # A second failing edge (here the binding against the portable build) is a different failure.
    row = uniform_row()
    row["comparisons"][1].update(status="divergence", max_absolute_delta=1e-3)
    assert limits.native_numerical_limit(row) is None


def test_native_pointer_ignores_the_third_party_edge_and_the_reverse():
    row = uniform_row()
    row["comparisons"][2]["status"] = "pass"
    assert limits.native_numerical_limit(row) == limits.BEADS_LIMIT_NOTE
    assert limits.pybaselines_numerical_limit(row) is None
    row = uniform_row()
    row["comparisons"][0]["status"] = "pass"
    assert limits.pybaselines_numerical_limit(row) == limits.BEADS_LIMIT_NOTE


@pytest.mark.parametrize("environment", [
    {"pybaselines": "1.2.0", "numpy": "2.5.5", "scipy": "1.18.1"},
    {"pybaselines": "1.2.1", "numpy": "2.5.5", "scipy": "1.17.1"},
    {"pybaselines": "1.2.1", "numpy": "2.4.6", "scipy": "1.18.1"},
    {"pybaselines": "1.2.1", "numpy": "2.5.5"},
])
def test_pybaselines_pointer_requires_the_studied_environment(environment):
    row = uniform_row()
    row["operands"]["pybaselines"]["versions"] = environment
    assert limits.pybaselines_numerical_limit(row) is None
    assert limits.library_numerical_limit(row, "pybaselines") is None
    assert limits.native_numerical_limit(row) == limits.BEADS_LIMIT_NOTE


def test_pybaselines_pointer_requires_its_own_measured_window_and_symbol():
    for change in (edge_delta(2, limits.BEADS_PYBASELINES_DELTA_LIMIT * 1.001), edge_delta(2, 0.0), edge_tolerance(2),
                   mutate(("operands", "pybaselines", "symbol"), "pybaselines.Baseline.airpls"),
                   mutate(("operands", "pybaselines", "status"), "error")):
        row = uniform_row()
        change(row)
        assert limits.pybaselines_numerical_limit(row) is None
    assert limits.library_numerical_limit(uniform_row(), "sklearn") is None


# --- the SDK-pipeline side: the same limit may be attached to a staged SDK scenario only for the exact studied run ---------

SDK_KEY = (limits.BEADS_ID, "authors-toolbox-uniform")
SDK_DIGEST, SDK_OPERATOR, SDK_VERSIONS, SDK_PARAMS, SDK_REFERENCE_PARAMS, SDK_ATOL, SDK_BOUND, SDK_NOTE = limits.SDK_LIMITS[SDK_KEY]
FRESH_SDK_DELTA = 0.0009644031524658203   # the fresh e1168a37 run (float32 held-out spectra)


@pytest.fixture
def stager():
    from benchmarks.cross_binding import stage_spectral_sdk_preview as module
    return module


def sdk_stage(tmp_path, stager, monkeypatch, *, value=FRESH_SDK_DELTA, tolerance=SDK_ATOL, status="fail", digest=SDK_DIGEST,
              params=None, operator=SDK_OPERATOR, versions=None, reference_params=None, replay_value=None):
    """Stage one SDK BEADS scenario whose archives are served by stubs; return (catalog, call)."""
    import json

    comparison = {"status": status, "value": value, "metric": "Max absolute spectral difference"}
    delta = {"metric": comparison["metric"], "value": value, "tolerance": tolerance}
    case = {"id": SDK_KEY[1], "native": "n/binding.n4a", "reference": "n/reference.n4a", "comparison": comparison}
    scenario = {"id": SDK_KEY[1], "native": {"referenceDelta": delta}}
    catalog = {limits.BEADS_ID: {"cases": [case], "scenarios": [scenario]}}
    (tmp_path / limits.BEADS_ID).mkdir()
    (tmp_path / limits.BEADS_ID / "comparison-index.json").write_text(json.dumps({"cases": [{"id": SDK_KEY[1]}]}))
    archives = {
        "n/binding.n4a": {"datasetSha256": digest, "recipe": {"pipeline": [{"params": dict(params or SDK_PARAMS)}]},
                          "run": {"runtime": {}}},
        "n/reference.n4a": {"datasetSha256": digest, "run": {"runtime": dict(versions or SDK_VERSIONS[0])},
                            "recipe": {"pipeline": [{"operator": operator,
                                                     "params": dict(reference_params or SDK_REFERENCE_PARAMS)}]}},
    }
    monkeypatch.setattr(stager, "read_archive", lambda path, sdk, node: archives[path.relative_to(tmp_path).as_posix()])
    replay = {"tolerance": tolerance, "comparison": dict(comparison, value=replay_value if replay_value is not None else value)}
    monkeypatch.setattr(stager, "spectral_pair", lambda *args: ({"native": {"referenceDelta": delta}}, replay))
    return catalog, case, scenario


def attached(tmp_path, stager, monkeypatch, **change):
    catalog, case, scenario = sdk_stage(tmp_path, stager, monkeypatch, **change)
    case["reviewedLimit"] = scenario["reviewedLimit"] = "stale limit from an earlier staging"
    stager.verify_sdk_numerical_limits(tmp_path, catalog, None, "node")
    assert case.get("reviewedLimit") == scenario.get("reviewedLimit")
    # the recorded verdict and the exact delta are never edited
    assert case["comparison"]["status"] == change.get("status", "fail")
    return case.get("reviewedLimit")


def test_the_fresh_sdk_run_gets_the_documented_limit(tmp_path, stager, monkeypatch):
    assert attached(tmp_path, stager, monkeypatch) == limits.BEADS_LIMIT_NOTE == SDK_NOTE


@pytest.mark.parametrize("change", [
    {"versions": {"octave": "9.2.0", "beads_toolbox": "2014-10-29"}},                 # another Octave
    {"versions": {"octave": "10.3.0", "beads_toolbox": "2015-03-01"}},                # another toolbox revision
    {"versions": {"octave": "10.3.0"}},                                                # missing toolbox identity
    {"params": {**SDK_PARAMS, "max_iter": 49}},                                        # another iteration budget
    {"reference_params": {"lam_0": 0.2}},                                              # another reference call
    {"operator": "pybaselines.Baseline.beads"},                                        # another reference callable
    {"digest": "0" * 64},                                                              # another dataset
    {"value": SDK_BOUND * 1.01, "replay_value": SDK_BOUND * 1.01},                     # a larger difference than studied
    {"value": SDK_ATOL / 2, "replay_value": SDK_ATOL / 2},                             # inside tolerance is not this limit
    {"tolerance": 1e-3},                                                               # a loosened tolerance
    {"status": "pass"},                                                                # a passing scenario has no limit
])
def test_any_other_sdk_scenario_or_reference_version_keeps_its_plain_failure(tmp_path, stager, monkeypatch, change):
    assert attached(tmp_path, stager, monkeypatch, **change) is None


def test_a_staged_failure_that_does_not_replay_is_an_error_not_a_waived_limit(tmp_path, stager, monkeypatch):
    catalog, _, _ = sdk_stage(tmp_path, stager, monkeypatch, replay_value=FRESH_SDK_DELTA * 2)
    with pytest.raises(ValueError, match="disagrees with its archived spectra"):
        stager.verify_sdk_numerical_limits(tmp_path, catalog, None, "node")
