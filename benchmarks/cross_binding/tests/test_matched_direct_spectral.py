# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Host-free checks of the matched-direct spectral cohort: admission, typing, exactness and the receipt."""

import hashlib
import json
import os
import struct
from pathlib import Path

import numpy as np
import pytest

from benchmarks.cross_binding import run_matched_direct_spectral_hosts as cohort
from benchmarks.cross_binding.run_matched_diagnostic_hosts import store

METHOD = "preprocessing.scaling.demo"
ENTRY = {
    "method_id": METHOD,
    "roles": ["transformer"],
    "params": [
        {"name": "scale", "type": "double"},
        {"name": "order", "type": "int"},
        {"name": "centered", "type": "bool"},
        {"name": "mode", "type": "enum", "choices": ["a", "b"]},
        {"name": "grid", "type": "double_array"},
    ],
}


def cell_of(identifier="live-spectral/demo/a", **overrides):
    cell = {"method": METHOD, "operation": "fit_transform", "scenario": {"id": identifier, "inputs": {"X": {}}}}
    return {**cell, **overrides}


def test_admission_names_the_group_of_every_entry_that_is_not_the_generic_transform_role():
    methods = {
        METHOD: ENTRY,
        "models.pls.demo": {**ENTRY, "method_id": "models.pls.demo", "roles": ["regressor"]},
        "preprocessing.resampling.resampler": {**ENTRY, "method_id": "preprocessing.resampling.resampler"},
    }
    classify = lambda **change: cohort.classify(cell_of(**change), methods)[0]
    assert classify() == "admitted"
    assert classify(operation="augment") == "operation"
    assert classify(operation="get_mask") == "operation"
    assert classify(method="preprocessing.feature_selection.spectral_encoding") == "dedicated_entry"
    assert classify(method="models.pls.demo") == "role"
    assert classify(method="preprocessing.resampling.resampler") == "output_axis"
    unsupported = cell_of(scenario={"id": "x", "inputs": {"X": {}, "y_eval": {}}})
    assert cohort.classify(unsupported, methods)[0] == "input"


def test_selection_follows_the_method_the_family_or_everything_and_reports_the_rest():
    other = "preprocessing.baselines.demo"
    methods = {METHOD: ENTRY, other: {**ENTRY, "method_id": other}}
    cells = [cell_of("a"), cell_of("b", method=other), cell_of("c", operation="diagnostic"),
             cell_of("d", method="preprocessing.scaling.unknown")]
    chosen, refused = cohort.select(cells, methods, [METHOD], [], False)
    # A selected method contributes all its cells: the others are reported with their group, never run.
    assert [c["scenario"]["id"] for c in chosen] == ["a"]
    assert [(row["scenario"], row["group"]) for row in refused] == [("c", "operation")]
    chosen, _ = cohort.select(cells, methods, [], ["preprocessing.baselines"], False)
    assert [c["scenario"]["id"] for c in chosen] == ["b"]
    chosen, refused = cohort.select(cells, methods, [], [], True)
    assert [c["scenario"]["id"] for c in chosen] == ["a", "b"]
    assert {(row["scenario"], row["group"]) for row in refused} == {("c", "operation"), ("d", "dedicated_entry")}


def test_parameters_are_typed_by_the_manifest_and_a_mistyped_value_is_refused():
    typed = cohort.typed_params(ENTRY, {"scale": 2, "order": 3, "centered": True, "mode": "b", "grid": [0.1, 2]})
    by_name = {item["name"]: item for item in typed}
    assert struct.unpack(">d", bytes.fromhex(by_name["scale"]["bits"])) == (2.0,)        # an int literal of a double
    assert by_name["order"]["int"] == 3 and by_name["centered"]["bool"] and by_name["mode"]["text"] == "b"
    assert [struct.unpack(">d", bytes.fromhex(bits))[0] for bits in by_name["grid"]["list"]] == [0.1, 2.0]
    for bad in ({"scale": True}, {"order": 1.5}, {"centered": 1}, {"mode": "c"}, {"unknown": 1}):
        with pytest.raises(ValueError):
            cohort.typed_params(ENTRY, bad)


def test_agreement_is_bit_identity_not_a_tolerance():
    one = np.array([1.0, 0.0, np.nan])
    assert cohort.bits_equal(one, one.copy())
    assert not cohort.bits_equal(one, np.array([1.0, -0.0, np.nan]))                      # the sign of zero
    assert not cohort.bits_equal(one, np.array([np.nextafter(1.0, 2.0), 0.0, np.nan]))    # one ulp
    assert not cohort.bits_equal(one, one[:2])
    assert cohort.bits_equal(np.array([np.nan]), np.array([-np.nan]))                     # any NaN is a NaN


def archive_with(tmp_path, x, rows_eval=None):
    archive = tmp_path / "archive"
    archive.mkdir(parents=True, exist_ok=True)
    inputs = {"X": store(archive, x)}
    if rows_eval is not None:
        inputs["X_eval"] = store(archive, rows_eval)
    return archive, inputs


def test_the_hosts_receive_the_receipts_own_bytes_and_a_negative_control_alters_only_their_request(tmp_path):
    x = np.arange(12.0).reshape(3, 4) * 0.1
    archive, inputs = archive_with(tmp_path, x)
    cell = cell_of(scenario={"id": "live-spectral/demo/a", "inputs": inputs,
                             "parameters": {"scale": 0.1, "order": 2}})
    request, info = cohort.write_case(tmp_path / "work", archive, cell, ENTRY, None)
    assert Path(request["files"]["x"]).read_bytes() == x.astype("<f8").tobytes()
    assert info["record"]["files_sha256"]["X"] == hashlib.sha256(x.astype("<f8").tobytes()).hexdigest()
    assert (request["rows"], request["x_cols"], request["eval_rows"]) == (3, 4, 3)
    assert request["files"]["x_eval"] == "" and request["files"]["y"] == ""

    reversed_request, again = cohort.write_case(tmp_path / "reversed", archive, cell, ENTRY, "reverse-rows")
    assert Path(reversed_request["files"]["x"]).read_bytes() == x[::-1].astype("<f8").tobytes()
    assert np.array_equal(again["arrays"]["X"], x)              # the C++ operand still takes the recorded rows

    moved, record = cohort.write_case(tmp_path / "moved", archive, cell, ENTRY, "perturb-parameter")[0], None
    original = {item["name"]: item for item in request["params"]}
    changed = {item["name"]: item for item in moved["params"]}
    assert changed["scale"]["bits"] != original["scale"]["bits"] and changed["order"] == original["order"]
    assert record is None


def test_a_crashed_host_batch_is_split_until_the_failing_case_is_alone(monkeypatch, tmp_path):
    calls = []

    def run_family(family, settings, folder, cases, **kwargs):
        calls.append([case["id"] for case in cases])
        if any(case["id"] == "bad" for case in cases):
            if len(cases) > 1:
                return {"runtime": None, "cases": [], "process": {"returncode": -11}}
            return {"runtime": None, "cases": [], "process": {"returncode": -11}}
        return {"runtime": {"family": family}, "cases": [{"id": c["id"], "status": "ok"} for c in cases],
                "process": {"returncode": 0}}

    monkeypatch.setattr(cohort.hosts, "run_family", run_family)
    requests = [{"id": name, "output": str(tmp_path / f"{name}.bin")} for name in ("a", "b", "bad", "c")]
    result = cohort.run_hosts({}, tmp_path, requests, ["rust-linked"], {})["rust-linked"]
    assert sorted(row["id"] for row in result["cases"]) == ["a", "b", "c"]       # "bad" has no result of its own
    assert ["bad"] in calls and calls[0] == ["a", "b", "bad", "c"]
    assert cohort.host_output(None, tmp_path / "x").startswith("the host process returned no result")


def synthetic_cell(tmp_path, reference_shift=0.0):
    archive, inputs = archive_with(tmp_path, np.arange(12.0).reshape(3, 4))
    native = (np.arange(12.0).reshape(3, 4) + 1) * 2          # no zeros: a one-ulp step is then relative
    operand = lambda values, **more: {"language": "Python", "status": "measured", "output": store(archive, values), **more}
    cell = {
        "method": METHOD, "operation": "fit_transform", "source_kind": "independent_reference",
        "canonical_reference": "spectral_reference", "profile_id": "live_spectral_v1/demo",
        "scenario": {"id": "live-spectral/demo/a", "parameters": {"scale": 2.0}, "inputs": inputs, "seed": 1},
        "operands": {
            "spectral_reference": operand(native + reference_shift, symbol="reference.demo", version="1.0"),
            "native_c_abi": operand(native, symbol="n4m", language="C++", timing={"value": 1.0}),
            "python_roles": operand(native, symbol="n4m.roles"),
        },
        "comparisons": [
            {"left": "native_c_abi", "right": "spectral_reference", "output": "output", "metric": "elementwise_allclose",
             "rtol": 0, "atol": 1e-6, "status": "pass"},
            {"left": "python_roles", "right": "native_c_abi", "output": "output", "metric": "elementwise_allclose",
             "rtol": 0, "atol": 0, "status": "pass"},
        ],
        "status": "pass",
    }
    return archive, cell, native


def build(tmp_path, archive, cell, native, outputs):
    out = tmp_path / "run"
    out.mkdir(parents=True, exist_ok=True)
    prepared = {"record": {"files_sha256": {}, "shapes": {}, "control": None, "perturbed": None}}
    runtimes = {family: {"family": family} for family in cohort.ROUTES.values()}
    return out, cohort.build_cell(out, archive, cell, native, outputs, prepared, {}, runtimes, {})


def test_the_cell_credits_only_bit_identical_hosts_and_keeps_the_reference_verdict(tmp_path):
    archive, cell, native = synthetic_cell(tmp_path)
    off_by_one_ulp = np.nextafter(native, np.inf)
    outputs = {route: native.copy() for route in cohort.ROUTES}
    _, exact = build(tmp_path, archive, cell, native, outputs)
    assert exact["binding_status"] == "exact" and exact["status"] == "pass" and exact["fresh_native_equals_recorded"]
    assert exact["mode"] == "out-n4a" and exact["role"] == "binding" and exact["profile"] == cohort.PROFILE

    outputs["js_wasm"] = off_by_one_ulp
    _, near = build(tmp_path, archive, cell, native, outputs)
    delta = next(e for e in near["comparisons"] if e["left"] == "js_wasm_roles")
    assert near["binding_status"] == "differs" and not near["bit_exact_vs_native"]["js_wasm"]
    assert delta["status"] == "divergence" and 0 < delta["max_absolute_delta"] < 1e-14
    assert near["bit_exact_vs_native"]["r"] and near["status"] == "fail"

    outputs["js_wasm"] = "no result"
    outputs["octave"] = None
    _, refused = build(tmp_path, archive, cell, native, outputs)
    assert refused["binding_status"] == "incomplete" and refused["operands"]["octave_roles"]["status"] == "refused"
    assert not any(e["left"] == "octave_roles" for e in refused["comparisons"])      # a refusal is never agreement

    # A recorded divergence from the canonical reference stays visible whatever the hosts do.
    archive, diverging, native = synthetic_cell(tmp_path / "other", reference_shift=1e-3)
    diverging["comparisons"][0]["status"] = "divergence"
    _, kept = build(tmp_path / "other", archive, diverging, native, {route: native.copy() for route in cohort.ROUTES})
    assert kept["binding_status"] == "exact" and kept["reference_status"] == "divergence" and kept["status"] == "fail"
    edge = next(e for e in kept["comparisons"] if e["right"] == "spectral_reference")
    assert (edge["rtol"], edge["atol"]) == (0, 1e-6) and 9e-4 < edge["max_absolute_delta"] < 1.1e-3


def recorded_run(tmp_path):
    """A complete receipt directory over a synthetic archive, as ``run`` writes it."""
    archive, cell, native = synthetic_cell(tmp_path)
    (archive / "live-spectral-v1.json").write_text(json.dumps({"cells": [cell]}))
    out, built = build(tmp_path, archive, cell, native, {route: native.copy() for route in cohort.ROUTES})
    library = tmp_path / "libn4m.so"
    library.write_bytes(b"library")
    payload = {
        "schema": cohort.SCHEMA, "mode": cohort.MODE, "role": cohort.ROLE, "profile": cohort.PROFILE, "revision": "r1",
        "source_archive": {"path": str(archive), "sha256": cohort.sha256(archive / "live-spectral-v1.json")},
        "native": {"path": str(library), "sha256": cohort.sha256(library), "git_revision": "r1"},
        "hosts": {}, "executables": {}, "cells": [built], "summary": {"routes": list(cohort.ROUTES)},
    }
    (out / cohort.ARTIFACT).write_text(json.dumps(payload))
    return out, archive


def test_a_stale_native_run_is_flagged(tmp_path):
    archive, cell, native = synthetic_cell(tmp_path)
    _, built = build(tmp_path, archive, cell, native + 1.0, {r: native + 1.0 for r in cohort.ROUTES})
    assert not built["fresh_native_equals_recorded"]


def test_the_receipt_verifies_from_its_stored_arrays_and_refuses_tampering(tmp_path):
    out, archive = recorded_run(tmp_path)
    assert cohort.verify(out) == 0
    receipt = json.loads((out / cohort.ARTIFACT).read_text())

    def altered(change):
        changed = json.loads(json.dumps(receipt))
        change(changed)
        (out / cohort.ARTIFACT).write_text(json.dumps(changed))
        return cohort.verify(out)

    assert altered(lambda r: r["cells"][0]["comparisons"][-1].update(max_absolute_delta=5.0)) == 1   # a delta that does not replay
    assert altered(lambda r: r["cells"][0].update(binding_status="exact", bit_exact_vs_native={})) == 1
    assert altered(lambda r: r.update(role="sdk")) == 1
    assert altered(lambda r: r["cells"][0]["scenario"]["parameters"].update(scale=3.0)) == 1       # another recipe than the archive's
    assert altered(lambda r: r["native"].update(sha256="0" * 64)) == 1
    (out / cohort.ARTIFACT).write_text(json.dumps(receipt))
    (archive / "live-spectral-v1.json").write_text("{\"cells\": []}")                              # the archive changed
    assert cohort.verify(out) == 1


@pytest.mark.skipif(not os.environ.get("N4M_MATCHED_DIRECT_RUN"), reason="needs a recorded host run")
def test_a_recorded_host_run_replays_from_its_stored_arrays():
    assert cohort.verify(Path(os.environ["N4M_MATCHED_DIRECT_RUN"])) == 0
