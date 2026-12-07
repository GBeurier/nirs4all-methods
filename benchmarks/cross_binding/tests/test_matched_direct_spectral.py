# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Host-free checks of the matched-direct spectral cohort: admission, typing, exactness and the receipt."""

import hashlib
import io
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


def test_spectral_encoding_native_kind_codes_resolve_to_the_same_manifest_choices():
    entry = {
        "method_id": "preprocessing.feature_selection.spectral_encoding",
        "params": [{"name": "kind", "type": "enum", "choices": ["lvse", "gcu"]}],
    }
    for code, choice in ((0, "lvse"), (1, "gcu")):
        assert cohort.typed_params(entry, {"kind": code}) == cohort.typed_params(entry, {"kind": choice})
    for value in (True, 2):
        with pytest.raises(ValueError):
            cohort.typed_params(entry, {"kind": value})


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

    from benchmarks.cross_binding import splitter_host_routes

    calls = []

    def run_family(family, settings, folder, cases, **kwargs):
        calls.append([case["id"] for case in cases])
        if any(case["id"] == "bad" for case in cases):
            if len(cases) > 1:
                return {"runtime": None, "cases": [], "process": {"returncode": -11}}
            return {"runtime": None, "cases": [], "process": {"returncode": -11}}
        return {"runtime": {"family": family}, "cases": [{"id": c["id"], "status": "ok"} for c in cases],
                "process": {"returncode": 0}}

    monkeypatch.setattr(splitter_host_routes, "run_family", run_family)
    requests = [{"id": name, "output": str(tmp_path / f"{name}.bin")} for name in ("a", "b", "bad", "c")]
    result = cohort.run_hosts({}, tmp_path, requests, ["rust-linked"], {})["rust-linked"]
    assert sorted(row["id"] for row in result["cases"]) == ["a", "b", "c"]       # "bad" has no result of its own
    assert ["bad"] in calls and calls[0] == ["a", "b", "bad", "c"]
    assert cohort.host_output(None, tmp_path / "x").startswith("the host process returned no result")


LIBRARY_SHA = hashlib.sha256(b"library").hexdigest()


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
            "native_c_abi": operand(native, symbol="n4m", language="C++", timing={"value": 1.0},
                                    library_sha256=LIBRARY_SHA, library_revision="r1"),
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


def request_record(archive, cell):
    """The record ``write_case`` keeps of what the hosts received, for the archived arrays of a synthetic cell."""
    arrays = {name: cohort.read_archived(archive, ref) for name, ref in cell["scenario"]["inputs"].items()}
    return {"files_sha256": {name: hashlib.sha256(cohort.raw(values)).hexdigest() for name, values in arrays.items()},
            "shapes": {name: list(values.shape) for name, values in arrays.items()}, "control": None, "perturbed": None,
            "layout": cohort.LAYOUT, "parameters_sha256": cohort.digest_of(cell["scenario"]["parameters"]),
            "request_parameters_sha256": cohort.digest_of([{"name": "scale"}])}


def build(tmp_path, archive, cell, native, outputs):
    out = tmp_path / "run"
    out.mkdir(parents=True, exist_ok=True)
    prepared = {"record": request_record(archive, cell)}
    runtimes = {family: {"family": family} for family in cohort.ROUTES.values()}
    return out, cohort.build_cell(out, archive, cell, native, outputs, prepared, {}, runtimes, {})


def test_the_cell_accepts_reference_parity_and_keeps_bit_identity_and_the_reference_verdict(tmp_path):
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
    assert near["bit_exact_vs_native"]["r"] and near["status"] == "pass"

    outputs["js_wasm"] = "no result"
    outputs["octave"] = None
    _, refused = build(tmp_path, archive, cell, native, outputs)
    assert refused["binding_status"] == "incomplete" and refused["operands"]["octave_roles"]["status"] == "refused"
    assert refused["status"] == "fail"
    assert not any(e["left"] == "octave_roles" for e in refused["comparisons"])      # a refusal is never agreement

    # A recorded divergence from the canonical reference stays visible whatever the hosts do.
    archive, diverging, native = synthetic_cell(tmp_path / "other", reference_shift=1e-3)
    diverging["comparisons"][0]["status"] = "divergence"
    _, kept = build(tmp_path / "other", archive, diverging, native, {route: native.copy() for route in cohort.ROUTES})
    assert kept["binding_status"] == "exact" and kept["reference_status"] == "divergence" and kept["status"] == "fail"
    edge = next(e for e in kept["comparisons"] if e["right"] == "spectral_reference")
    assert (edge["rtol"], edge["atol"]) == (0, 1e-6) and 9e-4 < edge["max_absolute_delta"] < 1.1e-3


def test_lvse_keeps_exact_embeddings_and_compares_their_gram_with_the_reference(tmp_path):
    archive, cell, native = synthetic_cell(tmp_path)
    cell["method"] = "preprocessing.feature_selection.spectral_encoding"
    cell["scenario"]["id"] = f"live-spectral/{cell['method']}/gaussian/lvse-heldout-gram"
    for operand in cell["operands"].values():
        operand["output"] = store(archive, native @ native.T)
    out, built = build(tmp_path, archive, cell, native, {route: native.copy() for route in cohort.ROUTES})
    r = built["operands"]["r_roles"]
    assert r["raw_output"]["shape"] == [3, 4] and r["output"]["shape"] == [3, 3]
    assert built["fresh_native_equals_recorded"] and built["binding_status"] == "exact"
    assert edge_of(built, "r_roles", "native_c_abi")["output"] == "raw_output"
    assert edge_of(built, "r_roles")["status"] == "pass"
    native_receipt = {"native": {"sha256": LIBRARY_SHA}, "revision": "r1", "summary": {"routes": list(cohort.ROUTES)}}
    assert cohort.cell_errors(out, native_receipt, built, cell) == []


def test_a_malformed_host_output_is_reported_without_discarding_other_comparisons(tmp_path):
    archive, cell, native = synthetic_cell(tmp_path)
    outputs = {route: native.copy() for route in cohort.ROUTES}
    outputs["r"] = native[:, :-1]
    _, built = build(tmp_path, archive, cell, native, outputs)
    comparison = edge_of(built, "r_roles", "native_c_abi")
    assert (comparison["status"], comparison["reason"]) == ("invalid_output", "Output shapes differ: (3, 3) vs (3, 4)")
    assert edge_of(built, "octave_roles", "native_c_abi")["status"] == "pass"


def recorded_run(tmp_path, outputs=None, **shift):
    """A complete receipt directory over a synthetic archive, as ``run`` writes it."""
    archive, cell, native = synthetic_cell(tmp_path, **shift)
    (archive / "live-spectral-v1.json").write_text(json.dumps({"cells": [cell]}))
    out, built = build(tmp_path, archive, cell, native, outputs or {route: native.copy() for route in cohort.ROUTES})
    library = tmp_path / "libn4m.so"
    library.write_bytes(b"library")
    payload = {
        "schema": cohort.SCHEMA, "mode": cohort.MODE, "role": cohort.ROLE, "profile": cohort.PROFILE, "revision": "r1",
        "negative_control": None,
        "source_archive": {"path": str(archive), "sha256": cohort.sha256(archive / "live-spectral-v1.json")},
        "native": {"path": str(library), "sha256": cohort.sha256(library), "git_revision": "r1"},
        "hosts": {}, "executables": {}, "cells": [built], "summary": {"routes": list(cohort.ROUTES)},
    }
    (out / cohort.ARTIFACT).write_text(json.dumps(payload))
    return out, archive


def edge_of(cell, left, right="spectral_reference"):
    return next(e for e in cell["comparisons"] if e["left"] == left and e["right"] == right)


def test_every_binding_is_compared_with_the_reference_by_the_rule_the_archive_recorded(tmp_path):
    archive, cell, native = synthetic_cell(tmp_path)
    cell["comparisons"][0].update(rtol=1e-10, atol=1e-6)          # a rule with a relative part, as the archive may record
    outputs = {route: native.copy() for route in cohort.ROUTES}
    outputs["js_wasm"] = np.nextafter(native, np.inf)               # not bit-identical, far inside the bound
    outputs["octave"] = native + 5e-6                               # outside the bound although the C++ output is inside
    _, built = build(tmp_path, archive, cell, native, outputs)
    rule = {k: v for k, v in edge_of(built, "native_c_abi").items()
            if k in {"metric", "output", "rtol", "atol"}}
    assert rule == {"metric": "elementwise_allclose", "output": "output", "rtol": 1e-10, "atol": 1e-6}
    for route in ("python", *cohort.ROUTES):
        edge = edge_of(built, f"{route}_roles")
        assert {k: v for k, v in edge.items() if k in rule} == rule      # the archive's rule, never another one
    assert built["binding_reference_status"] == {
        "python": "pass", "r": "pass", "js_wasm": "pass", "octave": "divergence", "rust_linked": "pass",
        "rust_dynamic": "pass"}
    # Bit identity with C++ is a separate fact: the near host passes the reference and still fails the exact edge.
    assert not built["bit_exact_vs_native"]["js_wasm"] and edge_of(built, "js_wasm_roles", "native_c_abi")["status"] == "divergence"
    assert built["bit_identity_vs_native"]["js_wasm"]["max_ulp"] == 1 and built["bit_identity_vs_native"]["r"]["identical"]
    assert edge_of(built, "octave_roles")["max_absolute_delta"] == pytest.approx(5e-6, abs=1e-12)
    # The verdict against the reference is computed from the host's own output, not inferred from the C++ edge.
    assert built["reference_status"] == "pass" and built["status"] == "fail"


def test_a_binding_that_equals_a_diverging_cpp_output_carries_the_same_measured_delta(tmp_path):
    archive, cell, native = synthetic_cell(tmp_path, reference_shift=1e-3)
    cell["comparisons"][0]["status"] = "divergence"
    outputs = {route: native.copy() for route in cohort.ROUTES}
    _, built = build(tmp_path, archive, cell, native, outputs)
    cpp = edge_of(built, "native_c_abi")
    assert cpp["status"] == "divergence"
    for route in ("python", *cohort.ROUTES):
        edge = edge_of(built, f"{route}_roles")
        assert (edge["status"], edge["max_absolute_delta"]) == (cpp["status"], cpp["max_absolute_delta"])
    assert set(built["binding_reference_status"].values()) == {"divergence"} and built["binding_status"] == "exact"
    assert cohort.bindings_pass(built, cohort.ROUTES) and built["status"] == "fail"


def test_a_refused_host_has_no_comparison_with_the_reference(tmp_path):
    archive, cell, native = synthetic_cell(tmp_path)
    outputs = {route: native.copy() for route in cohort.ROUTES}
    outputs["octave"] = "refused: no result"
    _, built = build(tmp_path, archive, cell, native, outputs)
    assert not any(e["left"] == "octave_roles" for e in built["comparisons"])
    assert built["binding_reference_status"]["octave"] == "unmeasured"
    assert built["binding_reference_status"]["r"] == "pass"


def test_an_archived_integer_reference_keeps_its_bytes_and_its_digest(tmp_path):
    archive, cell, native = synthetic_cell(tmp_path)
    integers = np.rint(native).astype("<i8")
    stream = io.BytesIO()
    np.save(stream, integers, allow_pickle=False)
    blob = stream.getvalue()
    sha = hashlib.sha256(blob).hexdigest()
    (archive / "arrays" / f"{sha}.npy").write_bytes(blob)
    descriptor = {"sha256": sha, "path": f"arrays/{sha}.npy", "shape": list(integers.shape)}
    cell["operands"]["spectral_reference"]["output"] = descriptor
    _, built = build(tmp_path, archive, cell, integers.astype("<f8"), {route: integers.astype("<f8") for route in cohort.ROUTES})
    assert built["operands"]["spectral_reference"]["output"] == descriptor           # not re-encoded as binary64
    stored = (tmp_path / "run" / descriptor["path"]).read_bytes()
    assert stored == blob and np.load(io.BytesIO(stored)).dtype == np.dtype("<i8")
    assert built["binding_reference_status"]["js_wasm"] == "pass"


def test_bit_difference_counts_entries_and_units_in_the_last_place():
    one = np.array([1.0, 2.0, 0.0, np.nan])
    assert cohort.bit_difference(one, one.copy()) == {"identical": True, "entries": 4, "differing_entries": 0, "max_ulp": 0}
    moved = one.copy()
    moved[1] = np.nextafter(np.nextafter(np.nextafter(2.0, 3.0), 3.0), 3.0)
    assert cohort.bit_difference(moved, one) == {"identical": False, "entries": 4, "differing_entries": 1, "max_ulp": 3}
    assert cohort.bit_difference(one, moved)["max_ulp"] == 3
    assert cohort.bit_difference(np.array([-0.0]), np.array([0.0]))["max_ulp"] == 1           # the sign of zero
    across = cohort.bit_difference(np.array([-np.nextafter(0.0, 1.0)]), np.array([np.nextafter(0.0, 1.0)]))
    assert across["max_ulp"] == 3                                                              # -tiny, -0, +0, +tiny
    assert cohort.bit_difference(np.array([np.nan]), np.array([1.0])) == {
        "identical": False, "entries": 1, "differing_entries": 1, "max_ulp": None}             # no distance to a NaN
    assert cohort.bit_difference(np.array([1.0]), np.array([1.0, 2.0]))["identical"] is False
    assert cohort.bit_difference(np.array([np.nan]), np.array([-np.nan]))["identical"]


def archived_cells(archive):
    return {cell["scenario"]["id"]: cell for cell in json.loads((archive / "live-spectral-v1.json").read_text())["cells"]}


def test_the_host_free_check_accepts_a_clean_receipt_and_names_each_kind_of_tampering(tmp_path):
    out, archive = recorded_run(tmp_path, outputs=None)
    receipt = json.loads((out / cohort.ARTIFACT).read_text())
    archived = archived_cells(archive)
    assert cohort.data_errors(out, receipt, archived) == []

    def errors(change, source=None):
        changed = json.loads(json.dumps(receipt))
        change(changed)
        return cohort.data_errors(out, changed, source or archived)

    cell = lambda r: r["cells"][0]
    rule_edge = lambda r, left, right: next(e for e in cell(r)["comparisons"] if e["left"] == left and e["right"] == right)
    cases = {
        "exact rule": lambda r: rule_edge(r, "r_roles", "native_c_abi").update(atol=1e-12),
        "rule the archive recorded": lambda r: rule_edge(r, "rust_linked_roles", "spectral_reference").update(atol=1.0),
        "octave_roles vs spectral_reference does not replay":
            lambda r: rule_edge(r, "octave_roles", "spectral_reference").update(max_absolute_delta=9.0),
        "no comparison with the reference": lambda r: cell(r)["comparisons"].remove(rule_edge(r, "js_wasm_roles", "spectral_reference")),
        "bytes the hosts received": lambda r: cell(r)["inputs"]["files_sha256"].update(X="0" * 64),
        "shape the hosts received": lambda r: cell(r)["inputs"]["shapes"].update(X=[4, 3]),
        "parameter digest": lambda r: cell(r)["inputs"].update(parameters_sha256="0" * 64),
        "not recorded": lambda r: cell(r)["inputs"].update(request_parameters_sha256=""),
        "declared layout": lambda r: cell(r)["inputs"].update(layout="column-major"),
        "candidate library": lambda r: cell(r)["operands"]["native_c_abi"].update(library_sha256="0" * 64),
        "reference identity": lambda r: cell(r)["operands"]["spectral_reference"].update(symbol="another.reference"),
        "bit identity": lambda r: cell(r)["bit_identity_vs_native"]["r"].update(identical=False),
        "bit identity does not replay": lambda r: cell(r)["bit_identity_vs_native"]["r"].update(max_ulp=7),
        "verdicts against the reference": lambda r: cell(r)["binding_reference_status"].update(r="divergence"),
        "qualification verdict": lambda r: cell(r).update(status="fail"),
        "negative control": lambda r: r.update(negative_control="reverse-rows"),
        "scenario differs": lambda r: cell(r)["scenario"]["parameters"].update(scale=3.0),
        "archived cell digest": lambda r: cell(r).update(archived_cell_sha256="0" * 64),
    }
    for needle, change in cases.items():
        found = errors(change)
        assert found and any(needle in message for message in found), (needle, found)
    # The archive is the authority for the rule: a receipt that kept its own rule against a changed archive is refused.
    other = json.loads(json.dumps(archived))
    next(iter(other.values()))["comparisons"][0]["atol"] = 1e-3
    assert any("rule the archive recorded" in message for message in cohort.data_errors(out, receipt, other))
    assert cohort.data_errors(out, receipt, {}) != []                                    # no archived cell, no evidence


def test_a_host_output_that_is_not_the_one_the_receipt_recorded_is_caught(tmp_path):
    outputs = None
    out, archive = recorded_run(tmp_path, outputs=outputs)
    receipt = json.loads((out / cohort.ARTIFACT).read_text())
    other = store(out, np.zeros((3, 4)))
    receipt["cells"][0]["operands"]["r_roles"]["output"] = other
    found = cohort.data_errors(out, receipt, archived_cells(archive))
    assert any("r_roles vs" in message for message in found)       # its recorded comparisons no longer replay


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
