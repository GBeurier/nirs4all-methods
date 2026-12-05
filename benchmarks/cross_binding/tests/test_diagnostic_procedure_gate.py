"""Check the strict scoped before/after gate on synthetic matrices: no preview, no host, no Methods build."""

import copy
import hashlib

import pytest

from benchmarks.cross_binding import diagnostic_procedure_gate as gate

RUN = "core-rust-dynamic-dag-binding"
ARCHIVE = f"m/s/{RUN}.n4a"


def cell(status="missing", archive=None):
    matched = {"archive": archive, "verdict": "pass", "status": "covered"} if archive else None
    return {"status": status, "primary_sdk_run": None, "matched_binding_check": matched}


def matrix(**cells):
    bindings = {"python": cell(), "octave": cell("covered_by_matched_check", "m/s/octave.n4a"),
                "rust_dynamic": cell(), "rust_linked": cell(), **cells}
    scope = {"id": "s", "protocol": "p", "verdict": "pass", "qualifying": True, "host": "Python", "operation": "diagnostics",
             "dataset_sha256": "d" * 64, "primary": {"path": "m/s/python-binding.n4a", "sha256": "1" * 64},
             "reference": {"archive": "m/s/python-reference.n4a", "verdict": "pass"}, "bindings": bindings}
    return {"methods": {"m": {"canonical_reference": {"kind": "k"}, "scopes": [scope]}}, "errors": []}


def seal(tmp_path, payload=b"sealed"):
    (tmp_path / "m" / "s").mkdir(parents=True)
    (tmp_path / ARCHIVE).write_bytes(payload)
    entry = {"archive": ARCHIVE, "archive_sha256": hashlib.sha256(payload).hexdigest()}
    return {"sealed": {f"m/s/{RUN}": entry}}


def covered():
    return matrix(rust_dynamic=cell("covered_by_matched_check", ARCHIVE))


def test_exactly_the_sealed_cell_goes_from_missing_to_covered_by_its_own_archive(tmp_path):
    result = gate.gate(matrix(), covered(), seal(tmp_path), tmp_path)
    assert result["problems"] == [] and result["changed_by_route"] == {"rust_dynamic": 1}
    assert (result["missing_before"], result["missing_after"]) == (3, 2)


def test_a_change_the_seal_does_not_report_is_refused(tmp_path):
    after = covered()
    after["methods"]["m"]["scopes"][0]["bindings"]["rust_linked"] = cell("covered_by_matched_check", "m/s/other.n4a")
    problems = gate.gate(matrix(), after, seal(tmp_path), tmp_path)["problems"]
    assert len(problems) == 1 and "rust_linked" in problems[0] and "unexpected change" in problems[0]


@pytest.mark.parametrize("status", ["missing", "missing_direct_baseline_comparison", "covered_by_primary_sdk_run"])
def test_a_sealed_cell_the_matrix_does_not_cover_by_a_matched_check_is_refused(tmp_path, status):
    after = matrix(rust_dynamic=cell(status, ARCHIVE))
    assert any("sealed but" in problem for problem in gate.gate(matrix(), after, seal(tmp_path), tmp_path)["problems"])


def test_the_matrix_must_count_the_archive_that_was_sealed_and_staged(tmp_path):
    after = matrix(rust_dynamic=cell("covered_by_matched_check", "m/s/another.n4a"))
    assert any("not the sealed" in p for p in gate.gate(matrix(), after, seal(tmp_path), tmp_path)["problems"])
    report = seal(tmp_path / "x", b"sealed")
    (tmp_path / "x" / ARCHIVE).write_bytes(b"swapped")
    assert any("staged archive" in p for p in gate.gate(matrix(), covered(), report, tmp_path / "x")["problems"])


def test_a_changed_primary_reference_or_verdict_a_lost_scope_or_a_new_error_is_refused(tmp_path):
    report = seal(tmp_path)
    for mutate, fragment in (
        (lambda s: s["primary"].update(sha256="2" * 64), "primary sha256 changed"),
        (lambda s: s["reference"].update(verdict="fail"), "reference run changed"),
        (lambda s: s.update(verdict="fail"), "verdict"),
    ):
        after = covered()
        mutate(after["methods"]["m"]["scopes"][0])
        assert any(fragment in p for p in gate.gate(matrix(), after, report, tmp_path)["problems"])
    lost = copy.deepcopy(covered())
    lost["methods"]["m"]["scopes"] = []
    assert any("scope lost" in p for p in gate.gate(matrix(), lost, report, tmp_path)["problems"])
    errored = covered()
    errored["errors"] = ["boom"]
    assert any("error gained" in p for p in gate.gate(matrix(), errored, report, tmp_path)["problems"])
