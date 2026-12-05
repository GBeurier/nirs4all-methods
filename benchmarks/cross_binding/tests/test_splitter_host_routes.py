"""Check the direct Methods binding routes of the matched splitter cohort without launching a host."""

import struct
from pathlib import Path

import numpy as np
import pytest

from benchmarks.cross_binding import run_splitter_cohort as cohort
from benchmarks.cross_binding import splitter_host_routes as direct
from benchmarks.cross_binding.matched_typed_evidence import fold_comparison


def test_typed_parameters_keep_exact_doubles_and_invent_nothing():
    typed = {item["name"]: item for item in direct.typed_params("kmeans", {"test_size": 0.3, "seed": 17})}
    assert struct.unpack(">d", bytes.fromhex(typed["test_size"]["bits"]))[0] == 0.3
    assert typed["seed"]["int"] == 17 and set(typed) == {"test_size", "seed"}
    with pytest.raises(ValueError, match="unknown parameters"):
        direct.typed_params("kmeans", {"n_clusters": 3})
    with pytest.raises(ValueError, match="not a native choice"):
        direct.typed_params("spxy_fold", {"y_metric": "cosine"})


def test_inputs_follow_what_the_method_takes_and_roundtrip_bitwise(tmp_path):
    fit = {
        "x": [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]],
        "y": [[1.0], [2.0], [3.0]],
        "groups": [-5, 7, 7],
    }
    only_x = direct.write_inputs(tmp_path / "x", fit, "kmeans")
    assert only_x["files"]["y"] == only_x["files"]["groups"] == "" and only_x["y_cols"] == 0
    grouped = direct.write_inputs(tmp_path / "g", fit, "spxy_g_fold")
    assert np.fromfile(grouped["files"]["groups"], "<i8").tolist() == [-5, 7, 7]
    assert np.fromfile(grouped["files"]["x"], "<f8").tolist() == [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    with pytest.raises(ValueError, match="supplies no groups"):
        direct.write_inputs(tmp_path / "n", {k: fit[k] for k in ("x", "y")}, "spxy_g_fold")
    probe = direct.write_inputs(tmp_path / "p", fit, "kmeans", y=True, groups=False)
    assert probe["y_cols"] == 1 and probe["files"]["groups"] == ""


def test_direct_routes_follow_the_sdk_routes_and_are_never_in_n4a():
    case = next(iter(cohort.cohort_cases("kennard_stone")))
    sdk = [route["id"] for route in cohort.plan_routes("kennard_stone", case)]
    planned = cohort.plan_routes("kennard_stone", case, r=False, direct_routes=list(direct.ROUTES))
    assert [route["id"] for route in planned] == [
        "python-sdk-methods",
        "python-sdk-reference",
        "python-core-portable",
        *direct.ROUTES,
    ]
    assert sdk[:2] == ["python-sdk-methods", "python-sdk-reference"] and "r-sdk-native-split" in sdk
    hosts = [route for route in planned if route["id"] in direct.ROUTES]
    assert {route["mode"] for route in hosts} == {"out-n4a"} == {direct.MODE}
    assert all(route["role"] == "binding" for route in hosts)
    assert all(route["node"]["workflow"] == "direct_binding" for route in hosts)
    languages = {cohort.recipe(route["node"])["language"] for route in hosts}
    assert languages == {"JS/WASM", "octave", "rust"}


def test_host_folds_become_signed_host_order_ranks():
    ids = ["a", "b", "c", "d"]
    (fold,) = cohort.host_output(ids, [{"train": [2, 0, 3], "test": 1}])  # a lone index is a scalar
    assert fold["values"] == [2, -1, 1, 3]
    with pytest.raises(ValueError, match="did not partition"):
        cohort.host_output(ids, [{"train": [2, 0], "test": 1}])


def test_membership_and_order_differences_are_reported_separately():
    ids = ["a", "b", "c", "d"]
    route = {"id": "octave-procedure", "role": "binding"}
    owner = {"outputs": cohort.host_output(ids, [{"train": [0, 1, 2], "test": [3]}])}

    def compare(train, test):
        run = {"outputs": cohort.host_output(ids, [{"train": train, "test": test}]), "runtime": {}}
        return fold_comparison(route, owner, run)

    assert compare([0, 1, 2], [3])["passed"]
    assert compare([0, 1, 2], [3])["name"] == "Owner Methods vs Methods Octave n4m.procedure"
    reordered = compare([2, 1, 0], [3])
    assert reordered["membership_differences"] == 0 and reordered["order_differences"] == 2
    assert not reordered["passed"], "a Methods host must reproduce the owner's within-fold order"
    swapped = compare([0, 1, 3], [2])
    assert swapped["membership_differences"] == 2 and not swapped["passed"]


def test_a_changed_fold_count_is_a_failed_control_comparison_not_an_abort():
    ids = ["a", "b", "c", "d"]
    route = {"id": "rust-linked-procedure", "role": "binding"}
    owner = {"outputs": cohort.host_output(ids, [{"train": [0, 1, 2], "test": [3]}])}
    run = {"outputs": cohort.host_output(ids, [{"train": [0, 1, 2], "test": [3]}] * 2), "runtime": {}}
    with pytest.raises(ValueError, match="Fold counts differ"):
        cohort.compare_route(route, owner, run)
    assert not cohort.compare_route(route, owner, run, tolerate=True)["passed"]


def test_a_host_is_credited_only_with_the_candidate_library(tmp_path):
    library = tmp_path / "libn4m.so.2.26.0"
    settings = {"library": library, "revision": "abc", "expect_wasm_sha256": "w" * 64}
    mapped = {"mapped_libn4m": [str(library)], "git_revision": "abc", "configured_library": str(library)}
    assert direct.identity_errors("octave", mapped, settings) == []
    assert direct.identity_errors("rust-dynamic", mapped, settings) == []
    other = {**mapped, "mapped_libn4m": [str(tmp_path / "libn4m.so.2.25.0")]}
    assert direct.identity_errors("octave", other, settings)
    assert direct.identity_errors("rust-linked", {**mapped, "git_revision": "def"}, settings)
    assert direct.identity_errors("js-wasm", {"wasm_sha256": "x" * 64}, settings)
    assert direct.identity_errors("js-wasm", {"wasm_sha256": "w" * 64}, settings) == []


def test_a_crashed_host_is_never_counted_as_a_refusing_probe(tmp_path, monkeypatch):
    monkeypatch.setattr(direct, "run_family", lambda family, settings, work, cases: {
        "runtime": None, "cases": [], "process": {"returncode": 139}})
    rows = direct.probe({"library": tmp_path}, tmp_path, ["octave"])
    assert {row["outcome"] for row in rows} == {"NO-RESULT"}


def test_probes_cover_declared_refusals_and_every_route_family(tmp_path):
    names = [name for name, *_ in direct.probe_specs()]
    assert len(set(names)) == len(names) == 6
    assert {name for name in names if name.startswith("declared-refusal-")} == {
        "declared-refusal-kennard_stone",
        "declared-refusal-split_splitter",
    }
    assert {spec[0] for spec in direct.ROUTES.values()} == set(direct.FAMILIES)


def test_run_case_records_each_route_outcome_in_the_hosts_own_words(tmp_path, monkeypatch):
    def fake(family, settings, work, cases):
        (case,) = cases
        rows = [{"id": case["id"], "route": "js-wasm-split-native", "status": "ok", "elapsed_ms": 1.0,
                 "folds": [{"train": [1, 2, 3], "test": [0]}]},
                {"id": case["id"], "route": "js-wasm-role", "status": "refused",
                 "error_kind": "UnsupportedInput", "reason": "no  matrix\ny"}]
        return {"runtime": {"wasm_sha256": "w"}, "cases": rows, "process": {"returncode": 0}}

    monkeypatch.setattr(direct, "run_family", fake)
    fit = {"x": [[0.0], [1.0], [2.0], [3.0]], "y": [[0.0], [1.0], [2.0], [3.0]]}
    result = direct.run_case(
        {"library_sha256": "s" * 64}, tmp_path, "case", "spxy", {"fit": fit}, {"test_size": 0.25},
        ["js-wasm-split-native", "js-wasm-role"],
    )
    ok, refused = result["js-wasm-split-native"], result["js-wasm-role"]
    assert ok["status"] == "ok" and ok["runtime"]["native_library_sha256"] == "s" * 64
    assert ok["runtime"]["route"] == "js-wasm-split-native"
    assert (refused["kind"], refused["reason"]) == ("UnsupportedInput", "no matrix y")


def test_a_negative_control_moves_a_fold_defining_parameter_only():
    typed = direct.typed_params("spxy_fold", {"n_splits": 3, "y_metric": "euclidean"})
    direct.perturb(typed)
    assert {item["name"]: item["int"] for item in typed}["n_splits"] == 4
    typed = direct.typed_params("kmeans", {"test_size": 0.25, "seed": 1})
    direct.perturb(typed)
    bits = next(item["bits"] for item in typed if item["name"] == "test_size")
    assert struct.unpack(">d", bytes.fromhex(bits))[0] == pytest.approx(0.35)
    with pytest.raises(ValueError, match="no fold-defining"):
        direct.perturb([])
    assert Path(direct.DRIVERS / "splitter_hosts.mjs").is_file()
