"""Audit of the Core Rust and GNU Octave DAG-ML SDK fold runs against the staged owner run, on synthetic records."""

import copy
import json
import re
from pathlib import Path

import pytest

from benchmarks.cross_binding import fold_host_evidence as evidence
from benchmarks.cross_binding.fold_host_evidence import (
    HOSTS,
    leakage_audit,
    validation_ids,
    verify_fold_host,
)
from benchmarks.cross_binding.pipeline_qualification import (
    CORE_FOLD_WIRE,
    DAG_FOLD_WIRE,
    METHODS_WIRE,
    QUALIFICATION_WIRES,
)

IDS = ["s1", "s2", "s3", "s4", "s5", "s6"]
GROUPS = ["a", "a", "b", "b", "c", "c"]
LIBRARY, REVISION, VERSION, ABI = "1" * 64, "2" * 40, "1.6.0+abi.2.26.0", [2, 26, 0]
# A fold method validates every sample once; any other splitter is a single holdout.
METHODS = {"cv": "splitters.spxy_g_fold", "holdout": "splitters.kennard_stone"}
HEX = "3" * 64
FOLDS = {"cv": [(["s3", "s4", "s5", "s6"], ["s1", "s2"]), (["s1", "s2"], ["s3", "s4", "s5", "s6"])],
         "holdout": [(["s1", "s2", "s3", "s4"], ["s5", "s6"])]}
LINKED = HOSTS["rust-core-linked-fold-sdk"]
DYNAMIC = HOSTS["rust-core-dynamic-fold-sdk"]
OCTAVE = HOSTS["octave-dag-fold-sdk"]


def ranks(train, test):
    order = {sample: rank for rank, sample in enumerate(train, start=1)}
    order.update({sample: -rank for rank, sample in enumerate(test, start=1)})
    return [order[sample] for sample in IDS]


def outputs(kind):
    return [{"name": f"fold-{index}", "input_partition": "fit", "sample_ids": IDS, "values": ranks(*fold)}
            for index, fold in enumerate(FOLDS[kind])]


def owner(kind):
    audit = leakage_audit(METHODS[kind].removeprefix("splitters."), {"fit": {"sample_ids": IDS, "groups": GROUPS}}, outputs(kind))
    return {
        "sha256": "o" * 64, "datasetSha256": "d" * 64, "dataset": {"fit": {"sample_ids": IDS, "groups": GROUPS}},
        "recipe": {"language": "python", "profile": "sdk-fold-membership-v1", "comparison_scope": "matched",
                   "pipeline": [{"id": "test", "kind": "splitter", "method": METHODS[kind].removeprefix("splitters."),
                                 "params": {"n_splits": len(FOLDS[kind]), "seed": 7}}]},
        "run": {"role": "binding", "runtime": {"native_library_sha256": LIBRARY, "library_revision": REVISION,
                                                "methods_version": VERSION, "abi_version": ABI, "leakage_audit": audit}},
        "result": {"outputs": outputs(kind)},
    }


def counts(kind):
    return [len(test) for _, test in FOLDS[kind]]


def rust_record(kind, host=LINKED):
    folds, path = len(FOLDS[kind]), "/lib/libn4m.so.2.26.0"
    owned = owner(kind)
    audit = owned["run"]["runtime"]["leakage_audit"]
    reports = [{"fold_id": f"n4m.fold.{index}", "row_count": count} for index, count in enumerate(counts(kind))]
    reports += [{"fold_id": "avg", "row_count": 6}]
    if folds > 1:
        held_out = {"selection_metric": "rmse", "reports": reports * 2}
        flags = {"fit_cv_scopes_equal_fold_train": True, "refit_scope_equals_fit_cohort": True,
                 "held_out_rows_in_no_fit_scope": True}
        candidates = [{"alpha": 0.1}, {"alpha": 1}]
    else:
        held_out = {"selection_metric": "rmse", "report": {**reports[0], "target_names": ["target_0"]},
                    "predictions": {"sample_ids": validation_ids(owned["result"]["outputs"][0]), "target_names": ["target_0"]}}
        flags = {"refit_training_ids_equal_fold_train": True, "refit_contains_held_out_rows": False,
                 "refit_contains_archived_evaluate_rows": False, "bank_status": "selected"}
        candidates = [{"alpha": 1}]
    attestation = {"source_library_path": path, "linkage": host.linkage, "library_path": path, "library_sha256": LIBRARY,
                   "abi_version": ABI, "version": VERSION, "git_revision": REVISION,
                   "build_info": "\nn4m-build-capabilities-v1;blas=0;openmp=0;cuda=0"}
    runtime = {
        "methods_runtime_linkage": host.linkage, "requested_library": path, "native_library_sha256": LIBRARY,
        "attestation": attestation, "mapped_libn4m_before_first_call": [path] if host.linkage == "linked" else [],
        "mapped_libn4m_after": [path], "language": "Rust", "sdk": "nirs4all-core-rust",
        "entrypoint": "nirs4all::methods_split::run", "methods_version": VERSION, "library_revision": REVISION,
        "core_git_commit": "4" * 40, "core_source_dirty": "0", "harness_source_sha256": HEX, "elapsed_ms": 12.5,
        "leakage_audit": audit,
        "observations": {"profile": "cv_select_refit" if folds > 1 else "single_holdout_refit",
                         "fold_set_id": f"folds:n4m:{METHODS[kind]}", "partition_mode": "partition",
                         "signed_splitter": {"method_id": METHODS[kind], "params": dict(owned["recipe"]["pipeline"][0]["params"]),
                                             "methods_abi": "2.26.0"}, "leakage_audit": audit, **flags},
    }
    step = {"id": "test", "kind": "splitter", "host": "nirs4all-core-rust", "method": METHODS[kind].removeprefix("splitters."),
            "params": dict(owned["recipe"]["pipeline"][0]["params"]), "operator": "nirs4all::methods_split::run",
            "workflow": evidence.RUST_WORKFLOW, "methods_runtime_linkage": host.linkage,
            "learner": {"pipeline": {"steps": [], "candidates": candidates}, "seed": 91}}
    return record_of(owned, host, {"language": "rust", "pipeline": [step, {"id": "observe"}]}, runtime,
                     {"outputs": outputs(kind), "metrics": {"held_out": held_out}})


def octave_record(kind, host=OCTAVE):
    folds = len(FOLDS[kind])
    owned = owner(kind)
    audit = owned["run"]["runtime"]["leakage_audit"]
    scores = [{"fold_id": f"n4m.fold.{index}", "row_count": count} for index, count in enumerate(counts(kind))]
    scores += [{"fold_id": "avg", "row_count": 6}]
    predictions = [{"fold_id": "n4m.fold.0", "sample_ids": validation_ids(owned["result"]["outputs"][0])}]
    observations = {
        "fold_set_id": f"folds:n4m:{METHODS[kind]}", "partition_mode": "partition", "split_kind": "precomputed", "producer": "n4m",
        "methods_inputs_passed": {"y": True, "groups": True}, "methods_package_version": VERSION,
        **dict.fromkeys(("dag_executed_methods_fold_set", "fold_set_in_native_methods_order",
                         "fold_fit_rows_are_fold_train_rows", "refit_training_ids_equal_dag_training_cohort",
                         "refit_rows_in_order", "cold_predict_rows_are_held_out_rows_by_id", "cold_predict_never_fits"), True),
        "refit_contains_held_out_rows": False}
    if folds > 1:
        observations["dag_cv"] = {"fit_cv_result_count": folds, "refit_result_count": 1}
    runtime = {
        "sdk": "dag-ml-octave", "language": "GNU Octave", "octave_version": "GNU Octave, version 10.3.0",
        "dag_source_commit": "5" * 40, "dag_source_dirty": False, "dag_cli_version": "dag-ml-cli 0.7.1",
        **dict.fromkeys(("dag_cli_sha256", "dag_ml_extension_sha256", "core_cli_sha256", "procedure_mex_sha256",
                         "role_pipeline_mex_sha256", "dag_octave_adapter_sha256", "dag_octave_fold_set_adapter_sha256",
                         "dag_octave_helper_sha256", "lane_driver_sha256", "lane_octave_script_sha256"), HEX),
        "dag_octave_binding": {"fitCv.m": HEX}, "native_library_sha256": LIBRARY, "methods_revision": REVISION,
        "methods_version": VERSION, "abi_version": ABI, "entrypoint": "octave_fold_dag", "seed": 91, "elapsed_ms": 9.0,
        "observations": observations, "leakage_audit": audit,
    }
    step = {"id": "test", "kind": "splitter", "host": "dagml-octave", "method": METHODS[kind].removeprefix("splitters."),
            "method_id": METHODS[kind], "params": dict(owned["recipe"]["pipeline"][0]["params"]), "operator": evidence.OCTAVE_OPERATOR,
            "workflow": evidence.OCTAVE_WORKFLOWS["cv" if folds > 1 else "holdout"],
            "learner": {"operator": {"type": "N4mRolePipeline"}, "candidates": 1, "root_seed": 91},
            "source_case": {"owner_archive_sha256": "o" * 64, "dataset_sha256": "d" * 64}}
    return record_of(owned, host, {"language": "octave", "pipeline": [step, {"id": "observe"}]}, runtime,
                     {"outputs": outputs(kind), "metrics": {"held_out": {"selection_metric": "rmse", "fold_scores": scores,
                                                                         "validation_predictions": predictions}}})


def record_of(owned, host, recipe, runtime, result):
    return {"wire": host.wire, "sha256": "h" * 64, "datasetSha256": "d" * 64, "dataset": owned["dataset"],
            "recipe": {"profile": "sdk-fold-membership-v1", "comparison_scope": "matched", **recipe},
            "run": {"role": "binding", "runtime": runtime}, "result": result}


def row(host, owned=None):
    return {"id": host.route, "mode": "in-n4a", "role": "binding", "wire": host.wire,
            "sourceArchiveSha256": (owned or owner("cv"))["sha256"]}


def check(host, record, kind, **change):
    owned = owner(kind)
    return verify_fold_host("m/case", host, {**row(host, owned), **change}, record, owned, METHODS[kind])


CASES = [(LINKED, rust_record), (DYNAMIC, lambda kind: rust_record(kind, DYNAMIC)), (OCTAVE, octave_record)]


@pytest.mark.parametrize("kind", ["cv", "holdout"])
@pytest.mark.parametrize(("host", "build"), CASES, ids=["linked", "dynamic", "octave"])
def test_a_complete_host_run_is_accepted_with_its_audited_facts(host, build, kind):
    facts = check(host, build(kind), kind)
    assert facts["route"] == host.route and facts["folds"] == len(FOLDS[kind])
    assert facts["held_out_rows"] == sum(counts(kind)) and facts["leakage_audit"]["passed"]


def multi_target(record, names=("target_0", "target_1")):
    """A multi-target Rust holdout records no single report: one report per target, all of the one validation fold."""
    held = record["result"]["metrics"]["held_out"]
    held["target_reports"] = [{**held["report"], "target_names": [name]} for name in names]
    held["report"] = None
    held["predictions"]["target_names"] = list(names)
    return record


@pytest.mark.parametrize("host", [LINKED, DYNAMIC], ids=["linked", "dynamic"])
def test_a_multi_target_rust_holdout_is_accepted_with_one_report_per_target(host):
    assert check(host, multi_target(rust_record("holdout", host)), "holdout")["held_out_rows"] == 2


@pytest.mark.parametrize(("edit", "message"), [
    (lambda held: held["target_reports"].pop(), "cover each target"),
    (lambda held: held["target_reports"][1].__setitem__("target_names", ["target_0"]), "cover each target"),
    (lambda held: held["target_reports"][1].__setitem__("row_count", 1), "validation rows"),
    (lambda held: held["target_reports"][1].__setitem__("fold_id", "n4m.fold.1"), "validation rows"),
    (lambda held: held.__setitem__("target_reports", None), "scores are missing"),
])
def test_an_incomplete_multi_target_holdout_report_is_refused(edit, message):
    record = multi_target(rust_record("holdout"))
    edit(record["result"]["metrics"]["held_out"])
    with pytest.raises(ValueError, match=message):
        check(LINKED, record, "holdout")


def test_every_route_has_its_owner_wire_registered_in_both_readers_and_its_matrix_binding():
    assert {host.route: (host.wire, host.binding) for host in HOSTS.values()} == {
        "rust-core-linked-fold-sdk": (CORE_FOLD_WIRE, "rust_linked"),
        "rust-core-dynamic-fold-sdk": (CORE_FOLD_WIRE, "rust_dynamic"),
        "octave-dag-fold-sdk": (DAG_FOLD_WIRE, "octave")}
    assert {CORE_FOLD_WIRE, DAG_FOLD_WIRE} <= QUALIFICATION_WIRES
    reader = (Path(__file__).parents[1] / "pipeline_archive_evidence.mjs").read_text(encoding="utf-8")
    assert re.search(r'\[CORE_FOLD_WIRE\]: "nirs4all-core"', reader) and re.search(r'\[DAG_FOLD_WIRE\]: "dag-ml"', reader)


def mutated(build, kind, edit):
    record = copy.deepcopy(build(kind))
    edit(record)
    return record


def runtime(record):
    return record["run"]["runtime"]


def step(record):
    return record["recipe"]["pipeline"][0]


RUST_REFUSALS = {
    "recipe names the other linkage": (lambda r: step(r).__setitem__("methods_runtime_linkage", "dynamic"),
                                       "does not record the linked"),
    "runtime names the other linkage": (lambda r: runtime(r).__setitem__("methods_runtime_linkage", "dynamic"),
                                        "does not record the linked"),
    "attestation names the other linkage": (lambda r: runtime(r)["attestation"].__setitem__("linkage", "dynamic"),
                                            "does not record the linked"),
    "library not mapped before the first call": (lambda r: runtime(r).__setitem__("mapped_libn4m_before_first_call", []),
                                                 "does not show a linked"),
    "another Methods library": (lambda r: runtime(r).__setitem__("native_library_sha256", "0" * 64),
                                "Methods library differs"),
    "another Methods revision": (lambda r: runtime(r).__setitem__("library_revision", "9" * 40),
                                 "revision, version or ABI"),
    "not the portable build": (lambda r: runtime(r)["attestation"].__setitem__("build_info", "blas=1;openmp=0;cuda=0"),
                               "not the portable build"),
    "dirty Core source": (lambda r: runtime(r).__setitem__("core_source_dirty", "1"), "exact clean commit"),
    "another entry point": (lambda r: runtime(r).__setitem__("entrypoint", "nirs4all::other"), "not the Core Rust"),
    "observed fit scope leaks": (lambda r: runtime(r)["observations"].__setitem__("fit_cv_scopes_equal_fold_train", False),
                                 "leak or are not"),
    "another signed splitter": (lambda r: runtime(r)["observations"]["signed_splitter"]["params"].__setitem__("seed", 8),
                                "do not describe this fold design"),
}
SHARED_REFUSALS = {
    "fold dropped": (lambda r: r["result"].__setitem__("outputs", r["result"]["outputs"][:1]), "incomplete or renamed"),
    "fold renamed": (lambda r: r["result"]["outputs"][0].__setitem__("name", "fold-9"), "incomplete or renamed"),
    "sample unranked": (lambda r: r["result"]["outputs"][0]["values"].pop(), "rank every fit sample"),
    "samples reordered": (lambda r: r["result"]["outputs"][0].__setitem__("sample_ids", IDS[::-1]), "rank every fit sample"),
    "zero rank": (lambda r: r["result"]["outputs"][0]["values"].__setitem__(0, 0), "rank every fit sample"),
    "held-out evidence removed": (lambda r: r["result"].__setitem__("metrics", {}), "no held-out evidence"),
    "another dataset": (lambda r: r.__setitem__("datasetSha256", "e" * 64), "another dataset"),
    "wrong recipe profile": (lambda r: r["recipe"].__setitem__("profile", "other"), "matched fold profile"),
    "another splitter parameter": (lambda r: step(r)["params"].__setitem__("seed", 8), "owner's method and parameters"),
    "leakage audit forged": (lambda r: runtime(r)["leakage_audit"].__setitem__("passed", False), "leakage audit"),
}


@pytest.mark.parametrize(("name", "refusal"), RUST_REFUSALS.items(), ids=list(RUST_REFUSALS))
def test_a_rust_run_with_a_wrong_identity_is_refused(name, refusal):
    edit, message = refusal
    with pytest.raises(ValueError, match=message):
        check(LINKED, mutated(rust_record, "cv", edit), "cv")


def test_a_dynamic_run_must_show_a_library_that_was_not_mapped_before_the_first_call():
    record = rust_record("cv", DYNAMIC)
    runtime(record)["mapped_libn4m_before_first_call"] = ["/lib/libn4m.so.2.26.0"]
    with pytest.raises(ValueError, match="does not show a dynamic"):
        check(DYNAMIC, record, "cv")


@pytest.mark.parametrize(("name", "refusal"), SHARED_REFUSALS.items(), ids=list(SHARED_REFUSALS))
@pytest.mark.parametrize(("host", "build"), CASES, ids=["linked", "dynamic", "octave"])
def test_incomplete_or_foreign_outputs_are_refused_on_every_route(host, build, name, refusal):
    edit, message = refusal
    record = mutated(build, "cv", edit)
    with pytest.raises(ValueError, match=message):
        check(host, record, "cv")


def test_a_group_crossing_run_is_refused_even_when_its_audit_was_rewritten_to_pass():
    record = rust_record("cv")
    values = record["result"]["outputs"][0]["values"]
    values[0], values[2] = values[2], values[0]  # s1 (group a) now trains beside s2, s3 (group b) validates beside s4
    runtime(record)["leakage_audit"] = {**runtime(record)["leakage_audit"], "passed": True, "group_leaks": 0,
                                        "sample_leaks": 0}
    with pytest.raises(ValueError, match="leakage audit"):
        check(LINKED, record, "cv")


OCTAVE_REFUSALS = {
    "source archive of another owner": (lambda r: step(r)["source_case"].__setitem__("owner_archive_sha256", "0" * 64),
                                        "another source archive"),
    "recipe workflow of the other design": (lambda r: step(r).__setitem__("workflow", evidence.OCTAVE_WORKFLOWS["holdout"]),
                                            "not the Octave DAG-ML workflow"),
    "dirty DAG-ML source": (lambda r: runtime(r).__setitem__("dag_source_dirty", True), "exact clean commit"),
    "another Methods library": (lambda r: runtime(r).__setitem__("native_library_sha256", "0" * 64),
                                "library, revision or ABI differs"),
    "unidentified MEX": (lambda r: runtime(r).__setitem__("procedure_mex_sha256", "x"), "not identified by sha256"),
    "fold set not executed by DAG-ML": (lambda r: runtime(r)["observations"].__setitem__("dag_executed_methods_fold_set", False),
                                        "DAG-executed Methods fold set"),
    "refit saw held-out rows": (lambda r: runtime(r)["observations"].__setitem__("refit_contains_held_out_rows", True),
                                "DAG-executed Methods fold set"),
    "groups not passed to Methods": (lambda r: runtime(r)["observations"]["methods_inputs_passed"].__setitem__("groups", False),
                                     "DAG-executed Methods fold set"),
    "one FIT_CV result missing": (lambda r: runtime(r)["observations"]["dag_cv"].__setitem__("fit_cv_result_count", 1),
                                  "one FIT_CV result per fold"),
    "held-out predictions of other rows": (lambda r: r["result"]["metrics"]["held_out"]["validation_predictions"][0]
                                           .__setitem__("sample_ids", ["s2", "s1"]), "rank order"),
}


@pytest.mark.parametrize(("name", "refusal"), OCTAVE_REFUSALS.items(), ids=list(OCTAVE_REFUSALS))
def test_an_octave_run_with_a_wrong_identity_is_refused(name, refusal):
    edit, message = refusal
    with pytest.raises(ValueError, match=message):
        check(OCTAVE, mutated(octave_record, "cv", edit), "cv")


@pytest.mark.parametrize(("change", "message"), [
    ({"wire": "nirs4all-methods.pipeline-qualification"}, "wire"),
    ({"sourceArchiveSha256": "0" * 64}, "another source archive"),
    ({"role": "reference"}, "binding SDK run"),
    ({"mode": "out-n4a"}, "binding SDK run"),
])
def test_the_receipt_row_must_declare_the_owner_wire_the_staged_source_and_a_binding_run(change, message):
    with pytest.raises(ValueError, match=message):
        check(LINKED, rust_record("cv"), "cv", **change)


def test_an_archive_read_under_the_other_hosts_wire_is_refused():
    record = rust_record("cv")
    record["wire"] = DAG_FOLD_WIRE
    with pytest.raises(ValueError, match="sealed under the"):
        check(LINKED, record, "cv")


def test_a_cross_host_archive_is_refused_by_its_identity_not_only_by_its_wire_and_language_label():
    octave_as_rust, rust_as_octave = octave_record("cv", LINKED), rust_record("cv", OCTAVE)
    octave_as_rust["recipe"]["language"], rust_as_octave["recipe"]["language"] = "rust", "octave"
    with pytest.raises(ValueError, match="not the Core Rust"):
        check(LINKED, octave_as_rust, "cv")
    with pytest.raises(ValueError, match="not the GNU Octave"):
        check(OCTAVE, rust_as_octave, "cv")


def test_validation_ids_follow_the_signed_rank_order():
    assert validation_ids({"sample_ids": IDS, "values": ranks(["s1", "s2"], ["s6", "s3", "s4", "s5"])}) == ["s6", "s3", "s4", "s5"]


class TestReferenceChecksOpenTheFoldArchivesUnderTheirOwnersWire:
    """The reference-check step reads each fold archive under the wire the case's matched receipt declares for it."""

    METHOD, CASE = "splitters.spxy_g_fold", "c"
    RUNS = (("python-sdk-reference", None), ("r-sdk-dag-cv", None), ("rust-core-linked-fold-sdk", CORE_FOLD_WIRE),
            ("octave-dag-fold-sdk", DAG_FOLD_WIRE))

    @classmethod
    def stage(cls, tmp_path, kind="folds"):
        base = tmp_path / cls.METHOD
        (base / cls.CASE).mkdir(parents=True)
        runs = [{"id": name, "archive": f"{cls.CASE}/{name}.n4a", **({"wire": wire} if wire else {})}
                for name, wire in cls.RUNS]
        receipt = f"{cls.METHOD}/{cls.CASE}/matched-receipt.json"
        (tmp_path / receipt).write_text(json.dumps({"case": {"id": cls.CASE, "runs": runs}}))
        links = [{"path": f"{cls.METHOD}/{run['archive']}"} for run in runs[1:]]
        case = {"id": cls.CASE, "kind": kind, "partitionBuilds": [{}], "reference": f"{cls.METHOD}/{runs[0]['archive']}",
                "matchedReceipt": receipt, "variantArchives": links}
        rows = [{"nativeCheck": "pass", "note": "n"} for _ in links]
        scenario = {"id": cls.CASE, "reference": {}, "canonicalReferenceOperand": "reference", "variants": rows}
        return {cls.METHOD: {"cases": [case], "scenarios": [scenario]}}, rows

    def read(self, tmp_path, monkeypatch, entries):
        from benchmarks.cross_binding import pipeline_reference_checks as checks

        output = {"name": "fold-0", "input_partition": "fit", "sample_ids": ["a", "b", "c"], "values": [1, -1, 2]}
        seen = []

        def read_archives(paths, *_, wires=None, **__):
            seen.append(wires)
            return [{"run": {"method": self.METHOD, "role": "reference" if not index else "binding"},
                     "datasetSha256": "x", "result": {"outputs": [dict(output)]}} for index in range(len(paths))]

        monkeypatch.setattr(checks, "read_archives", read_archives)
        (tmp_path / "runtime/core/src").mkdir(parents=True)
        checks.add_reference_checks(tmp_path.resolve(), entries)
        return seen

    def test_each_owner_archive_is_read_under_its_declared_wire_and_gets_its_reference_row(self, tmp_path, monkeypatch):
        entries, rows = self.stage(tmp_path)
        seen = self.read(tmp_path, monkeypatch, entries)
        assert seen == [[METHODS_WIRE, METHODS_WIRE, CORE_FOLD_WIRE, DAG_FOLD_WIRE]]
        assert [row["referenceCheck"] for row in rows] == ["pass"] * 3

    def test_a_case_that_is_not_a_fold_case_is_read_as_before(self, tmp_path, monkeypatch):
        entries, _ = self.stage(tmp_path, kind="retention")
        seen = self.read(tmp_path, monkeypatch, entries)
        assert seen == [[METHODS_WIRE] * 4]
