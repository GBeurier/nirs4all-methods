"""Typed CPU builds are build conformance; only a witnessed or a failed build is shown as a variant row."""

import copy
import json

import pytest

from benchmarks.cross_binding import sdk_cpu_build_evidence as evidence
from benchmarks.cross_binding.build_conformance import FIELD, TYPED_KINDS, rows_agree, typed, well_formed

METHOD, CASE = "splitters.kmeans", "20-seed0"
REVISION = "e" * 40
PRIMARY_SHA = "1" * 64
ROUTE = {"code": "nirs4all.explicit_legacy_engine", "engine": "legacy", "operation": "run", "schema_version": 1}
HOST = {"python": "3.11.15", "numpy": "2.4.6", "sdk": "nirs4all", "sdk_version": "1.4.15",
        "sdk_git_commit": "9" * 40, "sdk_source_dirty": False, "entrypoint": "nirs4all.run"}
LIBRARIES = {"blas-on": "b" * 64, "omp-on": "c" * 64, "blas-omp": "d" * 64}
IDS = ["a", "b", "c", "d"]
SCOPE = {"id": CASE, "kind": "folds"}


@pytest.mark.parametrize("conflict", [None, "archive", "receipt"])
def test_staging_reuses_inherited_cpu_archives_only_when_identical(tmp_path, monkeypatch, conflict):
    preview, donor = tmp_path / "preview", tmp_path / "donor"
    preview.mkdir()
    donor.mkdir()
    original = {"archive": "blas.n4a", "sourceArchiveSha256": PRIMARY_SHA}
    added = {"archive": "openmp.n4a", "sourceArchiveSha256": PRIMARY_SHA}
    existing = {**SCOPE, "partitionBuilds": [original]}
    entries = {METHOD: {"cases": [existing]}}
    inherited = {**original, "sourceArchiveSha256": "2" * 64} if conflict == "receipt" else original
    (donor / "index.json").write_text(json.dumps({METHOD: {"cases": [
        {**SCOPE, "partitionBuilds": [inherited, added]},
    ]}}))
    (preview / "blas.n4a").write_bytes(b"identical BLAS archive")
    (donor / "blas.n4a").write_bytes(b"other BLAS archive" if conflict == "archive" else b"identical BLAS archive")
    (donor / "openmp.n4a").write_bytes(b"new OpenMP archive")
    checked = []
    monkeypatch.setattr(evidence, "apply_sdk_cpu_builds", lambda root, records, *args, **kwargs: checked.extend(records))

    if conflict:
        with pytest.raises(ValueError, match="conflicting staged SDK CPU archive"):
            evidence.stage_sdk_cpu_builds(preview, entries, [donor], None, None)
        assert existing["partitionBuilds"] == [original]
        assert not checked
    else:
        assert evidence.stage_sdk_cpu_builds(preview, entries, [donor], None, None) == 1
        assert existing["partitionBuilds"] == [original, added]
        assert (preview / "openmp.n4a").read_bytes() == b"new OpenMP archive"
        assert checked == [METHOD]


def fold(name, values):
    return {"name": name, "input_partition": "fit", "sample_ids": IDS, "values": values}


FOLDS = [fold("fold-0", [1, 2, -1, -1]), fold("fold-1", [-1, -1, 1, 2])]
# The same two membership sets with the within-fold order of fold-0 changed.
REORDERED = [fold("fold-0", [2, 1, -1, -1]), FOLDS[1]]


def primary_record(outputs=FOLDS, language="Python"):
    return {
        "run": {"method": METHOD, "scenario": CASE, "mode": "in-n4a", "role": "binding",
                "runtime": {**HOST, "library_revision": REVISION, "native_library_sha256": "a" * 64,
                            "engine_receipt": ROUTE}},
        "recipe": {"language": language, "pipeline": [{"operator": "kmeans"}]},
        "datasetSha256": "2" * 64, "sha256": PRIMARY_SHA, "result": {"outputs": copy.deepcopy(outputs)},
    }


def build_record(build, outputs=FOLDS, primary=None, **runtime):
    base = primary or primary_record()
    record = copy.deepcopy(base)
    record["sha256"] = {"blas-on": "3", "omp-on": "4", "blas-omp": "5"}.get(build, "6") * 64
    record["run"].update(role="variant")
    record["run"]["runtime"] = {
        **{key: value for key, value in base["run"]["runtime"].items() if key != "engine_receipt"},
        "native_library_sha256": LIBRARIES.get(build, "f" * 64), "route": ROUTE, "build_profile": build,
        "source_archive_sha256": base["sha256"], **runtime,
    }
    record["result"] = {"outputs": copy.deepcopy(outputs)}
    return record


def row(build="blas-on", outputs=FOLDS, **kwargs):
    return evidence.typed_row(build, f"{METHOD}/{CASE}/cpu-builds/python-folds-{build}.n4a",
                              build_record(build, outputs), primary_record(), SCOPE, **kwargs)


def test_classifier_build_requires_exact_labels_and_matches_score_fields():
    scope = {"sample_ids": ["test-0"], "classes": ["a", "b"]}
    expected = [{**scope, "name": "prediction_labels", "values": ["a"]},
                {**scope, "name": "decision_scores", "values": [[1.0, -1.0]]}]
    candidate = copy.deepcopy(expected)
    candidate[1]["values"][0][0] += 5e-13
    assert evidence.compare_build_outputs("classification", candidate, expected)["status"] == "pass"
    candidate[0]["values"][0] = "b"
    assert evidence.compare_build_outputs("classification", candidate, expected)["status"] == "fail"
    with pytest.raises(ValueError, match="different fields"):
        evidence.compare_build_outputs("classification", candidate[:1], expected)


def test_every_typed_receipt_kind_has_a_conformance_kind():
    assert set(evidence.RECEIPT_KEYS) == set(TYPED_KINDS)


def test_a_typed_record_names_its_check_and_replays_exactly():
    claim = row()
    assert typed(claim) and well_formed(claim)
    assert claim["comparison"] == {"kind": "folds", "membership_differences": 0, "order_differences": 0,
                                   "passed": True, "status": "pass"}
    assert (claim["archiveSha256"], claim["sourceArchiveSha256"]) == ("3" * 64, PRIMARY_SHA)
    assert rows_agree([row()], [claim]) and not rows_agree([row()], [{**claim, "build": "omp-on"}])
    forged = {**claim, "comparison": {**claim["comparison"], "order_differences": 1}}
    assert well_formed(forged) and not rows_agree([claim], [forged])


def test_a_changed_fold_order_is_a_failed_comparison_not_a_forgery():
    claim = row(outputs=REORDERED)
    assert claim["comparison"]["status"] == "fail"
    assert claim["comparison"]["membership_differences"] == 0 and claim["comparison"]["order_differences"] == 2
    passing = {**claim, "comparison": {**claim["comparison"], "status": "pass"}}
    assert not rows_agree([claim], [passing])


@pytest.mark.parametrize("change", [
    pytest.param(lambda r: r["run"]["runtime"].update(build_profile="omp-on"), id="swapped-build"),
    pytest.param(lambda r: r["run"]["runtime"].update(source_archive_sha256="7" * 64), id="swapped-source-digest"),
    pytest.param(lambda r: r["run"].update(role="binding"), id="role"),
    pytest.param(lambda r: r["run"].update(mode="out-n4a"), id="mode"),
    pytest.param(lambda r: r["run"].update(scenario="other"), id="scenario"),
    pytest.param(lambda r: r["run"].update(method="splitters.kennard_stone"), id="method"),
    pytest.param(lambda r: r.update(datasetSha256="8" * 64), id="dataset"),
    pytest.param(lambda r: r["recipe"].update(pipeline=[]), id="recipe"),
    pytest.param(lambda r: r["run"]["runtime"].update(route={**ROUTE, "engine": "dag"}), id="route"),
    pytest.param(lambda r: r["run"]["runtime"].update(library_revision="f" * 40), id="library-revision"),
    pytest.param(lambda r: r["run"]["runtime"].pop("native_library_sha256"), id="library-digest"),
    pytest.param(lambda r: r["run"]["runtime"].update(sdk_version="1.4.16"), id="sdk"),
    pytest.param(lambda r: r["run"]["runtime"].update(python="3.12.0"), id="interpreter"),
])
def test_a_build_archive_of_another_scope_or_host_is_refused(change):
    candidate = build_record("blas-on")
    change(candidate)
    with pytest.raises(ValueError, match="differs in its recipe, input, source, role or host"):
        evidence.typed_row("blas-on", "x.n4a", candidate, primary_record(), SCOPE)


def test_the_build_must_be_a_cpu_build_and_the_check_a_typed_one():
    candidate = build_record("cuda-on")
    with pytest.raises(ValueError, match="differs in its recipe"):
        evidence.typed_row("cuda-on", "x.n4a", candidate, primary_record(), SCOPE)
    with pytest.raises(ValueError, match="not a typed SDK check"):
        evidence.typed_row("blas-on", "x.n4a", build_record("blas-on"), primary_record(),
                           {**SCOPE, "kind": "prediction"})
    with pytest.raises(ValueError, match="differs in its recipe"):
        row(revision="0" * 40)


def test_an_r_primary_may_record_no_methods_revision():
    primary = primary_record(language="R")
    del primary["run"]["runtime"]["library_revision"]
    candidate = build_record("blas-on", primary=primary, library_revision=REVISION)
    claim = evidence.typed_row("blas-on", "x.n4a", candidate, primary, SCOPE, revision=REVISION)
    assert claim["comparison"]["status"] == "pass"
    del candidate["run"]["runtime"]["library_revision"]
    with pytest.raises(ValueError, match="differs in its recipe"):
        evidence.typed_row("blas-on", "x.n4a", candidate, primary, SCOPE)


def selector(prediction):
    return [{"name": "selected-spectra", "sample_ids": ["a"], "selected_columns": [1, 2], "selection_order": [1, 2],
             "values": [[10.0, 20.0]]},
            {"name": "prediction", "sample_ids": ["a"], "values": [prediction]}]


def retention(mask):
    return [{"name": "calibration-mask", "sample_ids": ["a", "b", "c"], "values": mask,
             "retained_ids": [i for i, keep in zip("abc", mask, strict=True) if keep]}]


def diagnostic(score):
    return [{"name": "diagnostic", "kind": "diagnostic_fields", "operation": "fixture",
             "fields": {"scores": {"dtype": "float64", "shape": [2], "values": [score, 2.0]},
                        "labels": {"dtype": "int64", "shape": [1], "values": [2**60]}}}]


@pytest.mark.parametrize("kind, portable, same, near, different", [
    ("selection", selector(30.0), selector(30.0), selector(30.0 + 1e-10), selector(31.0)),
    ("retention", retention([True, False, True]), retention([True, False, True]),
     retention([True, False, True]), retention([True, True, True])),
    ("diagnostics", diagnostic(1.0), diagnostic(1.0), diagnostic(1.0 + 1e-14), diagnostic(1.0 + 1e-9)),
], ids=["selection", "retention", "diagnostics"])
def test_every_typed_kind_records_a_comparison_that_survives_the_index(kind, portable, same, near, different):
    scope = {"id": CASE, "kind": kind}
    primary = primary_record(portable)

    def claim(outputs):
        record = build_record("omp-on", outputs, primary=primary)
        return evidence.typed_row("omp-on", "x.n4a", record, primary, scope)

    stored = json.loads(json.dumps(claim(same)))  # the index stores the record as JSON
    assert typed(stored) and well_formed(stored) and stored["comparison"]["kind"] == kind
    assert stored["comparison"]["status"] == "pass" and rows_agree([claim(same)], [stored])
    # A difference below the owner's tolerance passes, and its measured float is replayed exactly.
    within = json.loads(json.dumps(claim(near)))
    assert within["comparison"]["status"] == "pass" and rows_agree([claim(near)], [within])
    failed = claim(different)
    assert failed["comparison"]["status"] == "fail"
    forged = {**failed, "comparison": {**failed["comparison"], "status": "pass"}}
    assert well_formed(forged) and not rows_agree([failed], [forged])


# ------------------------------------------------------------------------------------- the projection


def project(tmp_path, monkeypatch, runtimes=None, outputs=None, receipts=None, kind="folds", entry=None):
    """Run apply_sdk_cpu_builds over one case whose three CPU builds are read from the fake archives."""
    runtimes, outputs = runtimes or {}, outputs or {}
    primary = primary_record()
    names = {build: f"{METHOD}/{CASE}/cpu-builds/python-folds-{build}.n4a" for build in LIBRARIES}
    records = {f"{METHOD}/{CASE}/python-sdk-methods.n4a": primary}
    claims = {}
    for build, name in names.items():
        records[name] = build_record(build, outputs.get(build, FOLDS), **runtimes.get(build, {}))
        claims[build] = evidence.typed_row(build, name, records[name], primary, SCOPE)
    if receipts is None:
        receipts = [{"archive": name, "sourceArchiveSha256": PRIMARY_SHA,
                     "comparison": {key: value for key, value in claims[build]["comparison"].items() if key != "kind"}}
                    for build, name in names.items()]
    binding = {"name": "R SDK native split", "implementationType": "binding", "nativeCheck": "pass"}
    case = {"id": CASE, "kind": kind, "native": f"{METHOD}/{CASE}/python-sdk-methods.n4a",
            "variantArchives": [{"label": "R SDK native split archive", "path": f"{METHOD}/{CASE}/r.n4a"}],
            evidence.RECEIPT_KEYS[kind]: receipts}
    entries = entry or {METHOD: {"cases": [case], "scenarios": [{"id": CASE, "variants": [copy.deepcopy(binding)]}]}}
    root = tmp_path.resolve()
    monkeypatch.setattr(evidence, "read_archives",
                        lambda paths, *_args, **_kwargs: [records[path.relative_to(root).as_posix()] for path in paths])
    evidence.apply_sdk_cpu_builds(root, entries, REVISION)
    return entries[METHOD], case, binding


def test_cpu_builds_are_recorded_as_conformance_and_invent_no_variant(tmp_path, monkeypatch):
    entry, case, binding = project(tmp_path, monkeypatch)
    assert [claim["build"] for claim in case[FIELD]] == ["blas-on", "omp-on", "blas-omp"]
    assert all(claim["comparison"]["status"] == "pass" and well_formed(claim) for claim in case[FIELD])
    # The existing binding row and its link are the only variant; the raw receipts stay as replayed.
    assert entry["scenarios"][0]["variants"] == [binding]
    assert [link["path"] for link in case["variantArchives"]] == [f"{METHOD}/{CASE}/r.n4a"]
    assert [receipt["archive"] for receipt in case["partitionBuilds"]] == [claim["archive"] for claim in case[FIELD]]


def test_a_witnessed_build_is_the_only_one_shown(tmp_path, monkeypatch):
    witness = {"blas-on": {"backend_dispatch": [{"kind": "cblas", "symbol": "cblas_dgemm"}]},
               # OpenMP is not what a BLAS call witnesses, and an empty witness proves no dispatch.
               "omp-on": {"backend_dispatch": [{"kind": "cblas", "symbol": "cblas_dgemm"}]},
               "blas-omp": {"backend_dispatch": [{"kind": "openmp-team", "symbol": "n4m_omp_region"}]}}
    entry, case, binding = project(tmp_path, monkeypatch, runtimes=witness)
    names = [row["name"] for row in entry["scenarios"][0]["variants"][1:]]
    assert names == ["BLAS build · cblas_dgemm", "BLAS + OpenMP build · OpenMP observed · n4m_omp_region"]
    assert [link["path"] for link in case["variantArchives"][1:]] == [
        claim["archive"] for claim in case[FIELD] if claim["build"] != "omp-on"]
    shown = entry["scenarios"][0]["variants"][1]
    assert shown["implementationType"] == "build" and shown["nativeCheck"] == "pass"
    assert shown["nativeDelta"] == {"metric": "Fold assignments changed", "value": 0, "tolerance": 0}
    assert "timing" not in " ".join(shown).lower() and not {"milliseconds", "elapsed_ms"} & set(shown)
    assert len(case[FIELD]) == 3


def test_a_failed_build_stays_visible_with_its_measured_diagnostic(tmp_path, monkeypatch):
    entry, case, _ = project(tmp_path, monkeypatch, outputs={"omp-on": REORDERED})
    (shown,) = entry["scenarios"][0]["variants"][1:]
    assert shown["name"] == "OpenMP build · dispatch unconfirmed" and shown["nativeCheck"] == "fail"
    assert "differs from portable" in shown["note"] and "order changes against the portable run: 2" in shown["note"]
    assert [link["path"] for link in case["variantArchives"][1:]] == [case[FIELD][1]["archive"]]
    assert [claim["comparison"]["status"] for claim in case[FIELD]] == ["pass", "fail", "pass"]
    assert case[FIELD][1]["comparison"]["order_differences"] == 2


@pytest.mark.parametrize("damage, message", [
    ("comparison", "does not replay"),
    ("source", "does not replay"),
    ("twice", "recorded twice"),
])
def test_a_receipt_that_the_archives_do_not_replay_is_refused(tmp_path, monkeypatch, damage, message):
    _, case, _ = project(tmp_path, monkeypatch)
    receipts = copy.deepcopy(case["partitionBuilds"])
    if damage == "comparison":
        receipts[0]["comparison"] = {**receipts[0]["comparison"], "order_differences": 1}
    elif damage == "source":
        receipts[0]["sourceArchiveSha256"] = "9" * 64
    else:
        receipts[1] = receipts[0]
    with pytest.raises(ValueError, match=message):
        project(tmp_path, monkeypatch, receipts=receipts)


def test_a_primary_of_another_method_is_refused(tmp_path, monkeypatch):
    _, case, _ = project(tmp_path, monkeypatch)
    entries = {"splitters.kennard_stone": {"cases": [copy.deepcopy(case)], "scenarios": [{"id": CASE, "variants": []}]}}
    with pytest.raises(ValueError, match="another method"):
        project(tmp_path, monkeypatch, entry=entries)


def test_an_archive_outside_the_evidence_root_is_never_read(tmp_path, monkeypatch):
    monkeypatch.setattr(evidence, "read_archives", lambda *_a, **_k: pytest.fail("must not read"))
    case = {"id": CASE, "kind": "folds", "native": "../outside.n4a", "partitionBuilds": [{"archive": "x.n4a"}]}
    with pytest.raises(ValueError, match="Invalid SDK CPU build archive path"):
        evidence.apply_sdk_cpu_builds(tmp_path.resolve(), {
            METHOD: {"cases": [case], "scenarios": [{"id": CASE, "variants": []}]}}, REVISION)


# ----------------------------------------------- the portable operand of a CUDA primary (utilities.sweep)

SWEEP_METHOD, SWEEP_CASE = "utilities.sweep", "sweep-pls-cuda-device-48x1024-v1"
SWEEP_SCOPE = {"id": SWEEP_CASE, "kind": "diagnostics"}
CUDA_INFO = "\nn4m-build-capabilities-v1;blas=0;openmp=0;cuda=1"
PORTABLE_INFO = "\nn4m-build-capabilities-v1;blas=0;openmp=0;cuda=0"
# candidate_rmse of the archived device configuration (48 x 1024, four folds, components 1 to 3).
RMSE = [1.4474284891248452, 1.4595835486678153, 1.4582143049026584]
COUNTER = {"ridge": "n_ridge_dual_materialized_cv_fits", "host": "n_pls_moment_host_cv_fits",
           "device": "n_pls_moment_cuda_device_cv_fits", "batches": "n_pls_moment_cuda_many_batched_batches",
           "jobs": "n_pls_moment_cuda_many_batched_jobs"}
# configuration -> (counters recorded with a CUDA device, counters of the same sweep without one)
CONFIGURATIONS = {
    "ridge-prepared": ({"ridge": 9}, {"ridge": 9}),
    "pls-host": ({"host": 4}, {"host": 4}),
    "pls-device": ({"device": 4}, {"host": 4}),
    "pls-batched": ({"device": 4, "batches": 1, "jobs": 4}, {"host": 4}),
}


def sweep(rmse=RMSE, **counters):
    fields = {"candidate_rmse": {"dtype": "float64", "shape": [3], "values": list(rmse)},
              **{name: {"dtype": "int64", "shape": [], "values": [counters.get(key, 0)]}
                 for key, name in COUNTER.items()}}
    return [{"name": "diagnostic", "kind": "diagnostic_fields", "operation": "utilities.sweep", "fields": fields,
             "comparison_tolerance": {"rtol": 0.0, "atol": 1e-8}}]


def cuda_primary(**counters):
    record = primary_record(sweep(**counters))
    record["run"].update(method=SWEEP_METHOD, scenario=SWEEP_CASE)
    record["run"]["runtime"]["methods_build_info"] = CUDA_INFO
    return record


def operand(primary, outputs=None, **runtime):
    """The sealed record of a portable replay of the CUDA primary."""
    return build_record(evidence.PORTABLE, outputs or sweep(host=4), primary=primary,
                        **{"methods_build_info": PORTABLE_INFO, **runtime})


def operand_row(primary=None, **kwargs):
    primary = primary or cuda_primary(device=4)
    return evidence.typed_row(evidence.PORTABLE, f"{SWEEP_METHOD}/{SWEEP_CASE}/cpu-builds/portable.n4a",
                              operand(primary, **kwargs), primary, SWEEP_SCOPE)


def test_the_sweep_counters_are_the_ones_the_qualification_profiles_record():
    from benchmarks.cross_binding import sdk_diagnostic_supplements as supplements
    assert evidence.SWEEP_COUNTERS == supplements.SWEEP_COUNTERS == set(COUNTER.values())
    assert evidence.COUNTER_PROFILE == "sweep-backend-counters-v1"


@pytest.mark.parametrize("configuration", CONFIGURATIONS)
def test_a_portable_operand_proves_the_output_and_verifies_each_backends_counters(configuration):
    cuda, portable = CONFIGURATIONS[configuration]
    primary = cuda_primary(**cuda)
    claim = operand_row(primary, outputs=sweep(**portable))
    comparison = claim["comparison"]
    assert claim["build"] == "dev-release" and typed(claim) and well_formed(claim)
    assert comparison["status"] == "pass" and comparison["kind"] == "diagnostics"
    # The scientific field is compared strictly; the counters are witnesses and no compared field.
    assert comparison["fields"] == {"candidate_rmse": {"max_abs_error": 0.0, "passed": True}}
    witness = comparison["backend_counters"]
    assert (witness["profile"], witness["device_side"], witness["passed"]) == ("sweep-backend-counters-v1", "primary", True)
    assert witness["primary"] == {name: cuda.get(key, 0) for key, name in COUNTER.items()}
    assert witness["candidate"] == {name: portable.get(key, 0) for key, name in COUNTER.items()}
    assert witness["expected_without_device"] == witness["candidate"]
    stored = json.loads(json.dumps(claim))  # the index stores the record as JSON
    assert rows_agree([operand_row(primary, outputs=sweep(**portable))], [stored])


def test_the_portable_operand_is_a_conformance_record_of_the_baseline_not_a_dispatch_claim():
    claim = operand_row()
    assert set(claim) == {"build", "archive", "archiveSha256", "sourceArchiveSha256", "comparison"}
    assert (claim["archiveSha256"], claim["sourceArchiveSha256"]) == ("6" * 64, PRIMARY_SHA)
    assert evidence.witnessed(evidence.PORTABLE, {"backend_dispatch": [{"kind": "cublas", "symbol": "cublasDgemm"}]}) == []


@pytest.mark.parametrize("shift, status", [(1e-13, "pass"), (1e-9, "fail")])
def test_the_scientific_tolerance_is_not_widened_for_the_portable_operand(shift, status):
    # 1e-9 is inside the original protocol bound (atol 1e-8) yet outside the build comparison, which stays 1e-12.
    outputs = sweep(rmse=[RMSE[0] + shift, *RMSE[1:]], host=4)
    comparison = operand_row(outputs=outputs)["comparison"]
    assert comparison["status"] == status and comparison["fields"]["candidate_rmse"]["passed"] is (status == "pass")
    assert comparison["backend_counters"]["passed"]


@pytest.mark.parametrize("counters", [
    {"device": 4},               # a build without a device claims a device dispatch
    {"host": 3},                 # a fit went missing
    {"host": 5},                 # a fit was run twice
    {"host": 4, "batches": 1},   # a device batch without a device
    {"host": 4, "jobs": 4},
    {"host": 4, "ridge": 1},     # a counter the device never moves
    {"host": 2, "device": 2},    # the total is right but half of it claims a device
])
def test_counters_that_the_other_build_does_not_imply_fail_and_stay_visible(counters):
    claim = operand_row(outputs=sweep(**counters))
    comparison = claim["comparison"]
    assert comparison["status"] == "fail" and comparison["backend_counters"]["passed"] is False
    assert comparison["fields"]["candidate_rmse"]["passed"]  # the output agrees, the discrepancy is the counters'
    forged = {**claim, "comparison": {**comparison, "status": "pass"}}
    assert well_formed(forged) and not rows_agree([claim], [forged])
    backend = {**comparison["backend_counters"], "passed": True}
    assert not rows_agree([claim], [{**claim, "comparison": {**comparison, "backend_counters": backend}}])


def test_the_counters_of_the_device_side_are_witnesses_of_that_side_too():
    # The CUDA primary records 3 device fits while the portable replay ran 4: the conserved total differs.
    comparison = operand_row(primary=cuda_primary(device=3))["comparison"]
    assert comparison["status"] == "fail" and comparison["backend_counters"]["expected_without_device"][COUNTER["host"]] == 3


def test_the_device_may_be_on_either_side():
    claim = evidence.compare_build_outputs("diagnostics", sweep(device=4), sweep(host=4), devices=(True, False))
    assert claim["status"] == "pass" and claim["backend_counters"]["device_side"] == "candidate"
    assert evidence.compare_build_outputs("diagnostics", sweep(host=4), sweep(device=4), devices=(False, True))["status"] == "pass"


@pytest.mark.parametrize("devices", [(False, False), (True, True), (None, True), (False, None), None])
def test_builds_with_the_same_or_an_unknown_device_still_compare_every_counter(devices):
    comparison = evidence.compare_build_outputs("diagnostics", sweep(host=4), sweep(device=4), devices=devices)
    assert comparison["status"] == "fail" and "backend_counters" not in comparison
    assert {COUNTER["host"], COUNTER["device"]} <= {name for name, row in comparison["fields"].items() if not row["passed"]}
    same = evidence.compare_build_outputs("diagnostics", sweep(device=4), sweep(device=4), devices=devices)
    assert same["status"] == "pass" and set(same["fields"]) == {"candidate_rmse", *COUNTER.values()}


def test_another_operation_never_gets_a_backend_exemption():
    comparison = evidence.compare_build_outputs("diagnostics", diagnostic(1.0), diagnostic(2.0), devices=(False, True))
    assert comparison["status"] == "fail" and "backend_counters" not in comparison and set(comparison["fields"]) == {"scores", "labels"}


def test_a_sweep_without_its_counters_has_no_backend_witness():
    def bare(outputs):
        return [{**outputs[0], "fields": {"candidate_rmse": outputs[0]["fields"]["candidate_rmse"]}}]

    with pytest.raises(ValueError, match="without its dispatcher counters"):
        evidence.compare_build_outputs("diagnostics", bare(sweep()), bare(sweep()), devices=(False, True))
    with pytest.raises(ValueError, match="Different diagnostic output fields"):
        evidence.compare_build_outputs("diagnostics", bare(sweep()), sweep(device=4), devices=(False, True))
    wide = sweep(device=4)
    wide[0]["fields"][COUNTER["device"]]["shape"] = [1]
    with pytest.raises(ValueError, match="different shape or dtype"):
        evidence.compare_build_outputs("diagnostics", sweep(host=4), wide, devices=(False, True))


@pytest.mark.parametrize("change", [
    pytest.param(lambda r: r["run"].update(scenario="sweep-other"), id="scenario"),
    pytest.param(lambda r: r["run"].update(role="binding"), id="role"),
    pytest.param(lambda r: r["run"]["runtime"].update(source_archive_sha256="7" * 64), id="source-digest"),
    pytest.param(lambda r: r["run"]["runtime"].update(build_profile="cuda-on"), id="build"),
    pytest.param(lambda r: r["run"]["runtime"].update(native_library_sha256="a" * 64), id="the-primary's-library"),
    pytest.param(lambda r: r["run"]["runtime"].pop("native_library_sha256"), id="library-digest"),
    pytest.param(lambda r: r["run"]["runtime"].update(library_revision="f" * 40), id="library-revision"),
    pytest.param(lambda r: r["run"]["runtime"].update(sdk_version="1.4.16"), id="sdk"),
    pytest.param(lambda r: r["run"]["runtime"].update(sdk_git_commit="0" * 40), id="sdk-commit"),
    pytest.param(lambda r: r["run"]["runtime"].update(route={**ROUTE, "engine": "dag"}), id="route"),
    pytest.param(lambda r: r.update(datasetSha256="8" * 64), id="dataset"),
    pytest.param(lambda r: r["recipe"].update(pipeline=[]), id="recipe"),
])
def test_a_portable_operand_of_another_scope_runtime_or_library_is_refused(change):
    primary = cuda_primary(device=4)
    candidate = operand(primary)
    change(candidate)
    with pytest.raises(ValueError, match="differs in its recipe, input, source, role or host"):
        evidence.typed_row(evidence.PORTABLE, "x.n4a", candidate, primary, SWEEP_SCOPE)


def test_a_capability_stamp_that_claims_a_device_is_compared_not_trusted():
    # A portable archive that stamps CUDA is compared like any build with the same device: counters must be equal.
    claim = operand_row(methods_build_info=CUDA_INFO)["comparison"]
    assert claim["status"] == "fail" and "backend_counters" not in claim


def test_the_capability_stamp_is_read_from_any_recorded_form():
    assert evidence.cuda_capable({"methods_build_info": CUDA_INFO}) is True
    assert evidence.cuda_capable({"build_info": PORTABLE_INFO}) is False
    assert evidence.cuda_capable({"build_capabilities": {"schema_version": 1, "blas": False, "openmp": False, "cuda": True}}) is True
    assert evidence.cuda_capable({}) is None and evidence.cuda_capable({"methods_build_info": "unstamped"}) is None


def project_sweep(tmp_path, monkeypatch, outputs=None, **runtime):
    """Run apply_sdk_cpu_builds over a CUDA-primary sweep case with one portable receipt."""
    primary = cuda_primary(device=4)
    name = f"{SWEEP_METHOD}/{SWEEP_CASE}/cpu-builds/python-diagnostics-dev-release.n4a"
    records = {f"{SWEEP_METHOD}/{SWEEP_CASE}/python-binding.n4a": primary, name: operand(primary, outputs, **runtime)}
    claim = evidence.typed_row(evidence.PORTABLE, name, records[name], primary, SWEEP_SCOPE)
    receipt = {"archive": name, "sourceArchiveSha256": PRIMARY_SHA,
               "comparison": {key: value for key, value in claim["comparison"].items() if key != "kind"}}
    case = {"id": SWEEP_CASE, "kind": "diagnostics", "native": f"{SWEEP_METHOD}/{SWEEP_CASE}/python-binding.n4a",
            "diagnosticBuilds": [receipt]}
    entries = {SWEEP_METHOD: {"cases": [case], "scenarios": [{"id": SWEEP_CASE, "variants": []}]}}
    root = tmp_path.resolve()
    monkeypatch.setattr(evidence, "read_archives",
                        lambda paths, *_args, **_kwargs: [records[path.relative_to(root).as_posix()] for path in paths])
    evidence.apply_sdk_cpu_builds(root, entries, REVISION)
    return entries[SWEEP_METHOD], case, receipt


def test_the_projection_records_the_portable_operand_and_invents_no_variant(tmp_path, monkeypatch):
    entry, case, receipt = project_sweep(tmp_path, monkeypatch)
    (claim,) = case[FIELD]
    assert claim["build"] == "dev-release" and claim["comparison"]["status"] == "pass"
    assert claim["comparison"]["backend_counters"]["passed"] and entry["scenarios"][0]["variants"] == []
    assert "variantArchives" not in case and case["diagnosticBuilds"] == [receipt]  # the raw receipt stays


def test_a_portable_operand_that_disagrees_is_shown_with_its_diagnostic(tmp_path, monkeypatch):
    entry, case, _ = project_sweep(tmp_path, monkeypatch, outputs=sweep(rmse=[2.0, *RMSE[1:]], host=4))
    (shown,) = entry["scenarios"][0]["variants"]
    assert shown["name"] == "Portable build · differs from the primary run" and shown["nativeCheck"] == "fail"
    assert shown["implementationType"] == "build" and shown["nativeDelta"]["metric"] == "Max absolute diagnostic difference"
    assert "accelerated primary run" in shown["note"] and "verified as witnesses (sweep-backend-counters-v1)" in shown["note"]
    assert [link["label"] for link in case["variantArchives"]] == ["Portable SDK archive"]
    assert case[FIELD][0]["comparison"]["status"] == "fail"


def test_a_receipt_with_other_counters_than_the_archives_replay_is_refused(tmp_path, monkeypatch):
    _, _, receipt = project_sweep(tmp_path, monkeypatch)
    forged = copy.deepcopy(receipt)
    forged["comparison"]["backend_counters"]["passed"] = False
    primary = cuda_primary(device=4)
    name = receipt["archive"]
    records = {f"{SWEEP_METHOD}/{SWEEP_CASE}/python-binding.n4a": primary, name: operand(primary)}
    case = {"id": SWEEP_CASE, "kind": "diagnostics", "native": f"{SWEEP_METHOD}/{SWEEP_CASE}/python-binding.n4a",
            "diagnosticBuilds": [forged]}
    monkeypatch.setattr(evidence, "read_archives",
                        lambda paths, *_a, **_k: [records[path.relative_to(tmp_path.resolve()).as_posix()] for path in paths])
    with pytest.raises(ValueError, match="does not replay"):
        evidence.apply_sdk_cpu_builds(tmp_path.resolve(), {SWEEP_METHOD: {
            "cases": [case], "scenarios": [{"id": SWEEP_CASE, "variants": []}]}}, REVISION)
