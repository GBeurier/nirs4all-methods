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
