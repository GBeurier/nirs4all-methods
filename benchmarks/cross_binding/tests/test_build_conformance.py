"""Verify builds apart from their displayed variant rows.

A build whose backend dispatch was not observed is still compared with the
portable run and recorded; absence, corruption and failure stay explicit.
"""

import json
from copy import deepcopy
from pathlib import Path

import pytest

from benchmarks.cross_binding import run_sdk_prediction_variants as variants
from benchmarks.cross_binding import stage_spectral_sdk_preview
from benchmarks.cross_binding.build_conformance import (
    FIELD,
    conformance_row,
    rows_agree,
)
from benchmarks.cross_binding.stage_spectral_sdk_preview import (
    verify_prediction_variants,
)

CAPABILITIES = {
    "dev-release": (False, False, False),
    "blas-on": (True, False, False),
    "omp-on": (False, True, False),
    "blas-omp": (True, True, False),
    "cuda-on": (False, False, True),
}
BASE = {
    "library_revision": "a" * 40,
    "qualification_source_sha256": "c" * 64,
    "input_archive_sha256": "d" * 64,
    "methods_version": "1.6.0",
    "abi_version": [2, 26, 0],
    "sdk_version": "2.0.0",
    "variant_tolerance": 1e-8,
}
DIRECTORY = Path("model/case")


def record(build, value=2.0, digit="b", calls=(), **runtime):
    blas, openmp, cuda = CAPABILITIES[build]
    return {
        "run": {
            "method": "model", "role": "binding", "scenario": "case",
            "runtime": {
                **BASE, "build_profile": build, "native_library_sha256": digit * 64,
                "build_capabilities": {"schema_version": 1, "blas": blas, "openmp": openmp, "cuda": cuda},
                "backend_dispatch": list(calls), "auditor_sha256": "1" * 64, "scikit_learn": "1.9.1", **runtime,
            },
        },
        "recipe": {"pipeline": []},
        "datasetSha256": "e" * 64,
        "sha256": digit * 64,
        "result": {"outputs": [{"name": "prediction", "sample_ids": ["one", "two"], "values": [value, 3.0]}]},
    }


def dispatch(kind="cblas"):
    return [{"kind": kind, "symbol": "cblas_dgemm", "provider_sha256": "2" * 64}]


@pytest.fixture
def stager(tmp_path, monkeypatch):
    """Serve in-memory Core records for the archive files placed in the staged directory."""
    served = {}

    def read(paths, *_):
        return [served[Path(path).name] for path in paths]

    monkeypatch.setattr("benchmarks.cross_binding.stage_spectral_sdk_preview.read_archives", read)
    (tmp_path / DIRECTORY).mkdir(parents=True)

    def place(builds):
        for build, built in builds.items():
            served[f"python-{build}.n4a"] = built
            (tmp_path / DIRECTORY / f"python-{build}.n4a").touch()

    def verify(portable, case, scenario):
        verify_prediction_variants(tmp_path, DIRECTORY, portable, case, scenario, tmp_path, "node")

    return place, verify


def claim(build, built, portable):
    check = variants.compare(built["result"], portable["result"], BASE["variant_tolerance"], build, "dev-release")
    return conformance_row(build, f"{DIRECTORY}/python-{build}.n4a", built["sha256"], portable["sha256"], check)


@pytest.mark.parametrize(
    "change",
    [
        {"name": "other"},  # identity fields other than sample_ids
        {"axis": "wavelength"},
        {"shape": [2]},  # a declared shape the other output does not carry
        {"values": [[2.0], [3.0]]},  # a single column against a vector: the difference would broadcast
        {"values": [2.0, 3.0, 4.0]},
        {"values": [2.0, float("nan")]},
        {"sample_ids": ["one"], "values": [2.0]},
    ],
    ids=["name", "axis", "declared-shape", "column-for-vector", "length", "nonfinite", "sample-ids"],
)
def test_shared_comparison_requires_the_exact_output_identity_and_array_shape(change):
    portable = record("dev-release", digit="9")
    built = record("blas-on", digit="4")
    built["result"]["outputs"][0].update(change)
    with pytest.raises(ValueError):
        variants.compare(built["result"], portable["result"], 1e-8, "blas-on", "dev-release")


def test_each_named_output_must_meet_the_build_tolerance():
    portable = record("dev-release")
    built = record("blas-on")
    portable["result"]["outputs"].append({"name": "heldout", "sample_ids": ["one", "two"], "values": [1.0, 1.0]})
    built["result"]["outputs"].append({"name": "heldout", "sample_ids": ["one", "two"], "values": [1.0001, 1.0001]})
    check = variants.compare(built["result"], portable["result"], 1e-8, "blas-on", "dev-release")
    assert check["status"] == "fail"
    assert check["value"] == pytest.approx(1e-4)
    assert check["max_absolute_difference"] == pytest.approx(1e-4)
    built["result"]["outputs"].reverse()
    with pytest.raises(ValueError, match="output identities"):
        variants.compare(built["result"], portable["result"], 1e-8, "blas-on", "dev-release")


def test_shared_comparison_is_exact_on_matching_columns_and_reports_the_elementwise_difference():
    portable, built = record("dev-release", digit="9"), record("blas-on", value=2.5, digit="4")
    for item in (portable, built):
        item["result"]["outputs"][0].update(values=[[v] for v in item["result"]["outputs"][0]["values"]], shape=[2, 1])
    check = variants.compare(built["result"], portable["result"], 1e-8, "blas-on", "dev-release")
    assert check["max_absolute_difference"] == 0.5 and check["status"] == "fail"


def test_stager_refuses_a_build_whose_output_identity_or_shape_differs_without_its_own_check(stager):
    place, verify = stager
    portable = record("dev-release", digit="9")
    column = record("omp-on", digit="3")
    column["result"]["outputs"][0]["values"] = [[2.0], [3.0]]
    place({"omp-on": column})
    with pytest.raises(ValueError, match=r"python-omp-on\.n4a: Builds returned different output shapes"):
        verify(portable, {"variantArchives": [], FIELD: []}, {"variants": []})
    renamed = record("omp-on", digit="3")
    renamed["result"]["outputs"][0]["name"] = "other"
    place({"omp-on": renamed})
    with pytest.raises(ValueError, match=r"python-omp-on\.n4a: Builds returned different output identities"):
        verify(portable, {"variantArchives": [], FIELD: []}, {"variants": []})


def test_unobserved_build_is_verified_without_a_variant_row(stager):
    place, verify = stager
    portable = record("dev-release", digit="9")
    omp = record("omp-on", digit="3")
    place({"omp-on": omp})
    case = {"variantArchives": [], FIELD: [claim("omp-on", omp, portable)]}
    verify(portable, case, {"variants": []})
    assert case[FIELD][0]["comparison"]["status"] == "pass"
    assert variants.variant_display(omp["run"]["runtime"], variants.compare(
        omp["result"], portable["result"], 1e-8, "omp-on", "dev-release")) is None


def test_every_present_build_is_opened_by_one_core_read(stager, monkeypatch):
    place, verify = stager
    portable = record("dev-release", digit="9")
    blas, omp = record("blas-on", digit="4"), record("omp-on", digit="3")
    place({"omp-on": omp, "blas-on": blas})
    serve, reads = stage_spectral_sdk_preview.read_archives, []
    monkeypatch.setattr(stage_spectral_sdk_preview, "read_archives",
                        lambda paths, *rest: reads.append([path.name for path in paths]) or serve(paths, *rest))
    case = {"variantArchives": [], FIELD: [claim("blas-on", blas, portable), claim("omp-on", omp, portable)]}
    verify(portable, case, {"variants": []})
    assert reads == [["python-blas-on.n4a", "python-omp-on.n4a"]]  # the builds' declared order, one Core process


def test_observed_dispatch_keeps_its_display_row_beside_the_record(stager):
    place, verify = stager
    portable = record("dev-release", digit="9")
    blas = record("blas-on", digit="4", calls=dispatch())
    omp = record("omp-on", digit="3")
    place({"blas-on": blas, "omp-on": omp})
    row = variants.variant_display(
        blas["run"]["runtime"], variants.compare(blas["result"], portable["result"], 1e-8, "blas-on", "dev-release"))
    assert row["name"].startswith("BLAS") and row["implementationType"] == "build"
    case = {
        "variantArchives": [{"label": f"{row['name']} SDK archive", "path": f"{DIRECTORY}/python-blas-on.n4a"}],
        FIELD: [claim("blas-on", blas, portable), claim("omp-on", omp, portable)],
    }
    verify(portable, case, {"variants": [row]})
    case["variantArchives"] = []
    with pytest.raises(ValueError, match="variant rows or archive links disagree"):
        verify(portable, case, {"variants": [row]})


def test_independent_campaigns_can_append_builds_in_either_order(stager):
    place, verify = stager
    portable = record("dev-release", digit="9")
    builds = {"blas-on": record("blas-on", value=2.5, digit="4"),
              "omp-on": record("omp-on", value=3.0, digit="3")}
    place(builds)
    claims = [claim(build, archive, portable) for build, archive in reversed(builds.items())]
    rows = [variants.variant_display(builds[item["build"]]["run"]["runtime"], item["comparison"])
            for item in claims]
    links = [{"label": f"{row['name']} SDK archive", "path": item["archive"]}
             for row, item in zip(rows, claims, strict=True)]
    verify(portable, {"variantArchives": links, FIELD: claims}, {"variants": rows})
    with pytest.raises(ValueError, match="variant rows or archive links disagree"):
        verify(portable, {"variantArchives": links[::-1], FIELD: claims}, {"variants": rows})
    with pytest.raises(ValueError, match="conformance records disagree"):
        verify(portable, {"variantArchives": links, FIELD: claims[:1] * 2}, {"variants": rows})


def test_a_failing_build_is_displayed_and_recorded_as_a_failure(stager):
    place, verify = stager
    portable = record("dev-release", digit="9")
    omp = record("omp-on", value=2.5, digit="3")
    place({"omp-on": omp})
    failed = claim("omp-on", omp, portable)
    assert failed["comparison"]["status"] == "fail"
    row = variants.variant_display(
        omp["run"]["runtime"], variants.compare(omp["result"], portable["result"], 1e-8, "omp-on", "dev-release"))
    assert row["nativeCheck"] == "fail"
    verify(portable, {"variantArchives": [{"label": f"{row['name']} SDK archive",
                                           "path": f"{DIRECTORY}/python-omp-on.n4a"}], FIELD: [failed]},
           {"variants": [row]})
    forged = deepcopy(failed)
    forged["comparison"]["status"] = "pass"
    with pytest.raises(ValueError, match="conformance records disagree"):
        verify(portable, {"variantArchives": [{"label": f"{row['name']} SDK archive",
                                               "path": f"{DIRECTORY}/python-omp-on.n4a"}], FIELD: [forged]},
               {"variants": [row]})


def test_corrupted_or_unsupported_records_are_refused(stager):
    place, verify = stager
    portable = record("dev-release", digit="9")
    omp = record("omp-on", digit="3")
    place({"omp-on": omp})
    good = claim("omp-on", omp, portable)
    verify(portable, {FIELD: [good]}, {"variants": []})
    for field, value in (("archiveSha256", "0" * 64), ("sourceArchiveSha256", "0" * 64), ("archive", "other.n4a")):
        with pytest.raises(ValueError, match="conformance records disagree"):
            verify(portable, {FIELD: [{**good, field: value}]}, {"variants": []})
    for change in ({"value": good["comparison"]["value"] + 1e-6}, {"max_absolute_difference": 0.5},
                   {"tolerance": 1.0}):
        with pytest.raises(ValueError, match="conformance records disagree"):
            verify(portable, {FIELD: [{**good, "comparison": {**good["comparison"], **change}}]}, {"variants": []})
    with pytest.raises(ValueError, match="conformance records disagree"):
        verify(portable, {FIELD: [{**good, "build": "blas-on"}]}, {"variants": []})
    with pytest.raises(ValueError, match="conformance records disagree"):
        verify(portable, {FIELD: [{**good, "extra": 1}]}, {"variants": []})


def test_absent_archive_is_neither_claimed_nor_silently_dropped(stager):
    place, verify = stager
    portable = record("dev-release", digit="9")
    omp = record("omp-on", digit="3")
    place({"omp-on": omp})
    good = claim("omp-on", omp, portable)
    absent = claim("blas-on", record("blas-on", digit="4"), portable)
    with pytest.raises(ValueError, match="conformance records disagree"):
        verify(portable, {FIELD: [good, absent]}, {"variants": []})
    with pytest.raises(ValueError, match="conformance records disagree"):
        verify(portable, {FIELD: []}, {"variants": []})
    # An index without the field makes no conformance claim, so none is verified.
    verify(portable, {}, {"variants": []})


def test_a_build_of_another_revision_or_input_is_not_the_scope(stager):
    place, verify = stager
    portable = record("dev-release", digit="9")
    for change in ({"library_revision": "f" * 40}, {"input_archive_sha256": "0" * 64},
                   {"variant_tolerance": 1e-3}, {"build_profile": "blas-on"}):
        omp = record("omp-on", digit="3")
        omp["run"]["runtime"].update(change)
        place({"omp-on": omp})
        with pytest.raises(ValueError):
            verify(portable, {FIELD: [claim("omp-on", record("omp-on", digit="3"), portable)]}, {"variants": []})
    changed = record("omp-on", digit="3")
    changed["recipe"] = {"pipeline": [{"operator": "other"}]}
    place({"omp-on": changed})
    with pytest.raises(ValueError, match="differs in its input, recipe or runtime"):
        verify(portable, {FIELD: []}, {"variants": []})


def test_claims_compare_floats_by_rounding_only():
    portable = record("dev-release", digit="9")
    omp = record("omp-on", value=2.0 + 1e-9, digit="3")
    row = claim("omp-on", omp, portable)
    assert row["comparison"]["value"] > 0
    near = deepcopy(row)
    near["comparison"]["value"] = row["comparison"]["value"] * (1 + 1e-14)
    assert rows_agree([row], [near])
    near["comparison"]["value"] = row["comparison"]["value"] * (1 + 1e-6)
    assert not rows_agree([row], [near])
    assert not rows_agree([row], [])
    assert not rows_agree([row], [{**row, "comparison": {**row["comparison"], "status": "fail"}}])


def archive_bytes(directory, run_id, content):
    path = directory / f"{run_id}.n4a"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def measured_case(tmp_path, builds):
    """A freshly measured case as `measure` returns it, with sealed bytes in place."""
    ids = ["python-reference", "python-binding", *(f"python-{build}" for build in builds)]
    runs = []
    for run_id in ids:
        build = "dev-release" if run_id in {"python-reference", "python-binding"} else run_id[len("python-"):]
        built = record(build, digit="9" if build == "dev-release" else "3")
        runs.append({
            "id": run_id, "role": "reference" if run_id == "python-reference" else "binding",
            "mode": "in-n4a", "recipe": {"pipeline": [{"operator": "sklearn.Ridge" if run_id == "python-reference"
                                                         else "n4m.roles.Ridge", "params": {}}]},
            "runtime": built["run"]["runtime"], "outputs": built["result"]["outputs"],
            "metrics": {"heldout_rmse": 0.5},
        })
        archive_bytes(tmp_path / "model" / "case", run_id, run_id.encode())
    reference, baseline, *others = runs
    checks = [variants.compare(baseline, reference, 1e-8, baseline["id"], reference["id"]),
              *(variants.compare(run, baseline, 1e-8, run["id"], baseline["id"]) for run in others)]
    return {"id": "case", "runs": runs, "comparisons": checks}


def test_projection_keeps_every_scope_and_shows_only_observed_dispatch(tmp_path):
    pytest.importorskip("benchmarks.cross_binding.run_prediction_qualification")
    case = measured_case(tmp_path, ["blas-on", "omp-on"])
    case["runs"][2]["runtime"]["backend_dispatch"] = dispatch()
    index = variants.project({"model": [case]}, tmp_path)
    (entry,) = index.values()
    (scenario,), (linked,) = entry["scenarios"], entry["cases"]
    assert [row["name"].split(" ")[0] for row in scenario["variants"]] == ["BLAS"]
    assert [link["path"] for link in linked["variantArchives"]] == ["model/case/python-blas-on.n4a"]
    assert [row["build"] for row in linked[FIELD]] == ["blas-on", "omp-on"]
    digest = {run_id: __import__("hashlib").sha256(run_id.encode()).hexdigest()
              for run_id in ("python-binding", "python-blas-on", "python-omp-on")}
    assert {row["build"]: (row["archiveSha256"], row["sourceArchiveSha256"]) for row in linked[FIELD]} == {
        "blas-on": (digest["python-blas-on"], digest["python-binding"]),
        "omp-on": (digest["python-omp-on"], digest["python-binding"]),
    }
    assert "no claim about backend dispatch" in scenario["basisNote"]

    # A method whose builds never dispatch keeps its scope and shows no variant row.
    quiet = measured_case(tmp_path / "quiet", ["blas-on", "omp-on"])
    index = variants.project({"model": [quiet]}, tmp_path / "quiet")
    (entry,) = index.values()
    assert entry["scenarios"][0]["variants"] == [] and entry["cases"][0]["variantArchives"] == []
    assert [row["comparison"]["status"] for row in entry["cases"][0][FIELD]] == ["pass", "pass"]


def test_reproject_replays_sealed_archives_and_keeps_stored_visible_rows(tmp_path, monkeypatch):
    pytest.importorskip("benchmarks.cross_binding.run_prediction_qualification")
    source = tmp_path / "source"
    case = measured_case(source, ["blas-on", "omp-on"])
    case["runs"][2]["runtime"]["backend_dispatch"] = dispatch()
    shown = variants.project({"model": [case]}, source)
    stored = deepcopy(shown)
    for entry in stored.values():
        for linked in entry["cases"]:
            del linked[FIELD]
    receipt = {
        "method_id": "model",
        "cases": [{"id": "case", "comparisons": case["comparisons"], "runs": [
            {"id": run["id"], "mode": "in-n4a", "role": run["role"], "runtime": run["runtime"],
             "archive": f"case/{run['id']}.n4a"} for run in case["runs"]]}],
    }
    (source / "model" / "comparison-index.json").write_text(json.dumps(receipt))
    (source / "index.json").write_text(json.dumps(stored))
    sealed = {f"python-{name}.n4a": run for name, run in zip(
        ("reference", "binding", "blas-on", "omp-on"), case["runs"], strict=True)}

    def read(paths, *_):
        return [{
            "run": {"method": "model", "scenario": "case", "mode": "in-n4a", "role": sealed[Path(path).name]["role"],
                    "runtime": sealed[Path(path).name]["runtime"]},
            "recipe": sealed[Path(path).name]["recipe"],
            "datasetSha256": "e" * 64, "result": {"outputs": sealed[Path(path).name]["outputs"],
                                                   "metrics": sealed[Path(path).name]["metrics"]},
        } for path in paths]

    monkeypatch.setattr(variants, "read_archives", read)
    out = tmp_path / "out"
    report = variants.reproject(source, out, tmp_path, "node", "a" * 40)
    again = json.loads((out / "index.json").read_bytes())
    assert again == shown
    assert report["methods"]["model"] == {
        "scopes": 1, "scopes_with_variant_rows": 1, "variant_rows": 1, "conformance_records": 2,
        "conformance_by_build": {"blas-on": {"pass": 1, "fail": 0}, "omp-on": {"pass": 1, "fail": 0}},
    }
    assert (out / "model/case/python-omp-on.n4a").read_bytes() == b"python-omp-on"

    # A recorded verdict that does not replay is refused, never copied.
    receipt["cases"][0]["comparisons"][2]["status"] = "fail"
    (source / "model" / "comparison-index.json").write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="do not replay"):
        variants.reproject(source, tmp_path / "bad", tmp_path, "node")
    receipt["cases"][0]["comparisons"][2]["status"] = "pass"
    (source / "model" / "comparison-index.json").write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="owner revisions"):
        variants.reproject(source, tmp_path / "other", tmp_path, "node", "b" * 40)
