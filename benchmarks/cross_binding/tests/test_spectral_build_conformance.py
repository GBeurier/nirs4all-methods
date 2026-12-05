"""Build conformance of archived Python SDK transform recipes: the archive-replay profile and its projection.

The primary archive of a spectral or calibration-exclusion scope is sealed earlier and records no prediction pins.
A build archive replays it: it names the primary by SHA-256, keeps the owner and SDK identity, and agrees on every
typed output field (typed spectra, or the keep mask with its retained identities).
"""

import hashlib
import json
from copy import deepcopy
from pathlib import Path

import pytest

from benchmarks.cross_binding import replay_transform_builds as transforms
from benchmarks.cross_binding import spectral_build_conformance as spectral
from benchmarks.cross_binding.build_conformance import (
    FIELD,
    PROFILE,
    REPLAY,
    REPLAY_TOLERANCE,
    build_row,
    require_same_scope,
)

METHOD = "preprocessing.resampling.axis_unit_conversion"
SCENARIO = "cm-1-to-nm-density-false"
IDENTITY = {
    "library_revision": "a" * 40, "methods_version": "1.6.0+abi.2.26.0", "abi_version": [2, 26, 0],
    "sdk": "nirs4all", "sdk_version": "1.4.15", "sdk_git_commit": "3" * 40, "engine": "legacy",
    "entrypoint": "nirs4all.run", "python": "3.11.15", "numpy": "2.4.6",
}
CAPABILITIES = {
    "dev-release": (False, False), "blas-on": (True, False), "omp-on": (False, True), "blas-omp": (True, True),
}
OUTPUT = {
    "name": "spectra", "sample_ids": ["e1", "e2"], "axis": [1000.0, 1100.0, 1250.0], "raw_fitted_axis": [1000.0, 1100.0, 1250.0],
    "axis_unit": "nm", "dtype": "float32", "shape": [2, 3], "values": [[0.5, 0.25, 0.125], [1.0, 2.0, 4.0]],
}


def primary():
    """The archived python-binding record: owner and SDK identity, but no prediction pins."""
    return {
        "run": {"method": METHOD, "scenario": SCENARIO, "role": "binding", "mode": "in-n4a",
                "runtime": {**IDENTITY, "native_library_sha256": "9" * 64, "qualification_source_sha256": "c" * 64}},
        "recipe": {"language": "Python", "pipeline": [{"id": "transform"}, {"id": "observer"}]},
        "datasetSha256": "e" * 64, "sha256": "f" * 64, "result": {"outputs": [deepcopy(OUTPUT)]},
    }


KEEP_MASK = {
    "name": "calibration-keep-mask", "input_partition": "fit", "sample_ids": ["c1", "c2", "c3", "c4"],
    "values": [True, False, True, True], "retained_ids": ["c1", "c3", "c4"],
}


def retained():
    """The archived python-binding record of a calibration exclusion: the receipt is recorded as ``engine_receipt``."""
    source = primary()
    source["run"]["runtime"].pop("route", None)
    source["run"]["runtime"]["engine_receipt"] = {"code": "nirs4all.explicit_legacy_engine", "engine": "legacy"}
    source["recipe"] = {"language": "python", "pipeline": [{"id": "test"}, {"id": "observe"}]}
    source["result"] = {"outputs": [deepcopy(KEEP_MASK)]}
    return source


def built(build, source=None, digit="4", calls=(), **runtime):
    source = source or primary()
    blas, openmp = CAPABILITIES[build]
    record = deepcopy(source)
    record["sha256"] = digit * 64
    record["run"]["runtime"].update(
        IDENTITY, native_library_sha256=digit * 64, build_profile=build, backend_dispatch=list(calls),
        build_capabilities={"schema_version": 1, "blas": blas, "openmp": openmp, "cuda": False},
        **{PROFILE: REPLAY, "input_archive_sha256": source["sha256"], "variant_tolerance": REPLAY_TOLERANCE}, **runtime,
    )
    return record


def test_an_archive_replay_conforms_to_a_primary_that_records_no_prediction_pins():
    source = primary()
    row = build_row("blas-on", "m/c/python-blas-on.n4a", built("blas-on", source), source)
    assert row["comparison"]["status"] == "pass" and row["comparison"]["max_absolute_difference"] == 0.0
    assert row["comparison"]["tolerance"] == REPLAY_TOLERANCE and row["sourceArchiveSha256"] == source["sha256"]


def test_a_candidate_that_does_not_declare_the_replay_profile_needs_the_prediction_pins_the_primary_lacks():
    source, candidate = primary(), built("omp-on")
    del candidate["run"]["runtime"][PROFILE]
    with pytest.raises(ValueError, match="differs in its input, recipe or runtime"):
        require_same_scope("omp-on", candidate, source)


@pytest.mark.parametrize(
    "alter",
    [
        lambda c: c["run"]["runtime"].update(input_archive_sha256="0" * 64),  # replays another archive
        lambda c: c["run"]["runtime"].update(variant_tolerance=1e-3),  # a looser tolerance than the profile's
        lambda c: c["run"]["runtime"].update(build_profile="blas-omp"),
        lambda c: c["run"]["runtime"].update(python="3.14.3"),
        lambda c: c["run"]["runtime"].update(numpy="2.5.5"),
        lambda c: c["run"]["runtime"].update(sdk_git_commit="4" * 40),
        lambda c: c["run"]["runtime"].update(library_revision="b" * 40),
        lambda c: c["run"]["runtime"].pop("sdk_version"),
        lambda c: c["run"].update(scenario="other"),
        lambda c: c["run"].update(method="other"),
        lambda c: c["run"].update(role="reference"),
        lambda c: c["recipe"]["pipeline"].pop(),
        lambda c: c.update(datasetSha256="d" * 64),
    ],
    ids=["source-sha", "tolerance", "build", "python", "numpy", "sdk-commit", "revision", "missing-pin",
         "scenario", "method", "role", "recipe", "dataset"],
)
def test_the_replay_scope_is_refused_on_any_single_difference(alter):
    source, candidate = primary(), built("omp-on")
    alter(candidate)
    with pytest.raises(ValueError):
        build_row("omp-on", "m/c/python-omp-on.n4a", candidate, source)


def test_an_unknown_profile_is_refused():
    source, candidate = primary(), built("omp-on")
    candidate["run"]["runtime"][PROFILE] = "archive-replay-v2"
    with pytest.raises(ValueError, match="unknown build conformance profile"):
        build_row("omp-on", "m/c/python-omp-on.n4a", candidate, source)


@pytest.mark.parametrize(
    "change",
    [
        {"axis": [1000.0, 1100.0, 1250.5]},
        {"raw_fitted_axis": [1000.0, 1100.0, 1250.5]},
        {"axis_unit": "cm-1"},
        {"sample_ids": ["e2", "e1"]},
        {"dtype": "float64"},
        {"shape": [3, 2]},
        {"name": "other"},
        {"values": [[0.5, 0.25, 0.125]], "sample_ids": ["e1"], "shape": [1, 3]},
    ],
    ids=["axis", "raw-axis", "unit", "order", "dtype", "shape", "name", "rows"],
)
def test_the_typed_output_identity_must_equal_the_primary_exactly(change):
    source, candidate = primary(), built("blas-omp")
    candidate["result"]["outputs"][0].update(change)
    with pytest.raises(ValueError):
        build_row("blas-omp", "m/c/python-blas-omp.n4a", candidate, source)


def test_a_value_outside_the_tolerance_is_a_failed_record_not_a_pass():
    source, candidate = primary(), built("blas-on")
    candidate["result"]["outputs"][0]["values"][1][2] = 4.001
    row = build_row("blas-on", "m/c/python-blas-on.n4a", candidate, source)
    assert row["comparison"]["status"] == "fail" and row["comparison"]["max_absolute_difference"] > 1e-4


def test_a_rounding_inside_the_tolerance_passes_and_is_reported():
    source, candidate = primary(), built("blas-on")
    candidate["result"]["outputs"][0]["values"][1][2] = 4.0 + 1e-12
    row = build_row("blas-on", "m/c/python-blas-on.n4a", candidate, source)
    assert row["comparison"]["status"] == "pass" and 0.0 < row["comparison"]["max_absolute_difference"] < 1e-11


def test_a_keep_mask_conforms_only_when_every_decision_and_the_retained_identities_agree():
    source = retained()
    row = build_row("blas-on", "m/c/python-blas-on.n4a", built("blas-on", source), source)
    assert row["comparison"]["status"] == "pass" and row["comparison"]["max_absolute_difference"] == 0.0
    flipped = built("blas-on", source)
    flipped["result"]["outputs"][0]["values"][1] = True  # one more row kept, same identities
    assert build_row("blas-on", "m/c/python-blas-on.n4a", flipped, source)["comparison"]["status"] == "fail"
    for change in ({"retained_ids": ["c1", "c4", "c3"]}, {"retained_ids": ["c1", "c3"]}, {"sample_ids": ["c1", "c2", "c3", "c5"]}):
        other = built("blas-on", source)
        other["result"]["outputs"][0].update(change)
        with pytest.raises(ValueError, match="different (output|sample) identities"):
            build_row("blas-on", "m/c/python-blas-on.n4a", other, source)


def test_the_archived_route_is_read_from_either_receipt_key():
    assert transforms.supports_retention({"pipeline": [{"id": "test"}, {"operator": "qualification_capture_retained_samples"}]})
    for steps in ([{"id": "test"}], [{"id": "t"}, {"operator": "qualification_capture_spectra"}],
                  [{"id": "t"}, {"id": "u"}, {"operator": "qualification_capture_retained_samples"}]):
        assert not transforms.supports_retention({"pipeline": steps})
    assert spectral.execution_route(retained()["run"]["runtime"]) == {
        "code": "nirs4all.explicit_legacy_engine", "engine": "legacy"}
    assert spectral.execution_route(primary()["run"]["runtime"]) is None


def test_the_traced_run_must_return_the_exact_spectra_of_the_unmodified_run():
    one = {"results": [{"output": deepcopy(OUTPUT), "inputs": ["x"]}]}
    assert spectral.same_spectra(one, deepcopy(one)) == {"status": "pass", "max_absolute_difference": 0.0}
    other = deepcopy(one)
    other["results"][0]["output"]["values"][0][0] = 0.75
    check = spectral.same_spectra(other, one)
    assert check["status"] == "fail" and check["max_absolute_difference"] == 0.25
    other = deepcopy(one)
    other["results"][0]["inputs"] = ["y"]
    assert spectral.same_spectra(other, one)["status"] == "fail"


# ------------------------------------------------------------------------------------------------ projection


class Fixture:
    """A staged preview with one spectral scope and the replay root sealed beside it, read through fake Core."""

    def __init__(self, tmp_path, monkeypatch, dispatch=None, kind="spectra"):
        self.preview, self.replay, self.served = tmp_path / "preview", tmp_path / "replay", {}
        monkeypatch.setattr(spectral, "read_archives", lambda paths, *_: [self.served[Path(path)] for path in paths])
        scope = self.preview / METHOD / SCENARIO
        scope.mkdir(parents=True)
        self.source = primary() if kind == "spectra" else retained()
        (scope / "python-binding.n4a").write_bytes(b"primary")
        self.source["sha256"] = hashlib.sha256(b"primary").hexdigest()
        self.served[scope / "python-binding.n4a"] = self.source
        index = {METHOD: {"name": "m", "scenarios": [{"id": SCENARIO, "variants": [{"name": "Core WASM SDK"}]}],
                          "cases": [{"id": SCENARIO, "kind": kind, "native": f"{METHOD}/{SCENARIO}/python-binding.n4a",
                                     "variantArchives": []}]}}
        (self.preview / "index.json").write_text(json.dumps(index, indent=2, ensure_ascii=False) + "\n")
        self.place(dispatch or {})

    def place(self, dispatch):
        folder = self.replay / METHOD / SCENARIO
        folder.mkdir(parents=True)
        runs = []
        for build in CAPABILITIES:
            data = f"sealed {build}".encode()
            calls = dispatch.get(build, [])
            record = built(build, self.source, digit=hashlib.sha256(data).hexdigest()[0], calls=calls)
            record["sha256"] = hashlib.sha256(data).hexdigest()
            (folder / f"python-{build}.n4a").write_bytes(data)
            self.served[folder / f"python-{build}.n4a"] = record
            runs.append({"id": f"python-{build}", "archive": f"{SCENARIO}/python-{build}.n4a"})
        (self.replay / METHOD / "comparison-index.json").write_text(
            json.dumps({"method_id": METHOD, "cases": [{"id": SCENARIO, "runs": runs}]}))

    def project(self, tmp_path):
        return spectral.project(self.preview, [self.replay], tmp_path / "out", Path("core"), "node")


def call(kind="cblas"):
    return {"kind": kind, "symbol": "cblas_dgemm", "provider": "libopenblas.so.0", "provider_sha256": "2" * 64}


def test_every_build_is_recorded_but_only_an_observed_dispatch_is_displayed(tmp_path, monkeypatch):
    fixture = Fixture(tmp_path, monkeypatch, {"blas-on": [call()], "blas-omp": [call(), call("openmp-team")]})
    receipt = fixture.project(tmp_path)
    assert receipt == {"cases": 1, "conformance_records": 3, "displayed_variant_rows": 2}
    out = json.loads((tmp_path / "out" / "index.json").read_text())
    case, scenario = out[METHOD]["cases"][0], out[METHOD]["scenarios"][0]
    assert [row["build"] for row in case[FIELD]] == ["blas-on", "omp-on", "blas-omp"]
    assert all(row["comparison"]["status"] == "pass" for row in case[FIELD])
    assert [row["name"].split(" ")[0] for row in scenario["variants"][1:]] == ["BLAS", "BLAS"]
    assert [link["path"] for link in case["variantArchives"]] == [
        f"{METHOD}/{SCENARIO}/python-blas-on.n4a", f"{METHOD}/{SCENARIO}/python-blas-omp.n4a"]
    assert scenario["variants"][0] == {"name": "Core WASM SDK"}  # the host rows stay where they were
    for build in ("blas-on", "omp-on", "blas-omp"):  # a build without dispatch keeps its archive and record
        assert (tmp_path / "out" / METHOD / SCENARIO / f"python-{build}.n4a").read_bytes() == f"sealed {build}".encode()
    assert not (tmp_path / "out" / METHOD / SCENARIO / "python-dev-release.n4a").exists()


def test_no_dispatch_anywhere_displays_nothing_and_keeps_all_three_records(tmp_path, monkeypatch):
    receipt = Fixture(tmp_path, monkeypatch).project(tmp_path)
    assert receipt == {"cases": 1, "conformance_records": 3, "displayed_variant_rows": 0}
    case = json.loads((tmp_path / "out" / "index.json").read_text())[METHOD]["cases"][0]
    assert case["variantArchives"] == []


def test_the_source_preview_is_kept_byte_for_byte(tmp_path, monkeypatch):
    fixture = Fixture(tmp_path, monkeypatch)
    before = {path: path.read_bytes() for path in fixture.preview.rglob("*") if path.is_file()}
    fixture.project(tmp_path)
    assert {path: path.read_bytes() for path in fixture.preview.rglob("*") if path.is_file()} == before
    assert (tmp_path / "out" / METHOD / SCENARIO / "python-binding.n4a").read_bytes() == b"primary"


def test_a_failed_comparison_is_displayed_and_recorded_as_failed(tmp_path, monkeypatch):
    fixture = Fixture(tmp_path, monkeypatch)
    fixture.served[fixture.replay / METHOD / SCENARIO / "python-omp-on.n4a"]["result"]["outputs"][0]["values"][0][0] = 9.0
    fixture.project(tmp_path)
    out = json.loads((tmp_path / "out" / "index.json").read_text())
    (failed,) = [row for row in out[METHOD]["cases"][0][FIELD] if row["comparison"]["status"] == "fail"]
    assert failed["build"] == "omp-on"
    assert out[METHOD]["scenarios"][0]["variants"][1]["nativeCheck"] == "fail"


@pytest.mark.parametrize(
    "alter",
    [
        lambda r: r["python-omp-on"]["run"]["runtime"].update(input_archive_sha256="0" * 64),
        lambda r: r["python-omp-on"]["run"]["runtime"].update(build_profile="blas-on"),
        lambda r: r["python-omp-on"]["result"]["outputs"][0].update(axis_unit="cm-1"),
        lambda r: r["python-dev-release"]["result"]["outputs"][0]["values"][0].__setitem__(0, 0.75),
        lambda r: r["python-dev-release"]["run"]["runtime"].update(input_archive_sha256="0" * 64),
    ],
    ids=["source", "build", "unit", "portable-replay-differs", "portable-replay-source"],
)
def test_the_projection_refuses_an_unfaithful_replay_and_writes_nothing(tmp_path, monkeypatch, alter):
    fixture = Fixture(tmp_path, monkeypatch)
    folder = fixture.replay / METHOD / SCENARIO
    alter({f"python-{build}": fixture.served[folder / f"python-{build}.n4a"] for build in CAPABILITIES})
    with pytest.raises(ValueError):
        fixture.project(tmp_path)
    assert not (tmp_path / "out").exists()


def test_the_projection_refuses_a_missing_build_or_a_scope_without_a_replay(tmp_path, monkeypatch):
    fixture = Fixture(tmp_path, monkeypatch)
    index = fixture.replay / METHOD / "comparison-index.json"
    document = json.loads(index.read_text())
    document["cases"][0]["runs"].pop(2)
    index.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="unexpected sealed builds"):
        fixture.project(tmp_path)
    other = Fixture(tmp_path / "second", monkeypatch)
    (other.replay / METHOD / "comparison-index.json").write_text(json.dumps({"method_id": METHOD, "cases": []}))
    with pytest.raises(ValueError, match="do not cover exactly"):
        other.project(tmp_path / "second")


def test_a_retention_scope_is_projected_with_its_three_records_and_no_display_without_dispatch(tmp_path, monkeypatch):
    fixture = Fixture(tmp_path, monkeypatch, {"omp-on": [call("openmp-team")]}, kind="retention")
    receipt = fixture.project(tmp_path)
    assert receipt == {"cases": 1, "conformance_records": 3, "displayed_variant_rows": 1}
    out = json.loads((tmp_path / "out" / "index.json").read_text())
    case = out[METHOD]["cases"][0]
    assert case["kind"] == "retention" and [row["build"] for row in case[FIELD]] == ["blas-on", "omp-on", "blas-omp"]
    assert [link["path"] for link in case["variantArchives"]] == [f"{METHOD}/{SCENARIO}/python-omp-on.n4a"]


def test_a_failed_keep_mask_is_recorded_as_failed(tmp_path, monkeypatch):
    fixture = Fixture(tmp_path, monkeypatch, kind="retention")
    fixture.served[fixture.replay / METHOD / SCENARIO / "python-blas-on.n4a"]["result"]["outputs"][0]["values"][1] = True
    fixture.project(tmp_path)
    out = json.loads((tmp_path / "out" / "index.json").read_text())
    assert [row["build"] for row in out[METHOD]["cases"][0][FIELD] if row["comparison"]["status"] == "fail"] == ["blas-on"]


def test_the_plan_selects_the_requested_kinds_and_checks_each_kind_against_its_own_capture(tmp_path, monkeypatch):
    from zipfile import ZipFile

    preview = tmp_path / "preview"
    index, served = {}, {}
    for method, kind, recipe in (
        ("a.spectra", "spectra", {"language": "Python", "pipeline": [{"id": "domain"}, {"operator": "qualification_capture_spectra"}]}),
        ("b.keep", "retention", {"language": "python", "pipeline": [{"id": "test"}, {"operator": "qualification_capture_retained_samples"}]}),
        ("c.augment", "spectra", sdk_recipe("qualification_capture_augmented_calibration")),
    ):
        folder = preview / method / "s"
        folder.mkdir(parents=True)
        data = json.dumps({"fit": {}}).encode()
        archive_name = "python-sdk-methods.n4a" if method == "c.augment" else "python-binding.n4a"
        with ZipFile(folder / archive_name, "w") as archive:
            archive.writestr("dataset.json", data)
        case = {"id": "s", "kind": kind, "native": f"{method}/s/{archive_name}"}
        if method == "c.augment":
            case.update(partition="generated_calibration", matchedReceipt=f"{method}/s/matched-routes.json")
        index[method] = {"cases": [case]}
        runtime = {"native_library_sha256": "9" * 64, "library_revision": "r" * 40}
        served[folder / archive_name] = {
            "run": {"method": method, "mode": "in-n4a", "scenario": "s", "runtime": runtime}, "recipe": recipe,
            "datasetSha256": hashlib.sha256(data).hexdigest()}
    (preview / "index.json").write_text(json.dumps(index))
    monkeypatch.setattr(transforms, "read_archives", lambda paths, *_: [served[Path(path)] for path in paths])
    args = type("Args", (), {"preview": preview, "method": None, "revision": "r" * 40, "core_sdk": Path("core"), "node": "node"})
    members, _, _, nodes = transforms.plan(args, "9" * 64)
    assert [method for method, *_ in members] == ["a.spectra"] and nodes == {"a.spectra": "domain"}
    members, _, _, nodes = transforms.plan(args, "9" * 64, spectral.KINDS)
    assert [method for method, *_ in members] == ["a.spectra", "b.keep"] and nodes["b.keep"] == "test"
    members, _, _, nodes = transforms.plan(args, "9" * 64, spectral.KINDS, matched_generated=True)
    assert [method for method, *_ in members] == ["c.augment"] and nodes == {"c.augment": "augmenter"}
    assert spectral.transform_scopes(index, matched_generated=True) == [("c.augment", index["c.augment"]["cases"][0])]
    served[preview / "b.keep/s/python-binding.n4a"]["recipe"]["pipeline"][-1]["operator"] = "qualification_capture_spectra"
    with pytest.raises(ValueError, match="unsupported Python retention capture recipe"):
        transforms.plan(args, "9" * 64, spectral.KINDS)


def sdk_recipe(*observers):
    """A legacy SDK recipe: the sample-augmentation control, the augmenter, then the capture observers."""
    steps = [{"id": "sample-control", "operator": "sample_augmentation"}, {"id": "augmenter", "operator": "n4m.roles.Mixup"}]
    return {"language": "Python", "engine": "legacy", "pipeline": [*steps, *({"id": "observer", "operator": o} for o in observers)]}


@pytest.mark.parametrize(
    "observer",
    ["qualification_capture_augmented_calibration", "qualification_capture_mixed_calibration", "qualification_capture_sdk_mixture"],
)
def test_every_sdk_augmentation_observer_is_a_replayable_capture(observer):
    from benchmarks.cross_binding.replay_transform_builds import supports_capture

    assert supports_capture(sdk_recipe(observer))


@pytest.mark.parametrize("recipe", [sdk_recipe("qualification_capture_unknown"), sdk_recipe(), sdk_recipe("qualification_capture_sdk_mixture", "extra")])
def test_an_unknown_observer_or_a_longer_recipe_is_not_replayable(recipe):
    from benchmarks.cross_binding.replay_transform_builds import supports_capture

    assert not supports_capture(recipe)
