"""Build conformance replayed directly on an archived Python SDK prediction primary.

The primary's paired reference may be any external callable, a C++ control or an analytical witness, so the CPU build
records name only the primary: the archive replay keeps its owner and SDK identity, whichever SDK receipt shape sealed
it, and attaches to the scope without creating another case ID or rewriting an earlier receipt.
"""

import hashlib
import json
from copy import deepcopy
from pathlib import Path
from zipfile import ZipFile

import pytest

from benchmarks.cross_binding import prediction_build_conformance as prediction
from benchmarks.cross_binding import spectral_build_conformance as spectral
from benchmarks.cross_binding import stage_spectral_sdk_preview as stager
from benchmarks.cross_binding.build_conformance import (
    FIELD,
    PROFILE,
    REPLAY,
    REPLAY_TOLERANCE,
    build_row,
    replay_identity,
    rows_agree,
)

METHOD, SCENARIO = "models.pls.kernel", "kernel_pls-tall-linear-v1"
REVISION, SDK_COMMIT, LIBRARY = "a" * 40, "3" * 40, "9" * 64
CAPABILITIES = {"dev-release": (False, False), "blas-on": (True, False), "omp-on": (False, True), "blas-omp": (True, True)}
PRIMARY_NAME = "python-binding.n4a"
RECIPE = {"language": "Python", "engine": "dag-ml", "pipeline": [{"id": "folds"}, {"id": "learner", "operator": "n4m.roles.KernelPLS"}]}
OUTPUT = {"name": "prediction", "sample_ids": ["e1", "e2", "e3"], "values": [[1.5], [2.5], [0.25]]}
# The earlier SDK prediction receipt: the interpreter entry is the "sdk" and the revisions carry the methods_/sdk_source_ names.
OLD_RUNTIME = {
    "python": "3.11.15", "numpy": "2.4.6", "sdk": "nirs4all.run", "sdk_version": "1.4.15", "sdk_source_revision": SDK_COMMIT,
    "methods_version": "1.6.0+abi.2.26.0", "methods_revision": REVISION, "methods_library_sha256": LIBRARY,
    "engine_receipt": {"engine": "dag-ml", "lane": "host_callback", "execution_profile": "strict"},
}
MODERN = {
    "python": "3.11.15", "numpy": "2.4.6", "sdk": "nirs4all", "sdk_version": "1.4.15", "sdk_git_commit": SDK_COMMIT,
    "engine": "dag-ml", "entrypoint": "nirs4all.run", "methods_version": "1.6.0+abi.2.26.0", "abi_version": [2, 26, 0],
    "library_revision": REVISION, "native_library_sha256": LIBRARY,
}


def primary(runtime=None, name="python-binding"):
    return {
        "run": {"method": METHOD, "scenario": SCENARIO, "role": "binding", "mode": "in-n4a",
                "runtime": deepcopy(runtime or OLD_RUNTIME)},
        "recipe": deepcopy(RECIPE), "datasetSha256": "e" * 64, "sha256": hashlib.sha256(name.encode()).hexdigest(),
        "result": {"outputs": [deepcopy(OUTPUT)], "metrics": {"heldout_rmse": 0.5}},
    }


def built(build, source, calls=(), **runtime):
    """The sealed replay of ``source`` on ``build``, as the replay driver records it."""
    blas, openmp = (False, False) if build == "cuda-on" else CAPABILITIES[build]
    record = deepcopy(source)
    record["sha256"] = hashlib.sha256(f"sealed {build}".encode()).hexdigest()
    record["run"]["runtime"] = {
        **MODERN, "native_library_sha256": LIBRARY if build == "dev-release" else record["sha256"], "build_profile": build,
        "build_capabilities": {"schema_version": 1, "blas": blas, "openmp": openmp, "cuda": build == "cuda-on"},
        "backend_dispatch": list(calls), "auditor_sha256": "1" * 64, "scikit_learn": "1.9.1",
        PROFILE: REPLAY, "input_archive_sha256": source["sha256"], "variant_tolerance": REPLAY_TOLERANCE, **runtime,
    }
    return record


def call(kind="cblas"):
    return {"kind": kind, "symbol": "cblas_dgemm", "provider": "libopenblas.so.0", "provider_sha256": "2" * 64}


def test_the_older_receipt_shape_is_read_as_the_pinned_identity_it_recorded():
    identity = replay_identity(OLD_RUNTIME)
    assert {key: identity[key] for key in MODERN} == MODERN
    assert replay_identity(MODERN) == MODERN
    no_abi = {**OLD_RUNTIME, "methods_version": "1.6.0"}
    assert "abi_version" not in replay_identity(no_abi)


def test_a_replay_conforms_to_a_primary_of_the_older_receipt_shape_and_keeps_the_prediction_exactly():
    source = primary()
    row = build_row("blas-on", f"{METHOD}/{SCENARIO}/python-blas-on.n4a", built("blas-on", source), source)
    assert row["comparison"]["status"] == "pass" and row["comparison"]["max_absolute_difference"] == 0.0
    assert row["comparison"]["tolerance"] == REPLAY_TOLERANCE and row["sourceArchiveSha256"] == source["sha256"]


@pytest.mark.parametrize(
    "alter",
    [
        lambda c: c["run"]["runtime"].update(sdk_git_commit="4" * 40),
        lambda c: c["run"]["runtime"].update(sdk_version="1.4.16"),
        lambda c: c["run"]["runtime"].update(library_revision="b" * 40),
        lambda c: c["run"]["runtime"].update(abi_version=[2, 27, 0]),
        lambda c: c["run"]["runtime"].update(methods_version="1.6.1+abi.2.26.0"),
        lambda c: c["run"]["runtime"].update(python="3.12.1"),
        lambda c: c["run"]["runtime"].update(numpy="2.5.0"),
        lambda c: c["run"]["runtime"].update(engine="dag"),
        lambda c: c["run"]["runtime"].update(input_archive_sha256="0" * 64),
        lambda c: c["run"]["runtime"].update(variant_tolerance=1e-8),
        lambda c: c["run"].update(scenario="other"),
        lambda c: c["recipe"]["pipeline"][-1].update(operator="n4m.roles.PLS"),
        lambda c: c.update(datasetSha256="d" * 64),
    ],
    ids=["sdk-commit", "sdk-version", "revision", "abi", "methods-version", "python", "numpy", "engine", "source",
         "tolerance", "scenario", "recipe", "dataset"],
)
def test_the_replay_scope_of_an_older_primary_is_refused_on_any_single_difference(alter):
    source, candidate = primary(), built("omp-on", primary())
    alter(candidate)
    with pytest.raises(ValueError):
        build_row("omp-on", "m/c/python-omp-on.n4a", candidate, source)


def test_a_field_the_older_primary_never_recorded_is_refused_not_assumed():
    source = primary({key: value for key, value in OLD_RUNTIME.items() if key != "methods_revision"})
    with pytest.raises(ValueError):
        build_row("blas-on", "m/c/python-blas-on.n4a", built("blas-on", source), source)


def test_a_value_beyond_the_replay_tolerance_is_a_failed_record():
    source, candidate = primary(), built("blas-on", primary())
    candidate["result"]["outputs"][0]["values"][1][0] = 2.5 + 1e-6
    assert build_row("blas-on", "m/c/python-blas-on.n4a", candidate, source)["comparison"]["status"] == "fail"


# ------------------------------------------------------------------------------------------- projection


class Preview:
    """A preview whose scope is a prediction primary beside its paired reference, and the sealed replay root, read through fake Core."""

    def __init__(self, tmp_path, monkeypatch, runtime=None, native=PRIMARY_NAME, dispatch=None, extra=None):
        self.tmp, self.served = tmp_path, {}
        self.preview, self.replay = tmp_path / "preview", tmp_path / "replay"
        monkeypatch.setattr(spectral, "read_archives", lambda paths, *_: [self.served[Path(path)] for path in paths])
        folder = self.preview / METHOD / SCENARIO
        folder.mkdir(parents=True)
        self.source = primary(runtime, native)
        (folder / native).write_bytes(native.encode())
        self.served[folder / native] = self.source
        case = {"id": SCENARIO, "native": f"{METHOD}/{SCENARIO}/{native}", "reference": f"{METHOD}/{SCENARIO}/python-reference.n4a",
                "variantArchives": [{"label": "Core WASM SDK archive", "path": f"{METHOD}/{SCENARIO}/wasm-core-sdk.n4a"}],
                **(extra or {})}
        index = {METHOD: {"name": "m", "scenarios": [{"id": SCENARIO, "variants": [{"name": "Core WASM SDK", "implementationType": "binding"}]}],
                          "cases": [case]}}
        (self.preview / "index.json").write_text(json.dumps(index, indent=2, ensure_ascii=False) + "\n")
        self.selectors = [f"{METHOD}:{SCENARIO}"]
        self.place(dispatch or {})

    def place(self, dispatch):
        folder = self.replay / METHOD / SCENARIO
        folder.mkdir(parents=True)
        runs = []
        for build in CAPABILITIES:
            record = built(build, self.source, dispatch.get(build, ()))
            (folder / f"python-{build}.n4a").write_bytes(f"sealed {build}".encode())
            self.served[folder / f"python-{build}.n4a"] = record
            runs.append({"id": f"python-{build}", "archive": f"{SCENARIO}/python-{build}.n4a"})
        (self.replay / METHOD / "comparison-index.json").write_text(json.dumps({"method_id": METHOD, "cases": [{"id": SCENARIO, "runs": runs}]}))

    def sealed(self, build):
        return self.served[self.replay / METHOD / SCENARIO / f"python-{build}.n4a"]

    def attach(self, selectors=None):
        args = type("Args", (), {"cases": None, "case": selectors or self.selectors, "preview": self.preview, "replay": [self.replay],
                                 "out": self.tmp / "out", "core_sdk": Path("core"), "node": "node",
                                 "include_cuda": False, "cuda_only": False})
        return prediction.attach(args)

    def staged(self):
        return json.loads((self.tmp / "out" / "index.json").read_text())[METHOD]


def test_the_replay_attaches_to_the_exact_primary_without_a_new_case_id(tmp_path, monkeypatch):
    preview = Preview(tmp_path, monkeypatch, dispatch={"blas-on": [call()]})
    assert preview.attach() == {"cases": 1, "conformance_records": 3, "displayed_variant_rows": 1}
    entry = preview.staged()
    (case,), (scenario,) = entry["cases"], entry["scenarios"]
    assert case["id"] == SCENARIO and [row["build"] for row in case[FIELD]] == ["blas-on", "omp-on", "blas-omp"]
    assert {row["sourceArchiveSha256"] for row in case[FIELD]} == {preview.source["sha256"]}
    assert [link["path"] for link in case["variantArchives"]][1:] == [f"{METHOD}/{SCENARIO}/python-blas-on.n4a"]
    assert [row["implementationType"] for row in scenario["variants"]] == ["binding", "build"]
    assert (tmp_path / "out" / METHOD / SCENARIO / PRIMARY_NAME).read_bytes() == PRIMARY_NAME.encode()
    assert not (tmp_path / "out" / METHOD / SCENARIO / "python-dev-release.n4a").exists()
    assert rows_agree(case[FIELD], case[FIELD])


def test_a_matched_primary_named_for_the_portable_build_receives_the_records_beside_it(tmp_path, monkeypatch):
    preview = Preview(tmp_path, monkeypatch, runtime=MODERN, native="python-dev-release.n4a")
    preview.attach()
    assert (tmp_path / "out" / METHOD / SCENARIO / "python-omp-on.n4a").read_bytes() == b"sealed omp-on"


def test_a_scope_that_already_records_build_conformance_is_never_rewritten(tmp_path, monkeypatch):
    preview = Preview(tmp_path, monkeypatch, extra={FIELD: []})
    with pytest.raises(ValueError, match="already records build conformance"):
        preview.attach()
    assert not (tmp_path / "out").exists()


def test_cuda_replay_preserves_the_existing_cpu_receipts(tmp_path, monkeypatch):
    preview = Preview(tmp_path, monkeypatch, dispatch={"blas-on": [call()]})
    preview.attach()
    staged = tmp_path / "out"
    prior = preview.staged()["cases"][0][FIELD]
    preview.served[staged / METHOD / SCENARIO / PRIMARY_NAME] = preview.source

    root = tmp_path / "cuda"
    folder = root / METHOD / SCENARIO
    folder.mkdir(parents=True)
    runs = []
    for build in ("dev-release", "cuda-on"):
        path = folder / f"python-{build}.n4a"
        path.write_bytes(f"sealed {build}".encode())
        preview.served[path] = built(build, preview.source)
        runs.append({"id": f"python-{build}", "archive": f"{SCENARIO}/{path.name}"})
    (root / METHOD / "comparison-index.json").write_text(json.dumps({
        "method_id": METHOD, "cases": [{"id": SCENARIO, "runs": runs}],
    }))

    final = tmp_path / "with-cuda"
    args = type("Args", (), {"cases": None, "case": preview.selectors, "preview": staged, "replay": [root],
                             "out": final, "core_sdk": Path("core"), "node": "node",
                             "include_cuda": False, "cuda_only": True})
    assert prediction.attach(args)["conformance_records"] == 1
    [case] = json.loads((final / "index.json").read_bytes())[METHOD]["cases"]
    assert case[FIELD][:-1] == prior
    assert case[FIELD][-1]["build"] == "cuda-on"
    assert preview.staged()["cases"][0][FIELD] == prior


@pytest.mark.parametrize(
    "alter",
    [
        lambda r: r["python-dev-release"]["result"]["metrics"].update(heldout_rmse=0.51),
        lambda r: r["python-dev-release"]["result"]["outputs"][0]["values"].__setitem__(0, [1.5000001]),
        lambda r: r["python-dev-release"]["run"]["runtime"].update(native_library_sha256="8" * 64),
        lambda r: r["python-dev-release"]["run"]["runtime"].update(effective_input_sha256={"x_train": "1" * 64}),
        lambda r: r["python-blas-on"]["run"]["runtime"].update(sdk_git_commit="4" * 40),
        lambda r: r["python-blas-omp"]["run"]["runtime"].update(input_archive_sha256="0" * 64),
    ],
    ids=["metrics", "prediction", "library-bytes", "estimator-inputs", "sdk-commit", "source-archive"],
)
def test_an_unfaithful_replay_is_refused_and_nothing_is_written(tmp_path, monkeypatch, alter):
    preview = Preview(tmp_path, monkeypatch)
    alter({f"python-{build}": preview.sealed(build) for build in CAPABILITIES})
    with pytest.raises(ValueError):
        preview.attach()
    assert not (tmp_path / "out").exists()


def test_a_selected_scope_without_a_replay_and_a_repeated_scope_are_refused(tmp_path, monkeypatch):
    preview = Preview(tmp_path, monkeypatch)
    (preview.replay / METHOD / "comparison-index.json").write_text(json.dumps({"method_id": METHOD, "cases": []}))
    with pytest.raises(ValueError, match="do not cover exactly"):
        preview.attach()
    with pytest.raises(ValueError, match="each once"):
        prediction.selected_scopes(json.loads((preview.preview / "index.json").read_text()), preview.selectors * 2)


def test_a_manifest_lists_one_scope_per_line(tmp_path):
    manifest = tmp_path / "cases.txt"
    manifest.write_text(f"# the gap batch\n{METHOD}:{SCENARIO}\n\n  other.method:other-v1  \n")
    assert prediction.read_selectors(manifest, ["x:y"]) == [f"{METHOD}:{SCENARIO}", "other.method:other-v1", "x:y"]


def test_the_plan_refuses_a_primary_that_is_not_a_replayable_run_of_the_portable_build(tmp_path, monkeypatch):
    path = tmp_path / "preview" / METHOD / SCENARIO / PRIMARY_NAME
    path.parent.mkdir(parents=True)
    data = json.dumps({"fit": {}}).encode()
    with ZipFile(path, "w") as archive:
        archive.writestr("dataset.json", data)
    record = primary()
    record["datasetSha256"] = hashlib.sha256(data).hexdigest()
    monkeypatch.setattr(prediction, "read_archives", lambda paths, *_: [record])
    args = type("Args", (), {"preview": tmp_path / "preview", "core_sdk": Path("core"), "node": "node", "revision": REVISION})
    scopes = [(METHOD, {"id": SCENARIO, "native": f"{METHOD}/{SCENARIO}/{PRIMARY_NAME}"})]
    (member,) = prediction.plan(args, scopes, LIBRARY)
    assert member["sdk"] == SDK_COMMIT and member["effective"] is None and member["inputs"] == {"fit": {}}
    for alter in (lambda r: r["run"].update(role="reference"), lambda r: r["recipe"].update(engine="dag"),
                  lambda r: r["run"]["runtime"].update(methods_library_sha256="8" * 64),
                  lambda r: r["run"]["runtime"].update(methods_revision="b" * 40)):
        broken = deepcopy(record)
        alter(broken)
        monkeypatch.setattr(prediction, "read_archives", lambda paths, *_, broken=broken: [broken])
        with pytest.raises(ValueError, match="not an archived Python SDK prediction run"):
            prediction.plan(args, scopes, LIBRARY)


# ------------------------------------------------------------------------------------------- stager


@pytest.fixture
def staged(tmp_path, monkeypatch):
    """Serve Core records for the build archives placed beside a primary that pins neither its build nor a tolerance."""
    served = {}
    monkeypatch.setattr(stager, "read_archives", lambda paths, *_: [served[Path(path).name] for path in paths])
    folder = Path(METHOD) / SCENARIO
    (tmp_path / folder).mkdir(parents=True)
    source = primary()

    def place(builds):
        for build, record in builds.items():
            served[f"python-{build}.n4a"] = record
            (tmp_path / folder / f"python-{build}.n4a").touch()

    def verify(case, scenario, record=source):
        stager.verify_prediction_variants(tmp_path, folder, record, case, scenario, tmp_path, "node")

    return source, place, verify


def claims(source, builds):
    return [build_row(build, f"{METHOD}/{SCENARIO}/python-{build}.n4a", record, source) for build, record in builds.items()]


def test_the_stager_verifies_replayed_builds_against_a_primary_that_pins_no_prediction_contract(staged):
    source, place, verify = staged
    builds = {"blas-on": built("blas-on", source, [call()]), "omp-on": built("omp-on", source)}
    place(builds)
    rows = claims(source, builds)
    display = stager.variant_display(builds["blas-on"]["run"]["runtime"], rows[0]["comparison"])
    case = {"variantArchives": [{"label": f"{display['name']} SDK archive", "path": f"{METHOD}/{SCENARIO}/python-blas-on.n4a"}],
            FIELD: rows}
    verify(case, {"variants": [display]})


def test_the_stager_refuses_a_replay_record_that_does_not_replay_from_its_archive(staged):
    source, place, verify = staged
    builds = {"omp-on": built("omp-on", source)}
    place(builds)
    (row,) = claims(source, builds)
    row["comparison"]["max_absolute_difference"] = 1.0
    with pytest.raises(ValueError, match="disagree with the archived builds"):
        verify({"variantArchives": [], FIELD: [row]}, {"variants": []})


def test_cuda_replay_verifies_its_device_on_the_original_scenario(staged):
    source, place, verify = staged
    device = {"index": "0", "uuid": "GPU-device", "compute_capability": "8.9"}
    record = built("cuda-on", source, cuda_device=device, cuda_visible_devices=device["uuid"])
    builds = {"cuda-on": record}
    place(builds)
    case = {FIELD: claims(source, builds)}
    verify(case, {"variants": []})
    del record["run"]["runtime"]["cuda_device"]
    with pytest.raises(ValueError, match="requires a physical device identity"):
        verify(case, {"variants": []})


def test_the_stager_refuses_a_replay_of_another_primary_or_sdk(staged):
    source, place, verify = staged
    for change in ({"input_archive_sha256": "0" * 64}, {"sdk_git_commit": "4" * 40}):
        place({"omp-on": built("omp-on", source, **change)})
        with pytest.raises(ValueError, match=r"python-omp-on\.n4a: build archive differs"):
            verify({"variantArchives": [], FIELD: []}, {"variants": []})


def test_a_build_archive_without_the_replay_profile_still_needs_the_pins_its_primary_lacks(staged):
    source, place, verify = staged
    plain = built("omp-on", source)
    del plain["run"]["runtime"][PROFILE]
    place({"omp-on": plain})
    with pytest.raises(ValueError):
        verify({"variantArchives": [], FIELD: []}, {"variants": []})


def test_a_matched_receipt_is_compared_without_the_builds_replayed_from_its_primary():
    built_path = f"{METHOD}/{SCENARIO}/python-blas-on.n4a"
    host = {"label": "Core WASM SDK archive", "path": f"{METHOD}/{SCENARIO}/wasm-core-sdk.n4a"}
    case = {"variantArchives": [host, {"label": "BLAS archive", "path": built_path}], FIELD: [{"archive": built_path}]}
    scenario = {"variants": [{"name": "Core WASM SDK"}, {"name": "BLAS"}]}
    view, shown = stager._without_variant_archives(case, scenario, {built_path})
    assert view == {"variantArchives": [host], FIELD: case[FIELD]} and shown == {"variants": [{"name": "Core WASM SDK"}]}
    only = {"variantArchives": [{"label": "BLAS archive", "path": built_path}], FIELD: [{"archive": built_path}]}
    assert "variantArchives" not in stager._without_variant_archives(only, {"variants": [{"name": "BLAS"}]}, {built_path})[0]
