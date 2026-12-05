"""A staged preview packages one default WASM replay runtime and any number of measured ones, one per recorded build."""

import hashlib
import json
import shutil
import zipfile
from concurrent.futures import ThreadPoolExecutor

import pytest

from benchmarks.cross_binding import stage_spectral_sdk_preview, wasm_replay_runtimes
from benchmarks.cross_binding.wasm_replay_runtimes import (
    ASSETS,
    FIELD,
    REGISTRY,
    asset_digests,
    load,
    read_registry,
    recorded_runtime,
    route,
    stage_runtimes,
    verify_preview,
)

METHOD = "models.pls.pls_regression"


def runtime_root(base, name):
    """A runtime directory whose five assets are the bytes ``name`` plus the asset key."""
    root = base / name
    for key, relative in ASSETS.items():
        (root / relative).parent.mkdir(parents=True, exist_ok=True)
        (root / relative).write_bytes(f"{name}:{key}".encode())
    return root


def packaged_preview(tmp_path, extras=("core-0.5",)):
    """A preview whose default is ``typed`` and whose extras (registered by id) have their own bytes."""
    preview = tmp_path / "preview"
    shutil.copytree(runtime_root(tmp_path / "src", "typed"), preview / "runtime")
    (preview / "index.json").write_text("{}")
    sources = {identifier: runtime_root(tmp_path / "src", identifier) for identifier in extras}
    if sources:
        stage_runtimes(preview, sources)
    return preview


def recorded(root):
    return asset_digests(root, "root")


def case(identifier, *, wasm=True, runtime=None, language="Python"):
    item = {"id": identifier, "language": language, "native": f"{METHOD}/{identifier}/native.n4a"}
    if wasm and language == "Python":
        item["wasmReplay"] = f"{METHOD}/{identifier}/wasm-core-sdk.n4a"
    if runtime:
        item[FIELD] = runtime
    return item


def archive_runtimes(case_item, digests):
    return {path: digests for path in wasm_replay_runtimes.wasm_archives(case_item)}


def test_a_preview_without_extra_runtimes_keeps_the_original_single_runtime_contract(tmp_path):
    preview = packaged_preview(tmp_path, extras=())
    packaged = load(preview, True)
    assert packaged.extras == {} and packaged.default == recorded(preview / "runtime")
    on_default, elsewhere = case("a"), case("b")
    catalog = {METHOD: {"cases": [on_default, elsewhere]}}
    measured = {**archive_runtimes(on_default, recorded(preview / "runtime")),
                **archive_runtimes(elsewhere, dict(recorded(preview / "runtime"), coreWasmSha256="0" * 64))}
    with pytest.raises(ValueError, match=r"b/wasm-core-sdk\.n4a: packaged WASM replay runtime differs from the measured runtime"):
        route(catalog, packaged, measured, assign=True)  # nothing to assign to: still refused
    assert FIELD not in on_default and FIELD not in elsewhere
    assert route({METHOD: {"cases": [on_default]}}, packaged, measured, assign=True) == {"runtime": 1}
    assert FIELD not in on_default  # the default is implicit, so a single-runtime index is byte-identical
    assert not (preview / "runtimes").exists()


def test_staging_packages_extras_in_canonical_order_and_routes_each_case_by_its_recorded_digests(tmp_path):
    preview = packaged_preview(tmp_path, extras=())
    sources = {name: runtime_root(tmp_path / "src", name) for name in ("zeta", "alpha")}
    (sources["zeta"] / "core" / "node_modules" / "yaml").mkdir(parents=True)
    (sources["zeta"] / "core" / "node_modules" / "yaml" / "index.js").write_text("not packaged")
    stage_runtimes(preview, sources)
    assert list(read_registry(preview)) == ["alpha", "zeta"]
    assert not (preview / "runtimes" / "zeta" / "core" / "node_modules").exists()
    assert sorted(path.name for path in (preview / "runtimes").iterdir()) == ["alpha", "index.json", "zeta"]

    default, alpha, zeta = (case(name) for name in ("d", "a", "z"))
    measured = {**archive_runtimes(default, recorded(preview / "runtime")),
                **archive_runtimes(alpha, recorded(preview / "runtimes/alpha")),
                **archive_runtimes(zeta, recorded(preview / "runtimes/zeta"))}
    catalog = {METHOD: {"cases": [default, alpha, zeta]}}
    assert route(catalog, load(preview, True), measured, assign=True) == {"alpha": 1, "runtime": 1, "zeta": 1}
    assert [item.get(FIELD) for item in (default, alpha, zeta)] == [None, "alpha", "zeta"]
    # Verification alone assigns nothing and passes on the routed catalog; it refuses a case that does not name its runtime.
    assert route(catalog, load(preview, True), measured, assign=False) == {"alpha": 1, "runtime": 1, "zeta": 1}
    del alpha[FIELD]
    with pytest.raises(ValueError, match="measured on the packaged runtime alpha, which models.pls.pls_regression/a does not name"):
        route(catalog, load(preview, True), measured, assign=False)


def test_a_case_measured_on_the_runtime_it_names_is_the_only_accepted_pairing(tmp_path):
    preview = packaged_preview(tmp_path, extras=("alpha", "beta"))
    packaged = load(preview, True)
    on_alpha = case("a", runtime="alpha")
    catalog = {METHOD: {"cases": [on_alpha]}}
    for wrong in ("runtime", "beta"):
        with pytest.raises(ValueError, match="differs from the runtime alpha that"):
            route(catalog, packaged, archive_runtimes(on_alpha, recorded(preview / ("runtime" if wrong == "runtime" else f"runtimes/{wrong}"))),
                  assign=False)
    mixed = case("m")
    measured = {mixed["native"]: recorded(preview / "runtime"), mixed["wasmReplay"]: recorded(preview / "runtimes/beta")}
    mixed["language"] = "JavaScript"
    with pytest.raises(ValueError, match="archives were measured on different runtimes"):
        route({METHOD: {"cases": [mixed]}}, packaged, measured, assign=True)


@pytest.mark.parametrize(("declared", "message"), [
    ("../escape", "invalid WASM replay runtime id"),
    ("Upper", "invalid WASM replay runtime id"),
    ("a/b", "invalid WASM replay runtime id"),
    ("", "invalid WASM replay runtime id"),
    ("absent", "is not a packaged WASM replay runtime"),
])
def test_a_declared_runtime_must_be_a_registered_id(tmp_path, declared, message):
    preview = packaged_preview(tmp_path)
    item = case("a", runtime=declared) if declared else {**case("a"), FIELD: ""}
    with pytest.raises(ValueError, match=message):
        route({METHOD: {"cases": [item]}}, load(preview, True), archive_runtimes(item, recorded(preview / "runtime")), assign=False)


def test_a_runtime_without_an_archive_or_an_archive_less_registered_runtime_is_refused(tmp_path):
    preview = packaged_preview(tmp_path)
    packaged = load(preview, True)
    bare = {"id": "bare", "language": "Python", "native": f"{METHOD}/bare/native.n4a", FIELD: "core-0.5"}
    with pytest.raises(ValueError, match="names a runtime but the case has no WASM replay archive"):
        route({METHOD: {"cases": [bare]}}, packaged, {}, assign=False)
    default = case("d")
    with pytest.raises(ValueError, match=r"no case replays on \['core-0.5'\]"):
        route({METHOD: {"cases": [default]}}, packaged, archive_runtimes(default, recorded(preview / "runtime")), assign=True)


def test_a_javascript_case_routes_its_native_archive_and_a_python_case_its_replay(tmp_path):
    preview = packaged_preview(tmp_path)
    native = case("n", language="JavaScript")
    assert wasm_replay_runtimes.wasm_archives(native) == [native["native"]]
    assert wasm_replay_runtimes.wasm_archives(case("p")) == [f"{METHOD}/p/wasm-core-sdk.n4a"]
    assert wasm_replay_runtimes.wasm_archives(case("q", wasm=False)) == []
    assert route({METHOD: {"cases": [native]}}, load(preview, True), archive_runtimes(native, recorded(preview / "runtimes/core-0.5")),
                 assign=True) == {"core-0.5": 1}
    assert native[FIELD] == "core-0.5"


def test_registry_refusals_cover_paths_order_duplicates_and_hashes(tmp_path):
    preview = packaged_preview(tmp_path, extras=("alpha", "beta"))
    registry = preview / REGISTRY
    document = json.loads(registry.read_text())
    assert load(preview, True).extras.keys() == {"alpha", "beta"}

    def refuses(match, mutate, undo):
        mutate()
        try:
            with pytest.raises(ValueError, match=match):
                load(preview, True)
        finally:
            undo()

    original = registry.read_text()
    # order: the registry is canonical, so a hand-edited one cannot reorder the packaged runtimes
    reordered = {**document, "runtimes": dict(reversed(list(document["runtimes"].items())))}
    refuses("not in canonical", lambda: registry.write_text(json.dumps(reordered)), lambda: registry.write_text(original))
    # duplicate: the same id twice in the JSON would silently keep the last one
    duplicated = original.replace('"beta": {', '"alpha": {', 1)
    refuses("duplicate key", lambda: registry.write_text(duplicated), lambda: registry.write_text(original))
    # path: ids are plain names; a registry id that could leave runtimes/ is refused before any file is read
    hostile = original.replace('"alpha"', '"../alpha"')
    refuses("invalid WASM replay runtime id", lambda: registry.write_text(hostile), lambda: registry.write_text(original))
    # path: a directory nobody registered, a registered one that is missing, and a symbolic link in its place
    stray = preview / "runtimes" / "stray"
    refuses("holds", lambda: stray.mkdir(), lambda: stray.rmdir())
    moved = preview / "runtimes" / "beta.moved"
    refuses("holds", lambda: (preview / "runtimes" / "beta").rename(moved), lambda: moved.rename(preview / "runtimes" / "beta"))
    outside = tmp_path / "outside-beta"
    shutil.move(preview / "runtimes" / "beta", outside)
    (preview / "runtimes" / "beta").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="not a directory"):
        load(preview, True)
    (preview / "runtimes" / "beta").unlink()
    shutil.move(outside, preview / "runtimes" / "beta")
    # path: an asset reached through a linked directory, and a runtimes/ that is itself a link
    side = tmp_path / "side-beta"
    (preview / "runtimes" / "beta").rename(side)
    (preview / "runtimes" / "beta").mkdir()
    (preview / "runtimes" / "beta" / "methods").symlink_to(side / "methods", target_is_directory=True)
    shutil.copytree(side / "core", preview / "runtimes" / "beta" / "core")
    with pytest.raises(ValueError, match="beta/methods/index.js: missing packaged WASM replay runtime asset"):
        load(preview, True)
    shutil.rmtree(preview / "runtimes" / "beta")
    side.rename(preview / "runtimes" / "beta")
    real = tmp_path / "real-runtimes"
    (preview / "runtimes").rename(real)
    (preview / "runtimes").symlink_to(real, target_is_directory=True)
    with pytest.raises(ValueError, match=r"runtimes/: not a directory"):
        load(preview, True)
    (preview / "runtimes").unlink()
    real.rename(preview / "runtimes")
    # hash: a packaged asset that no longer has its registered digest
    asset = preview / "runtimes" / "alpha" / ASSETS["methodsWasmSha256"]
    before = asset.read_bytes()
    asset.write_bytes(before + b"!")
    with pytest.raises(ValueError, match=r"alpha: methods/n4m\.wasm differs from its registered digest"):
        load(preview, True)
    asset.write_bytes(before)
    asset.unlink()
    with pytest.raises(ValueError, match="missing packaged WASM replay runtime asset"):
        load(preview, True)
    asset.write_bytes(before)
    # runtimes/ without any registry, and an empty or foreign-schema registry
    registry.unlink()
    with pytest.raises(ValueError, match="packaged without runtimes/index.json"):
        load(preview, True)
    registry.write_text(json.dumps({"schema": "other", "runtimes": {}}))
    with pytest.raises(ValueError, match="expected exactly schema"):
        load(preview, True)
    registry.write_text(json.dumps({"schema": wasm_replay_runtimes.SCHEMA, "runtimes": {}}))
    with pytest.raises(ValueError, match="lists no runtime"):
        load(preview, True)


def test_two_runtimes_with_the_same_assets_are_one_runtime(tmp_path):
    preview = packaged_preview(tmp_path, extras=())
    twin = runtime_root(tmp_path / "src", "typed-again")
    for relative in ASSETS.values():
        (twin / relative).write_bytes((preview / "runtime" / relative).read_bytes())
    stage_runtimes(preview, {"twin": twin})  # packaging copies; the refusal is at load, where the digests meet
    with pytest.raises(ValueError, match=r"runtimes/twin: same assets as runtime; a measured runtime has one id"):
        load(preview, True)
    shutil.rmtree(preview / "runtimes")
    first, second = (runtime_root(tmp_path / "src", name) for name in ("one", "two"))
    for relative in ASSETS.values():
        (second / relative).write_bytes((first / relative).read_bytes())
    stage_runtimes(preview, {"one": first, "two": second})
    with pytest.raises(ValueError, match="runtimes/two: same assets as runtimes/one"):
        load(preview, True)


def test_staging_refuses_a_second_id_a_bad_id_a_missing_asset_and_a_symbolic_link(tmp_path):
    preview = packaged_preview(tmp_path, extras=("alpha",))
    other = runtime_root(tmp_path / "src", "other")
    with pytest.raises(ValueError, match="runtimes/alpha: already packaged"):
        stage_runtimes(preview, {"alpha": other})
    for identifier in ("Alpha", "../x", "a b", ""):
        with pytest.raises(ValueError, match="invalid WASM replay runtime id"):
            stage_runtimes(preview, {identifier: other})
    (other / ASSETS["coreWasmSha256"]).unlink()
    with pytest.raises(ValueError, match="missing packaged WASM replay runtime asset"):
        stage_runtimes(preview, {"beta": other})
    linked = runtime_root(tmp_path / "src", "linked")
    (linked / "core" / "src" / "alias.js").symlink_to(linked / "core" / "src" / "index.js")
    with pytest.raises(ValueError, match="contains a symbolic link"):
        stage_runtimes(preview, {"beta": linked})
    assert sorted(read_registry(preview)) == ["alpha"] and not (preview / "runtimes" / "beta").exists()


def test_the_stager_chunks_its_core_reads_and_assigns_the_runtime_a_case_was_measured_on(tmp_path, monkeypatch):
    preview = packaged_preview(tmp_path)
    digests = {"runtime": recorded(preview / "runtime"), "core-0.5": recorded(preview / "runtimes/core-0.5")}
    chunk = stage_spectral_sdk_preview.ARCHIVE_CHUNK
    cases = [case(f"c{index}") for index in range(chunk + 2)]
    reads = []

    def read(paths, sdk, node):
        reads.append(len(paths))
        return [{"run": {"runtime": digests["core-0.5" if path.parent.name in {"c1", f"c{chunk + 1}"} else "runtime"]}}
                for path in paths]

    monkeypatch.setattr(stage_spectral_sdk_preview, "read_archives", read)
    catalog = {METHOD: {"cases": cases}}
    with ThreadPoolExecutor(max_workers=2) as executor:
        counts = stage_spectral_sdk_preview.verify_wasm_replay_runtime(preview, catalog, preview, "node", executor, assign=True)
    assert counts == {"core-0.5": 2, "runtime": chunk}
    assert sorted(reads) == [2, chunk]
    assert [item["id"] for item in cases if item.get(FIELD) == "core-0.5"] == ["c1", f"c{chunk + 1}"]
    # Without ``assign`` (the original signature) the same catalog is refused, never silently routed.
    for item in cases:
        item.pop(FIELD, None)
    with ThreadPoolExecutor(max_workers=2) as executor, pytest.raises(ValueError, match="which .* does not name"):
        stage_spectral_sdk_preview.verify_wasm_replay_runtime(preview, catalog, preview, "node", executor)


def test_a_registered_runtime_with_no_wasm_replay_in_the_catalog_is_refused(tmp_path, monkeypatch):
    preview = packaged_preview(tmp_path)
    with ThreadPoolExecutor(max_workers=1) as executor, pytest.raises(ValueError, match=r"no case replays on \['core-0.5'\]"):
        stage_spectral_sdk_preview.verify_wasm_replay_runtime(
            preview, {METHOD: {"cases": [case("a", wasm=False)]}}, preview, "node", executor, assign=True)
    shutil.rmtree(preview / "runtimes")
    with ThreadPoolExecutor(max_workers=1) as executor:  # no WASM archive and no extras: nothing is read
        assert stage_spectral_sdk_preview.verify_wasm_replay_runtime(
            preview, {METHOD: {"cases": [case("a", wasm=False)]}}, preview, "node", executor, assign=True) == {}


def write_archive(path, runtime):
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as container:
        container.writestr("run.json", json.dumps({"runtime": runtime}))


def test_the_publisher_check_reads_recorded_runtimes_without_core_and_leaves_single_runtime_sites_alone(tmp_path):
    preview = packaged_preview(tmp_path)
    default, extra = case("d"), case("e", runtime="core-0.5")
    catalog = {METHOD: {"cases": [default, extra]}}
    for item, root in ((default, "runtime"), (extra, "runtimes/core-0.5")):
        write_archive(preview / item["wasmReplay"], recorded(preview / root))
    summary = verify_preview(preview, catalog)
    assert summary == {"core-0.5": {ASSETS[key]: value for key, value in recorded(preview / "runtimes/core-0.5").items()}}
    assert recorded_runtime(preview / default["wasmReplay"]) == recorded(preview / "runtime")
    # An archive that went to the wrong runtime, a case that forgot to name one, and an unreadable archive.
    write_archive(preview / extra["wasmReplay"], recorded(preview / "runtime"))
    with pytest.raises(ValueError, match="differs from the runtime core-0.5 that"):
        verify_preview(preview, catalog)
    write_archive(preview / extra["wasmReplay"], recorded(preview / "runtimes/core-0.5"))
    extra.pop(FIELD)
    with pytest.raises(ValueError, match="which models.pls.pls_regression/e does not name"):
        verify_preview(preview, catalog)
    extra[FIELD] = "core-0.5"
    (preview / extra["wasmReplay"]).write_bytes(b"not a zip")
    with pytest.raises(ValueError, match=r"wasm-core-sdk\.n4a: no readable run\.json"):
        verify_preview(preview, catalog)
    # A single-runtime site (no registry, no case naming a runtime) is not re-measured by the publisher.
    shutil.rmtree(preview / "runtimes")
    plain = {METHOD: {"cases": [case("p")]}}
    write_archive(preview / plain[METHOD]["cases"][0]["wasmReplay"], recorded(preview / "runtime"))
    assert verify_preview(preview, plain) == {}
    plain[METHOD]["cases"][0][FIELD] = "core-0.5"
    with pytest.raises(ValueError, match="is not a packaged WASM replay runtime"):
        verify_preview(preview, plain)


def test_digests_are_sha256_of_the_assets(tmp_path):
    root = runtime_root(tmp_path, "typed")
    assert asset_digests(root, "x")["methodsWasmSha256"] == hashlib.sha256(b"typed:methodsWasmSha256").hexdigest()
