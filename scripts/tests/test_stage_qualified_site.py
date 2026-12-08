import json
import subprocess

import pytest

from scripts import stage_qualified_site
from scripts.stage_qualified_site import (
    qualified_variant,
    sdk_site_receipt,
    validate_native_inventory,
)


@pytest.fixture
def replay_assets(tmp_path):
    for runtime in ("core/src/index.js", "core/native/nirs4all_core_wasm_native.js",
                    "core/native/nirs4all_core_wasm_native_bg.wasm",
                    "methods/index.js", "methods/n4m.wasm", "yaml/index.js"):
        path = tmp_path / "runtime" / runtime
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()


def test_release_site_keeps_measurement_revision_for_documentation_changes(tmp_path, monkeypatch):
    repo = tmp_path
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    monkeypatch.setattr(stage_qualified_site, "ROOT", repo)

    def commit(file, payload):
        path = repo / file
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(payload, encoding="utf-8")
        subprocess.run(["git", "-C", str(repo), "add", file], check=True)
        subprocess.run(
            ["git", "-C", str(repo), "-c", "user.name=Test", "-c", "user.email=test@example.com",
             "commit", "-qm", file],
            check=True,
        )
        return subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()

    measured = commit("cpp/model.cpp", "recorded implementation\n")
    release = commit("docs/methods/model.md", "reviewed report\n")
    assert stage_qualified_site.site_source_receipt(release, measured) == {
        "release_sha": release,
        "measurement_sha": measured,
        "changed_files": ["docs/methods/model.md"],
    }

    with pytest.raises(ValueError, match="must be an ancestor"):
        stage_qualified_site.site_source_receipt(measured, release)

    changed = commit("cpp/model.cpp", "different implementation\n")
    with pytest.raises(ValueError, match=r"fresh measurements after changes to cpp/model.cpp"):
        stage_qualified_site.site_source_receipt(changed, measured)


def test_release_site_requires_native_binding_comparisons_for_the_catalog():
    cpp = {"name": "n4m", "language": "C++", "executionRoute": "native_c_abi", "status": "measured"}
    routes = ("python", "r", "js_wasm", "octave", "rust_linked", "rust_dynamic")
    bindings = [{"bindingRoute": route, "implementationType": "binding", "nativeCheck": "pass"} for route in routes]
    scenario = {"id": "fixture", "native": cpp, "variants": bindings, "canonicalReferenceOperand": "native"}
    method = {"id": "example", "name": "Example", "family": "test", "scenarios": [scenario],
              "canonicalReference": {"kind": "native", "measurement": cpp},
              "validation": {"status": "validated", "category": "original", "reason": "Preliminary report passed."}}
    composition = {"methods": [method]}
    reports = {"example": {}}

    validate_native_inventory(composition, reports)

    bindings[2]["nativeCheck"] = "unavailable"
    with pytest.raises(ValueError, match=r"Standalone binding checks remain.*example \(js_wasm\)"):
        validate_native_inventory(composition, reports)

    bindings[2]["nativeCheck"] = "pass"
    cpp["status"] = "unrecorded"
    with pytest.raises(ValueError, match="Standalone C[+][+] qualification is incomplete for example"):
        validate_native_inventory(composition, reports)

    with pytest.raises(ValueError, match="standalone inventory differs"):
        validate_native_inventory(composition, {**reports, "missing": {}})


def test_release_site_requires_sdk_coverage_and_real_archive_links(tmp_path, replay_assets):
    native = "method/native.n4a"
    reference = "method/reference.n4a"
    (tmp_path / "method").mkdir()
    (tmp_path / native).touch()
    (tmp_path / reference).touch()
    case = {"id": "test", "native": native, "reference": reference, "comparison": {"status": "pass"}}
    scenario = {"id": "test", "native": {"referenceCheck": "pass"}, "status": "pass"}
    entries = {"method": {"cases": [case], "scenarios": [scenario]}}
    index = tmp_path / "index.json"
    index.write_text(json.dumps(entries))

    receipt = sdk_site_receipt(tmp_path, "a" * 40, {"method"})
    assert receipt["scenario_counts"] == {"pass": 1, "fail": 0, "informational": 0}
    case["wasmReplay"] = "method/other.n4a"
    index.write_text(json.dumps(entries))
    with pytest.raises(ValueError, match="one of the recorded archives"):
        sdk_site_receipt(tmp_path, "a" * 40, {"method"})
    case.pop("wasmReplay")
    index.write_text(json.dumps(entries))
    (tmp_path / "runtime/methods/n4m.wasm").write_bytes(b"new replay runtime")
    changed = sdk_site_receipt(tmp_path, "a" * 40, {"method"})
    assert changed["runtime_sha256"]["methods/n4m.wasm"] != receipt["runtime_sha256"]["methods/n4m.wasm"]
    with pytest.raises(ValueError, match="inventory differs"):
        sdk_site_receipt(tmp_path, "a" * 40, {"method", "unmeasured"})
    (tmp_path / reference).unlink()
    with pytest.raises(ValueError, match="missing or invalid SDK archive"):
        sdk_site_receipt(tmp_path, "a" * 40, {"method"})


def test_release_site_refuses_unreviewed_sdk_failures(tmp_path, replay_assets):
    native, reference = "native.n4a", "reference.n4a"
    (tmp_path / native).touch()
    (tmp_path / reference).touch()
    entry = {
        "cases": [
            {"id": key, "native": native, "reference": reference, "comparison": {"status": key}}
            for key in ("pass", "fail")
        ],
        "scenarios": [
            {"id": key, "status": key, "native": {"referenceCheck": key}}
            for key in ("pass", "fail")
        ],
    }
    index = tmp_path / "index.json"
    index.write_text(json.dumps({"method": entry}))
    with pytest.raises(ValueError, match="without a reviewed limit"):
        sdk_site_receipt(tmp_path, "a" * 40, {"method"})
    for item in (entry["cases"][1], entry["scenarios"][1]):
        item["reviewedLimit"] = "One held-out spectrum crosses the reference stopping boundary."
    index.write_text(json.dumps({"method": entry}))
    assert sdk_site_receipt(tmp_path, "a" * 40, {"method"})["scenario_counts"]["fail"] == 1


def test_release_site_accepts_a_binding_compared_to_the_independent_reference(tmp_path, replay_assets):
    for path in ("native.n4a", "reference.n4a", "binding.n4a"):
        (tmp_path / path).touch()
    binding = {"implementationType": "binding", "referenceCheck": "pass"}
    scenario = {"id": "test", "status": "pass", "native": {"referenceCheck": "pass"},
                "reference": {"name": "independent"}, "variants": [binding]}
    case = {"id": "test", "native": "native.n4a", "reference": "reference.n4a",
            "variantArchives": [{"path": "binding.n4a"}], "comparison": {"status": "pass"}}
    index = tmp_path / "index.json"
    entries = {"method": {"cases": [case], "scenarios": [scenario]}}
    index.write_text(json.dumps(entries))
    assert sdk_site_receipt(tmp_path, "a" * 40, {"method"})["scenario_counts"]["pass"] == 1

    case["variantArchives"][0]["sourcePath"] = "binding-owner.n4a"
    index.write_text(json.dumps(entries))
    with pytest.raises(ValueError, match="missing or invalid SDK archive binding-owner.n4a"):
        sdk_site_receipt(tmp_path, "a" * 40, {"method"})
    (tmp_path / "binding-owner.n4a").touch()
    assert sdk_site_receipt(tmp_path, "a" * 40, {"method"})["scenario_counts"]["pass"] == 1

    case["standaloneControl"] = scenario["reference"]["standaloneControl"] = True
    index.write_text(json.dumps(entries))
    with pytest.raises(ValueError, match="outside tolerance or unchecked"):
        sdk_site_receipt(tmp_path, "a" * 40, {"method"})


def test_release_site_checks_the_portable_cpp_operand_against_its_receipt():
    link = {"path": "cpp.n4a"}
    row = {"executionRoute": "native_c_abi", "referenceCheck": "pass"}
    operand = {"archive": link["path"], "bindingComparison": {"status": "pass"},
               "referenceComparison": {"status": "pass"}}
    case = {"cppNative": operand}
    assert qualified_variant(row, link, case, {})
    assert not qualified_variant(row, {"path": "wrong.n4a"}, case, {})
    row["referenceCheck"] = operand["referenceComparison"]["status"] = "fail"
    assert not qualified_variant(row, link, case, {})
    row["reviewedReferenceLimit"] = case["reviewedLimit"] = "Reviewed numerical limit."
    assert qualified_variant(row, link, case, {})
    operand["bindingComparison"]["status"] = "fail"
    assert not qualified_variant(row, link, case, {})


def test_release_site_packages_every_build_conformance_archive_and_refuses_failures(tmp_path, replay_assets):
    from benchmarks.cross_binding.build_conformance import FIELD

    for path in ("native.n4a", "reference.n4a", "omp-on.n4a"):
        (tmp_path / path).touch()
    record = {"archive": "omp-on.n4a", "comparison": {"status": "pass"}}
    scenario = {"id": "test", "status": "pass", "native": {"referenceCheck": "pass"}, "variants": []}
    case = {"id": "test", "native": "native.n4a", "reference": "reference.n4a", "variantArchives": [],
            "comparison": {"status": "pass"}, FIELD: [record]}
    index = tmp_path / "index.json"
    entries = {"method": {"cases": [case], "scenarios": [scenario]}}
    index.write_text(json.dumps(entries))
    assert sdk_site_receipt(tmp_path, "a" * 40, {"method"})["scenario_counts"]["pass"] == 1

    record["comparison"]["status"] = "fail"
    index.write_text(json.dumps(entries))
    with pytest.raises(ValueError, match="build conformance check is outside tolerance"):
        sdk_site_receipt(tmp_path, "a" * 40, {"method"})
    record["comparison"]["status"] = "pass"
    case[FIELD] = [record, dict(record)]
    index.write_text(json.dumps(entries))
    with pytest.raises(ValueError, match="build conformance archive paths must be distinct"):
        sdk_site_receipt(tmp_path, "a" * 40, {"method"})
    case[FIELD] = [record]
    index.write_text(json.dumps(entries))
    (tmp_path / "omp-on.n4a").unlink()
    with pytest.raises(ValueError, match="missing or invalid SDK archive"):
        sdk_site_receipt(tmp_path, "a" * 40, {"method"})
    case[FIELD] = [{"comparison": {"status": "pass"}}]
    index.write_text(json.dumps(entries))
    with pytest.raises(ValueError, match="malformed build conformance record"):
        sdk_site_receipt(tmp_path, "a" * 40, {"method"})


def test_release_site_packages_measured_runtimes_next_to_the_default_and_routes_each_case(tmp_path, replay_assets):
    import zipfile

    from benchmarks.cross_binding.wasm_replay_runtimes import (
        ASSETS,
        FIELD,
        REGISTRY,
        SCHEMA,
        asset_digests,
    )

    def write(path, runtime):
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("run.json", json.dumps({"runtime": runtime}))

    for index, relative in enumerate(ASSETS.values()):  # distinct bytes: the fixture's empty assets would all collide
        (tmp_path / "runtime" / relative).write_bytes(f"typed:{index}".encode())
        (tmp_path / "runtimes/core-0.5" / relative).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / "runtimes/core-0.5" / relative).write_bytes(f"sealing:{index}".encode())
    default, extra = asset_digests(tmp_path / "runtime", "runtime"), asset_digests(tmp_path / "runtimes/core-0.5", "extra")
    (tmp_path / REGISTRY).write_text(json.dumps({"schema": SCHEMA, "runtimes": {"core-0.5": {"assets": extra}}}))
    (tmp_path / "method").mkdir()
    cases, scenarios = [], []
    for name, runtime in (("typed", default), ("old", extra)):
        for kind in ("native", "reference", "wasm"):
            write(tmp_path / "method" / f"{name}-{kind}.n4a", runtime if kind == "wasm" else {})
        cases.append({"id": name, "native": f"method/{name}-native.n4a", "reference": f"method/{name}-reference.n4a",
                      "variantArchives": [{"path": f"method/{name}-wasm.n4a"}], "wasmReplay": f"method/{name}-wasm.n4a",
                      "comparison": {"status": "pass"}})
        scenarios.append({"id": name, "native": {"referenceCheck": "pass"}, "status": "pass",
                          "variants": [{"implementationType": "binding", "nativeCheck": "pass"}]})
    cases[1][FIELD] = "core-0.5"
    (tmp_path / "index.json").write_text(json.dumps({"method": {"cases": cases, "scenarios": scenarios}}))

    receipt = sdk_site_receipt(tmp_path, "a" * 40, {"method"})
    assert receipt["extra_runtime_sha256"] == {"core-0.5": {ASSETS[key]: value for key, value in extra.items()}}
    assert receipt["runtime_sha256"]["methods/n4m.wasm"] == default["methodsWasmSha256"]

    cases[1].pop(FIELD)  # the site never guesses: a case measured on a packaged runtime must name it
    (tmp_path / "index.json").write_text(json.dumps({"method": {"cases": cases, "scenarios": scenarios}}))
    with pytest.raises(ValueError, match="does not name"):
        sdk_site_receipt(tmp_path, "a" * 40, {"method"})
    cases[1][FIELD] = "core-0.5"
    (tmp_path / "index.json").write_text(json.dumps({"method": {"cases": cases[:1], "scenarios": scenarios[:1]}}))
    with pytest.raises(ValueError, match="no case replays on"):
        sdk_site_receipt(tmp_path, "a" * 40, {"method"})
    (tmp_path / "index.json").write_text(json.dumps({"method": {"cases": cases, "scenarios": scenarios}}))
    (tmp_path / "runtimes/core-0.5/methods/n4m.wasm").write_bytes(b"swapped after registration")
    with pytest.raises(ValueError, match="differs from its registered digest"):
        sdk_site_receipt(tmp_path, "a" * 40, {"method"})
