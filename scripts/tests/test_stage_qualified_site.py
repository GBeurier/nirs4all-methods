import json

import pytest

from scripts.stage_qualified_site import sdk_site_receipt


@pytest.fixture
def replay_assets(tmp_path):
    for runtime in ("core/src/index.js", "core/native/nirs4all_core_wasm_native.js",
                    "core/native/nirs4all_core_wasm_native_bg.wasm",
                    "methods/index.js", "methods/n4m.wasm", "yaml/index.js"):
        path = tmp_path / "runtime" / runtime
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()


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

    case["standaloneControl"] = scenario["reference"]["standaloneControl"] = True
    index.write_text(json.dumps(entries))
    with pytest.raises(ValueError, match="outside tolerance or unchecked"):
        sdk_site_receipt(tmp_path, "a" * 40, {"method"})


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
