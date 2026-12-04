import hashlib
import json
import zipfile

import pytest

from scripts.sdk_release_matrix import build_matrix, gap_message, package_id

METHOD = "models.pls.pls_regression"
PORTABLE_SHA = "a" * 64
BLAS_SHA = "b" * 64
DATASET = json.dumps({"fit": [1, 2], "evaluate": [3]}).encode()


def write_archive(path, role, runtime, dataset=DATASET, language="Python"):
    members = {
        "dataset.json": dataset,
        "recipe.json": json.dumps({"language": language, "pipeline": []}).encode(),
        "run.json": json.dumps({"method": METHOD, "scenario": "tall", "mode": "in-n4a",
                                "role": role, "runtime": runtime}).encode(),
        "result.json": b"{}",
    }
    manifest = {"container_id": path.stem, "members": [
        {"path": name, "sha256": hashlib.sha256(data).hexdigest()} for name, data in members.items()]}
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("manifest.json", json.dumps(manifest))
        for name, data in members.items():
            archive.writestr(name, data)


SDK = {"sdk": "nirs4all", "engine": "legacy", "entrypoint": "nirs4all.run"}


@pytest.fixture
def evidence(tmp_path):
    sdk, native = tmp_path / "sdk", tmp_path / "native"
    native.mkdir()
    write_archive(sdk / "m/tall/python-binding.n4a", "binding",
                  {**SDK, "native_library_sha256": PORTABLE_SHA, "build_profile": "dev-release"})
    write_archive(sdk / "m/tall/python-reference.n4a", "reference", dict(SDK))
    write_archive(sdk / "m/tall/python-third-party.n4a", "third_party", dict(SDK))
    write_archive(sdk / "m/tall/python-blas-on.n4a", "variant",
                  {**SDK, "native_library_sha256": BLAS_SHA, "build_profile": "blas-on"})
    write_archive(sdk / "m/tall/rust-core.n4a", "binding",
                  {"execution_api": "nirs4all::N4mRolePipeline::fit_recipe/predict",
                   "native_library_sha256": PORTABLE_SHA}, language="Rust")
    case = {
        "id": "tall", "kind": "prediction", "language": "Python",
        "native": "m/tall/python-binding.n4a", "reference": "m/tall/python-reference.n4a",
        "comparison": {"status": "pass"},
        "libraryArchives": [{"label": "pls", "path": "m/tall/python-third-party.n4a"}],
        "variantArchives": [{"label": "BLAS", "path": "m/tall/python-blas-on.n4a"},
                            {"label": "Rust", "path": "m/tall/rust-core.n4a"}],
    }
    scenario = {
        "id": "tall", "comparisonProtocol": "python-sdk-prediction-v1", "status": "pass",
        "native": {"referenceCheck": "pass"},
        "reference": {"name": "scikit-learn", "language": "Python", "version": "1.4.2"},
        "libraries": [{"name": "pls", "language": "R", "version": "2.8.5", "referenceCheck": "pass"}],
        "variants": [
            {"name": "BLAS", "implementationType": "build", "language": "Python", "nativeCheck": "pass"},
            {"name": "Core Rust", "implementationType": "binding", "bindingRoute": "rust_dynamic",
             "language": "Rust", "nativeCheck": "pass"},
        ],
    }
    (sdk / "index.json").write_text(json.dumps({METHOD: {"cases": [case], "scenarios": [scenario]}}))
    (native / "native-variant-registry-diagnostics-v1.json").write_text(json.dumps({
        "builds": {"dev-release": PORTABLE_SHA, "blas-on": BLAS_SHA},
        "cells": [{"method": "pls", "catalog_id": METHOD, "operands": {
            "dev-release@1": {"status": "measured", "versions": {"native_library_sha256": PORTABLE_SHA}},
            "blas-on@1": {"status": "measured", "versions": {"native_library_sha256": BLAS_SHA}},
        }}],
    }))
    composition = {"methods": [{"id": METHOD, "scenarios": [{
        "id": "tall", "reference": {"name": "sklearn.cross_decomposition.PLSRegression", "language": "Python",
                                    "version": "1.4.2", "status": "measured"},
        "libraries": [{"name": "pls", "language": "R", "version": "2.8.5", "status": "measured"},
                      {"name": "NumPy closed-form witness", "language": "Python", "status": "measured"}],
    }]}]}
    catalog = {METHOD: {
        "validation": {"category": "reproducible_reference"},
        "binding_checks": [{"route": "python", "status": "baseline", "verified": True},
                           {"route": "rust_dynamic", "status": "pass", "verified": True}],
    }}
    return sdk, native, composition, catalog


def matrix_for(evidence):
    sdk, native, composition, catalog = evidence
    return build_matrix(sdk, composition, native, catalog, "f" * 40)


def edit_index(sdk, change):
    index = json.loads((sdk / "index.json").read_bytes())
    change(index[METHOD]["cases"][0], index[METHOD]["scenarios"][0])
    (sdk / "index.json").write_text(json.dumps(index))


def test_complete_scope_is_ready_and_keeps_both_binding_axes(evidence):
    matrix = matrix_for(evidence)
    assert matrix["errors"] == [] and matrix["release_ready"], gap_message(matrix)
    row = matrix["methods"][METHOD]
    (scope,) = row["scopes"]
    assert scope["portable"]["status"] == "covered"
    assert scope["primary"]["build"]["computed"] == "dev-release"
    assert scope["bindings"]["python"]["primary_sdk_run"]["status"] == "covered"
    assert scope["bindings"]["rust_dynamic"]["matched_binding_check"]["status"] == "covered"
    assert scope["bindings"]["rust_dynamic"]["primary_sdk_run"] is None
    assert scope["bindings"]["r"]["status"] == "not_declared"
    assert scope["compute"]["blas-on"]["status"] == "covered"
    assert set(scope["third_parties"]) == {"python:scikit-learn", "r:pls"}
    assert list(row["obligations"]["unidentified_third_parties"]) == [
        "unidentified:python:NumPy closed-form witness"]
    assert row["native_scopes"]["linked_by_identifier"] == ["tall"]


def test_standalone_controls_are_not_paired_sdk_references(evidence):
    sdk = evidence[0]
    basis = {"evidence_basis": "standalone-owner-conformance"}
    write_archive(sdk / "m/tall/python-reference.n4a", "reference", basis)
    write_archive(sdk / "m/tall/python-binding.n4a", "binding",
                  {**SDK, **basis, "native_library_sha256": PORTABLE_SHA, "build_profile": "dev-release"})
    matrix = matrix_for(evidence)
    (scope,) = matrix["methods"][METHOD]["scopes"]
    assert scope["reference"]["status"] == "standalone_owner_conformance"
    assert scope["portable"]["status"] == "covered"
    assert not matrix["release_ready"]
    assert {"kind": "reference", "scope": "tall", "route": "paired SDK external reference",
            "status": "standalone_owner_conformance"} in matrix["methods"][METHOD]["gaps"]


def test_control_reference_does_not_hide_a_library_run_of_the_same_package(evidence):
    sdk, _, composition, _ = evidence
    write_archive(sdk / "m/tall/python-reference.n4a", "reference", {"sdk": "Independent scientific reference"})
    edit_index(sdk, lambda case, scenario: scenario["libraries"][0].update(name="scikit-learn", language="Python"))
    composition["methods"][0]["scenarios"][0]["libraries"].pop(0)
    (scope,) = matrix_for(evidence)["methods"][METHOD]["scopes"]
    assert scope["reference"]["status"] == "independent_scientific_reference"
    assert scope["third_parties"]["python:scikit-learn"]["archive"] == "m/tall/python-third-party.n4a"
    assert scope["third_parties"]["python:scikit-learn"]["status"] == "covered"


def test_wasm_hosted_scope_needs_a_matched_portable_build(evidence):
    sdk, _, _, catalog = evidence
    write_archive(sdk / "m/tall/python-binding.n4a", "binding",
                  {"sdk": "N4mRolePipeline", "methodsWasmSha256": "d" * 64}, language="JavaScript")
    edit_index(sdk, lambda case, scenario: case.update(language="JavaScript"))
    catalog[METHOD]["binding_checks"].append({"route": "js_wasm", "status": "pass", "verified": True})
    matrix = matrix_for(evidence)
    (scope,) = matrix["methods"][METHOD]["scopes"]
    assert scope["portable"]["status"] == "unidentified_build"
    assert scope["bindings"]["js_wasm"]["primary_sdk_run"]["status"] == "covered"
    write_archive(sdk / "m/tall/python-dev-release.n4a", "variant",
                  {**SDK, "native_library_sha256": PORTABLE_SHA, "build_profile": "dev-release"})

    def add_portable(case, scenario):
        case["variantArchives"].append({"label": "Portable", "path": "m/tall/python-dev-release.n4a"})
        scenario["variants"].append({"name": "Portable", "implementationType": "build", "nativeCheck": "pass"})

    edit_index(sdk, add_portable)
    matrix = matrix_for(evidence)
    (scope,) = matrix["methods"][METHOD]["scopes"]
    assert scope["portable"]["axis"] == "matched build check"
    assert scope["bindings"]["python"]["status"] == "missing"
    assert matrix["summary"]["gaps"] == {"binding": 1}
    assert "dev-release" not in scope["compute"]
    catalog[METHOD]["binding_checks"].append({"route": "matlab", "status": "pass", "verified": True})
    assert "outside the audited set" in " ".join(matrix_for(evidence)["errors"])


def test_unmeasured_declared_routes_stay_missing(evidence):
    sdk, _, _, catalog = evidence
    catalog[METHOD]["binding_checks"].append({"route": "r", "status": "pass", "verified": True})
    edit_index(sdk, lambda case, scenario: (case.pop("libraryArchives"), scenario.update(libraries=[])))
    matrix = matrix_for(evidence)
    (scope,) = matrix["methods"][METHOD]["scopes"]
    assert scope["bindings"]["r"]["status"] == "missing"
    assert scope["third_parties"]["r:pls"]["status"] == "missing"
    assert matrix["summary"]["gaps"] == {"binding": 1, "third_party": 1}
    assert "unavailable" not in json.dumps(matrix["methods"])


def test_build_identity_comes_from_native_receipts(evidence):
    sdk = evidence[0]
    write_archive(sdk / "m/tall/python-blas-on.n4a", "variant",
                  {**SDK, "native_library_sha256": PORTABLE_SHA, "build_profile": "blas-on"})
    assert "records build blas-on but loaded the dev-release libn4m" in " ".join(matrix_for(evidence)["errors"])
    write_archive(sdk / "m/tall/python-blas-on.n4a", "variant",
                  {**SDK, "native_library_sha256": "c" * 64, "build_profile": "cuda-on"})
    matrix = matrix_for(evidence)
    (scope,) = matrix["methods"][METHOD]["scopes"]
    assert matrix["errors"] == []
    assert scope["compute"]["blas-on"]["status"] == "missing"
    assert scope["unmapped"][0]["build"]["basis"] == "unidentified libn4m fingerprint"


def test_archive_integrity_and_dataset_identity(evidence):
    sdk = evidence[0]
    write_archive(sdk / "m/tall/python-reference.n4a", "reference", dict(SDK), dataset=b'{"other": 1}')
    (scope,) = matrix_for(evidence)["methods"][METHOD]["scopes"]
    assert scope["reference"]["status"] == "dataset_mismatch"
    path = sdk / "m/tall/python-third-party.n4a"
    with zipfile.ZipFile(path, "a") as archive:
        archive.writestr("result.json", b'{"tampered": true}')
    assert any("result.json differs from its manifest" in error for error in matrix_for(evidence)["errors"])


def test_package_identity_does_not_use_descriptions():
    assert package_id("pls::plsr", "Python") == "r:pls"
    assert package_id("sklearn.linear_model.Ridge", "Python") == "python:scikit-learn"
    assert package_id("NumPy", "python") == "python:numpy"
    assert package_id("mixOmics", "R") == "r:mixOmics"
    assert package_id("kernlab+pls", "R") is None
    assert package_id("NumPy and SciPy", "Python") is None
