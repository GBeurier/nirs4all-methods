import hashlib
import json
import zipfile

import pytest

from benchmarks.cross_binding.build_conformance import (
    FIELD,
    PORTABLE,
    compare,
    conformance_row,
)
from benchmarks.cross_binding.method_operations import (
    FEATURE_PROTOCOL,
    SELECTION_PROTOCOL,
    describe,
    excused,
    proven_operation,
)
from benchmarks.cross_binding.sdk_cpu_build_evidence import SWEEP_COUNTERS, typed_row
from scripts.sdk_release_matrix import (
    PRIVATE_PORTS,
    _cell_state,
    _third_party,
    build_matrix,
    gap_message,
    missing_cli_routes,
    native_obligations,
    package_id,
    shared_fixture_alignment,
)

METHOD = "models.pls.pls_regression"
PORTABLE_SHA = "a" * 64
BLAS_SHA = "b" * 64
ANALYSIS_SHA = "e" * 64
# Matched binding archives: route -> (host language, engine provenance recorded by that host).
MATCHED_ROUTES = {
    "r": ("R", {"sdk": "nirs4all", "native_sha256": PORTABLE_SHA}),
    "js_wasm": ("JavaScript", {"sdk": "N4mRolePipeline", "entrypoint": "N4mRolePipeline.fit"}),
    "octave": ("Octave", {"dag_version": "0.7.1"}),
    "rust_linked": ("Rust", {"execution_api": "nirs4all::N4mRolePipeline::fit_recipe/predict",
                             "native_library_sha256": PORTABLE_SHA, "methods_binding_linkage": "linked"}),
    "rust_dynamic": ("Rust", {"execution_api": "nirs4all::N4mRolePipeline::fit_recipe/predict",
                              "native_library_sha256": PORTABLE_SHA, "methods_binding_linkage": "dynamic"}),
}
DATASET = json.dumps({"fit": [1, 2], "evaluate": [3]}).encode()


def test_shared_fixture_coverage_requires_the_executed_cpp_route_and_identical_dataset():
    cases = [
        {"id": "tall", "qualifying": True, "dataset_sha256": PORTABLE_SHA},
        {"id": "wide", "qualifying": True, "dataset_sha256": BLAS_SHA},
    ]
    matrix = {"methods": {METHOD: {"scopes": cases}}}
    cli = [
        {"pairedPipelineCase": "tall", "pairedDatasetSha256": BLAS_SHA, "status": "pass",
         "native": {"executionRoute": "native_c_abi"}},
        {"pairedPipelineCase": "wide", "pairedDatasetSha256": BLAS_SHA, "status": "pass",
         "native": {"executionRoute": "python"}},
    ]
    composition = {"methods": [{"id": METHOD, "scenarios": cli}]}
    alignment = shared_fixture_alignment(composition, matrix)
    assert (alignment["paired"], alignment["required"]) == (0, 2)

    cli[0]["pairedDatasetSha256"] = PORTABLE_SHA
    cli[0]["status"] = "fail"
    alignment = shared_fixture_alignment(composition, matrix)
    assert alignment["methods"][METHOD] == {"required": 2, "paired": 1, "missing": ["wide"]}

    # A verified alias of the tall experiment does not require another execution.
    cases[0]["analysis_scope"] = {"id": "tall", "members": ["tall", "tall-replay"]}
    cases.append({**cases[0], "id": "tall-replay"})
    assert shared_fixture_alignment(composition, matrix)["methods"][METHOD] == alignment["methods"][METHOD]


def test_available_routes_need_their_own_result_on_the_shared_fixture():
    scope = {"id": "tall", "qualifying": True, "dataset_sha256": PORTABLE_SHA,
             "bindings": {"r": {"status": "covered_by_matched_check"}},
             "compute": {"blas-on": {"status": "covered", "comparator": "portable"},
                         "omp-on": {"status": "covered", "axis": "build conformance"}},
             "third_parties": {"python:numpy": {"status": "missing_not_applicable"},
                               "r:pls": {"status": "covered", "version": ["2.8-5"]}}}
    matrix = {"methods": {METHOD: {"scopes": [scope]}}}
    cli = {"pairedPipelineCase": "tall", "pairedDatasetSha256": BLAS_SHA,
           "native": {"executionRoute": "native_c_abi"},
           "variants": [{"implementationType": "binding", "bindingRoute": "r", "nativeCheck": "pass"},
                        {"implementationType": "build", "buildProfile": "blas-on", "nativeCheck": "pass"}],
           "reference": {"name": "pls", "language": "R", "status": "measured", "version": "2.8-5"}}
    composition = {"methods": [{"id": METHOD, "scenarios": [cli]}]}
    assert {(row["kind"], row["route"]) for row in missing_cli_routes(composition, matrix)} == {
        ("binding", "r"), ("compute", "blas-on"), ("third_party", "r:pls"),
    }
    cli["pairedDatasetSha256"] = PORTABLE_SHA
    assert missing_cli_routes(composition, matrix) == []
    cli["variants"][0]["nativeCheck"] = "fail"
    assert [row["route"] for row in missing_cli_routes(composition, matrix)] == ["r"]
    cli["reference"]["version"] = "2.8-4"
    assert [row["route"] for row in missing_cli_routes(composition, matrix)] == ["r", "r:pls"]


def test_one_callable_does_not_cover_another_callable_of_the_same_version():
    scope = {"id": "tall", "qualifying": True, "dataset_sha256": PORTABLE_SHA,
             "bindings": {}, "compute": {},
             "third_parties": {"r:pls": {"status": "covered", "version": ["2.8-5"]}},
             "third_party_calls": {"r:pls": [("pls::pcr", "2.8-5"), ("pls::plsr", "2.8-5")]}}
    cli = {"pairedPipelineCase": "tall", "pairedDatasetSha256": PORTABLE_SHA,
           "native": {"executionRoute": "native_c_abi"},
           "reference": {"name": "pls", "language": "R", "status": "measured", "version": "2.8-5",
                         "symbol": "pls::pcr"}}
    composition = {"methods": [{"id": METHOD, "scenarios": [cli]}]}
    matrix = {"methods": {METHOD: {"scopes": [scope]}}}
    assert missing_cli_routes(composition, matrix) == [
        {"method": METHOD, "scope": "tall", "kind": "third_party", "route": "r:pls",
         "callable": "pls::plsr", "version": "2.8-5"}
    ]
    cli["libraries"] = [{**cli["reference"], "symbol": "pls::plsr", "referenceCheck": "pass"}]
    assert missing_cli_routes(composition, matrix) == []


def write_archive(path, role, runtime, dataset=DATASET, language="Python", pipeline=(), result=b"{}",
                  method=METHOD, mode="in-n4a", recipe_extra=None, wire=None, scenario="tall"):
    members = {
        "dataset.json": dataset,
        "recipe.json": json.dumps({"language": language, **(recipe_extra or {}), "pipeline": pipeline}).encode(),
        "run.json": json.dumps({"method": method, "scenario": scenario, "mode": mode,
                                "role": role, "runtime": runtime}).encode(),
        "result.json": result,
    }
    manifest = {"container_id": path.stem, "members": [
        {"path": name, "sha256": hashlib.sha256(data).hexdigest()} for name, data in members.items()]}
    if wire:  # the content types an owner seals its records under
        manifest["artifacts"] = [{"kind": kind, "content_type": {"id": f"{wire}.{kind}", "version": 1}}
                                 for kind in ("dataset", "recipe", "run", "result")]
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
    for route, (language, runtime) in MATCHED_ROUTES.items():
        write_archive(sdk / f"m/tall/{route}.n4a", "binding", runtime, language=language)
    case = {
        "id": "tall", "kind": "prediction", "language": "Python",
        "native": "m/tall/python-binding.n4a", "reference": "m/tall/python-reference.n4a",
        "comparison": {"status": "pass"},
        "libraryArchives": [{"label": "pls", "path": "m/tall/python-third-party.n4a"}],
        "variantArchives": [{"label": "BLAS", "path": "m/tall/python-blas-on.n4a"},
                            *({"label": route, "path": f"m/tall/{route}.n4a"} for route in MATCHED_ROUTES)],
    }
    scenario = {
        "id": "tall", "comparisonProtocol": "python-sdk-prediction-v1", "status": "pass",
        "native": {"referenceCheck": "pass"},
        "reference": {"name": "scikit-learn", "language": "Python", "version": "1.4.2"},
        "libraries": [{"name": "pls", "language": "R", "version": "2.8.5", "referenceCheck": "pass"}],
        "variants": [
            {"name": "BLAS", "implementationType": "build", "language": "Python", "nativeCheck": "pass"},
            *({"name": route, "implementationType": "binding", "bindingRoute": route,
               "language": language, "nativeCheck": "pass"} for route, (language, _) in MATCHED_ROUTES.items()),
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


@pytest.mark.parametrize("ddof, rows, operator, version, boundary", [
    (0, [[1.0, 2.0]], "n4m.roles.SNV", "0.2.8", "option"),
    (1, [[1.0, 1.0]], "n4m.roles.SNV", "0.2.8", "domain"),
    (1, [[1.0, 2.0]], "n4m.roles.SNV", "0.2.8", None),
    (1, [[1.0, 1.0]], "another.operator", "0.2.8", None),
    (1, [[1.0, 1.0]], "n4m.roles.SNV", "0.3.0", None),
])
def test_snv_prospectr_scope_uses_the_archived_parameters_and_rows(tmp_path, ddof, rows, operator, version, boundary):
    method = "preprocessing.scatter.snv"
    runtime = {**SDK, "native_library_sha256": PORTABLE_SHA, "build_profile": "dev-release"}
    params = {"with_mean": True, "with_std": True, "ddof": ddof}
    dataset = json.dumps({"fit": {"x": rows}, "evaluate": {"x": [[2.0, 3.0]]}}).encode()
    native, reference = (f"snv/tall/{name}.n4a" for name in ("python-binding", "python-reference"))
    write_archive(tmp_path / native, "binding", runtime, dataset, method=method,
                  pipeline=[{"id": "transform", "operator": operator, "params": params}])
    write_archive(tmp_path / reference, "reference", SDK, dataset, method=method)
    reference_row = {"name": "numpy", "language": "Python", "version": "2.4.6", "status": "measured"}
    case = {"id": "tall", "kind": "spectra", "language": "Python", "native": native,
            "reference": reference, "comparison": {"status": "pass"}}
    scenario = {"id": "tall", "reference": reference_row}
    (tmp_path / "index.json").write_text(json.dumps({method: {"cases": [case], "scenarios": [scenario]}}))
    composition = {"methods": [{"id": method, "scenarios": [{"id": "native", "reference": reference_row,
                   "libraries": [{"name": "prospectr", "language": "R", "version": version,
                                  "status": "measured"}]}]}]}
    catalog = {method: {"validation": {"category": "reproducible_reference"}, "binding_checks": []}}
    matrix = build_matrix(tmp_path, composition, None, catalog, "f" * 40)
    scope, = matrix["methods"][method]["scopes"]
    cell = scope["third_parties"]["r:prospectr"]
    if boundary is None:
        assert cell["status"] == "missing"
        assert "applicability" not in cell
        return
    assert cell["status"] == "missing_not_applicable"
    assert cell["archive"] is None
    applicability = cell["applicability"]
    assert applicability["kind"] == boundary
    assert applicability["proof"]["dataset_sha256"] == hashlib.sha256(dataset).hexdigest()
    assert applicability["proof"]["params"] == params


@pytest.mark.parametrize("delta, status", [
    ({"value": 0.03}, "documented_external_difference"),
    ({}, "comparison_not_accepted"),
    ({"value": "0.03"}, "comparison_not_accepted"),
    ({"value": True}, "comparison_not_accepted"),
    ({"value": float("nan")}, "comparison_not_accepted"),
    ({"value": float("inf")}, "comparison_not_accepted"),
])
def test_external_warning_requires_a_measured_delta(evidence, delta, status):
    sdk, _, _, _ = evidence

    def add_warning(_, scenario):
        scenario["libraries"][0].update(referenceCheck="informational", externalWarning=True,
                                         referenceDelta=delta, note="The external solver uses a different penalty.")

    edit_index(sdk, add_warning)
    (scope,) = matrix_for(evidence)["methods"][METHOD]["scopes"]
    assert scope["third_parties"]["r:pls"]["status"] == status


def promote_to_cpp_reference(sdk, *, source=None):
    """Replace the archived reference by the C++ SDK run that is the canonical operand of the scope."""
    from benchmarks.cross_binding.pipeline_qualification import (
        CPP_PREDICTION_OPERATOR,
        CPP_REFERENCE_BASIS,
    )

    digest = hashlib.sha256((sdk / "m/tall/python-binding.n4a").read_bytes()).hexdigest()
    write_archive(sdk / "m/tall/cpp-sdk-reference.n4a", "reference", {
        **SDK, "native_library_sha256": PORTABLE_SHA, "build_profile": "dev-release",
        "evidence_basis": CPP_REFERENCE_BASIS, "implementation_language": "C++", "native_probe_sha256": "a" * 64,
        "source_archive_sha256": source or digest,
    }, pipeline=[{"id": "folds"}, {"id": "learner", "operator": CPP_PREDICTION_OPERATOR, "method": METHOD}])

    def edit(case, scenario):
        case["reference"] = "m/tall/cpp-sdk-reference.n4a"
        case["cppReference"] = {"archive": "m/tall/cpp-sdk-reference.n4a"}
        scenario["canonicalReferenceOperand"] = "reference"
        scenario["libraries"][0].update(referenceCheck="informational", externalWarning=True,
                                         referenceDelta={"value": 0.03}, note="The external solver differs.")

    edit_index(sdk, edit)


@pytest.mark.parametrize("source, status", [
    (None, "documented_external_difference"),
    ("0" * 64, "comparison_not_accepted"),
])
def test_a_warned_library_difference_is_documented_against_the_canonical_cpp_run_only(evidence, source, status):
    sdk, _, _, _ = evidence
    promote_to_cpp_reference(sdk, source=source)
    (scope,) = matrix_for(evidence)["methods"][METHOD]["scopes"]
    assert scope["reference"].get("cpp_pipeline") is (source is None)
    assert scope["third_parties"]["r:pls"]["status"] == status


def test_complete_scope_is_ready_and_keeps_both_binding_axes(evidence):
    matrix = matrix_for(evidence)
    assert matrix["errors"] == [] and matrix["release_ready"], gap_message(matrix)
    row = matrix["methods"][METHOD]
    (scope,) = row["scopes"]
    assert scope["portable"]["status"] == "covered"
    assert scope["primary"]["build"]["computed"] == "dev-release"
    assert scope["bindings"]["python"]["status"] == "covered_by_primary_sdk_run"
    assert scope["bindings"]["rust_dynamic"]["status"] == "covered_by_matched_check"
    assert scope["bindings"]["rust_dynamic"]["primary_sdk_run"] is None
    # Native verification is reported beside the status and never waives a route.
    assert scope["bindings"]["r"]["native_verified"] is False
    assert scope["bindings"]["r"]["status"] == "covered_by_matched_check"
    assert scope["compute"]["blas-on"]["status"] == "covered"
    assert set(scope["third_parties"]) == {"python:scikit-learn", "r:pls"}
    assert list(row["obligations"]["unidentified_third_parties"]) == [
        "unidentified:python:NumPy closed-form witness"]
    assert row["native_scopes"]["linked_by_identifier"] == ["tall"]


def test_projected_index_matches_the_report_from_the_written_site_index(evidence):
    sdk, native, composition, catalog = evidence
    expected = matrix_for(evidence)
    index = sdk / "index.json"
    projected = index.read_bytes()
    index.unlink()

    actual = build_matrix(sdk, composition, native, catalog, expected["release_sha"], projected_index=projected)

    assert actual == expected


def test_canonical_pipeline_requires_a_separate_cpp_run(evidence):
    sdk, _, composition, catalog = evidence
    method = composition["methods"][0]
    direct = method["scenarios"][0]
    identity = {"kind": "external", "measurement": direct["reference"]}
    method["canonicalReference"] = identity
    direct["canonicalReferenceOperand"] = "reference"
    direct["native"] = {"name": "n4m", "executionRoute": "native_c_abi", "referenceCheck": "pass"}
    index_path = sdk / "index.json"
    index = json.loads(index_path.read_bytes())
    index[METHOD]["canonicalReference"] = identity
    [scenario] = index[METHOD]["scenarios"]
    [case] = index[METHOD]["cases"]
    scenario["canonicalReferenceOperand"] = "reference"
    index_path.write_text(json.dumps(index))

    matrix = matrix_for(evidence)
    assert matrix["summary"]["gaps"] == {"canonical_reference": 1, "cpp_native": 1}

    primary = hashlib.sha256((sdk / case["native"]).read_bytes()).hexdigest()
    reference = hashlib.sha256((sdk / case["reference"]).read_bytes()).hexdigest()
    cpp = "m/tall/cpp-sdk-method.n4a"
    write_archive(sdk / cpp, "methods", {
        **SDK, "implementation_language": "C++", "evidence_basis": "native-cpp-pipeline-method",
        "native_probe_sha256": "c" * 64, "build_profile": "dev-release",
        "native_library_sha256": PORTABLE_SHA, "source_archive_sha256": primary,
    }, pipeline=[
        {"id": "transform", "operator": "n4m_cpp.standalone_fit_transform", "method": METHOD},
        {"id": "observer", "operator": "qualification_capture_spectra"},
    ])
    case["cppNative"] = {"archive": cpp, "sourceArchiveSha256": primary, "referenceArchiveSha256": reference}
    case["variantArchives"].append({"label": "n4m C++", "path": cpp})
    scenario["variants"].append({"name": "n4m", "executionRoute": "native_c_abi", "referenceCheck": "pass"})
    index_path.write_text(json.dumps(index))

    matrix = matrix_for(evidence)
    assert matrix["release_ready"], gap_message(matrix)
    assert matrix["summary"]["cells"]["cpp_native"] == {"covered": 1}
    catalog[METHOD]["validation"]["category"] = None
    matrix = matrix_for(evidence)
    assert not matrix["errors"]
    [scope] = matrix["methods"][METHOD]["scopes"]
    assert scope["cpp_native"]["status"] == "covered"
    assert not scope["cpp_native"]["required"]
    catalog[METHOD]["validation"]["category"] = "reproducible_reference"

    case["cppNative"]["referenceArchiveSha256"] = "c" * 64
    index_path.write_text(json.dumps(index))
    matrix = matrix_for(evidence)
    assert not matrix["release_ready"]
    assert matrix["errors"] == [f"{cpp}: invalid C++ pipeline operand for dev-release"]



def _divergent_canonical_direct_scope(evidence):
    """A direct (CLI) scope against an external canonical reference where n4m and a library both fail."""
    sdk, _, composition, _ = evidence
    method = composition["methods"][0]
    direct = method["scenarios"][0]
    identity = {"kind": "external", "measurement": direct["reference"]}
    method["canonicalReference"] = identity
    direct["canonicalReferenceOperand"] = "reference"
    direct["native"] = {"name": "n4m", "executionRoute": "native_c_abi", "referenceCheck": "fail"}
    direct["libraries"] = [{"name": "pybaselines", "language": "Python", "version": "1.2.1", "referenceCheck": "fail"}]
    index = json.loads((sdk / "index.json").read_bytes())
    index[METHOD]["canonicalReference"] = identity
    (sdk / "index.json").write_text(json.dumps(index))
    return direct


def _divergence_gaps(evidence):
    return sorted(gap["status"] for gap in matrix_for(evidence)["methods"][METHOD]["gaps"]
                  if gap["kind"] == "canonical_divergence")


def test_canonical_divergence_is_cleared_only_by_a_matching_reviewed_limit_on_each_failing_row(evidence):
    direct = _divergent_canonical_direct_scope(evidence)
    limit = "The authored Octave solver amplifies rounding on uniform spectra. See the BEADS solver study."
    assert _divergence_gaps(evidence) == ["n4m exceeds the canonical tolerance without a reviewed limit",
                                          "pybaselines exceeds the canonical tolerance without a reviewed limit"]
    # The scenario's reviewed limit covers n4m's own row; a library row needs its own matching proof.
    direct["reviewedLimit"] = limit
    assert _divergence_gaps(evidence) == ["pybaselines exceeds the canonical tolerance without a reviewed limit"]
    direct["libraries"][0]["reviewedReferenceLimit"] = "A different reviewed limit."
    assert _divergence_gaps(evidence) == ["pybaselines exceeds the canonical tolerance without a reviewed limit"]
    direct["libraries"][0]["reviewedReferenceLimit"] = limit
    assert _divergence_gaps(evidence) == []
    # The recorded failures are untouched, so the scope never reads as a pass.
    assert direct["native"]["referenceCheck"] == direct["libraries"][0]["referenceCheck"] == "fail"
    # A proof on the library row without the scenario's own reviewed limit clears nothing.
    del direct["reviewedLimit"]
    assert len(_divergence_gaps(evidence)) == 2


def test_n4a_binding_divergence_is_cleared_only_by_a_pass_or_the_matching_limit_on_each_row(evidence):
    """Binding rows are judged one by one: a pass clears itself, a reviewed limit only the rows it was proven on."""
    sdk, _, composition, _ = evidence
    method = composition["methods"][0]
    identity = {"kind": "external", "measurement": method["scenarios"][0]["reference"]}
    method["canonicalReference"] = identity
    limit = "The authored Octave solver amplifies rounding on uniform spectra."
    index = json.loads((sdk / "index.json").read_bytes())
    index[METHOD]["canonicalReference"] = identity
    [scenario] = index[METHOD]["scenarios"]
    scenario.update(canonicalReferenceOperand="reference", reviewedLimit=limit,
                    native={"name": "n4m", "referenceCheck": "fail"})
    rows = {row["name"]: row for row in scenario["variants"]}
    rows["BLAS"]["referenceCheck"] = "fail"                                 # agrees with portable C++
    rows["r"]["referenceCheck"] = "pass"                                    # agrees with the reference
    rows["js_wasm"].update(referenceCheck="fail", nativeCheck="fail")       # fails both operands, no proof
    rows["octave"].update(referenceCheck="fail", nativeCheck="fail", reviewedReferenceLimit=limit)
    rows["rust_linked"].update(referenceCheck="fail", nativeCheck="fail",
                               reviewedReferenceLimit="A different reviewed limit.")
    rows["rust_dynamic"]["referenceCheck"] = "fail"                        # agrees with portable C++
    (sdk / "index.json").write_text(json.dumps(index))
    assert _divergence_gaps(evidence) == ["js_wasm exceeds the canonical tolerance without a reviewed limit",
                                          "rust_linked exceeds the canonical tolerance without a reviewed limit"]
    # The scenario's reviewed limit never rescues the primary run's rows without it, and nothing erases a failure.
    del scenario["reviewedLimit"]
    (sdk / "index.json").write_text(json.dumps(index))
    assert len(_divergence_gaps(evidence)) == 4
    assert rows["octave"]["referenceCheck"] == rows["rust_linked"]["referenceCheck"] == "fail"


def test_standalone_variant_must_match_cpp_even_when_it_matches_the_external_reference(evidence):
    direct = _divergent_canonical_direct_scope(evidence)
    direct["variants"] = [{"name": "BLAS", "implementationType": "build",
                           "nativeCheck": "fail", "referenceCheck": "pass"}]
    gaps = matrix_for(evidence)["methods"][METHOD]["gaps"]
    assert [gap for gap in gaps if gap["kind"] == "variant_divergence"] == [
        {"kind": "variant_divergence", "scope": direct["id"], "route": "CLI",
         "status": "BLAS exceeds the portable C++ tolerance"},
    ]


def test_native_scope_names_are_diagnostic_and_declared_scopes_are_required(evidence):
    _, _, composition, catalog = evidence
    composition["methods"][0]["scenarios"].append({"id": "standalone-witness-v1", "status": "pass"})
    matrix = matrix_for(evidence)
    assert matrix["release_ready"], gap_message(matrix)
    assert matrix["methods"][METHOD]["native_scopes"]["without_sdk_scope"] == ["standalone-witness-v1"]
    catalog["models.pls.pcr"] = {"validation": {"category": "reproducible_reference"}, "binding_checks": []}
    matrix = matrix_for(evidence)
    assert not matrix["release_ready"]
    assert matrix["methods"]["models.pls.pcr"]["gaps"] == [
        {"kind": "method", "scope": None, "route": None, "status": "no qualifying SDK scope"}]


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


@pytest.mark.parametrize("language", ["JavaScript", "js-wasm"])
def test_wasm_hosted_scope_needs_a_matched_portable_build(evidence, language):
    sdk, _, _, catalog = evidence
    write_archive(sdk / "m/tall/python-binding.n4a", "binding",
                  {"sdk": "N4mRolePipeline", "methodsWasmSha256": "d" * 64}, language=language)
    edit_index(sdk, lambda case, scenario: case.update(language="JavaScript"))
    matrix = matrix_for(evidence)
    (scope,) = matrix["methods"][METHOD]["scopes"]
    assert scope["portable"]["status"] == "unidentified_build"
    assert scope["bindings"]["js_wasm"]["primary_sdk_run"]["status"] == "covered"
    assert scope["bindings"]["js_wasm"]["status"] == "covered_by_primary_sdk_run"
    assert scope["bindings"]["js_wasm"]["primary_sdk_run"]["comparator"] == "reference"
    write_archive(sdk / "m/tall/python-dev-release.n4a", "variant",
                  {**SDK, "native_library_sha256": PORTABLE_SHA, "build_profile": "dev-release"})

    def add_portable(case, scenario):
        case["variantArchives"].append({"label": "Portable", "path": "m/tall/python-dev-release.n4a"})
        scenario["variants"].append({"name": "Portable", "implementationType": "build", "nativeCheck": "pass"})

    edit_index(sdk, add_portable)
    matrix = matrix_for(evidence)
    (scope,) = matrix["methods"][METHOD]["scopes"]
    assert scope["portable"]["axis"] == "matched build check"
    assert scope["bindings"]["js_wasm"]["status"] == "covered_by_primary_sdk_run"
    assert scope["bindings"]["python"]["status"] == "missing"
    assert scope["bindings"]["rust_dynamic"]["status"] == "missing_direct_baseline_comparison"
    assert matrix["summary"]["gaps"] == {"binding": 5}
    assert "dev-release" not in scope["compute"]
    def compare_rust_to_reference(case, scenario):
        for row in scenario["variants"]:
            if row.get("bindingRoute") == "rust_dynamic":
                row["referenceCheck"] = "pass"

    edit_index(sdk, compare_rust_to_reference)
    (scope,) = matrix_for(evidence)["methods"][METHOD]["scopes"]
    assert scope["bindings"]["rust_dynamic"]["status"] == "covered_by_matched_check"
    assert scope["bindings"]["rust_dynamic"]["matched_binding_check"]["comparator"] == "reference"
    catalog[METHOD]["binding_checks"].append({"route": "matlab", "status": "pass", "verified": True})
    assert "outside the audited set" in " ".join(matrix_for(evidence)["errors"])


def test_unmeasured_routes_stay_missing(evidence):
    sdk = evidence[0]

    def drop(case, scenario):
        case.pop("libraryArchives")
        scenario.update(libraries=[])
        case["variantArchives"] = [link for link in case["variantArchives"] if link["label"] != "r"]
        scenario["variants"] = [row for row in scenario["variants"] if row["name"] != "r"]

    edit_index(sdk, drop)
    matrix = matrix_for(evidence)
    (scope,) = matrix["methods"][METHOD]["scopes"]
    assert scope["bindings"]["r"] == {"native_verified": False, "primary_sdk_run": None,
                                      "matched_binding_check": None, "status": "missing"}
    assert scope["third_parties"]["r:pls"]["status"] == "missing"
    assert matrix["summary"]["gaps"] == {"binding": 1, "third_party": 1}
    assert "unavailable" not in json.dumps(matrix["methods"])


def test_reported_binding_host_must_agree_with_the_archive(evidence):
    sdk = evidence[0]
    write_archive(sdk / "m/tall/r.n4a", "binding", SDK, language="Python")
    edit_index(sdk, lambda case, scenario: case.update(language="R"))

    matrix = matrix_for(evidence)
    scope = matrix["methods"][METHOD]["scopes"][0]
    assert scope["bindings"]["r"]["status"] == "missing"
    assert any("primary SDK host disagrees" in message for message in matrix["errors"])
    assert any("disagrees with binding r" in message for message in matrix["errors"])
    assert not matrix["release_ready"]


DAG_HOST = {"dag_cli_version": "dag-ml-cli 0.7.1", "dag_source_commit": "c" * 40}


def test_a_dag_ml_host_run_covers_its_route_under_its_own_language_name(evidence):
    sdk = evidence[0]
    write_archive(sdk / "m/tall/octave.n4a", "binding", dict(DAG_HOST), language="GNU Octave")
    matrix = matrix_for(evidence)
    (scope,) = matrix["methods"][METHOD]["scopes"]
    assert matrix["errors"] == []
    assert scope["bindings"]["octave"]["status"] == "covered_by_matched_check"
    assert scope["bindings"]["octave"]["matched_binding_check"]["status"] == "covered"


def test_a_run_that_records_no_engine_or_another_host_never_covers_a_binding_route(evidence):
    sdk = evidence[0]
    # No SDK, execution API or DAG-ML command is recorded: the archive is not an SDK pipeline run.
    write_archive(sdk / "m/tall/octave.n4a", "binding", {"native_library_sha256": PORTABLE_SHA}, language="GNU Octave")
    # A DAG-ML host run under another host's language is refused, whatever it records.
    write_archive(sdk / "m/tall/r.n4a", "binding", dict(DAG_HOST), language="GNU Octave")
    matrix = matrix_for(evidence)
    (scope,) = matrix["methods"][METHOD]["scopes"]
    assert scope["bindings"]["octave"]["status"] == "missing"
    assert scope["bindings"]["octave"]["matched_binding_check"]["status"] == "unrecorded_engine"
    assert scope["bindings"]["r"]["status"] == "missing"
    assert any("disagrees with binding r" in message for message in matrix["errors"])
    assert not matrix["release_ready"]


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


def test_linked_rust_coverage_requires_recorded_linkage(evidence):
    sdk = evidence[0]
    write_archive(sdk / "m/tall/rust_linked.n4a", "binding", MATCHED_ROUTES["rust_dynamic"][1], language="Rust")
    matrix = matrix_for(evidence)
    cell = matrix["methods"][METHOD]["scopes"][0]["bindings"]["rust_linked"]
    assert cell["status"] == "missing"
    assert any("linkage disagrees with binding rust_linked" in error for error in matrix["errors"])


RUST_AUGMENTATION = "nirs4all-core.rust-sample-augmentation-qualification"


def sealed_rust_run(sdk, mode, wire=RUST_AUGMENTATION, recipe_mode=None, attested=None, **runtime):
    """A Core Rust augmentation run: its linkage is `methods_runtime_linkage`, never the matched-route field."""
    record = {key: value for key, value in MATCHED_ROUTES["rust_dynamic"][1].items() if key != "methods_binding_linkage"}
    record |= {"methods_runtime_linkage": mode, "attestation": {"linkage": attested or mode}, **runtime}
    write_archive(sdk / "m/tall/rust_linked.n4a", "binding", record, language="Rust", wire=wire,
                  recipe_extra={"methods_runtime_linkage": recipe_mode or mode})


def test_sealed_rust_augmentation_run_maps_its_attested_runtime_linkage(evidence):
    sealed_rust_run(evidence[0], "linked")
    matrix = matrix_for(evidence)
    assert matrix["errors"] == []
    assert matrix["methods"][METHOD]["scopes"][0]["bindings"]["rust_linked"]["status"] == "covered_by_matched_check"
    sealed_rust_run(evidence[0], "dynamic")  # the linked route cannot be covered by a dynamic run
    matrix = matrix_for(evidence)
    assert matrix["methods"][METHOD]["scopes"][0]["bindings"]["rust_linked"]["status"] == "missing"
    assert any("linkage disagrees with binding rust_linked" in error for error in matrix["errors"])


@pytest.mark.parametrize("change", [
    {"recipe_mode": "dynamic"},                      # the recipe names another mode than the runtime
    {"attested": "dynamic"},                         # the library attestation names another mode
    {"wire": "nirs4all-r.sample-augmentation-qualification"},   # sealed under another owner's wire
    {"wire": None},                                  # not a sealed qualification run at all
    {"methods_runtime_linkage": "static"},           # not a linkage mode
])
def test_runtime_linkage_without_a_full_proof_maps_nothing(evidence, change):
    sealed_rust_run(evidence[0], "linked", **change)
    matrix = matrix_for(evidence)
    assert matrix["methods"][METHOD]["scopes"][0]["bindings"]["rust_linked"]["status"] == "missing"
    assert any("linkage disagrees with binding rust_linked" in error for error in matrix["errors"])


OCTAVE_AUGMENTATION = "dag-ml.octave-sample-augmentation-qualification"
OCTAVE_COMMIT = "3" * 40


def sealed_octave_run(sdk, wire=OCTAVE_AUGMENTATION, **runtime):
    """An Octave DAG-ML augmentation run: it names its engine `dag_ml_version` and `dag_source_commit`."""
    record = {"dag_ml_version": "0.7.1", "dag_source_commit": OCTAVE_COMMIT, "dag_source_dirty": False,
              "native_library_sha256": PORTABLE_SHA, **runtime}
    write_archive(sdk / "m/tall/octave.n4a", "binding", record, language="Octave", wire=wire)


def test_sealed_octave_augmentation_run_names_its_dag_engine(evidence):
    sealed_octave_run(evidence[0])
    matrix = matrix_for(evidence)
    assert matrix["errors"] == []
    (scope,) = matrix["methods"][METHOD]["scopes"]
    assert scope["bindings"]["octave"]["status"] == "covered_by_matched_check"
    assert matrix["summary"]["archives_by_execution"] == {"sdk_pipeline": matrix["summary"]["archives_read"]}


@pytest.mark.parametrize("change", [
    {"dag_source_dirty": True},                         # the engine's source is not exactly the committed one
    {"dag_source_dirty": None},                         # not recorded
    {"dag_source_commit": "3" * 12},                    # not an exact commit
    {"dag_ml_version": ""},                             # no version
    {"wire": "nirs4all-r.sample-augmentation-qualification"},   # sealed under another owner's wire
    {"wire": None},                                     # not a sealed qualification run at all
])
def test_dag_engine_names_without_a_full_proof_leave_the_engine_unrecorded(evidence, change):
    sealed_octave_run(evidence[0], **change)
    (scope,) = matrix_for(evidence)["methods"][METHOD]["scopes"]
    assert scope["bindings"]["octave"]["status"] == "missing"
    assert scope["bindings"]["octave"]["matched_binding_check"]["status"] == "unrecorded_engine"


CORE_MIXTURE = "nirs4all-core.sample-mixture-qualification"
OCTAVE_MIXTURE = "dag-ml.octave-supervised-mixture-qualification"


@pytest.mark.parametrize("mode", ["linked", "dynamic"])
def test_a_sealed_core_mixture_run_maps_its_attested_runtime_linkage_like_an_augmentation_run(evidence, mode):
    sealed_rust_run(evidence[0], mode, wire=CORE_MIXTURE)
    scope = matrix_for(evidence)["methods"][METHOD]["scopes"][0]
    assert scope["bindings"]["rust_linked"]["status"] == ("covered_by_matched_check" if mode == "linked" else "missing")


@pytest.mark.parametrize("change", [
    {"recipe_mode": "dynamic"},
    {"attested": "dynamic"},
    {"wire": OCTAVE_MIXTURE},                        # another owner's mixture wire: its run is not a Core Rust run
    {"wire": "nirs4all-r.supervised-mixture-qualification"},
    {"methods_runtime_linkage": "static"},
])
def test_a_mixture_run_without_a_full_linkage_proof_maps_nothing(evidence, change):
    sealed_rust_run(evidence[0], "linked", **{"wire": CORE_MIXTURE, **change})
    matrix = matrix_for(evidence)
    assert matrix["methods"][METHOD]["scopes"][0]["bindings"]["rust_linked"]["status"] == "missing"
    assert any("linkage disagrees with binding rust_linked" in error for error in matrix["errors"])


RUST_FOLD = "nirs4all-core.sdk-fold-qualification"


def sealed_rust_fold_run(sdk, mode, wire=RUST_FOLD, steps=None, attested=None, **runtime):
    """A Core Rust SDK fold run: the recipe names its linkage on the one pipeline step that runs the Methods library."""
    record = {key: value for key, value in MATCHED_ROUTES["rust_dynamic"][1].items() if key != "methods_binding_linkage"}
    record |= {"methods_runtime_linkage": mode, "attestation": {"linkage": attested or mode}, **runtime}
    steps = [{"id": "test", "methods_runtime_linkage": mode}, {"id": "observe"}] if steps is None else steps
    write_archive(sdk / "m/tall/rust_linked.n4a", "binding", record, language="Rust", wire=wire, pipeline=steps)


@pytest.mark.parametrize("mode", ["linked", "dynamic"])
def test_a_sealed_core_rust_fold_run_maps_its_linkage_from_its_methods_step(evidence, mode):
    sealed_rust_fold_run(evidence[0], mode)
    matrix = matrix_for(evidence)
    scope = matrix["methods"][METHOD]["scopes"][0]
    assert scope["bindings"]["rust_linked"]["status"] == ("covered_by_matched_check" if mode == "linked" else "missing")
    assert any("linkage disagrees with binding rust_linked" in error for error in matrix["errors"]) == (mode == "dynamic")


@pytest.mark.parametrize("change", [
    {"steps": [{"id": "test", "methods_runtime_linkage": "dynamic"}]},      # the step names another mode than the runtime
    {"steps": [{"id": "test"}, {"id": "observe"}]},                         # no step names it
    {"steps": [{"id": "a", "methods_runtime_linkage": "linked"},
               {"id": "b", "methods_runtime_linkage": "linked"}]},          # ambiguous: two steps name it
    {"attested": "dynamic"},                                                # the library attestation names another mode
    {"wire": "nirs4all-r.sample-augmentation-qualification"},               # sealed under another owner's wire
    {"wire": RUST_AUGMENTATION},                                            # the step-level rule is the fold wire's alone
    {"wire": None},                                                         # not a sealed qualification run at all
    {"methods_runtime_linkage": "static"},                                  # not a linkage mode
])
def test_a_rust_fold_run_without_a_full_linkage_proof_maps_nothing(evidence, change):
    sealed_rust_fold_run(evidence[0], "linked", **change)
    matrix = matrix_for(evidence)
    assert matrix["methods"][METHOD]["scopes"][0]["bindings"]["rust_linked"]["status"] == "missing"
    assert any("linkage disagrees with binding rust_linked" in error for error in matrix["errors"])


def test_a_sealed_octave_mixture_run_names_its_dag_engine_like_an_augmentation_run(evidence):
    sealed_octave_run(evidence[0], wire=OCTAVE_MIXTURE)
    matrix = matrix_for(evidence)
    assert matrix["errors"] == []
    assert matrix["methods"][METHOD]["scopes"][0]["bindings"]["octave"]["status"] == "covered_by_matched_check"


@pytest.mark.parametrize("change", [
    {"dag_source_dirty": True},
    {"dag_ml_version": ""},
    {"wire": CORE_MIXTURE},                          # another owner's mixture wire
    {"wire": None},
])
def test_an_octave_mixture_run_without_a_full_engine_proof_leaves_the_engine_unrecorded(evidence, change):
    sealed_octave_run(evidence[0], **{"wire": OCTAVE_MIXTURE, **change})
    (scope,) = matrix_for(evidence)["methods"][METHOD]["scopes"]
    assert scope["bindings"]["octave"]["status"] == "missing"
    assert scope["bindings"]["octave"]["matched_binding_check"]["status"] == "unrecorded_engine"


def test_analysis_build_is_a_baseline_only_where_native_evidence_requires_it(evidence):
    sdk, native, _, _ = evidence
    write_archive(sdk / "m/tall/python-binding.n4a", "binding",
                  {**SDK, "native_library_sha256": ANALYSIS_SHA,
                   "methods_build_info": "n4m-build-capabilities-v1;blas=0;openmp=0;cuda=0"})
    diagnostics = native / "diagnostics-live-evidence-v1.json"
    diagnostics.write_text(json.dumps({
        "native_builds": {"dev-release": {"library": {"sha256": PORTABLE_SHA}},
                          "analysis-all": {"library": {"sha256": ANALYSIS_SHA}}},
        "cells": [{"method": METHOD, "operands": {"native_c_abi": {
            "status": "measured", "library_sha256": ANALYSIS_SHA}}}],
    }))
    matrix = matrix_for(evidence)
    (scope,) = matrix["methods"][METHOD]["scopes"]
    assert matrix["errors"] == []
    assert scope["primary"]["build"]["computed"] == "analysis-all"
    assert scope["portable"]["status"] == "build_analysis-all"
    roles = native / "role-cpu-builds-evidence-v1.json"
    roles.write_text(json.dumps({
        "fixtures": {"dev-release": {"library_sha256": ANALYSIS_SHA,
                                     "capabilities": "n4m-build-capabilities-v1;blas=0;openmp=0;cuda=0"}},
        "methods": {METHOD: {"dev-release": {"status": "pass"}}},
    }))
    registry = native / "native-variant-registry-diagnostics-v1.json"
    receipt = json.loads(registry.read_bytes())
    receipt["cells"][0]["operands"].pop("dev-release@1")
    registry.write_text(json.dumps(receipt))
    matrix = matrix_for(evidence)
    assert matrix["errors"] == []
    (scope,) = matrix["methods"][METHOD]["scopes"]
    assert matrix["summary"]["non_portable_baselines"] == {METHOD: "analysis-all"}
    assert scope["portable"]["status"] == "covered"
    roles.unlink()
    diagnostics.unlink()
    matrix = matrix_for(evidence)
    assert matrix["methods"][METHOD]["scopes"][0]["portable"]["status"] == "unidentified_build"
    assert list(matrix["summary"]["unidentified_sdk_libraries"]) == [ANALYSIS_SHA]


def test_optional_analyses_only_require_accelerated_builds_that_include_the_backend():
    forest, mixed = "model_selection.fanova", "model_selection.mixed_effects"
    compute = ["blas-on", "omp-on", "blas-omp"]
    obligations = native_obligations({"methods": []}, {forest: {}, mixed: {}, METHOD: {}}, {
        forest: {"analysis-all": ["native-analysis"]},
        mixed: {"analysis-all": ["native-analysis"], "blas-on": ["accelerated-analysis"]},
    }, compute)

    assert obligations[forest]["baseline_build"] == "analysis-all"
    assert obligations[forest]["compute_builds"] == []
    assert obligations[mixed]["compute_builds"] == ["blas-on"]
    assert obligations[METHOD]["compute_builds"] == compute


def test_archive_integrity_and_dataset_identity(evidence):
    sdk = evidence[0]
    write_archive(sdk / "m/tall/python-reference.n4a", "reference", dict(SDK), dataset=b'{"other": 1}')
    (scope,) = matrix_for(evidence)["methods"][METHOD]["scopes"]
    assert scope["reference"]["status"] == "dataset_mismatch"
    path = sdk / "m/tall/python-third-party.n4a"
    with zipfile.ZipFile(path, "a") as archive, pytest.warns(UserWarning, match="Duplicate name"):
        archive.writestr("result.json", b'{"tampered": true}')
    assert any("result.json differs from its manifest" in error for error in matrix_for(evidence)["errors"])


def test_package_identity_does_not_use_descriptions():
    assert package_id("pls::plsr", "Python") == "r:pls"
    assert package_id("sklearn.linear_model.Ridge", "Python") == "python:scikit-learn"
    assert package_id("NumPy", "python") == "python:numpy"
    assert package_id("mixOmics", "R") == "r:mixOmics"
    assert package_id("kernlab+pls", "R") is None
    assert package_id("NumPy and SciPy", "Python") is None


PINS = {"library_revision": "a" * 40, "qualification_source_sha256": "c" * 64, "input_archive_sha256": "d" * 64,
        "methods_version": "1.6.0", "abi_version": [2, 26, 0], "sdk_version": "2.0.0", "variant_tolerance": 1e-8}


def predictions(values):
    output = {"name": "prediction", "sample_ids": ["a", "b"], "values": list(values)}
    return output, json.dumps({"outputs": [output], "metrics": {}}).encode()


def sealed(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def conformed(evidence, build="blas-on", sha=BLAS_SHA, values=(1.0, 2.0), show=False, **pins):
    """Turn the BLAS display row into a conformance record of the same sealed build archive."""
    sdk = evidence[0]
    primary, path = sdk / "m/tall/python-binding.n4a", sdk / f"m/tall/python-{build}.n4a"
    base = {**SDK, **PINS}
    expected, expected_bytes = predictions((1.0, 2.0))
    actual, actual_bytes = predictions(values)
    write_archive(primary, "binding", {**base, "native_library_sha256": PORTABLE_SHA, "build_profile": "dev-release"},
                  result=expected_bytes)
    write_archive(path, "binding", {**base, "native_library_sha256": sha, "build_profile": build, **pins},
                  result=actual_bytes)
    check = compare({"outputs": [actual]}, {"outputs": [expected]}, 1e-8, build, PORTABLE)
    claim = conformance_row(build, f"m/tall/python-{build}.n4a", sealed(path), sealed(primary), check)

    def attach(case, scenario):
        if not show:
            case["variantArchives"] = [link for link in case["variantArchives"] if link["label"] != "BLAS"]
            scenario["variants"] = [row for row in scenario["variants"] if row["name"] != "BLAS"]
        case[FIELD] = [claim]

    edit_index(sdk, attach)
    return claim, path


def compute_cell(evidence, build="blas-on"):
    matrix = matrix_for(evidence)
    return matrix, matrix["methods"][METHOD]["scopes"][0]["compute"][build]


def test_unobserved_build_conformance_covers_its_build_without_a_variant_row(evidence):
    conformed(evidence)
    index = json.loads((evidence[0] / "index.json").read_bytes())[METHOD]
    assert all(row["name"] != "BLAS" for row in index["scenarios"][0]["variants"])
    matrix, cell = compute_cell(evidence)
    assert matrix["errors"] == [] and matrix["release_ready"], gap_message(matrix)
    assert cell["status"] == "covered" and cell["axis"] == "build conformance"
    assert cell["archive"] == "m/tall/python-blas-on.n4a" and cell["verdict"] == "pass"
    assert matrix["summary"]["cells"]["compute:blas-on"] == {"covered": 1}
    assert "dispatch" not in json.dumps(cell)


def test_displayed_variant_row_stays_the_credit_when_its_record_agrees(evidence):
    conformed(evidence, show=True)
    matrix, cell = compute_cell(evidence)
    assert matrix["errors"] == [] and matrix["release_ready"], gap_message(matrix)
    assert cell["status"] == "covered" and cell["label"] == "BLAS"


def test_absent_record_or_archive_stays_missing(evidence):
    claim, path = conformed(evidence)
    path.unlink()
    matrix, cell = compute_cell(evidence)
    assert cell["status"] == "missing" and cell["archive"] is None and cell["verdict"] is None
    assert any(claim["archive"] in error and "missing or invalid SDK archive" in error for error in matrix["errors"])
    assert not matrix["release_ready"]
    edit_index(evidence[0], lambda case, scenario: case.pop(FIELD))
    matrix, cell = compute_cell(evidence)
    assert cell == {"archive": None, "verdict": None, "status": "missing", "native_measured": True}
    assert matrix["errors"] == [] and matrix["summary"]["gaps"] == {"compute": 1}


def test_failed_build_conformance_is_an_explicit_failure(evidence):
    claim, _ = conformed(evidence, values=(1.0, 2.5))
    assert claim["comparison"]["status"] == "fail"
    matrix, cell = compute_cell(evidence)
    assert cell["status"] == "comparison_not_accepted" and cell["verdict"] == "fail"
    assert matrix["errors"] == [] and matrix["summary"]["gaps"] == {"compute": 1}
    assert not matrix["release_ready"]


def test_unreplayable_record_is_rejected_not_credited(evidence):
    _, path = conformed(evidence, values=(1.0, 2.5))

    def forge(case, scenario):
        case[FIELD][0]["comparison"]["status"] = "pass"

    edit_index(evidence[0], forge)
    matrix, cell = compute_cell(evidence)
    assert cell["status"] == "build_conformance_mismatch" and "does not replay" in cell["reason"]
    assert any("build conformance record rejected" in error for error in matrix["errors"])
    assert not matrix["release_ready"]
    # Honest values in the archive no longer match a record that was computed from other bytes.
    _, honest = predictions((1.0, 2.0))
    write_archive(path, "binding", {**SDK, **PINS, "native_library_sha256": BLAS_SHA, "build_profile": "blas-on"},
                  result=honest)
    matrix, cell = compute_cell(evidence)
    assert cell["status"] == "build_conformance_mismatch" and "recorded digest" in cell["reason"]


def test_corrupted_archive_bytes_are_not_credited(evidence):
    _, path = conformed(evidence)
    _, tampered = predictions((1.0, 2.0 + 1e-6))
    with zipfile.ZipFile(path, "a") as archive, pytest.warns(UserWarning, match="Duplicate name"):
        archive.writestr("result.json", tampered)
    matrix, cell = compute_cell(evidence)
    assert cell["status"] == "build_conformance_mismatch"
    assert any("result.json differs from its manifest" in error for error in matrix["errors"])
    assert not matrix["release_ready"]


@pytest.mark.parametrize("pins", [{"library_revision": "f" * 40}, {"input_archive_sha256": "0" * 64},
                                  {"variant_tolerance": 1e-3}, {"qualification_source_sha256": "0" * 64}])
def test_a_build_of_another_revision_or_input_is_not_the_scope(evidence, pins):
    conformed(evidence, **pins)
    matrix, cell = compute_cell(evidence)
    assert cell["status"] == "build_conformance_mismatch" and "differs in its input" in cell["reason"]
    assert not matrix["release_ready"]


def test_record_must_name_the_scope_primary_and_identified_build(evidence):
    conformed(evidence)

    def other_source(case, scenario):
        case[FIELD][0]["sourceArchiveSha256"] = sealed(evidence[0] / "m/tall/python-reference.n4a")

    edit_index(evidence[0], other_source)
    matrix, cell = compute_cell(evidence)
    assert cell["status"] == "build_conformance_mismatch" and "primary archive" in cell["reason"]

    conformed(evidence, sha=PORTABLE_SHA)
    matrix, cell = compute_cell(evidence)
    assert cell["status"] == "build_conformance_mismatch" and "run on dev-release" in cell["reason"]
    assert not matrix["release_ready"]

    conformed(evidence, sha="c" * 64)
    matrix, cell = compute_cell(evidence)
    (scope,) = matrix["methods"][METHOD]["scopes"]
    assert cell["status"] == "unidentified_build" and matrix["errors"] == []
    assert scope["unmapped"][0]["reason"] == "build conformance without an identified build"


def test_malformed_conformance_field_is_an_integrity_error(evidence):
    conformed(evidence)
    edit_index(evidence[0], lambda case, scenario: case[FIELD].append({"build": "blas-on"}))
    matrix, cell = compute_cell(evidence)
    assert cell["status"] == "covered"
    assert any("invalid or duplicate build conformance record" in error for error in matrix["errors"])
    edit_index(evidence[0], lambda case, scenario: case.update({FIELD: "blas-on"}))
    assert any("not a list" in error for error in matrix_for(evidence)["errors"])


ROUTE = {"code": "nirs4all.explicit_legacy_engine", "engine": "legacy", "operation": "run", "schema_version": 1}
TYPED_HOST = {**SDK, "python": "3.11.15", "numpy": "2.4.6", "sdk_version": "1.4.15", "library_revision": "e" * 40}
IDS = ["a", "b", "c", "d"]
FOLDS = [{"name": "fold-0", "input_partition": "fit", "sample_ids": IDS, "values": [1, 2, -1, -1]},
         {"name": "fold-1", "input_partition": "fit", "sample_ids": IDS, "values": [-1, -1, 1, 2]}]
# The same membership sets with the within-fold order of the first fold swapped.
SWAPPED = [{**FOLDS[0], "values": [2, 1, -1, -1]}, FOLDS[1]]


def read_record(path):
    """The record `typed_row` reads from a sealed archive: run, recipe, result, dataset digest and archive digest."""
    with zipfile.ZipFile(path) as archive:
        found = {name: archive.read(f"{name}.json") for name in ("run", "recipe", "result", "dataset")}
    return {"run": json.loads(found["run"]), "recipe": json.loads(found["recipe"]),
            "result": json.loads(found["result"]), "datasetSha256": hashlib.sha256(found["dataset"]).hexdigest(),
            "sha256": sealed(path)}


def typed_conformed(evidence, build="blas-on", sha=BLAS_SHA, outputs=FOLDS, damage=None, kind="folds"):
    """Turn the BLAS display row into a typed record of a replayed CPU-build archive of the fold set.

    ``damage`` rewrites the sealed build archive after its record was computed (runtime fields, or its ``role``),
    and re-seals the record's digest.
    """
    sdk = evidence[0]
    primary, path = sdk / "m/tall/python-binding.n4a", sdk / f"m/tall/python-{build}.n4a"

    def seal(role="variant", **changes):
        runtime = {**TYPED_HOST, "native_library_sha256": sha, "build_profile": build, "route": ROUTE,
                   "source_archive_sha256": sealed(primary), **changes}
        write_archive(path, role, runtime, result=json.dumps({"outputs": outputs}).encode())

    write_archive(primary, "binding", {**TYPED_HOST, "native_library_sha256": PORTABLE_SHA,
                                       "build_profile": "dev-release", "engine_receipt": ROUTE},
                  result=json.dumps({"outputs": FOLDS}).encode())
    seal()
    claim = typed_row(build, f"m/tall/python-{build}.n4a", read_record(path), read_record(primary),
                      {"id": "tall", "kind": "folds"})
    if damage:
        seal(**damage)
        claim = {**claim, "archiveSha256": sealed(path)}

    def attach(case, scenario):
        case["kind"] = kind
        case["variantArchives"] = [link for link in case["variantArchives"] if link["label"] != "BLAS"]
        scenario["variants"] = [row for row in scenario["variants"] if row["name"] != "BLAS"]
        case[FIELD] = [claim]

    edit_index(sdk, attach)
    return claim, path


def test_typed_build_conformance_covers_its_build_without_a_variant_row(evidence):
    claim, _ = typed_conformed(evidence)
    assert claim["comparison"]["kind"] == "folds" and claim["comparison"]["status"] == "pass"
    index = json.loads((evidence[0] / "index.json").read_bytes())[METHOD]
    assert all(row["implementationType"] != "build" for row in index["scenarios"][0]["variants"])
    matrix, cell = compute_cell(evidence)
    assert matrix["errors"] == [] and matrix["release_ready"], gap_message(matrix)
    assert cell["status"] == "covered" and cell["axis"] == "build conformance" and cell["verdict"] == "pass"
    assert cell["archive"] == "m/tall/python-blas-on.n4a"
    assert matrix["summary"]["cells"]["compute:blas-on"] == {"covered": 1}
    assert read_record(evidence[0] / "m/tall/python-blas-on.n4a")["run"]["role"] == "variant"
    assert read_record(evidence[0] / "m/tall/python-binding.n4a")["run"]["role"] == "binding"
    assert "dispatch" not in json.dumps(cell)


def test_a_changed_fold_order_is_an_explicit_typed_failure(evidence):
    claim, _ = typed_conformed(evidence, outputs=SWAPPED)
    assert claim["comparison"]["status"] == "fail" and claim["comparison"]["order_differences"] == 2
    matrix, cell = compute_cell(evidence)
    assert cell["status"] == "comparison_not_accepted" and cell["verdict"] == "fail"
    assert matrix["errors"] == [] and matrix["summary"]["gaps"] == {"compute": 1}
    assert not matrix["release_ready"]

    def forge(case, scenario):
        case[FIELD][0]["comparison"]["status"] = "pass"

    edit_index(evidence[0], forge)
    matrix, cell = compute_cell(evidence)
    assert cell["status"] == "build_conformance_mismatch" and "does not replay" in cell["reason"]
    assert any("build conformance record rejected" in error for error in matrix["errors"])


def test_a_typed_record_must_name_the_scope_primary_and_the_identified_build(evidence):
    typed_conformed(evidence)

    def other_source(case, scenario):
        case[FIELD][0]["sourceArchiveSha256"] = sealed(evidence[0] / "m/tall/python-reference.n4a")

    edit_index(evidence[0], other_source)
    matrix, cell = compute_cell(evidence)
    assert cell["status"] == "build_conformance_mismatch" and "primary archive" in cell["reason"]

    typed_conformed(evidence, sha=PORTABLE_SHA)  # a build archive that loaded the portable library
    matrix, cell = compute_cell(evidence)
    assert cell["status"] == "build_conformance_mismatch" and "run on dev-release" in cell["reason"]
    assert not matrix["release_ready"]

    typed_conformed(evidence, sha="c" * 64)
    matrix, cell = compute_cell(evidence)
    assert cell["status"] == "unidentified_build" and matrix["errors"] == []


@pytest.mark.parametrize("kwargs", [
    {"damage": {"source_archive_sha256": "7" * 64}},
    {"damage": {"build_profile": "omp-on"}},
    {"damage": {"route": {**ROUTE, "engine": "dag"}}},
    {"damage": {"sdk_version": "1.4.16"}},
    {"damage": {"role": "binding"}},
], ids=["source-digest", "build", "route", "sdk", "role"])
def test_a_replayed_archive_of_another_source_build_route_or_role_is_not_credited(evidence, kwargs):
    typed_conformed(evidence, **kwargs)
    matrix, cell = compute_cell(evidence)
    assert cell["status"] == "build_conformance_mismatch" and not matrix["release_ready"]
    assert "cannot be replayed" in cell["reason"] or "run on" in cell["reason"]


def test_a_typed_record_on_a_scope_that_has_no_typed_check_is_not_credited(evidence):
    typed_conformed(evidence, kind="prediction")
    _, cell = compute_cell(evidence)
    assert cell["status"] == "build_conformance_mismatch" and "not a typed SDK check" in cell["reason"]


def test_a_numeric_retention_record_keeps_the_prediction_replay(evidence):
    conformed(evidence)
    edit_index(evidence[0], lambda case, scenario: case.update(kind="retention"))
    matrix, cell = compute_cell(evidence)
    assert matrix["errors"] == [] and matrix["release_ready"], gap_message(matrix)
    assert cell["status"] == "covered" and cell["axis"] == "build conformance"


CUDA_SHA = "d" * 64
CUDA_STAMP = "n4m-build-capabilities-v1;blas=0;openmp=0;cuda=1"


def cuda_receipt(native, catalog_id=METHOD, operation="fit_predict", witness="observed", sha=CUDA_SHA):
    """An untimed native CUDA receipt cell: the portable and the CUDA endpoint of one scenario."""
    (native / "compute-variants-cuda-evidence-v1.json").write_text(json.dumps({
        "profile": "linux-cuda-compute-variants",
        "cells": [{"method": "pls", "catalog_id": catalog_id, "operation": operation, "status": "pass",
                   "scenario": {"id": "native-scenario"}, "operands": {
            "native_c_abi": {"status": "measured", "language": "C++", "native_library_sha256": PORTABLE_SHA,
                             "build_capabilities": "n4m-build-capabilities-v1;blas=0;openmp=0;cuda=0"},
            "native_cuda": {"status": "measured", "language": "C++", "native_library_sha256": sha,
                            "build_capabilities": CUDA_STAMP,
                            "kernel_witness": {"symbol": "cublasDgemm_v2", "status": witness,
                                               "provider_sha256": "f" * 64}},
        }}],
    }))


def cuda_cell(evidence):
    return compute_cell(evidence, "cuda-on")


def test_a_witnessed_cuda_profile_is_required_and_a_missing_cell_stays_a_gap(evidence):
    conformed(evidence, build="cuda-on", sha=CUDA_SHA, show=True)
    matrix, cell = cuda_cell(evidence)
    assert cell["status"] == "unidentified_build_not_required" and matrix["errors"] == []
    cuda_receipt(evidence[1])
    matrix, cell = cuda_cell(evidence)
    obligations = matrix["methods"][METHOD]["obligations"]
    assert cell["status"] == "covered" and cell["axis"] == "build conformance" and cell["native_measured"]
    assert matrix["errors"] == [] and matrix["release_ready"], gap_message(matrix)
    # The CPU obligation is unchanged: CUDA never joins the builds every method owes.
    assert obligations["compute_builds"] == ["blas-on"]
    assert obligations["cuda_applicability"] == {"identified": True, "status": "established", "profiles": [{
        "operation": "fit_predict", "scenario": "native-scenario", "symbol": "cublasDgemm_v2",
        "provider_sha256": "f" * 64, "source": "compute-variants-cuda-evidence-v1.json"}]}
    # Not waived: without its record the established profile owes a CUDA cell.
    edit_index(evidence[0], lambda case, scenario: case.pop(FIELD))
    matrix, cell = cuda_cell(evidence)
    assert cell["status"] == "missing" and matrix["summary"]["gaps"] == {"compute": 1}
    assert not matrix["release_ready"]


def test_a_measured_cuda_build_without_a_witnessed_call_is_assessed_but_unproven(evidence):
    conformed(evidence, build="cuda-on", sha=CUDA_SHA, show=True)
    cuda_receipt(evidence[1], witness="unwitnessed")
    matrix, cell = cuda_cell(evidence)
    obligations = matrix["methods"][METHOD]["obligations"]
    assert cell["status"] == "covered_applicability_unproven" and cell["native_measured"]
    assert obligations["cuda_applicability"] == {"identified": True, "status": "unproven", "profiles": []}
    # Applicability is unproven, not absent: the cell stays visible and blocks nothing.
    edit_index(evidence[0], lambda case, scenario: case.pop(FIELD))
    matrix, cell = cuda_cell(evidence)
    assert cell["status"] == "missing_applicability_unproven"
    assert matrix["summary"]["gaps"] == {} and matrix["release_ready"], gap_message(matrix)


@pytest.mark.parametrize("receipt", [{"catalog_id": "models.unrelated.method"}, {"operation": "fit_transform"}],
                         ids=["unrelated-method", "other-operation"])
def test_cuda_is_not_required_outside_the_witnessed_method_and_operation(evidence, receipt):
    cuda_receipt(evidence[1], **receipt)
    matrix, cell = cuda_cell(evidence)
    assert cell["status"] == "missing_applicability_unproven"
    assert matrix["errors"] == [] and matrix["summary"]["gaps"] == {} and matrix["release_ready"], gap_message(matrix)


def test_cpu_builds_stay_required_with_a_cuda_receipt_present(evidence):
    cuda_receipt(evidence[1], catalog_id="models.unrelated.method")
    (evidence[0] / "m/tall/python-blas-on.n4a").unlink()
    matrix, cell = compute_cell(evidence)
    assert cell["status"] == "missing" and matrix["summary"]["gaps"] == {"compute": 1}
    assert matrix["methods"][METHOD]["scopes"][0]["compute"]["cuda-on"]["status"] == "missing_applicability_unproven"


def test_a_cuda_receipt_cannot_relabel_another_builds_library(evidence):
    cuda_receipt(evidence[1], sha=BLAS_SHA)
    matrix = matrix_for(evidence)
    assert any(f"libn4m {BLAS_SHA} is recorded as blas-on and cuda-on" in error for error in matrix["errors"])
    assert not matrix["release_ready"]


# --- the portable operand of a scope whose primary archive ran on CUDA --------------------------------------------

PORTABLE_STAMP = "n4m-build-capabilities-v1;blas=0;openmp=0;cuda=0"
DEVICE_FITS, HOST_FITS = "n_pls_moment_cuda_device_cv_fits", "n_pls_moment_host_cv_fits"


def sweep_result(rmse=(1.5, 1.25), **counters):
    fields = {"candidate_rmse": {"dtype": "float64", "shape": [2], "values": list(rmse)},
              **{name: {"dtype": "int64", "shape": [], "values": [counters.get(name, 0)]}
                 for name in sorted(SWEEP_COUNTERS)}}
    return json.dumps({"outputs": [{
        "name": "diagnostic", "kind": "diagnostic_fields", "operation": "utilities.sweep", "fields": fields,
        "comparison_tolerance": {"rtol": 0.0, "atol": 1e-8}}]}).encode()


def portable_operand(evidence, record=True, damage=None, primary_build="cuda"):
    """Make the primary archive a sweep run and record the portable replay of it as the scope's baseline.

    ``damage`` rewrites the sealed portable archive after its record was computed (a runtime field, ``role``,
    ``scenario`` or its ``result``) and re-seals the record's digest, so that only the replay can tell.
    ``primary_build="portable"`` runs the primary on the portable library instead of the CUDA one.
    """
    sdk, cuda = evidence[0], primary_build == "cuda"
    primary, path = sdk / "m/tall/python-binding.n4a", sdk / "m/tall/python-dev-release.n4a"
    cuda_receipt(evidence[1], operation="diagnostics")
    write_archive(primary, "binding", {
        **TYPED_HOST, "native_library_sha256": CUDA_SHA if cuda else PORTABLE_SHA,
        "methods_build_info": CUDA_STAMP if cuda else PORTABLE_STAMP, "engine_receipt": ROUTE,
    }, result=sweep_result(**{DEVICE_FITS if cuda else HOST_FITS: 4}))

    def seal(role="variant", result=None, scenario="tall", **changes):
        runtime = {**TYPED_HOST, "native_library_sha256": PORTABLE_SHA if cuda else "c" * 64,
                   "build_profile": "dev-release", "methods_build_info": PORTABLE_STAMP, "route": ROUTE,
                   "source_archive_sha256": sealed(primary), **changes}
        write_archive(path, role, result=result or sweep_result(**{HOST_FITS: 4}), runtime=runtime, scenario=scenario)

    seal()
    claim = typed_row("dev-release", "m/tall/python-dev-release.n4a", read_record(path), read_record(primary),
                      {"id": "tall", "kind": "diagnostics"})
    if damage:
        seal(**damage)
        claim = {**claim, "archiveSha256": sealed(path)}

    def attach(case, scenario_row):
        case["kind"] = "diagnostics"
        if record:
            case[FIELD] = [claim]

    edit_index(sdk, attach)
    return claim, path, primary


def baseline_scope(evidence):
    matrix = matrix_for(evidence)
    return matrix, matrix["methods"][METHOD]["scopes"][0]


def test_a_portable_operand_fills_the_baseline_a_cuda_primary_lacks(evidence):
    portable_operand(evidence, record=False)
    matrix, scope = baseline_scope(evidence)
    assert scope["primary"]["build"]["computed"] == "cuda-on"
    assert scope["portable"]["status"] == "build_cuda-on" and matrix["summary"]["gaps"].get("portable") == 1
    claim, path, primary = portable_operand(evidence)
    digest = sealed(primary)
    assert claim["comparison"]["status"] == "pass" and claim["sourceArchiveSha256"] == digest
    matrix, scope = baseline_scope(evidence)
    assert matrix["errors"] == [] and scope["portable"] == {
        "archive": "m/tall/python-dev-release.n4a", "verdict": "pass", "axis": "matched build check",
        "status": "covered", "label": "dev-release build conformance", "baseline": "dev-release",
        "primary_status": "build_cuda-on"}
    # Only the portable gap closes. The matched bindings were compared with the CUDA primary, not with the baseline,
    # so they keep owing a direct baseline comparison, as for any primary that ran on another build.
    assert matrix["summary"]["gaps"] == {"binding": 5}
    assert {cell["status"] for cell in scope["bindings"].values()} >= {"missing_direct_baseline_comparison"}
    # The primary stays the CUDA archive, byte for byte, and the baseline is not a compute build.
    assert scope["primary"]["path"] == "m/tall/python-binding.n4a" and sealed(primary) == digest
    assert "dev-release" not in scope["compute"] and matrix["summary"]["cells"]["compute:blas-on"] == {"covered": 1}
    assert read_record(path)["run"]["role"] == "variant" and read_record(primary)["run"]["role"] == "binding"


@pytest.mark.parametrize("damage, expected", [
    pytest.param({"scenario": "other"}, "cannot be replayed", id="scenario"),
    pytest.param({"role": "binding"}, "cannot be replayed", id="role"),
    pytest.param({"sdk_version": "1.4.16"}, "cannot be replayed", id="sdk"),
    pytest.param({"route": {**ROUTE, "engine": "dag"}}, "cannot be replayed", id="route"),
    pytest.param({"python": "3.12.0"}, "cannot be replayed", id="interpreter"),
    pytest.param({"library_revision": "f" * 40}, "cannot be replayed", id="owner-revision"),
    pytest.param({"source_archive_sha256": "7" * 64}, "cannot be replayed", id="source-digest"),
    pytest.param({"build_profile": "cuda-on"}, "cannot be replayed", id="build"),
    pytest.param({"methods_build_info": CUDA_STAMP}, "does not replay", id="capability-stamp"),
    pytest.param({"result": sweep_result(**{DEVICE_FITS: 4})}, "does not replay", id="counters-claim-a-device"),
    pytest.param({"result": sweep_result(**{HOST_FITS: 3})}, "does not replay", id="counters-lose-a-fit"),
    pytest.param({"result": sweep_result(rmse=(1.5, 1.2500001), **{HOST_FITS: 4})}, "does not replay", id="scientific-output"),
])
def test_a_tampered_portable_operand_is_not_the_baseline(evidence, damage, expected):
    portable_operand(evidence, damage=damage)
    matrix, scope = baseline_scope(evidence)
    assert scope["portable"]["status"] == "build_cuda-on" and matrix["summary"]["gaps"].get("portable") == 1
    assert any("build conformance record rejected" in error and expected in error for error in matrix["errors"]), \
        matrix["errors"]
    assert not matrix["release_ready"]


def test_portable_counters_that_the_cuda_run_does_not_imply_are_a_visible_failure(evidence):
    claim, _, _ = portable_operand(evidence, damage=None)
    assert claim["comparison"]["status"] == "pass"
    sdk = evidence[0]
    # An honest record of a portable archive whose counters claim a device dispatch is a recorded failure.
    path = sdk / "m/tall/python-dev-release.n4a"
    run = read_record(path)["run"]
    write_archive(path, "variant", run["runtime"], result=sweep_result(**{DEVICE_FITS: 4}))
    failed = typed_row("dev-release", "m/tall/python-dev-release.n4a", read_record(path),
                       read_record(sdk / "m/tall/python-binding.n4a"), {"id": "tall", "kind": "diagnostics"})
    assert failed["comparison"]["status"] == "fail" and failed["comparison"]["backend_counters"]["passed"] is False
    edit_index(sdk, lambda case, scenario: case.update({FIELD: [failed]}))
    matrix, scope = baseline_scope(evidence)
    assert scope["portable"]["status"] == "build_cuda-on" and matrix["errors"] == []
    # The failed check stays on the baseline cell, and the scope owes its portable run.
    assert scope["portable"]["matched_build_check"]["status"] == "comparison_not_accepted"
    assert scope["portable"]["matched_build_check"]["verdict"] == "fail"
    assert matrix["summary"]["gaps"].get("portable") == 1 and not matrix["release_ready"]


def test_the_baseline_may_not_be_recorded_for_a_primary_that_is_not_accelerated(evidence):
    portable_operand(evidence, primary_build="portable")
    matrix, scope = baseline_scope(evidence)
    assert scope["primary"]["build"]["computed"] == "dev-release" and scope["portable"]["status"] == "covered"
    assert any("not an accelerated build" in error for error in matrix["errors"]) and not matrix["release_ready"]


def test_only_a_typed_record_may_name_the_baseline(evidence):
    portable_operand(evidence, record=False)
    numeric = conformance_row("dev-release", "m/tall/python-dev-release.n4a", "1" * 64, "2" * 64, {
        "metric": "rmse_rel", "value": 0.0, "tolerance": 1e-8, "max_absolute_difference": 0.0, "status": "pass"})
    edit_index(evidence[0], lambda case, scenario: case.update({FIELD: [numeric]}))
    matrix, scope = baseline_scope(evidence)
    assert scope["portable"]["status"] == "build_cuda-on"
    assert any("invalid or duplicate build conformance record" in error for error in matrix["errors"])


# --- analysis scopes: one analysis recorded by several cases of the SDK index ---------------------------------

OWNER = [{"operator": "n4m.roles.PLS", "params": {"n_components": 2}}]
EXTERNAL = [{"operator": "sklearn.cross_decomposition.PLSRegression", "params": {"n_components": 2}}]
TWIN = "tall-matched-routes"


def write_scope(sdk, folder, values=(1.0, 2.0), owner=OWNER, external=EXTERNAL, dataset=DATASET):
    """A primary archive and its reference that predict ``values`` with the given owner and reference recipes."""
    result = predictions(values)[1]
    write_archive(sdk / folder / "python-binding.n4a", "binding",
                  {**SDK, "native_library_sha256": PORTABLE_SHA, "build_profile": "dev-release"},
                  dataset=dataset, pipeline=owner, result=result)
    write_archive(sdk / folder / "python-reference.n4a", "reference", dict(SDK),
                  dataset=dataset, pipeline=external, result=result)


def add_twin(evidence, identifier=TWIN, receipt=False, version="1.4.2", **write):
    """Record the analysis of the base scope a second time as another case, with no route evidence of its own."""
    sdk = evidence[0]
    write_scope(sdk, "m/tall")
    write_scope(sdk, f"m/{identifier}", **write)
    index = json.loads((sdk / "index.json").read_bytes())
    entry = index[METHOD]
    entry["cases"][0]["tolerance"] = 1e-8
    case = {"id": identifier, "kind": "prediction", "language": "Python", "tolerance": 1e-8,
            "native": f"m/{identifier}/python-binding.n4a", "reference": f"m/{identifier}/python-reference.n4a",
            "comparison": {"status": "pass"}}
    if receipt:
        case["matchedReceipt"] = f"m/{identifier}/matched-receipt.json"
    scenario = {"id": identifier, "comparisonProtocol": "matched-sdk-prediction-routes-v1", "status": "pass",
                "native": {"referenceCheck": "pass"}, "libraries": [], "variants": [],
                "reference": {**entry["scenarios"][0]["reference"], "version": version}}
    entry["cases"].append(case)
    entry["scenarios"].append(scenario)
    (sdk / "index.json").write_text(json.dumps(index))
    return case, scenario


def method_row(evidence):
    matrix = matrix_for(evidence)
    return matrix, matrix["methods"][METHOD]


def test_a_method_without_a_shared_dataset_carries_no_identity_record(evidence):
    matrix, row = method_row(evidence)
    assert "scope_identity" not in row and "analysis_scope" not in row["scopes"][0]
    assert matrix["summary"]["analysis_scopes"] == matrix["summary"]["qualifying_scopes"] == 1
    assert matrix["summary"]["scope_identity"] == {"folded_groups": 0, "folded_scopes": 0, "refused_pairs": {},
                                                   "ambiguous_groups": 0}
    assert matrix["summary"]["gaps_per_measured_scope"] == matrix["summary"]["gaps"] == {}


def test_a_recording_of_one_analysis_shares_its_obligations_and_both_runs_are_kept(evidence):
    add_twin(evidence)
    matrix, row = method_row(evidence)
    members = ["tall", TWIN]
    # The twin owes every host binding, the BLAS build and the R package on its own; the base covers them.
    assert matrix["summary"]["gaps_per_measured_scope"] == {"binding": 5, "compute": 1, "third_party": 1}
    assert matrix["summary"]["gaps"] == {} and row["gaps"] == []
    assert matrix["errors"] == [] and matrix["release_ready"], gap_message(matrix)
    assert [scope["id"] for scope in row["scopes"]] == members
    assert all(scope["analysis_scope"] == {"id": "tall", "members": members} for scope in row["scopes"])
    assert {scope["primary"]["path"] for scope in row["scopes"]} == {
        "m/tall/python-binding.n4a", f"m/{TWIN}/python-binding.n4a"}
    assert matrix["summary"]["qualifying_scopes"] == 2 and matrix["summary"]["analysis_scopes"] == 1
    assert matrix["summary"]["scope_identity"] == {"folded_groups": 1, "folded_scopes": 2, "refused_pairs": {},
                                                   "ambiguous_groups": 0}
    (folded,) = row["scope_identity"]["folded"]
    assert folded["id"] == "tall" and folded["members"] == members
    (proof,) = folded["proofs"]
    assert proof["owner_recipe"]["learner"] == "n4m.roles.PLS" and proof["outputs"]["primary"]["bit_identical"]
    assert proof["reference"]["name"] == "scikit-learn" and proof["dataset_sha256"] == row["scopes"][0]["dataset_sha256"]


@pytest.mark.parametrize("name, write, scenario", [
    ("owner parameter", {"owner": [{"operator": "n4m.roles.PLS", "params": {"n_components": 3}}]}, {}),
    ("owner algorithm", {"owner": [{"operator": "n4m.roles.PCR", "params": {"n_components": 2}}]}, {}),
    ("external callable", {"external": [{"operator": "sklearn.linear_model.Ridge", "params": {}}]}, {}),
    ("external version", {}, {"version": "1.5.0"}),
    ("held-out predictions", {"values": (1.0, 2.5)}, {}),
])
def test_a_suffix_and_a_shared_dataset_do_not_make_a_different_analysis_the_same_scope(evidence, name, write, scenario):
    add_twin(evidence, **write, **scenario)
    matrix, row = method_row(evidence)
    assert matrix["summary"]["gaps"] == matrix["summary"]["gaps_per_measured_scope"] == {
        "binding": 5, "compute": 1, "third_party": 1}, name
    assert all("analysis_scope" not in scope for scope in row["scopes"])
    assert matrix["summary"]["analysis_scopes"] == 2
    (refused,) = row["scope_identity"]["refused"]
    assert refused["status"] == "distinct" and refused["differs"], name
    assert "folded" not in row["scope_identity"]
    assert matrix["summary"]["scope_identity"]["refused_pairs"] == {"distinct": 1}
    assert not matrix["release_ready"]


def test_another_dataset_is_never_a_candidate_whatever_the_identifier(evidence):
    add_twin(evidence, dataset=json.dumps({"fit": [9, 9], "evaluate": [3]}).encode())
    matrix, row = method_row(evidence)
    assert "scope_identity" not in row
    assert matrix["summary"]["gaps"] == {"binding": 5, "compute": 1, "third_party": 1}
    assert matrix["summary"]["analysis_scopes"] == 2


def test_an_unreadable_archive_leaves_the_pair_unproven_and_unfolded(evidence):
    add_twin(evidence)
    (evidence[0] / f"m/{TWIN}/python-reference.n4a").unlink()
    matrix, row = method_row(evidence)
    (refused,) = row["scope_identity"]["refused"]
    assert refused["status"] == "unproven" and "could not be read" in refused["unproven"][0]
    assert matrix["summary"]["scope_identity"]["refused_pairs"] == {"unproven": 1}
    assert all("analysis_scope" not in scope for scope in row["scopes"])
    assert any("python-reference.n4a" in error for error in matrix["errors"]) and not matrix["release_ready"]


def test_a_siblings_failed_cell_keeps_the_gap_open_whatever_the_base_covers(evidence):
    sdk = evidence[0]
    add_twin(evidence)
    write_archive(sdk / f"m/{TWIN}/python-blas-on.n4a", "variant",
                  {**SDK, "native_library_sha256": BLAS_SHA, "build_profile": "blas-on"}, pipeline=OWNER)

    def reject(blas):
        index = json.loads((sdk / "index.json").read_bytes())
        case, scenario = index[METHOD]["cases"][1], index[METHOD]["scenarios"][1]
        case["variantArchives"] = [{"label": "BLAS", "path": f"m/{TWIN}/python-blas-on.n4a"}]
        scenario["variants"] = [{"name": "BLAS", "implementationType": "build", "language": "Python",
                                 "nativeCheck": blas}]
        (sdk / "index.json").write_text(json.dumps(index))

    reject("pass")
    matrix, row = method_row(evidence)
    assert matrix["release_ready"], gap_message(matrix)
    assert matrix["summary"]["gaps_per_measured_scope"] == {"binding": 5, "third_party": 1}
    reject("fail")
    matrix, row = method_row(evidence)
    assert matrix["summary"]["gaps_per_measured_scope"] == {"binding": 5, "compute": 1, "third_party": 1}
    assert row["gaps"] == [{"kind": "compute", "scope": TWIN, "route": "blas-on", "status": "comparison_not_accepted",
                            "members": ["tall", TWIN]}]
    assert row["scopes"][0]["compute"]["blas-on"]["status"] == "covered"
    assert not matrix["release_ready"]


@pytest.mark.parametrize("receipt, carrier", [(True, TWIN), (False, "tall")])
def test_a_route_that_no_member_covers_is_one_gap_on_the_case_the_host_runners_extend(evidence, receipt, carrier):
    add_twin(evidence, receipt=receipt)
    edit = json.loads((evidence[0] / "index.json").read_bytes())
    case, scenario = edit[METHOD]["cases"][0], edit[METHOD]["scenarios"][0]
    case["variantArchives"] = [link for link in case["variantArchives"] if link["label"] != "r"]
    scenario["variants"] = [row for row in scenario["variants"] if row["name"] != "r"]
    (evidence[0] / "index.json").write_text(json.dumps(edit))
    matrix, row = method_row(evidence)
    assert row["gaps"] == [{"kind": "binding", "scope": carrier, "route": "r", "status": "missing",
                            "members": ["tall", TWIN]}]
    assert matrix["summary"]["gaps"] == {"binding": 1}
    assert matrix["summary"]["gaps_per_measured_scope"] == {"binding": 6, "compute": 1, "third_party": 1}


def test_a_chain_of_recordings_that_is_not_transitive_is_ambiguous_and_nothing_is_folded(evidence):
    add_twin(evidence, values=(1.0 + 1e-8, 2.0 + 1e-8))
    add_twin(evidence, identifier="tall-third", values=(1.0 + 2e-8, 2.0 + 2e-8))
    matrix, row = method_row(evidence)
    (ambiguous,) = row["scope_identity"]["ambiguous"]
    assert ambiguous["members"] == ["tall", TWIN, "tall-third"]
    assert [pair["status"] for pair in ambiguous["pairs"]] == ["same", "distinct", "same"]
    assert all("analysis_scope" not in scope for scope in row["scopes"])
    assert matrix["summary"]["scope_identity"]["ambiguous_groups"] == 1
    assert matrix["summary"]["analysis_scopes"] == 3
    assert matrix["summary"]["gaps"] == matrix["summary"]["gaps_per_measured_scope"] == {
        "binding": 10, "compute": 2, "third_party": 2}


def test_a_private_port_is_an_analytical_control_not_an_owed_third_party(evidence):
    sdk, native, composition, catalog = evidence
    scenario = composition["methods"][0]["scenarios"][0]
    scenario["libraries"] += [
        {"name": "iriv_numpy_port", "language": "Python", "version": "1.0.0", "status": "measured"},
        {"name": "scars_numpy_port", "language": "Python", "version": "1.0.0", "status": "measured"},
        {"name": "chun_keles_splsda", "language": "Python", "version": "1.0", "status": "measured"},
        {"name": "chun_keles_spls", "language": "Python", "version": "1.0", "status": "measured"},
        {"name": "sgpls_numpy_port", "language": "Python", "version": "in-tree", "status": "measured"},
        {"name": "stone-brooks-1990-py", "language": "Python", "version": "1.0", "status": "measured"},
    ]
    matrix = matrix_for((sdk, native, composition, catalog))
    obligations = matrix["methods"][METHOD]["obligations"]
    # Not an obligation and not a scope cell ...
    assert set(obligations["third_parties"]) == {"python:scikit-learn", "r:pls"}
    assert set(matrix["methods"][METHOD]["scopes"][0]["third_parties"]) == {"python:scikit-learn", "r:pls"}
    scopes = json.dumps(matrix["methods"][METHOD]["scopes"])
    assert "numpy_port" not in scopes and "chun_keles" not in scopes and matrix["release_ready"], gap_message(matrix)
    # ... but the control and its provenance stay in the matrix.
    assert obligations["private_ports"] == {
        port: {"description": PRIVATE_PORTS[port], "native_scopes": 1} for port in sorted(PRIVATE_PORTS)}
    assert matrix["summary"]["private_ports"] == dict.fromkeys(sorted(PRIVATE_PORTS), 1)
    # Another library of the same ecosystem is still an obligation.
    scenario["libraries"].append({"name": "auswahl", "language": "Python", "version": "0.9.0", "status": "measured"})
    assert "python:auswahl" in matrix_for((sdk, native, composition, catalog))["methods"][METHOD]["obligations"]["third_parties"]


def test_internal_numpy_prediction_controls_do_not_create_independent_package_obligations():
    row = {"name": "NumPy", "language": "Python", "version": "1.26.4", "status": "measured"}
    for method in ("models.multiblock.o2pls", "models.multiblock.rosa", "models.regularized.continuum_regression",
                   "models.specialized.tensor_pls"):
        assert _third_party(row, method) is None
    found = _third_party({**row, "symbol": "numpy.trapezoid"}, "preprocessing.scatter.area_normalization")
    assert found[0] == "python:numpy"


def test_pls_cox_calibration_control_is_distinct_from_a_numpy_package_reference():
    method = "models.heads.pls_cox"
    historical = {"name": "numpy", "language": "Python", "version": "1.26.4", "status": "measured",
                  "note": "Historical NumPy implementation for comparison on tie-free datasets."}
    external = {**historical, "note": None, "symbol": "numpy.linalg.svd"}
    composition = {"methods": [{"id": method, "scenarios": [
        {"id": "calibration", "libraries": [historical]},
        {"id": "external", "libraries": [external]},
    ]}]}
    result = native_obligations(composition, {}, {}, [])[method]
    assert result["private_ports"]["python:pls_cox_numpy_control"]["native_scopes"] == 1
    assert result["third_parties"]["python:numpy"]["native_scopes"] == 1


def test_every_private_port_is_defined_in_this_repository_and_is_no_installable_package():
    """Check each analytical control's implementation and non-installable publication ID."""
    import importlib.metadata
    import importlib.util

    from docs._extras.comparison_registry import _annotate_recorded_references

    registry = pytest.importorskip("benchmarks.parity_timing.registry")
    found = {}
    for spec in registry.METHODS:
        for _, factory in spec.extra_references:
            adapter = factory(**{**spec.cell_params, "n_components": 2, "max_rounds": 2, "fold": 3, "seed": 11}) \
                if spec.name in {"iriv_select", "scars_select"} else None
            if adapter is not None and f"python:{adapter.library_name}" in PRIVATE_PORTS:
                found[f"python:{adapter.library_name}"] = adapter
    # The sparse PLS-DA reference class of the registry (n_components, sparsity_lambda, n_classes).
    sparse = registry.SparsePlsDaPythonReference(2, 0.25, 3)
    found[f"python:{sparse.library_name}"] = sparse
    group_sparse = registry._GroupSparseNumpyReference(2)
    assert group_sparse.library_name == "numpy"
    group_sparse_operand = {"name": group_sparse.library_name, "status": "measured"}
    _annotate_recorded_references(
        {"ref_python_numpy": group_sparse_operand},
        [{"backend": "ref_python_numpy", "library": group_sparse.library_name, "note": group_sparse.notes}],
    )
    assert group_sparse_operand["analyticalControl"] is True
    found[f"python:{group_sparse_operand['name']}"] = group_sparse
    for adapter in (registry.SparseSimplsPythonReference(2, 0.25), registry.ContinuumPyReference(2, 0.35)):
        found[f"python:{adapter.library_name}"] = adapter
    assert set(found) == set(PRIVATE_PORTS)
    for port, adapter in found.items():
        name = port.partition(":")[2]
        assert type(adapter).__module__ == registry.__name__, port
        algorithm, version = {
            "chun_keles_splsda": (registry.SparseSimplsPythonReference, "1.0"),
            "chun_keles_spls": (registry.SparseSimplsPythonReference, "1.0"),
            "iriv_numpy_port": (registry._iriv_indices_numpy, "1.0.0"),
            "scars_numpy_port": (registry._scars_indices_numpy, "1.0.0"),
            "sgpls_numpy_port": (registry._group_sparse_pls_python, registry.np.__version__),
            "stone-brooks-1990-py": (registry.ContinuumPyReference, "1.0"),
        }[name]
        assert algorithm.__module__ == registry.__name__, port
        assert importlib.util.find_spec(name) is None, port
        with pytest.raises(importlib.metadata.PackageNotFoundError):
            importlib.metadata.version(name)
        assert (adapter.library_version, adapter.language) == (version, "python")


# --- one Method id, two C ABI operations: selection.interval ---------------------------------------------------------------

INTERVAL = "selection.interval"
GENERATOR_STEP = {"operator": "n4m.roles.IntervalGenerator", "params": {"interval_size": 7, "step": 0}, "id": "transform"}
OBSERVER_STEP = {"id": "observer", "operator": "qualification_capture_spectra", "params": {"output": "positional_features"}}
SELECTOR_STEP = {"id": "test", "kind": "selector", "method": INTERVAL, "registry_id": "interval_select",
                 "operator": "n4m.feature_selection.Selector(interval_select)", "operand": "binding",
                 "params": {"n_components": 2, "interval_width": 4, "interval_step": 2}}
SELECTION_OBSERVER = {"id": "observe", "kind": "selection_observer", "operator": "qualification_capture_selection"}


def interval_evidence(tmp_path, *, generator=None, generator_protocol=FEATURE_PROTOCOL, generator_role="binding",
                      generator_mode="in-n4a", generator_runtime=None, generator_library=False):
    """A selector scope and an interval-generator scope of one Method id, both owing the two stock R comparators."""
    sdk, native = tmp_path / "sdk", tmp_path / "native"
    native.mkdir()
    runtime = {**SDK, "native_library_sha256": PORTABLE_SHA, "build_profile": "dev-release"}
    pipeline = generator if generator is not None else [GENERATOR_STEP, OBSERVER_STEP]

    def archive(scope, name, role, steps, runtime_, **extra):
        write_archive(sdk / INTERVAL / scope / f"{name}.n4a", role, runtime_, pipeline=steps, method=INTERVAL, **extra)

    archive("gen", "python-binding", generator_role, pipeline, generator_runtime or runtime, mode=generator_mode)
    archive("gen", "python-reference", "reference",
            [{"id": "transform", "operator": "numpy.concatenate (ordered interval slices)"}, OBSERVER_STEP], dict(SDK))
    archive("sel", "python-binding", "binding", [SELECTOR_STEP, SELECTION_OBSERVER], runtime,
            language="python", recipe_extra={"profile": SELECTION_PROTOCOL})
    archive("sel", "python-reference", "reference", [{**SELECTOR_STEP, "operator": "_FixedWindowPlsReference",
                                                       "operand": "reference"}, SELECTION_OBSERVER], dict(SDK),
            language="python", recipe_extra={"profile": SELECTION_PROTOCOL})
    cases = [
        {"id": "gen", "kind": "spectra", "language": "Python", "comparison": {"status": "pass"},
         "native": f"{INTERVAL}/gen/python-binding.n4a", "reference": f"{INTERVAL}/gen/python-reference.n4a"},
        {"id": "sel", "kind": "selection", "language": "Python", "comparison": {"status": "pass"},
         "native": f"{INTERVAL}/sel/python-binding.n4a", "reference": f"{INTERVAL}/sel/python-reference.n4a"},
    ]
    scenarios = [
        {"id": "gen", "comparisonProtocol": generator_protocol, "status": "pass", "native": {"referenceCheck": "pass"},
         "reference": {"name": "NumPy", "symbol": "numpy.concatenate (ordered interval slices)", "language": "Python",
                       "version": "2.4.6"}, "libraries": [], "variants": []},
        {"id": "sel", "comparisonProtocol": SELECTION_PROTOCOL, "status": "pass", "native": {"referenceCheck": "pass"},
         "reference": {"name": "pls", "symbol": "_FixedWindowPlsReference", "language": "R", "version": "2.8-5"},
         "libraries": [], "variants": []},
    ]
    if generator_library:
        archive("gen", "r-mdatools", "third_party", [GENERATOR_STEP], dict(SDK))
        cases[0]["libraryArchives"] = [{"label": "mdatools", "path": f"{INTERVAL}/gen/r-mdatools.n4a"}]
        scenarios[0]["libraries"] = [{"name": "mdatools", "language": "R", "version": "0.15.0", "referenceCheck": "pass"}]
    (sdk / "index.json").write_text(json.dumps({INTERVAL: {"cases": cases, "scenarios": scenarios}}))
    (native / "native-variant-registry-diagnostics-v1.json").write_text(json.dumps({"builds": {"dev-release": PORTABLE_SHA}}))
    composition = {"methods": [{"id": INTERVAL, "scenarios": [{
        "id": "interval_select/registry/200x40/1234567890",
        "reference": {"name": "pls", "language": "R", "version": "2.8-5", "status": "measured"},
        "libraries": [{"name": "mdatools", "language": "R", "version": "0.15.0", "status": "measured"}],
    }]}]}
    catalog = {INTERVAL: {"validation": {"category": "reproducible_reference"}, "binding_checks": []}}
    return build_matrix(sdk, composition, native, catalog, "f" * 40)


def interval_scopes(matrix):
    return {scope["id"]: scope for scope in matrix["methods"][INTERVAL]["scopes"]}


def third_party_gaps(matrix):
    return sorted((gap["scope"], gap["route"], gap["status"]) for gap in matrix["methods"][INTERVAL]["gaps"]
                  if gap["kind"] == "third_party")


def test_a_proven_interval_generator_scope_does_not_owe_the_supervised_selection_comparators(tmp_path):
    matrix = interval_evidence(tmp_path)
    assert matrix["errors"] == []
    scopes = interval_scopes(matrix)
    generator = scopes["gen"]
    assert generator["method_operation"]["name"] == "interval_generator"
    proof = generator["method_operation"]["proof"]
    assert proof["step"] == {"id": "transform", "operator": "n4m.roles.IntervalGenerator"}
    assert proof["protocol"] == FEATURE_PROTOCOL and proof["archive"] == f"{INTERVAL}/gen/python-binding.n4a"
    assert proof["archive_sha256"] == generator["primary"]["sha256"]
    for party, callable_ in (("r:mdatools", "mdatools::ipls"), ("r:pls", "pls::simpls.fit")):
        cell = generator["third_parties"][party]
        # The raw cell is kept (no archive, nothing credited); only the obligation is lifted.
        assert (cell["status"], cell["archive"], cell["verdict"]) == ("missing_not_applicable", None, None)
        assert _cell_state(cell["status"]) == "not_required"
        assert cell["applicability"]["reason"] == "not_applicable"
        assert (cell["applicability"]["operation"], cell["applicability"]["comparator"]) == ("interval_generator", callable_)
        assert cell["applicability"]["supported_operations"] == ["interval_select"]
        assert cell["applicability"]["proof"] == proof
    # The selector scope of the same Method id keeps everything it owed: pls is its covered reference, mdatools stays missing.
    selector = scopes["sel"]
    assert selector["method_operation"]["name"] == "interval_select"
    assert selector["method_operation"]["proof"]["recipe_profile"] == SELECTION_PROTOCOL
    assert selector["third_parties"]["r:pls"]["status"] == "covered"
    assert selector["third_parties"]["r:mdatools"]["status"] == "missing"
    assert "applicability" not in selector["third_parties"]["r:mdatools"]
    assert third_party_gaps(matrix) == [("sel", "r:mdatools", "missing")]
    assert matrix["summary"]["method_operations"] == {INTERVAL: {"interval_generator": 1, "interval_select": 1}}
    # NumPy is the generator's own reference: covered but never declared natively, so it was never an obligation.
    assert matrix["summary"]["cells"]["third_party"] == {
        "covered": 1, "covered_not_declared": 1, "missing": 1, "missing_not_applicable": 2}


WRONG_OR_UNPROVEN = {
    "operator is a longer name": {"generator": [{**GENERATOR_STEP, "operator": "n4m.roles.IntervalGenerator2"}, OBSERVER_STEP]},
    "operator only contains the name": {
        "generator": [{**GENERATOR_STEP, "operator": "numpy ~ n4m.roles.IntervalGenerator"}, OBSERVER_STEP]},
    "step id is not the transform": {"generator": [{**GENERATOR_STEP, "id": "observer"}, OBSERVER_STEP]},
    "recipe holds no step": {"generator": []},
    "step is repeated": {"generator": [GENERATOR_STEP, GENERATOR_STEP]},
    "recipe holds both operations": {"generator": [GENERATOR_STEP, SELECTOR_STEP]},
    "protocol is the other operation's": {"generator_protocol": SELECTION_PROTOCOL},
    "protocol is absent": {"generator_protocol": None},
    "protocol is an exploratory variant": {"generator_protocol": FEATURE_PROTOCOL + "-exploratory"},
    "primary is the reference role": {"generator_role": "reference"},
    "primary is not a live run": {"generator_mode": "archive-only"},
    "primary records no SDK engine": {
        "generator_runtime": {"native_library_sha256": PORTABLE_SHA, "build_profile": "dev-release"}},
}


@pytest.mark.parametrize("variant", WRONG_OR_UNPROVEN)
def test_an_unproven_or_wrong_scope_keeps_the_comparators_required(tmp_path, variant):
    matrix = interval_evidence(tmp_path, **WRONG_OR_UNPROVEN[variant])
    scope = interval_scopes(matrix)["gen"]
    assert scope["method_operation"]["name"] is None and scope["method_operation"]["unproven"], variant
    for party in ("r:mdatools", "r:pls"):
        assert scope["third_parties"][party]["status"] == "missing" and "applicability" not in scope["third_parties"][party]
    assert third_party_gaps(matrix) == [("gen", "r:mdatools", "missing"), ("gen", "r:pls", "missing"),
                                        ("sel", "r:mdatools", "missing")]
    assert matrix["summary"]["method_operations"] == {INTERVAL: {"interval_select": 1, "unproven": 1}}


def test_a_scope_is_never_classified_by_its_name_or_path(tmp_path):
    """A scope id and archive path that say 'interval' and 'transform' prove nothing when the recipe does not."""
    matrix = interval_evidence(tmp_path, generator=[{"id": "interval7-step0", "operator": "interval_transform"}])
    scope = interval_scopes(matrix)["gen"]
    assert scope["method_operation"]["name"] is None
    assert third_party_gaps(matrix)[:2] == [("gen", "r:mdatools", "missing"), ("gen", "r:pls", "missing")]


def test_an_existing_archive_of_a_not_applicable_comparator_keeps_its_raw_result(tmp_path):
    matrix = interval_evidence(tmp_path, generator_library=True)
    cell = interval_scopes(matrix)["gen"]["third_parties"]["r:mdatools"]
    assert cell["status"] == "covered" and cell["archive"] == f"{INTERVAL}/gen/r-mdatools.n4a" and cell["verdict"] == "pass"
    assert cell["applicability"]["reason"] == "not_applicable"
    # r:pls has no archive: only that absent cell stops being owed.
    assert interval_scopes(matrix)["gen"]["third_parties"]["r:pls"]["status"] == "missing_not_applicable"
    assert third_party_gaps(matrix) == [("sel", "r:mdatools", "missing")]


def test_a_comparator_the_declaration_does_not_name_stays_required_on_every_operation():
    generator = proven_operation_stub("interval_generator")
    assert excused(INTERVAL, "r:mdatools", generator) and excused(INTERVAL, "r:pls", generator)
    assert excused(INTERVAL, "python:numpy", generator) is None
    assert excused(INTERVAL, "python:numpy", proven_operation_stub("interval_select"))["supported_operations"] == [
        "interval_generator",
    ]
    assert excused(INTERVAL, "r:somepackage", generator) is None
    assert excused("models.pls.pls_regression", "r:pls", generator) is None
    assert excused(INTERVAL, "r:pls", proven_operation_stub("interval_select")) is None
    assert excused(INTERVAL, "r:pls", {"name": None, "unproven": "x"}) is None
    assert excused(INTERVAL, "r:pls", None) is None


def proven_operation_stub(name):
    return {"name": name, "proof": {"archive": "a.n4a"}}


def test_a_method_with_a_single_operation_is_untouched(evidence):
    matrix = matrix_for(evidence)
    (scope,) = matrix["methods"][METHOD]["scopes"]
    assert "method_operation" not in scope and matrix["summary"]["method_operations"] == {}
    assert proven_operation(METHOD, "python-sdk-prediction-v1", scope["primary"], {"pipeline": []}) is None
    assert matrix["operation_boundaries"] == describe()


def test_the_matrix_publishes_the_two_operations_and_what_each_comparator_supports():
    boundary = describe()[INTERVAL]
    generator, selector = boundary["operations"]["interval_generator"], boundary["operations"]["interval_select"]
    assert generator["comparators"] == ["python:numpy"] and selector["comparators"] == ["r:mdatools", "r:pls"]
    assert generator["abi"] and selector["abi"] == ["n4m_feature_selection_interval_select"]
    assert not set(generator["abi"]) & set(selector["abi"])
    assert generator["protocol"] == FEATURE_PROTOCOL and selector["protocol"] == SELECTION_PROTOCOL
    assert generator["independent_reference"] == "numpy.concatenate (ordered interval slices)"
    assert {key: row["callable"] for key, row in boundary["comparators"].items()} == {
        "python:numpy": "numpy.concatenate", "r:mdatools": "mdatools::ipls", "r:pls": "pls::simpls.fit"}
    assert all(row["operations"] == ["interval_select"] and "interval_select only" in row["supports"]
               for key, row in boundary["comparators"].items() if key.startswith("r:"))
