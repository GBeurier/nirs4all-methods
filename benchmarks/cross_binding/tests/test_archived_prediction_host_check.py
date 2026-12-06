"""Language-specific identity of a host final fit of an archived Python SDK regression."""

from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from struct import pack

import pytest

from benchmarks.cross_binding.stage_spectral_sdk_preview import (
    _archived_prediction_host_check,
    verify_prediction_variants,
)

METHOD = "aom_pop.aom_pls"
REVISION, LIBRARY = "e1168a37" + "0" * 32, "1" * 64
PARAMETERS = {"n_components": 3}
RAW = {"x_train": "a" * 64, "y_train": "b" * 64, "x_eval": "c" * 64}
NATIVE = {"run": {"runtime": {"sdk": "nirs4all.run", "sdk_source_revision": "d5376646",
                              "methods_revision": REVISION, "methods_library_sha256": LIBRARY}}}
MAPPED = "/tmp/n4m-copy/libn4m.so"
SOURCE = "/opt/candidate/libn4m.so"


def host(language):
    """Return (record, run) as the host runner records them."""
    runtime = {"library_revision": REVISION, "native_library_sha256": LIBRARY, "fitted_state_replay_exact": True,
               "fit_input_raw_f64le_sha256": {}}
    recipe = {"language": language, "pipeline": [], "fit_inputs": {}}
    run = {"id": f"{language.lower()}-host"}
    if language == "R":
        recipe["pipeline"] = [{"id": "learner", "class": f"n4m:{METHOD}", "params": dict(PARAMETERS)}]
        runtime["engine"] = "nirs4all-r-sdk"
    elif language == "JavaScript":
        recipe["pipeline"] = [{"class": f"n4m:{METHOD}", "params": dict(PARAMETERS)}]
        runtime = {"engine": "core-wasm-sdk", "methods_revision": REVISION}
    elif language == "Rust":
        recipe["pipeline"] = [{"operator": f"n4m:{METHOD}", "params": dict(PARAMETERS)}]
        runtime.update({"methods_binding_linkage": "dynamic", "build_profile": "dev-release", "core_feature": "methods-dynamic",
                        "runtime_attestation": {"linkage": "dynamic", "library_sha256": LIBRARY, "source_library_path": SOURCE,
                                                "library_path": MAPPED},
                        "loaded_libn4m": {"before_first_call": [], "after_run": [MAPPED]}})
        run["id"] = "rust-core-dynamic-dev-release"
    elif language == "Octave":
        recipe["pipeline"] = [{"steps": [{"methodId": METHOD, "params": dict(PARAMETERS)}]}]
        runtime.update({"engine": "dag-ml-octave-role-pipeline", "input_transport": "binary64 little-endian",
                        "attested_input_sha256": {"x_train": RAW["x_train"], "y_train": RAW["y_train"]}})
    return {"recipe": recipe, "run": {"runtime": runtime}}, run


def check(language, record, run, *, named=None, fingerprints=None):
    return _archived_prediction_host_check(language, METHOD, NATIVE, record, run, dict(PARAMETERS), named or {},
                                           fingerprints or {}, RAW)


@pytest.mark.parametrize("language", ["R", "JavaScript", "Rust", "Octave"])
def test_a_host_final_fit_of_the_archived_operand_is_accepted(language):
    record, run = host(language)
    assert check(language, record, run)


@pytest.mark.parametrize("language", ["R", "Rust", "Octave"])
def test_another_build_of_the_library_is_refused(language):
    record, run = host(language)
    record["run"]["runtime"]["library_revision"] = "f" * 40
    assert not check(language, record, run)
    record, run = host(language)
    record["run"]["runtime"]["native_library_sha256"] = "9" * 64
    assert not check(language, record, run)


def test_the_wasm_module_is_its_own_build_of_the_revision_and_records_no_library_digest():
    record, run = host("JavaScript")
    assert "native_library_sha256" not in record["run"]["runtime"] and check("JavaScript", record, run)
    record["run"]["runtime"]["methods_revision"] = "f" * 40
    assert not check("JavaScript", record, run)


@pytest.mark.parametrize("language", ["R", "JavaScript", "Rust", "Octave"])
def test_another_parameter_set_is_refused(language):
    record, run = host(language)
    step = record["recipe"]["pipeline"][0]
    holder = step["steps"][0] if language == "Octave" else step
    holder["params"]["n_components"] = 4
    assert not check(language, record, run)


@pytest.mark.parametrize("language", ["JavaScript", "Octave"])
def test_source_named_fit_inputs_must_appear_in_the_host_recipe(language):
    record, run = host(language)
    assert not check(language, record, run, named={"blocks": [0, 1]})


def test_r_checks_named_fit_inputs_with_their_raw_fingerprints():
    named, fingerprints = {"blocks": [0, 1]}, {"blocks": "d" * 64}
    record, run = host("R")
    record["recipe"]["fit_inputs"] = dict(named)
    record["run"]["runtime"]["fit_input_raw_f64le_sha256"] = dict(fingerprints)
    assert check("R", record, run, named=named, fingerprints=fingerprints)
    record["run"]["runtime"]["fit_input_raw_f64le_sha256"] = {"blocks": "0" * 64}
    assert not check("R", record, run, named=named, fingerprints=fingerprints)
    record, run = host("Rust")
    record["recipe"]["fit_inputs"] = dict(named)
    assert not check("Rust", record, run, named=named, fingerprints=fingerprints)


def test_core_wasm_named_profile_requires_the_archived_fit_inputs_and_fingerprints():
    named, fingerprints = {"blocks": [2, 2]}, {"blocks": "d" * 64}
    record, run = host("JavaScript")
    record["recipe"].update(inputProfile="archived-python-sdk-named-fit-inputs-v1", fit_inputs=named)
    record["run"]["runtime"]["fit_input_raw_f64le_sha256"] = fingerprints
    assert check("JavaScript", record, run, named=named, fingerprints=fingerprints)
    assert not check("JavaScript", record, run, named={"blocks": [1, 3]}, fingerprints=fingerprints)
    assert not check("JavaScript", record, run, named=named, fingerprints={"blocks": "e" * 64})
    record["recipe"].pop("inputProfile")
    assert not check("JavaScript", record, run, named=named, fingerprints=fingerprints)


def test_rust_checks_named_integer_and_float_operands_separately():
    record, run = host("Rust")
    named = {"blocks": [2, 2], "X_target": "target_domain"}
    fingerprints = {"blocks": sha256(pack("<dd", 2, 2)).hexdigest(), "X_target": "d" * 64}
    record["recipe"]["fit_inputs"] = named
    runtime = record["run"]["runtime"]
    runtime["fit_input_raw_i64le_sha256"] = {"blocks": sha256(pack("<qq", 2, 2)).hexdigest()}
    runtime["fit_input_raw_f64le_sha256"] = {"X_target": fingerprints["X_target"]}
    assert check("Rust", record, run, named=named, fingerprints=fingerprints)
    runtime["fit_input_raw_i64le_sha256"]["blocks"] = fingerprints["blocks"]
    assert not check("Rust", record, run, named=named, fingerprints=fingerprints)


def test_octave_checks_block_sizes_using_its_owner_input_name():
    record, run = host("Octave")
    named = {"blocks": [2, 2]}
    fingerprints = {"blocks": "d" * 64}
    record["recipe"]["fit_inputs"] = {"block_sizes": [2, 2]}
    record["run"]["runtime"]["fit_input_raw_f64le_sha256"] = {"block_sizes": fingerprints["blocks"]}
    assert check("Octave", record, run, named=named, fingerprints=fingerprints)
    record["recipe"]["fit_inputs"] = {"block_sizes": [1, 3]}
    assert not check("Octave", record, run, named=named, fingerprints=fingerprints)


def test_a_rust_host_that_fitted_named_inputs_the_archive_does_not_have_is_refused():
    record, run = host("Rust")
    record["recipe"]["fit_inputs"] = {"blocks": [0, 1]}
    assert not check("Rust", record, run)
    record, run = host("Rust")
    record["run"]["runtime"]["fit_input_raw_f64le_sha256"] = {"blocks": "d" * 64}
    assert not check("Rust", record, run)


def test_a_host_that_did_not_replay_its_fitted_state_is_refused():
    for language in ("R", "Rust"):
        record, run = host(language)
        record["run"]["runtime"]["fitted_state_replay_exact"] = False
        assert not check(language, record, run)


@pytest.mark.parametrize("mutate", [
    lambda record, run: run.update(id="rust-core-linked-dev-release"),
    lambda record, run: record["run"]["runtime"].update(core_feature="methods-linked"),
    lambda record, run: record["run"]["runtime"]["runtime_attestation"].update(library_sha256="9" * 64),
    lambda record, run: record["run"]["runtime"]["loaded_libn4m"].update(before_first_call=[SOURCE]),
    lambda record, run: record["run"]["runtime"]["loaded_libn4m"].update(after_run=[SOURCE]),
    lambda record, run: record["run"]["runtime"].update(methods_binding_linkage="static"),
])
def test_a_rust_route_must_attest_its_own_linkage_and_single_mapped_image(mutate):
    record, run = host("Rust")
    mutate(record, run)
    assert not check("Rust", record, run)


def test_a_linked_rust_route_maps_the_requested_library_from_process_start():
    record, run = host("Rust")
    runtime = record["run"]["runtime"]
    runtime.update(methods_binding_linkage="linked", core_feature="methods-linked")
    runtime["runtime_attestation"].update(linkage="linked", library_path=SOURCE)
    runtime["loaded_libn4m"] = {"before_first_call": [SOURCE], "after_run": [SOURCE]}
    run["id"] = "rust-core-linked-dev-release"
    assert check("Rust", deepcopy(record), run)
    runtime["loaded_libn4m"]["before_first_call"] = []
    assert not check("Rust", record, run)


def test_octave_must_have_transported_the_exact_binary64_matrices():
    record, run = host("Octave")
    record["run"]["runtime"]["attested_input_sha256"]["y_train"] = "0" * 64
    assert not check("Octave", record, run)
    record, run = host("Octave")
    record["run"]["runtime"]["input_transport"] = "text"
    assert not check("Octave", record, run)


def test_an_unknown_language_is_refused():
    record, run = host("R")
    assert not check("Julia", record, run)


def host_variants():
    row = {"name": "Core WASM SDK", "implementationType": "binding", "bindingRoute": "js_wasm"}
    return row, {"label": "Core WASM SDK archive", "path": "m/s/core-wasm-sdk/core-wasm-sdk.n4a"}


def test_host_rows_alone_leave_the_cpu_build_check_to_the_build_archives():
    row, link = host_variants()
    primary = {"run": {"runtime": {}}}  # a staged SDK archive: no build stamp and no variant tolerance
    case = {"id": "s", "variantArchives": [link]}
    verify_prediction_variants(Path("/nonexistent"), Path("m/s"), primary, case, {"variants": [row]}, None, "node")


def test_a_build_row_still_needs_the_stamped_portable_primary_and_matching_archives():
    row, link = host_variants()
    build = {"name": "BLAS build", "implementationType": "build"}
    primary = {"run": {"runtime": {}}}
    case = {"id": "s", "variantArchives": [{"label": "BLAS", "path": "m/s/python-blas-on.n4a"}, link]}
    with pytest.raises(ValueError, match="does not match the requested build"):
        verify_prediction_variants(Path("/nonexistent"), Path("m/s"), primary, case, {"variants": [build, row]}, None, "node")
    with pytest.raises(ValueError):  # unpaired rows and links are never accepted
        verify_prediction_variants(Path("/nonexistent"), Path("m/s"), primary, {"id": "s", "variantArchives": [link]},
                                   {"variants": [build, row]}, None, "node")
