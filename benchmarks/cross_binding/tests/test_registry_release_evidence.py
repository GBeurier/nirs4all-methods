"""Reject unverified registry results while retaining their observed status."""

from __future__ import annotations

import json
from hashlib import sha256

import numpy as np
import pytest
import yaml

from benchmarks.cross_binding import cox_separation
from benchmarks.cross_binding import registry_variant_evidence as variants
from benchmarks.cross_binding import verify_release_evidence as gate
from benchmarks.cross_binding.qualify_mb_pls_r import valid_timing_summary
from benchmarks.cross_binding.qualify_predict import REFERENCE_VERSIONS, store_array
from benchmarks.cross_binding.qualify_predict import timing as prediction_timing
from benchmarks.cross_binding.registry_evidence import (
    attribute_catalog_ids,
    reference_diagnostics,
)
from benchmarks.cross_binding.registry_release_evidence import (
    NATIVE,
    check_cell,
    check_reference_inventory,
    synthetic_cells,
)
from benchmarks.cross_binding.replay_evidence import replay
from benchmarks.cross_binding.spectral_live_evidence import (
    BEADS,
    BEADS_PARAMS,
    BEADS_PROFILE,
    BEADS_TOLERANCE,
    BEADS_TOOLBOX_SHA256,
    BEADS_TOOLBOX_VERSION,
    beads_input,
    spectral_profile_id,
)
from benchmarks.cross_binding.synthetic_registry_campaign import (
    CASES,
    DEFAULT_SEED,
    PROFILE,
)
from benchmarks.parity_timing._comparator import reference_parity
from benchmarks.parity_timing.registry import MethodSpec, ReferenceAdapter

REVISION = "a" * 40
BINARY = "b" * 64
DONOR = "ref_python_scikit_learn"
CATALOG = "models.pls.pls_regression"
SEED = 1_234_567_890
PRIMARY = {
    "id": DONOR.removeprefix("ref_"), "role": "python", "language": "python",
    "library": "scikit-learn", "version": REFERENCE_VERSIONS["scikit-learn"],
    "tolerance": 1e-8,
}
PY_RUNTIME = {"language": "Python 3.11.14", "numpy": REFERENCE_VERSIONS["numpy"]}


def test_interval_selector_registry_results_use_the_selector_role(tmp_path):
    crosswalk = tmp_path / "crosswalk.json"
    declaration = {"evidence": {"registry_ids": ["interval_select"]}}
    methods = {"selection.interval": declaration, "selection.interval_select": declaration}
    crosswalk.write_text(json.dumps({"methods": methods}))
    rows = {"interval_select": {}}
    attribute_catalog_ids(rows, crosswalk)
    assert rows["interval_select"] == {
        "catalog_id": "selection.interval_select", "catalog_ids": ["selection.interval_select"],
    }

    crosswalk.write_text(json.dumps({"methods": {"selection.interval": declaration}}))
    attribute_catalog_ids(rows, crosswalk)
    assert rows["interval_select"]["catalog_id"] == "selection.interval"

def test_mb_pls_timing_summary_must_match_raw_samples():
    scope = "fit and held-out prediction"
    observed = prediction_timing([1.5, 1.0, 3.0, 5.0], scope)
    assert valid_timing_summary(observed, scope)
    for field, value in (("value", 999.0), ("statistic", "single"),
                         ("mad_ms", 0.0), ("warmup_ms", -1.0), ("unit", "s")):
        assert not valid_timing_summary({**observed, field: value}, scope)


def test_beads_release_distinguishes_native_failure_from_third_party_divergence(tmp_path):
    assert gate._live_spectral_receipts(tmp_path, [], REVISION, BINARY) == (
        [], ["Missing live spectral evidence"],
    )
    rtol, atol = BEADS_TOLERANCE
    rows = []
    for name, shape in (("gaussian", (8, 48)), ("laplace", (11, 63)), ("uniform", (15, 96))):
        x = store_array(tmp_path, beads_input(name))
        reference = store_array(tmp_path, np.zeros(shape))
        divergence = store_array(tmp_path, np.ones(shape))
        row = {
            "method": BEADS,
            "canonical_reference": "spectral_reference",
            "profile_id": BEADS_PROFILE,
            "scenario": {"id": f"live-spectral/{BEADS}/{name}/beads", "parameters": BEADS_PARAMS,
                         "inputs": {"X": x}},
            "operands": {
                "spectral_reference": {
                    "symbol": "BEADS toolbox.beads", "status": "measured", "output": reference,
                    "source_sha256": BEADS_TOOLBOX_SHA256,
                    "versions": {"Octave": "10.3.0", "BEADS toolbox": BEADS_TOOLBOX_VERSION},
                },
                "python_roles": {"status": "measured", "output": reference, "language": "Python",
                                 "library_revision": REVISION, "library_sha256": BINARY},
                "native_c_abi": {"status": "measured", "output": reference, "language": "C++",
                                 "library_revision": REVISION, "library_sha256": BINARY,
                                 "symbol": gate.native_probe_transform_symbol(BEADS, {"X": reference})},
                "pybaselines": {"status": "measured", "output": divergence,
                               "symbol": "pybaselines.Baseline.beads",
                               "versions": {"pybaselines": "1.2.1", "numpy": "2.5.5", "scipy": "1.18.1"}},
            },
            "status": "pass",
            "comparisons": [],
        }
        for left, right in (("native_c_abi", "spectral_reference"), ("pybaselines", "spectral_reference"),
                            ("python_roles", "native_c_abi")):
            edge = {"left": left, "right": right, "output": "output", "metric": "elementwise_allclose",
                    "status": "unmeasured", "rtol": 0 if right == "native_c_abi" else rtol,
                    "atol": 0 if right == "native_c_abi" else atol}
            observed = replay(tmp_path, row, edge)
            row["comparisons"].append({**edge, "status": observed["status"],
                                       "max_absolute_delta": observed["max_absolute_delta"]})
        rows.append(row)

    def verified():
        producer = gate.REPO / "benchmarks/cross_binding/spectral_live_evidence.py"
        payload = {"schema_version": 1, "release_sha": REVISION, "source_dirty": False,
                   "source_sha256": sha256(producer.read_bytes()).hexdigest(),
                   "native_probe_source_sha256": sha256(gate.NATIVE_PROBE_SOURCE.read_bytes()).hexdigest(),
                   "native_probe_sha256": "c" * 64,
                   "native_library_revision": REVISION, "native_library_sha256": BINARY, "cells": rows}
        (tmp_path / "live-spectral-v1.json").write_text(json.dumps(payload))
        return gate._live_spectral_receipts(tmp_path, rows, REVISION, BINARY)

    measured, issues = verified()
    assert len(measured) == 3 and not issues

    direct = rows[0]["operands"]["native_c_abi"]
    direct["language"] = "Python"
    measured, issues = verified()
    assert len(measured) == 2
    assert "Missing or incompatible native" in issues[0]
    direct["language"] = "C++"

    uniform = rows[-1]
    input_before = uniform["scenario"]["inputs"]["X"]
    perturbed = beads_input("uniform")
    perturbed[0, 0] = np.nextafter(perturbed[0, 0], np.inf)
    uniform["scenario"]["inputs"]["X"] = store_array(tmp_path, perturbed)
    measured, issues = verified()
    assert len(measured) == 2
    assert "BEADS input differs from the canonical fixture" in issues[0]
    uniform["scenario"]["inputs"]["X"] = input_before

    uniform["operands"]["python_roles"]["output"] = uniform["operands"]["pybaselines"]["output"]
    uniform["operands"]["native_c_abi"]["output"] = uniform["operands"]["pybaselines"]["output"]
    uniform["comparisons"][0].update(status="divergence", max_absolute_delta=1.0)
    uniform["status"] = "fail"
    measured, issues = verified()
    assert len(measured) == 3
    assert issues == [f"{uniform['scenario']['id']}: native_c_abi exceeds the tolerance against spectral_reference"]

    truncated = store_array(tmp_path, np.zeros((1, 96)))
    for operand in uniform["operands"].values():
        operand["output"] = truncated
    measured, issues = verified()
    assert len(measured) == 2
    assert "complete spectral outputs for the evaluation rows" in issues[0]

    uniform["method"] = "preprocessing.baselines.detrend"
    uniform["profile_id"] = "live_spectral_v1/preprocessing.baselines.detrend"
    measured, issues = verified()
    assert len(measured) == 2
    assert "scenario ID does not match the declared method" in issues[0]


def test_historical_absorbance_receipt_keeps_its_distinct_identity():
    method = "preprocessing.signal_conversion.to_absorbance"
    declaration = yaml.safe_load(
        (gate.REPO / "catalog" / "methods" / f"{method}.yaml").read_text()
    )
    assert (spectral_profile_id(method), "fit_transform") not in {
        (profile["id"], profile["operation"])
        for profile in declaration["parity"]["profiles"]
    }


@pytest.mark.parametrize(
    "method",
    ["preprocessing.signal_conversion.kubelka_munk", gate.ABSORBANCE],
)
def test_spectral_release_replays_the_raw_third_party_observation(tmp_path, method):
    signal = np.array([[0.05, 0.80]])
    epsilon = 0.15
    floored = np.maximum(signal, epsilon)
    if method == gate.ABSORBANCE:
        variant = "fraction"
        parameters = {"is_percent": False, "epsilon": epsilon}
        canonical_symbol = gate.ASTROPY_FLOORED_ABSORBANCE
        raw_key, raw_symbol = "astropy_raw_dex", gate.ASTROPY_RAW_ABSORBANCE
        reference = {"language": "Python", "versions": {"astropy": "8.0.3"}}
        canonical_values, raw_values = -np.log10(floored), -np.log10(signal)
    else:
        variant = "fraction-epsilon-clip"
        parameters = {"epsilon": epsilon}
        canonical_symbol = "mdatools::prep.ref2km"
        raw_key = "mdatools_raw_default"
        raw_symbol = "mdatools::prep.ref2km (raw default, no epsilon clip)"
        reference = {"language": "R", "versions": {"R": "4.3.3", "mdatools": "0.15.0"}}
        canonical_values = (1 - floored) ** 2 / (2 * floored)
        raw_values = (1 - signal) ** 2 / (2 * signal)

    case = f"live-spectral/{method}/gaussian/{variant}"
    inputs = {"X": store_array(tmp_path, signal)}
    canonical = store_array(tmp_path, canonical_values)
    raw = store_array(tmp_path, raw_values)
    library = {"library_revision": REVISION, "library_sha256": BINARY,
               "status": "measured", "output": canonical}
    reference["status"] = "measured"
    row = {
        "method": method, "canonical_reference": "spectral_reference",
        "profile_id": spectral_profile_id(method), "status": "pass",
        "scenario": {"id": case, "parameters": parameters, "inputs": inputs},
        "operands": {
            "native_c_abi": {**library, "language": "C++",
                             "symbol": gate.native_probe_transform_symbol(method, inputs)},
            "python_roles": {**library, "language": "Python"},
            "spectral_reference": {**reference, "symbol": canonical_symbol, "output": canonical},
            raw_key: {**reference, "output": raw, "symbol": raw_symbol},
        },
        "comparisons": [],
    }
    for left, right in (("native_c_abi", "spectral_reference"), ("python_roles", "native_c_abi"),
                        (raw_key, "spectral_reference")):
        edge = {"left": left, "right": right, "output": "output", "metric": "elementwise_allclose",
                "status": "unmeasured", "rtol": 0, "atol": 0}
        observed = replay(tmp_path, row, edge)
        row["comparisons"].append({**edge, "status": observed["status"],
                                   "max_absolute_delta": observed["max_absolute_delta"]})
    producer = gate.REPO / "benchmarks/cross_binding/spectral_live_evidence.py"
    receipt = {"schema_version": 1, "release_sha": REVISION, "source_dirty": False,
               "source_sha256": sha256(producer.read_bytes()).hexdigest(),
               "native_probe_source_sha256": sha256(gate.NATIVE_PROBE_SOURCE.read_bytes()).hexdigest(),
               "native_probe_sha256": "c" * 64, "native_library_revision": REVISION,
               "native_library_sha256": BINARY, "cells": [row]}
    path = tmp_path / "live-spectral-v1.json"
    path.write_text(json.dumps(receipt))
    assert gate._live_spectral_receipts(
        tmp_path, [row], REVISION, BINARY, require_beads=False,
    ) == ([case], [])
    assert row["comparisons"][-1]["status"] == "divergence"

    row["operands"][raw_key]["versions"] = {}
    path.write_text(json.dumps(receipt))
    assert any("Invalid versioned" in issue
               for issue in gate._live_spectral_receipts(tmp_path, [row], REVISION, BINARY)[1])

    row["operands"][raw_key]["versions"] = reference["versions"]
    row["comparisons"].pop()
    path.write_text(json.dumps(receipt))
    assert any("Missing or duplicate spectral output comparisons" in issue
               for issue in gate._live_spectral_receipts(tmp_path, [row], REVISION, BINARY)[1])


def test_reference_inventory_keeps_unavailable_roles_and_measures_secondary_directly(tmp_path):
    class Donor(ReferenceAdapter):
        library_name = "Example selection"
        language = "python"

    native = np.array([[1, 0, 1]])
    donor = np.array([[1, 1, 0]])
    paths = [tmp_path / f"{name}.npy" for name in ("native", "donor")]
    for path, output in zip(paths, (native, donor), strict=True):
        np.save(path, output)
    method = MethodSpec(
        name="selector", description="", pls4all_fn=lambda: None, cell_params={},
        python_reference=lambda **_: None,
        extra_references=(("secondary", lambda **_: Donor()),), prediction_key="mask",
    )
    cell = {"operands": {
        NATIVE: {"output": {"absolute_path": paths[0]}},
        "ref_python_example_selection": {
            "status": "measured", "output": {"absolute_path": paths[1]},
        },
    }}
    primary, secondary = reference_diagnostics(method, cell, {})
    assert primary == {"role": "python", "status": "unavailable"}
    assert secondary["status"] == "measured"
    assert secondary["difference"] == {"metric": "jaccard_overlap", "value": 1 / 3}


@pytest.fixture
def registry_row(tmp_path):
    rng = np.random.default_rng(SEED)
    x = rng.standard_normal((200, 50))
    y = 2.0 * x[:, 2] - x[:, 5] + 0.5 * x[:, 8] + 0.05 * rng.standard_normal(200)
    predictions = x[:, :1] - x[:, 1:2]
    reference = predictions + 1e-10
    tolerance = 1e-8
    return {
        "method": "pls",
        "catalog_id": CATALOG,
        "operation": "predictions",
        "status": "pass",
        "canonical_reference": DONOR,
        "scenario": {
            "id": f"pls/registry/200x50/{SEED}",
            "rows": 200,
            "features": 50,
            "seed": SEED,
            "generator": "registry normal float64 v1, PCG64",
            "fit_scope": "same rows for fit and reported output",
            "parameters": {"n_samples": 200, "n_features": 50, "n_components": 4},
            "inputs": {
                "X": store_array(tmp_path, x),
                "Y": store_array(tmp_path, y[:, None]),
            },
        },
        "operands": {
            NATIVE: {
                "status": "measured",
                "kind": "pls4all_binding",
                "backend": NATIVE,
                "versions": {
                    "registry_cell": True,
                    "registry_method": "pls",
                    "native_revision": REVISION,
                    "native_library_sha256": BINARY,
                },
                "output": store_array(tmp_path, predictions),
            },
            DONOR: {
                "status": "measured",
                "kind": "external",
                "backend": DONOR,
                "language": "Python",
                "versions": {
                    "registry_cell": True,
                    "reference_id": DONOR.removeprefix("ref_"),
                    "reference_library": "scikit-learn",
                    "reference_version": REFERENCE_VERSIONS["scikit-learn"],
                    **PY_RUNTIME,
                },
                "output": store_array(tmp_path, reference),
            },
        },
        "comparisons": [
            {
                "left": NATIVE,
                "right": DONOR,
                "status": "pass",
                "metric": "rmse_rel",
                "direction": "lower_is_better",
                "tolerance": tolerance,
                "value": reference_parity(predictions, reference, tolerance).rmse_rel,
            }
        ],
    }


def test_release_requires_all_reference_roles_and_replays_each_delta(tmp_path, registry_row):
    primary = PRIMARY
    secondary = {"id": "python_other", "role": "second", "language": "python",
                 "library": "other"}
    row = registry_row
    row["reference_diagnostics"] = [{"role": "python", "backend": DONOR, "status": "measured",
                                     "library": primary["library"], "difference": {"metric": "rmse_rel",
                                     "value": row["comparisons"][0]["value"]}}]
    declared = {"primary": primary, "secondary": secondary}
    with pytest.raises(ValueError, match="missing or unexpected declared reference roles"):
        check_reference_inventory(tmp_path, row, declared)
    row["reference_diagnostics"].append({"role": "second", "backend": "ref_python_other",
                                         "status": "unattempted", "library": "other"})
    with pytest.raises(ValueError, match="second.*no measured, versioned output"):
        check_reference_inventory(tmp_path, row, declared)
    row["reference_diagnostics"].pop()
    check_reference_inventory(tmp_path, row, {"primary": primary})
    row["reference_diagnostics"][0]["difference"]["value"] *= 2
    with pytest.raises(ValueError, match="comparison does not replay"):
        check_reference_inventory(tmp_path, row, {"primary": primary})


def _diagnostic_operand(tmp_path, row, library, role, package_version, values, runtime):
    identifier = "r_" + library.lower().replace("+", "_")
    backend = f"ref_{identifier}"
    row["operands"][backend] = {
        "backend": backend, "kind": "external", "status": "measured", "language": "R",
        "output": store_array(tmp_path, values),
        "versions": {"registry_cell": True, "reference_id": identifier, "reference_library": library,
                     "reference_version": package_version, "language": runtime},
    }
    declaration = {"role": role, "id": identifier, "language": "R", "library": library,
                   "version": package_version, "tolerance": 1e-8}
    entry = {"role": role, "backend": backend, "library": library, "status": "measured"}
    return declaration, entry


@pytest.mark.parametrize("corrupted", ["package", "runtime", "missing_runtime"])
def test_secondary_inventory_rejects_spoofed_package_or_runtime(tmp_path, registry_row, corrupted):
    row = registry_row
    rng = np.random.default_rng(SEED)
    values = rng.standard_normal((200, 50))
    native = values[:, :1] - values[:, 1:2]
    donor, item = _diagnostic_operand(tmp_path, row, "mixOmics", "mixomics", "6.26.0",
                                      native, "R 4.3.3")
    item["difference"] = {"metric": "rmse_rel", "value": 0.0}
    row["reference_diagnostics"] = [item]
    check_reference_inventory(tmp_path, row, {"second": donor})
    versions = row["operands"][item["backend"]]["versions"]
    if corrupted == "package":
        versions["reference_version"] = "99.99.99"
    elif corrupted == "runtime":
        versions["language"] = "R 4.3.4"
    else:
        versions.pop("language")
    with pytest.raises(ValueError, match="mixOmics.*(locked version|runtime)"):
        check_reference_inventory(tmp_path, row, {"second": donor})


def test_legacy_r_driver_rejects_conflicting_generic_version(tmp_path, registry_row):
    row = registry_row
    rng = np.random.default_rng(SEED)
    values = rng.standard_normal((200, 50))
    native = values[:, :1] - values[:, 1:2]
    donor, item = _diagnostic_operand(tmp_path, row, "mixOmics", "mixomics", "6.26.0",
                                      native, "R 4.3.3")
    row["operands"][item["backend"]]["versions"] = {
        "registry_cell": True, "language": "R 4.3.3", "mixOmics": "6.26.0",
    }
    item["difference"] = {"metric": "rmse_rel", "value": 0.0}
    row["reference_diagnostics"] = [item]
    check_reference_inventory(tmp_path, row, {"second": donor})
    row["operands"][item["backend"]]["versions"]["reference_version"] = "99.99.99"
    with pytest.raises(ValueError, match="mixOmics.*expected locked version"):
        check_reference_inventory(tmp_path, row, {"second": donor})


def test_secondary_exact_role_applies_its_own_bound(tmp_path, registry_row):
    row = registry_row
    rng = np.random.default_rng(SEED)
    values = rng.standard_normal((200, 50))
    native = values[:, :1] - values[:, 1:2]
    external = native + 0.02
    donor, item = _diagnostic_operand(tmp_path, row, "pls+survival", "secondary",
                                      "2.8-5+3.8-3", external, "R 4.3.3")
    donor["version"] = "2.8.5+3.8.3"
    item["difference"] = {"metric": "rmse_rel",
                          "value": reference_parity(native, external, donor["tolerance"]).rmse_rel}
    row["reference_diagnostics"] = [item]
    with pytest.raises(ValueError, match="secondary.*outside its registered tolerance"):
        check_reference_inventory(tmp_path, row, {"second": donor})
    donor["comparison"] = "diagnostic"
    check_reference_inventory(tmp_path, row, {"second": donor})


def test_secondary_mask_requires_exact_overlap(tmp_path, registry_row):
    row = registry_row
    row["method"] = "uve_select"
    row["operands"][NATIVE]["output"] = store_array(tmp_path, np.array([[0, 1, 0]]))
    donor, item = _diagnostic_operand(tmp_path, row, "plsVarSel", "secondary",
                                      "0.10.0", np.array([[0, 1, 1]]), "R 4.3.3")
    item["difference"] = {"metric": "jaccard_overlap", "value": 0.5}
    row["reference_diagnostics"] = [item]
    with pytest.raises(ValueError, match="outside its registered tolerance"):
        check_reference_inventory(tmp_path, row, {"second": donor})
    donor["comparison"] = "diagnostic"
    check_reference_inventory(tmp_path, row, {"second": donor})


@pytest.mark.parametrize(
    "corruption",
    [
        "revision",
        "binary",
        "no_native",
        "no_edge",
        "reference",
        "mismatched_input",
        "loose_tolerance",
        "wrong_delta",
        "wrong_output",
    ],
)
def test_registry_pass_requires_replayable_operands_and_release_library(
    tmp_path, registry_row, corruption
):
    metadata = {f"ref.{DONOR.removeprefix('ref_')}": PRIMARY}
    assert check_cell(tmp_path, registry_row, metadata, REVISION, BINARY, None)
    native = registry_row["operands"][NATIVE]
    edge = registry_row["comparisons"][0]
    if corruption == "revision":
        native["versions"]["native_revision"] = "c" * 40
    elif corruption == "binary":
        native["versions"]["native_library_sha256"] = "d" * 64
    elif corruption == "no_native":
        del registry_row["operands"][NATIVE]
        registry_row["comparisons"].clear()
    elif corruption == "no_edge":
        registry_row["comparisons"].clear()
    elif corruption == "reference":
        registry_row["operands"][DONOR]["versions"]["reference_library"] = "nirs4all"
    elif corruption == "mismatched_input":
        registry_row["scenario"]["inputs"]["X"] = store_array(
            tmp_path, np.zeros((200, 50))
        )
    elif corruption == "loose_tolerance":
        edge["tolerance"] = 1.0
    elif corruption == "wrong_delta":
        edge["value"] = 0.0
    else:
        native["output"] = store_array(tmp_path, np.ones((200, 1)))
    with pytest.raises(ValueError):
        check_cell(tmp_path, registry_row, metadata, REVISION, BINARY, None)


def test_cpu_build_evidence_requires_same_inputs_and_actual_build_provenance(tmp_path, registry_row,
                                                                      monkeypatch):
    monkeypatch.setattr(variants, "method_names", lambda: ["pls"])
    binaries = {build: str(i + 1) * 64 for i, build in enumerate(variants.CAPABILITIES)}
    native = registry_row["operands"][NATIVE]
    native.update(build_slot="dev-release", requested_threads=1)
    native["versions"].update(native_library_sha256=binaries["dev-release"],
                              build="n4m-build-capabilities-v1;blas=0;openmp=0;cuda=0")
    path = tmp_path / "registry-evidence-v1.json"
    path.write_text(json.dumps({"profile": "registry-fit-output-diagnostic",
                                "source_dirty": False, "release_sha": REVISION,
                                "cells": [registry_row]}))
    scenario = registry_row["scenario"]
    arrays = [np.load(tmp_path / scenario["inputs"][key]["path"]) for key in ("X", "Y")]
    data = np.column_stack(arrays)
    inputs = tmp_path / f"data_200x50_seed{SEED}.csv"
    np.savetxt(inputs, data, header="data", comments="", delimiter=",")
    rows = []
    for build, (blas, openmp) in variants.CAPABILITIES.items():
        version = {**native["versions"], "native_library_sha256": binaries[build],
                   "build": f"n4m-build-capabilities-v1;blas={blas};openmp={openmp};cuda=0"}
        rows.append({"algorithm": "pls", "backend": NATIVE, "language": "Python",
                     "kind": "pls4all_binding", "tier": "canonical", "libp4a_build": build,
                     "n": 200, "p": 50, "prediction_seed": SEED, "threads": 1,
                     "ok": True, "versions": version,
                     "predictions_path": tmp_path / native["output"]["path"]})
    report = variants.export(rows, path, tmp_path, tmp_path, binaries, {1})
    assert report["status"] == "pass"
    assert len(report["cells"][0]["same_input_native_build_parity"]) == 3
    assert len(report["cells"][0]["canonical_reference_comparisons"]) == 4
    artifact = tmp_path / variants.ARTIFACT
    artifact.write_text(json.dumps(report))
    assert variants.verify(artifact, path, REVISION, binaries, (1,)) == []
    report["cells"][0]["same_input_native_build_parity"][0]["value"] += 1e-10
    artifact.write_text(json.dumps(report))
    assert variants.verify(artifact, path, REVISION, binaries, (1,)) == [
        "pls: same-input native build comparisons are incomplete or fail replay"
    ]
    rows[-1]["versions"]["native_library_sha256"] = binaries["dev-release"]
    report = variants.export(rows, path, tmp_path, tmp_path, binaries, {1})
    assert report["status"] == "fail"
    assert report["cells"][0]["operands"]["blas-omp@1"]["status"] == "provenance_error"
    data[0, 0] += 1
    np.savetxt(inputs, data, header="data", comments="", delimiter=",")
    variants.read_data.cache_clear()
    with pytest.raises(ValueError, match="variant X differs"):
        variants.export(rows, path, tmp_path, tmp_path, binaries, {1})


def test_cox_refusal_cannot_waive_an_unrelated_registry_comparison(tmp_path, registry_row):
    registry_row["status"] = "expected_refusal"
    native = registry_row["operands"][NATIVE]
    native["status"] = "domain_refusal"
    native["reason"] = cox_separation.MESSAGE
    native["versions"]["native_status"] = cox_separation.STATUS
    native["output"] = None

    with pytest.raises(ValueError, match="unexpected registry domain refusal"):
        check_cell(tmp_path, registry_row, {}, REVISION, BINARY, None)


def test_registry_audit_keeps_unverified_pass_visible_without_qualifying(
    tmp_path, registry_row, monkeypatch
):
    predictor = "predict-evidence-v1.json"
    monkeypatch.setattr(gate, "FILES", (predictor, gate.REGISTRY_ARTIFACT))
    monkeypatch.setattr(gate, "method_names", lambda: ["pls"])
    release = next(scenario for scenario in gate.SCENARIOS if not scenario.refusal)
    monkeypatch.setattr(gate, "SCENARIOS", (release,))
    # Prediction operands have their own integration suite. Isolate the registry join.
    monkeypatch.setattr(gate, "_predict_issues", lambda *_: [])
    monkeypatch.setattr(gate, "check_reference_inventory", lambda *_: None)
    monkeypatch.setattr(gate, "verify_binding_roles", lambda *_, **__: {
        "cells": [], "routes": {}, "dedicated_catalog_routes": [],
    })
    monkeypatch.setattr(gate, "verify_dedicated_bindings", lambda *_, **__: {"cells": [], "scientific_profiles": {}})
    monkeypatch.setattr(gate, "verify_registry_variants", lambda *_, **__: [])
    (tmp_path / gate.BINDING_ARTIFACT).write_text("{}", encoding="utf-8")
    (tmp_path / "dedicated").mkdir()
    (tmp_path / "dedicated" / gate.DEDICATED_ARTIFACT).write_text("{}", encoding="utf-8")
    (tmp_path / gate.REGISTRY_VARIANTS).write_text("{}", encoding="utf-8")
    documents = {"schema_version": 1, "release_sha": REVISION, "source_dirty": False}
    prediction = {
        **documents,
        "profile": "release",
        "reference_environment": REFERENCE_VERSIONS,
        "cells": [
            {
                "status": "pass",
                "scenario": {"id": release.id},
                "operands": {
                    "native_c_abi": {"native_library_sha256": BINARY},
                },
            }
        ],
    }
    (tmp_path / predictor).write_text(json.dumps(prediction), encoding="utf-8")
    registry = tmp_path / gate.REGISTRY_ARTIFACT
    registry_receipt = {
        **documents,
        "profile": "registry-fit-output-diagnostic",
        "cells": [registry_row],
    }
    registry.write_text(json.dumps(registry_receipt), encoding="utf-8")
    crosswalk = {"methods": {CATALOG: {"evidence": {"registry_ids": ["pls"]}}}}
    coverage = gate.audit(tmp_path, crosswalk, REVISION)
    assert not coverage["errors"]
    assert coverage["qualified_methods"] == [CATALOG]

    registry_row["operands"][NATIVE]["versions"]["native_revision"] = "c" * 40
    registry.write_text(json.dumps(registry_receipt), encoding="utf-8")
    coverage = gate.audit(tmp_path, crosswalk, REVISION)
    assert coverage["errors"]
    assert coverage["qualified_methods"] == []
    assert coverage["observations"][gate.REGISTRY_ARTIFACT] == {"pass": 1}


def test_donor_error_is_permitted_only_without_a_required_comparable_reference(
    tmp_path, registry_row
):
    registry_row["status"] = "oracle_error"
    del registry_row["operands"][DONOR]
    with pytest.raises(
        ValueError, match="required reference comparison did not execute"
    ):
        check_cell(
            tmp_path, registry_row, {}, REVISION, BINARY, "reproducible_reference"
        )
    for category in ("original", "nonreplayable_reference"):
        assert not check_cell(tmp_path, registry_row, {}, REVISION, BINARY, category)
    del registry_row["operands"][NATIVE]
    with pytest.raises(ValueError, match="native result lacks"):
        check_cell(tmp_path, registry_row, {}, REVISION, BINARY, "original")


def test_synthetic_grid_checks_unique_complete_factorial_receipts(monkeypatch):
    monkeypatch.setattr(
        "benchmarks.cross_binding.registry_release_evidence.method_names",
        lambda: ["pls"],
    )
    receipt = {
        "schema_version": 1,
        "release_sha": REVISION,
        "source_dirty": False,
        "profile": PROFILE,
        "status": "complete",
        "planned_cases": [case.name for case in CASES],
    }
    receipt["cells"] = [
        {
            "method": "pls",
            "scenario": {
                "id": f"pls/synthetic-registry/{case.name}-seed{DEFAULT_SEED}-v1",
            },
        }
        for case in CASES
    ]
    expected, errors = synthetic_cells(receipt, REVISION)
    assert len(expected) == len(CASES)
    assert errors == []
    receipt["cells"][-1] = receipt["cells"][0]
    _, errors = synthetic_cells(receipt, REVISION)
    assert errors == [
        "synthetic grid has 1 missing, 0 unexpected and 1 duplicate cells"
    ]
