# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Stage DAG REFIT-only procedure archives alongside their exact Methods SDK input archives.

The original bytes and the producer's route receipt remain distinct. Core and DAG validate the
results-only archive. Matched input identities make the results inspectable under the corresponding
SDK case without substituting a procedure result for that case's scientific comparison.
"""

import argparse
import hashlib
import json
import math
import shutil
import struct
import subprocess
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from benchmarks.cross_binding import procedure_chart_attestation as attestation
from benchmarks.cross_binding.diagnostic_procedure_routes import (
    BY_BINDING,
    ENGINE,
    EXECUTION_API,
    PAIRED_PROFILE,
    RUST_LINKAGE,
)
from benchmarks.cross_binding.pipeline_qualification import (
    METHODS_WIRE,
    collect,
    path_key,
    read_archives,
    write_json,
)
from benchmarks.cross_binding.run_diagnostic_procedure_hosts import (
    field_from_output,
    native_values,
    wire_equal,
)
from benchmarks.cross_binding.run_r_diagnostic_cohort import comparison
from benchmarks.cross_binding.sdk_diagnostic_supplements import (
    AOM_FITTED_FIELDS,
    AOM_SCORES,
    SWEEP,
    aom_score_fields,
)

CONTROLLERS = {
    "octave": "controller:methods.octave.diagnostic-chart",
    "r": "controller:methods.r.diagnostic-chart",
    "js_wasm": "controller:methods.wasm.diagnostic-chart",
    **dict.fromkeys(RUST_LINKAGE, "controller:methods.rust.diagnostic-chart"),
}
REGRESSION_METRIC_NAMES = {
    "residual_sd": "sep",
    "r_squared": "r2",
    "relative_rmse": "nrmse",
}
PAIRED_PARAMETER_FIELDS = {
    "diagnostics.adjusted_rand_index": {"labels": "labels_a", "groups": "labels_b"},
    "diagnostics.cluster_jaccard_matrix": {"labels": "labels_a", "groups": "labels_b"},
    "diagnostics.energy_distance": {"groups": "codes"},
    "diagnostics.factor_association_exact": {"labels": "groups"},
    "diagnostics.group_means": {"groups": "codes"},
    "diagnostics.permanova": {"labels": "codes", "groups": "strata"},
    "diagnostics.permdisp": {"groups": "codes"},
    "diagnostics.variance_components": {"groups": "groups"},
    "utilities.sweep": {"fold_ids": "fold_ids"},
}
PAIRED_INTEGER_ROLES = {"groups", "labels", "fold_ids"}


def regression_metric_projection(fields, outputs):
    """Verify the archived SDK field names against the declared Methods metric outputs."""
    projection = {name: {"status": "bit_equal", "native_output": REGRESSION_METRIC_NAMES.get(name, name)}
                  for name in fields}
    expected = {"fields": fields}
    actual, _ = project_output(expected, {"outputs": outputs}, projection, "diagnostics.regression_metrics")
    if not wire_equal(actual, expected):
        mismatches = [name for name, value in actual["fields"].items() if not wire_equal(value, fields[name])]
        raise ValueError(f"Regression metric fields differ from the binding archive: {', '.join(mismatches)}")
    return projection


def open_results(paths, core_sdk, node, dag_sdk):
    """Use Core's results-only reader and DAG's own procedure-record validator."""
    script = """
        import { createHash } from 'node:crypto';
        import { readFile } from 'node:fs/promises';
        import { join } from 'node:path';
        import { pathToFileURL } from 'node:url';
        const [core, dag, ...paths] = process.argv.slice(1);
        const load = path => import(pathToFileURL(path));
        const [sdk, dagMl, procedureResults] = await Promise.all([
          load(core), load(join(dag, 'dag_ml_wasm.js')), load(join(dag, 'procedure_results.mjs')),
        ]);
        if (typeof dagMl.default === 'function') {
          await dagMl.default({ module_or_path: await readFile(join(dag, 'dag_ml_wasm_bg.wasm')) });
        }
        for (const path of paths) {
          const bytes = await readFile(path);
          let opened;
          try {
            opened = await sdk.openProcedureChartResults(bytes, { dagMl, procedureResults });
          } catch (error) {
            throw new Error(`${path}: ${error.message}`);
          }
          const sha256 = createHash('sha256').update(bytes).digest('hex');
          const { inputs, recordJson, controllerManifestsJson, trainingSampleIdsJson } = opened;
          console.log(JSON.stringify({ sha256, inputs, recordJson, controllerManifestsJson, trainingSampleIdsJson }));
        }
    """
    response = subprocess.run(
        [node, "--input-type=module", "-e", script, str(core_sdk.resolve()), str(dag_sdk.resolve()), *map(str, paths)],
        capture_output=True, text=True, check=False,
    )
    if response.returncode:
        raise ValueError(response.stderr.strip() or "Core could not open the DAG procedure results")
    return [json.loads(row) for row in response.stdout.splitlines()]


def archive_manifest(path, expected_sha):
    """Read inventory metadata from the same bytes the Core owner verified."""
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected_sha:
        raise ValueError(f"{path}: archive differs from the verified bytes")
    with ZipFile(BytesIO(data)) as archive:
        return json.loads(archive.read("manifest.json"))


def raw_input_identities(path, source, record=None):
    """Reuse the two raw owner identities in a Core-verified Methods primary."""
    manifest = archive_manifest(path, source["sha256"])
    artifacts = {artifact["id"]: artifact["identity"] for artifact in manifest["artifacts"]}
    identities = [{"id": name, "identity": artifacts[name]} for name in ("dataset", "recipe")]
    if record is not None:
        result, = record["procedure_results"]
        identities.extend(paired_input_identities(record, result, source, record["training_sample_ids"]))
    return sorted(identities, key=lambda input_: input_["id"])


def archive_inputs(path, source):
    """Read the exact source member bytes so JSON readers cannot round signed int64 operands."""
    expected = {"dataset": source["datasetSha256"], "recipe": source["memberSha256"]["recipe"]}
    inputs = {}
    with ZipFile(path) as archive:
        for name, digest in expected.items():
            member = archive.read(f"{name}.json")
            if hashlib.sha256(member).hexdigest() != digest:
                raise ValueError(f"{path}: {name} differs from its verified bytes")
            inputs[name] = json.loads(member)
    return inputs


def signed_int64(value):
    if isinstance(value, dict) and set(value) == {"integer_decimal"}:
        token = value["integer_decimal"]
        if not isinstance(token, str):
            raise ValueError(f"Invalid paired integer token {token!r}")
        value = int(token)
        if str(value) != token:
            raise ValueError(f"Non-canonical paired integer token {token!r}")
    if type(value) is not int or not -(1 << 63) <= value < (1 << 63):
        raise ValueError(f"Invalid paired int64 operand {value!r}")
    return value


def paired_input_identities(record, result, source, ids):
    """Rebuild DAG's ordered signed-integer operand identities from the verified Methods source."""
    ports = result["role_inputs"]
    paired = sorted(PAIRED_INTEGER_ROLES & ports.keys())
    if not paired:
        return []
    method = source["run"]["method"]
    fit_ids = source["dataset"]["fit"]["sample_ids"]
    params = source["recipe"]["pipeline"][0]["parameters"]
    aux = source["dataset"].get("auxiliary") or {}
    identities = []
    for role in paired:
        field = PAIRED_PARAMETER_FIELDS.get(method, {}).get(role)
        if role == "fold_ids" and role in aux:
            if field in params or aux[role]["dtype"] != "int64" or aux[role]["shape"] != [len(fit_ids)]:
                raise ValueError(f"{method}: ambiguous or invalid archived fold IDs")
            values, field = aux[role]["values"], f"auxiliary.{role}"
            member = {"dataset_sha256": source["datasetSha256"]}
        else:
            values = params.get(field)
            member = {"recipe_sha256": source["memberSha256"]["recipe"]}
        if not isinstance(values, list) or len(values) != len(fit_ids):
            raise ValueError(f"{method}: {role} must come from one archived integer per fit sample")
        by_sample = dict(zip(fit_ids, map(signed_int64, values), strict=True))
        if len(by_sample) != len(fit_ids) or (not set(ids) <= by_sample.keys()):
            raise ValueError(f"{method}: invalid sample identities for {role}")
        ordered = struct.pack(f"<{len(ids)}q", *(by_sample[sample] for sample in ids))
        descriptor = {**member, "field": field, "sample_ids": ids,
                      "int64_le_sha256": hashlib.sha256(ordered).hexdigest()}
        encoded = json.dumps(descriptor, sort_keys=True, separators=(",", ":")).encode()
        digest = hashlib.sha256(encoded).hexdigest()
        key = f"{result['node_id']}.{ports[role]}"
        matches = [row for row in record["input_data_identities"] if row["requirement_key"] == key]
        if len(matches) != 1 or matches[0]["data_content_fingerprint"] != digest:
            raise ValueError(f"{method}: {role} does not bind the exact archived integers in sample order")
        identities.append({"id": role, "identity": {"owner": "nirs4all-methods", "schema": f"{METHODS_WIRE}.paired-input",
                            "schema_version": 1, "fingerprint_profile": "sha256.raw.v1", "fingerprint": digest}})
    return identities


def procedure_sample_ids(source):
    ids = source["dataset"]["fit"]["sample_ids"]
    if source["run"]["method"] != "utilities.moments":
        return ids
    positions = source["recipe"]["pipeline"][-1]["parameters"].get("row_indices")
    if positions is None:
        return ids
    if (not positions or any(type(position) is not int or not 0 <= position < len(ids) for position in positions)
            or len(set(positions)) != len(positions)):
        raise ValueError("The archived moment row selection must identify distinct calibration rows")
    return [ids[position] for position in positions]


def axis_fingerprint(source):
    """Hash the archived binary64 coordinates in their feature order."""
    dataset = source["dataset"]
    axis = (dataset.get("auxiliary") or {}).get("axis", {})
    shape = dataset["fit"]["x"]["shape"]
    values = axis.get("values", [])
    if (len(shape) != 2 or axis.get("dtype") != "float64"
            or axis.get("shape") != [shape[1]] or len(values) != shape[1]
            or not all(type(value) in (float, int) and math.isfinite(value) for value in values)):
        return None
    return hashlib.sha256(struct.pack(f"<{len(values)}d", *values)).hexdigest()


def loss_baseline_fingerprint(dataset, ids):
    """Rebuild the chart's claim for the archived baselines in procedure row order."""
    baselines = (dataset.get("auxiliary") or {}).get("baselines", {})
    sample_ids = dataset["fit"]["sample_ids"]
    values = baselines.get("values", [])
    if (baselines.get("dtype") != "float64"
            or baselines.get("shape") not in ([len(sample_ids)], [len(sample_ids), 1])
            or len(values) != len(sample_ids)):
        return None
    by_sample = dict(zip(sample_ids, values, strict=True))
    target_sha = hashlib.sha256(struct.pack(f"<{len(ids)}d", *(by_sample[sample] for sample in ids))).hexdigest()
    proof = {
        "artifact_schema": f"{METHODS_WIRE}.dataset",
        "field": "auxiliary.baselines",
        "rule": "auxiliary.baselines row i is the y input of fit.x row i (archived order)",
        "sample_ids": ids,
        "shape": [len(ids), 1],
        "binary64_le_sha256": target_sha,
    }
    return hashlib.sha256(json.dumps(proof, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def role_rows_match(record, result, source, ids):
    """Attest aligned rows or a separate domain against the verified raw input."""
    ports, rows = result["role_inputs"], result.get("role_sample_ids", {})
    if "axis" in ports:
        if (ports["axis"] != result["input_port"] or axis_fingerprint(source) is None
                or not any(
                    item["requirement_key"] == f"{result['node_id']}.{result['input_port']}"
                    and item["data_content_fingerprint"] == source["datasetSha256"]
                    for item in record["input_data_identities"]
                )):
            return False
        ports = {name: port for name, port in ports.items() if name != "axis"}
        if not ports:
            return not rows
    if not ports or ports.keys() != rows.keys():
        return False
    if source["run"]["method"] == "model_selection.normalize_loss":
        if ports != {"y": "x"} or rows["y"] != ids:
            return False
        expected = loss_baseline_fingerprint(source["dataset"], ids)
        return expected is not None and any(
            item["requirement_key"] == f"{result['node_id']}.x"
            and item["data_content_fingerprint"] == source["datasetSha256"]
            and item["target_content_fingerprint"] == expected
            for item in record["input_data_identities"]
        )
    domain_roles = {"target_domain", "paired_target_domain"}
    domain = (source["dataset"].get("auxiliary") or {}).get("target_domain")
    if domain is None:
        return not domain_roles.intersection(ports) and all(values == ids for values in rows.values())

    fit = source["dataset"]["fit"]["x"]
    shape = domain["shape"]
    if len(shape) != 2 or shape[0] <= 0 or shape[1] != fit["shape"][1] or domain["dtype"] != "float64":
        return False
    paired = source["run"]["method"] == "utilities.transfer_metrics"
    role = "paired_target_domain" if paired else "target_domain"
    if domain_roles.intersection(ports) != {role}:
        return False
    if paired:
        if shape[0] != len(ids):
            return False
        reference_ids = ids
    else:
        scenario = source["run"]["scenario"]
        reference_ids = [f"{scenario}-target_domain-{row}" for row in range(1, shape[0] + 1)]
        if set(ids).intersection(reference_ids):
            return False
    port = ports[role]
    if (port != "x_reference" or rows[role] != reference_ids
            or any(values != ids for other, values in rows.items() if other != role)):
        return False
    key = f"{result['node_id']}.{port}"
    identity, = [item for item in record["input_data_identities"] if item["requirement_key"] == key]
    reference, = [item for item in record["procedure_references"] if item["requirement_key"] == key]
    return (reference["sample_ids"] == reference_ids
            and identity["data_content_fingerprint"] == source["datasetSha256"])


def record_receipt(path, opened, row, route, runtime, source, identities, order):
    """Bind a verified DAG record to one exact primary and the producer's declared route."""
    run = source["run"]
    record = json.loads(opened["recordJson"])
    (result,) = record["procedure_results"]
    (controller,) = json.loads(opened["controllerManifestsJson"])
    ids = procedure_sample_ids(source)
    ids = ids if order == "archived" else list(reversed(ids))
    identities = sorted([*identities, *paired_input_identities(record, result, source, ids)], key=lambda input_: input_["id"])
    controller_version = runtime.get("controller_version") or runtime.get("methods", {}).get("controller_version")
    manifest = archive_manifest(path, opened["sha256"])
    links = {item["source_artifact"] for item in manifest["links"]
             if item["relation"] == "dataset_of" and item["target_artifact"] == "result"}
    roots = {item["id"]: item["storage"]["root_sha256"] for item in manifest["artifacts"]
             if item["id"] in links and item["storage"]["kind"] == "reference"}
    expected_roots = {f"input.{item['id']}": item["identity"]["fingerprint"] for item in identities}
    axis_sha = axis_fingerprint(source) if "axis" in result["role_inputs"] else None
    if (
        opened["sha256"] != row["archive_sha256"]
        or row.get("source_archive_sha256", source["sha256"]) != source["sha256"]
        or sorted(opened["inputs"], key=lambda item: item["id"]) != identities
        or links != expected_roots.keys() or roots != expected_roots
        or len(manifest["artifacts"]) != 5 + len(identities) or len(manifest["members"]) != 5
        or controller["controller_id"] != CONTROLLERS[route]
        or not controller_version or controller["controller_version"] != controller_version
        or result["operator"] != f"n4m:{run['method']}" or result["phase"] != "REFIT"
        or result["sample_ids"] != ids or record["training_sample_ids"] != ids
        or json.loads(opened["trainingSampleIdsJson"]) != ids
        or not role_rows_match(record, result, source, ids)
        or row.get("axis_binary64_le_sha256") != axis_sha
        or row["record_fingerprint"] != record["record_fingerprint"]
        or row["result_fingerprint"] != result["result_fingerprint"]
        or row.get("cold_reproduced") is not True
    ):
        raise ValueError(f"{path}: procedure record does not match the source, REFIT scope or producer receipt")
    methods = runtime.get("methods", runtime)
    library_sha = methods.get("library_sha256")
    binary_sha = methods.get("wasm_sha256") if route == "js_wasm" else library_sha
    version = methods.get("version", methods.get("methods_version"))
    if (version != run["runtime"]["methods_version"]
            or not binary_sha or not controller_version.endswith(f"+lib-sha256.{binary_sha}")
            or (route != "js_wasm" and library_sha != run["runtime"]["methods_library_sha256"])):
        raise ValueError(f"{path}: host Methods identity disagrees with the source or its controller")
    if route in RUST_LINKAGE and runtime.get("linkage") != RUST_LINKAGE[route]:
        raise ValueError(f"{path}: producer receipt has different Rust linkage")
    return {
        "bindingRoute": route, "rowOrder": order, "sha256": opened["sha256"],
        "recordFingerprint": record["record_fingerprint"], "resultFingerprint": result["result_fingerprint"],
        "controllerId": controller["controller_id"], "controllerVersion": controller_version,
        "methodsVersion": version, "methodsBinarySha256": binary_sha,
        "coldReproducedByProducer": True,
        **({"axisBinary64LeSha256": axis_sha} if axis_sha is not None else {}),
        **({"methodsBindingLinkage": runtime["linkage"], "linkageSource": "producer_receipt"} if route in RUST_LINKAGE else {}),
    }


def project_output(expected, result, projection, method):
    """Align typed procedure outputs with the field names and coordinates of the binding archive."""
    if set(expected["fields"]) != set(projection):
        raise ValueError("The field map must account for every archived diagnostic field")
    by_name = {item["name"]: item for item in result["outputs"]}
    if method == AOM_SCORES:
        import numpy as np

        fitted = sum(len(native_values(by_name[name])) for name in AOM_FITTED_FIELDS)
        table, score_only = by_name["candidate_scores"], by_name["score_only"]
        if fitted or score_only["value"] != 1.0 or table["kind"] != "double_matrix" or table["cols"] < 5:
            raise ValueError("The AOM score-only chart must return candidate scores and empty fitted outputs")
        decoded = aom_score_fields(np.asarray(table["values"]), score_only["value"], fitted)
        if decoded.keys() != expected["fields"].keys():
            raise ValueError("The AOM score chart differs from the archived field contract")
        fields = {name: field_from_output({"name": name, "kind": "double_matrix", "values": [np.ravel(values).tolist()]},
                                          expected["fields"][name]) for name, values in decoded.items()}
        return {**expected, "fields": fields}, []
    if method == SWEEP and set(expected["fields"]) == {"ridge_heldout_rmse"}:
        table = by_name["candidate_scores"]
        rows = table["values"]
        if (table["kind"] != "double_matrix" or table["cols"] != 4
                or any(row[1] != 0.0 for row in rows)
                or [row[2] for row in rows] != result["params"]["ridge_lambdas"]):
            raise ValueError("Sweep chart must report each declared ridge penalty in order")
        score_only = result["params"]["score_only"]
        if by_name["score_only"]["value"] != float(score_only) or (
            score_only and any(native_values(by_name[name]) for name in ("coefficients", "oof_predictions", "predictions"))
        ):
            raise ValueError("Sweep chart output does not match the declared score-only mode")
        name = "ridge_heldout_rmse"
        field = field_from_output({"name": name, "kind": "double_matrix", "values": [[row[3] for row in rows]]},
                                  expected["fields"][name])
        return {**expected, "fields": {name: field}}, []
    if method == "diagnostics.regression_scores":
        significand = by_name["r2_significand"]
        exponent = by_name["r2_exponent"]["value"]
        if result["phase"] != "REFIT" or int(exponent) != exponent:
            raise ValueError("Expected a completed regression score and an integral R² exponent")
        by_name[significand["name"]] = {**significand, "value": math.ldexp(float(significand["value"]), int(exponent))}
        # A completed typed result attests N4M_OK, the status exposed by the low-level SDK adapter.
        by_name["status"] = {"kind": "scalar", "name": "status", "value": 0}
    if method == "diagnostics.regression_metrics":
        for name, denominator in (("rpd", "sep"), ("rpiq", "rmse")):
            if by_name[denominator]["value"] == 0.0 and by_name[name]["value"] in {"Infinity", -1.0}:
                by_name[name] = {**by_name[name], "value": "NaN"}
    fields, missing = {}, []
    for name, template in expected["fields"].items():
        mapped = projection[name]
        if mapped["status"] == "unmapped":
            missing.append(name)
            continue
        if mapped["status"] != "bit_equal" or mapped["native_output"] not in by_name:
            raise ValueError(f"{name}: the owner did not identify a matching native field")
        fields[name] = field_from_output(by_name[mapped["native_output"]], template)
    return {**expected, "fields": fields}, missing


def field_comparisons(primary, reference, result, projection, route):
    """Compare only typed outputs the owner's field map identifies in the archived diagnostic."""
    expected, = primary["result"]["outputs"]
    comparator, = reference["result"]["outputs"]
    if primary["datasetSha256"] != reference["datasetSha256"] or set(expected["fields"]) != set(comparator["fields"]):
        raise ValueError("The paired diagnostic binding and reference must describe the same input and fields")
    actual, missing = project_output(expected, result, projection, primary["run"]["method"])
    fields = actual["fields"]
    edges = {}
    for key, operand in (("binding", expected), ("reference", comparator)):
        edges[key] = comparison(actual, {**operand, "fields": {name: operand["fields"][name] for name in fields}},
                                f"paired_procedure_vs_python_sdk_{key}", route, f"python-sdk-{key}") if fields else []
    return {"binding": edges["binding"], "reference": edges["reference"], "missingFields": missing,
            "complete": bool(fields) and not missing and all(edge["status"] == "pass" for edge in edges["binding"])}


def comparison_projection(proof, role, primary, reference, projection):
    """Recompute the complete field projection from the original owner archive and matched operands."""
    route = BY_BINDING[proof["bindingRoute"]]
    result, = role["record"]["procedure_results"]
    controller, = role["controllers"]
    source = primary["run"]["runtime"]
    dataset, recipe = (role["artifacts"][f"input.{name}"]["identity"]["fingerprint"] for name in ("dataset", "recipe"))
    ids = procedure_sample_ids(primary)
    paired = paired_input_identities(role["record"], result, primary, ids)
    expected_inputs = {"input.dataset", "input.recipe", *(f"input.{item['id']}" for item in paired)}
    axis_sha = axis_fingerprint(primary) if "axis" in result["role_inputs"] else None
    if not (
        proof["rowOrder"] == "archived" and proof["coldReproducedByProducer"] is True
        and (role["sha256"], reference["sha256"]) == (proof["sha256"], proof["referenceArchiveSha256"])
        and (role["record"]["record_fingerprint"], result["result_fingerprint"])
        == (proof["recordFingerprint"], proof["resultFingerprint"])
        and controller["controller_id"] == proof["controllerId"] == CONTROLLERS[route.binding]
        and controller["controller_version"] == proof["controllerVersion"]
        and controller["controller_version"].endswith(f"+lib-sha256.{proof['methodsBinarySha256']}")
        and source["methods_version"] == proof["methodsVersion"]
        and (f"+rev.{source['methods_revision']}+" in controller["controller_version"] if route.binding == "js_wasm"
             else source["methods_library_sha256"] == proof["methodsBinarySha256"])
        and (route.binding not in RUST_LINKAGE or proof["methodsBindingLinkage"] == RUST_LINKAGE[route.binding])
        and (dataset, recipe) == (primary["datasetSha256"], primary["memberSha256"]["recipe"])
        and {key for key in role["artifacts"] if key.startswith("input.")} == expected_inputs
        and all(role["artifacts"][f"input.{item['id']}"]["identity"] == item["identity"] for item in paired)
        and proof.get("axisBinary64LeSha256") == axis_sha
        and set(role["recipe"]) == {"dsl", "training_envelope"}
        and result["operator"] == f"n4m:{primary['run']['method']}" and result["phase"] == "REFIT"
        and result["sample_ids"] == role["training_sample_ids"] == ids
        and role_rows_match(role["record"], result, primary, ids)
    ):
        raise ValueError(f"{route.binding}: paired chart disagrees with the matched source or its route receipt")
    measured = field_comparisons(primary, reference, result, projection, route.binding)
    if not measured["complete"] or measured != proof["fieldComparisons"]:
        raise ValueError(f"{route.binding}: the paired chart field checks are incomplete or differ from the receipt")
    (expected,) = primary["result"]["outputs"]
    output, _ = project_output(expected, result, projection, primary["run"]["method"])
    comparisons = [dict(edge, right_archive_sha256=operand["sha256"])
                   for label, operand in (("binding", primary), ("reference", reference)) for edge in measured[label]]
    return output, comparisons


def seal_comparisons(preview, receipts, output, sdk, node, projections):
    """Attach complete, newly measured host comparisons without changing the original results archives."""
    catalog = json.loads((preview / "index.json").read_bytes())
    selected = json.loads((receipts / "procedure-results.json").read_bytes())["cases"]
    output.mkdir()
    selected_cases = [(key.split("/"), receipt) for key, receipt in selected.items()]
    paths = [preview / method / identifier / f"python-{role}.n4a"
             for (method, identifier), _ in selected_cases for role in ("binding", "reference")]
    operands = iter(read_archives(paths, sdk, node))
    methods = {}
    originals = []
    for (method, identifier), receipt in selected_cases:
        primary, reference = next(operands), next(operands)
        if primary["sha256"] != receipt["sourceArchiveSha256"]:
            raise ValueError(f"{method}/{identifier}: the staged source differs from the measured input archive")
        primary.update(archive_inputs(preview / method / identifier / "python-binding.n4a", primary))
        scenario = next(row for row in catalog[method]["scenarios"] if row["id"] == identifier)
        existing = {row.get("bindingRoute") for row in scenario["variants"]}
        runs, comparisons = [], []
        for proof in receipt["runs"]:
            if not proof.get("fieldComparisons", {}).get("complete") or proof["bindingRoute"] in existing:
                continue
            route = BY_BINDING[proof["bindingRoute"]]
            owner = receipts / method / identifier / f"{route.run_id}-archived.n4a"
            chart = attestation.read_chart(owner, proof["sha256"])
            payload, edges = comparison_projection(proof, chart, primary, reference, projections[identifier])
            source = primary["run"]["runtime"]
            runtime = {
                "route_id": route.run_id, "execution_api": EXECUTION_API,
                "methods_version": source["methods_version"], "methods_revision": source["methods_revision"],
                "field_projection": projections[identifier], "paired_chart": proof,
                "matched_python_sdk": {
                    "binding_archive_sha256": primary["sha256"], "reference_archive_sha256": reference["sha256"],
                    "methods_revision": source["methods_revision"], "methods_library_sha256": source["methods_library_sha256"],
                    "python_sdk_version": source["sdk_version"],
                },
            }
            if route.binding == "js_wasm":
                runtime["methodsWasmSha256"] = proof["methodsBinarySha256"]
            else:
                runtime["native_library_sha256"] = proof["methodsBinarySha256"]
            if route.binding in RUST_LINKAGE:
                runtime["methods_binding_linkage"] = proof["methodsBindingLinkage"]
            runs.append({"id": route.run_id, "mode": "in-n4a", "role": "binding", "runtime": runtime,
                         "outputs": [payload], "recipe": {"language": route.language, "profile": PAIRED_PROFILE,
                         "engine": ENGINE, "dag_recipe": chart["recipe"], "pipeline": [{"id": "diagnostic", "kind": "chart",
                         "operator": f"n4m:{method}", "implementation": route.implementation, "role": "binding",
                         "parameters": chart["record"]["procedure_results"][0]["params"]}]}})
            originals.append((owner, output / method / identifier / f"{route.run_id}-owner.n4a"))
            comparisons.extend(edges)
        if runs:
            methods.setdefault(method, []).append({"id": identifier, "inputs": primary["dataset"],
                                                   "runs": runs, "comparisons": comparisons})
    for method, cases in methods.items():
        collect({"method_id": method, "cases": cases}, "diagnostic", output / method, sdk, node)
    for source, target in originals:
        shutil.copyfile(source, target)
    return len(originals)


def procedure_results(primary_root, batches, core_sdk, node, dag_sdk, reference_root=None, projection=None):
    """Verify a producer's original archives against a directory of Methods comparison indexes."""
    paths = sorted(primary_root.glob("*/comparison-index.json"))
    primaries = {}
    for path in paths:
        index = json.loads(path.read_bytes())
        method = path_key(index["method_id"])
        for case in index["cases"]:
            scenario = path_key(case["id"])
            if any(run["id"] == "python-binding" for run in case["runs"]):
                key = (method, scenario)
                primaries[key] = primary_root / method / scenario / "python-binding.n4a"
    records = read_archives(list(primaries.values()), core_sdk, node)
    references = (dict(zip(primaries, read_archives([
        reference_root / method / scenario / "python-reference.n4a" for method, scenario in primaries
    ], core_sdk, node), strict=True)) if reference_root else {})
    by_inputs = {}
    for (key, path), record in zip(primaries.items(), records, strict=True):
        if (record["run"]["method"], record["run"]["scenario"], record["run"]["role"]) != (*key, "binding"):
            raise ValueError(f"{path}: inconsistent Python SDK primary")
        record.update(archive_inputs(path, record))
        inputs = raw_input_identities(path, record)
        fingerprints = tuple(item["identity"]["fingerprint"] for item in inputs)
        if fingerprints in by_inputs:
            raise ValueError(f"{path}: duplicate dataset and recipe identities")
        by_inputs[fingerprints] = (key, record, inputs)
    seen, attached = set(), []
    for route, receipt_path in batches:
        if route not in CONTROLLERS:
            raise ValueError(f"Unknown paired procedure host {route}")
        receipt_bytes = receipt_path.read_bytes()
        receipt = json.loads(receipt_bytes)
        receipt_sha = hashlib.sha256(receipt_bytes).hexdigest()
        base = receipt_path.parent.resolve()
        runtime = receipt["runtime"]
        candidates = []
        for label, row in receipt["archives"].items():
            scenario, order = label.rsplit("--", 1)
            relative = Path(row["archive"])
            # The R producer lists paths relative to its archive directory.
            path = (base / (relative if relative.parent.parts else Path("archives") / relative)).resolve()
            if order not in {"archived", "reversed"} or not path.is_relative_to(base):
                raise ValueError(f"{receipt_path}: invalid archive path or row order {label}")
            candidates.append((scenario, order, path, row))
        opened = open_results([path for _, _, path, _ in candidates], core_sdk, node, dag_sdk)
        for (scenario, order, path, row), chart in zip(candidates, opened, strict=True):
            by_name = {item["id"]: item["identity"]["fingerprint"] for item in chart["inputs"]}
            fingerprints = tuple(by_name.get(name) for name in ("dataset", "recipe"))
            if fingerprints not in by_inputs:
                raise ValueError(f"{path}: archive has no exact dataset and recipe source")
            key, source, inputs = by_inputs[fingerprints]
            if key[1] != scenario or (*key, route, order) in seen:
                raise ValueError(f"{path}: mismatched or duplicate procedure case")
            seen.add((*key, route, order))
            receipt_row = record_receipt(path, chart, row, route, runtime, source, inputs, order)
            if order == "archived" and projection is not None:
                reference = references[key]
                if (reference["run"]["method"], reference["run"]["scenario"], reference["run"]["role"]) != (*key, "reference"):
                    raise ValueError(f"{key}: mismatched diagnostic reference archive")
                (result,) = json.loads(chart["recordJson"])["procedure_results"]
                receipt_row["fieldComparisons"] = field_comparisons(source, reference, result, projection[key[1]], route)
                receipt_row["referenceArchiveSha256"] = reference["sha256"]
            attached.append((key, path, {**receipt_row, "producerReceiptSha256": receipt_sha}, source["sha256"]))
    return attached


def stage(primary_root, destination, batches, core_sdk, node, dag_sdk, reference_root=None, projection=None):
    """Copy the measured results without re-encoding them and produce a publication receipt."""
    if destination.exists():
        raise FileExistsError(destination)
    rows = procedure_results(primary_root, batches, core_sdk, node, dag_sdk, reference_root, projection)
    if not rows:
        raise ValueError("No DAG procedure results selected")
    destination.parent.mkdir(parents=True, exist_ok=True)
    cases = {}
    with TemporaryDirectory(prefix="procedure-results-", dir=destination.parent) as work:
        staging = Path(work) / "results"
        for (method, scenario), source, row, primary_sha in rows:
            route = BY_BINDING[row["bindingRoute"]]
            relative = f"{method}/{scenario}/{route.run_id}-{row['rowOrder']}.n4a"
            target = staging / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            if hashlib.sha256(target.read_bytes()).hexdigest() != row["sha256"]:
                raise ValueError(f"{source}: archive changed while staging")
            case = cases.setdefault(f"{method}/{scenario}", {"sourceArchiveSha256": primary_sha, "runs": []})
            case["runs"].append({**row, "archive": relative})
        write_json(staging / "procedure-results.json", {"cases": cases})
        staging.rename(destination)
    return len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--primary", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--core-sdk", type=Path, required=True)
    parser.add_argument("--dag-sdk", type=Path, required=True, help="Local dag-ml-wasm package with procedure results")
    parser.add_argument("--node", default="node")
    parser.add_argument("--host", action="append", required=True, metavar="BINDING=RECEIPT")
    parser.add_argument("--references", type=Path, help="staged preview holding the paired scientific reference archives")
    parser.add_argument("--field-projection", type=Path, help="field coverage report of the owner Python chart")
    parser.add_argument("--seal-to", type=Path, help="export complete comparisons for the release-matrix stager")
    args = parser.parse_args()
    if bool(args.references) != bool(args.field_projection):
        parser.error("--references and --field-projection must be supplied together")
    if args.seal_to and not args.references:
        parser.error("--seal-to requires --references and --field-projection")
    batches = []
    for item in args.host:
        route, sep, receipt = item.partition("=")
        if not sep or not receipt or route not in CONTROLLERS:
            parser.error(f"--host expects BINDING=RECEIPT for {sorted(CONTROLLERS)}")
        batches.append((route, Path(receipt)))
    projection = json.loads(args.field_projection.read_bytes())["python"] if args.field_projection else None
    print(stage(args.primary, args.out, batches, args.core_sdk, args.node, args.dag_sdk, args.references, projection))
    if args.seal_to:
        print(seal_comparisons(args.references, args.out, args.seal_to, args.core_sdk, args.node, projection))


if __name__ == "__main__":
    main()
