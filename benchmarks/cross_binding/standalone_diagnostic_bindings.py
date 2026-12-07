# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Replay the public standalone diagnostic binding calls on the shared fixtures."""

import argparse
import hashlib
import json
import platform
import struct
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

from benchmarks.cross_binding import diagnostic_direct_evidence as direct
from benchmarks.cross_binding.pipeline_qualification import (
    compare_diagnostic_outputs,
    write_json,
)
from benchmarks.cross_binding.run_shared_spectral_bindings import LANGUAGES, _version

FIELD = "standaloneDiagnosticBindingsReceipt"
SCHEMA = "nirs4all-methods.standalone-diagnostic-bindings.v1"
FILENAME = "standalone-diagnostic-bindings.json"
NORMALIZE_LOSS = "model_selection.normalize_loss"
NORMALIZE_REFUSAL = "normalize loss requires nonnegative losses and positive baselines with finite ratios"


def operands(root, method, case, revision):
    source = (root / case[direct.FIELD]).resolve(strict=True)
    if source != root / method / case["id"] / "diagnostic-direct.json":
        raise ValueError("the standalone diagnostic receipt path differs")
    raw = source.read_bytes()
    native, reference = direct._operands(root, case)
    receipt = json.loads(raw)
    direct._checks(method, case["id"], native, reference, revision, receipt)
    identity = {**receipt["identity"], "portableReceiptSha256": hashlib.sha256(raw).hexdigest()}
    return identity, native, receipt["native"]


def compare(output, portable):
    if "attribution_standard_error" in portable["fields"]:
        from benchmarks.cross_binding.run_r_diagnostic_cohort import same_seed_edges

        return same_seed_edges(output, portable)
    return compare_diagnostic_outputs(output, portable)


def normalized_refusal(method, raw, portable):
    """Keep the original binding error on fixtures that require the invalid-argument status."""
    status = portable["fields"].get("status")
    native = raw.get("native_status")
    named_status = native in (None, []) and "invalid argument" in raw["reason"]
    if (method != NORMALIZE_LOSS or status != {"dtype": "int64", "shape": [], "values": [1]}
            or raw["status"] != "refused" or not (type(native) is int and native == 1 or named_status)
            or NORMALIZE_REFUSAL not in raw["reason"]):
        raise ValueError(f"{method}: the binding did not emit the archived domain refusal")
    return {**portable, "fields": {"status": status}}


def project(root, method, case, revision):
    path = (root / case[FIELD]).resolve()
    if path != root / method / case["id"] / FILENAME:
        raise ValueError("invalid standalone diagnostic binding receipt path")
    observed = json.loads(path.read_bytes())
    identity, _, portable = operands(root, method, case, revision)
    if observed["schema"] != SCHEMA or observed["identity"] != identity:
        raise ValueError("the diagnostic bindings name another experiment")
    rows = []
    for route, row in observed["bindings"].items():
        if "rejection" in row and normalized_refusal(method, row["rejection"], portable) != row["output"]:
            raise ValueError("the stored rejection does not match the binding observation")
        checks = compare(row["output"], portable)
        failed = sum(check["status"] != "pass" for check in checks)
        rows.append({"name": "n4m", "language": LANGUAGES[route], "symbol": row["symbol"],
                     "status": "measured", "version": _version(route, row["runtime"]),
                     "bindingRoute": route, "implementationType": "binding",
                     "nativeCheck": "fail" if failed else "pass",
                     "nativeDelta": {"metric": "Diagnostic fields outside their tolerance", "value": failed,
                                     "tolerance": 0}})
    return rows


def python_output(native):
    from benchmarks.cross_binding import run_diagnostic_qualification as runner

    [node] = native["recipe"]["pipeline"]
    dataset = native["dataset"]
    arrays = {key: runner.decode_tensor(value) for key, value in dataset["auxiliary"].items()}
    for partition, (x_name, y_name) in runner.primary_roles(node["entry"], node["label"]).items():
        arrays[x_name] = runner.decode_tensor(dataset[partition]["x"])
        if y_name is not None:
            arrays[y_name] = runner.decode_tensor(dataset[partition]["y"])
    return runner.evaluate_diagnostic({**node, "operator": runner.NODE, "implementation": runner.BINDING},
                                      arrays, dataset)


def typed_host_outputs(row):
    """Keep 64-bit procedure integers and floating-point values exact across JSON."""
    outputs = row["outputs"]
    for field in outputs:
        if field["kind"] == "int64_vector":
            field["values"] = [int(value) for value in field["values"]]
        if row.get("numeric_encoding") == "f64be-hex":
            if field["kind"] == "scalar":
                field["value"] = struct.unpack(">d", bytes.fromhex(field["value"]))[0]
            if field["kind"] == "double_matrix":
                field["values"] = [[struct.unpack(">d", bytes.fromhex(value))[0] for value in values]
                                   for values in field["values"]]
    return outputs


def candidate_score_fields(method, outputs, templates):
    """Project the documented C ABI sweep columns into the named SDK observations."""
    from benchmarks.cross_binding.run_diagnostic_procedure_hosts import field_from_output, native_values

    fields = {field["name"]: field for field in outputs}
    width = 4 if method == "utilities.sweep" else 5
    scores = fields["candidate_scores"]["values"]
    if any(len(row) != width for row in scores):
        raise ValueError(f"{method}: the binding returned an invalid candidate score table")

    def matrix(name, columns):
        field = {"name": name, "kind": "double_matrix",
                 "values": [[row[column] for column in columns] for row in scores]}
        return field_from_output(field, templates[name])

    if method == "utilities.sweep":
        if any(row[1] != 0 for row in scores):
            raise ValueError("the archived sweep qualifies Ridge candidates only")
        return {"ridge_heldout_rmse": matrix("ridge_heldout_rmse", (3,))}

    fitted = sum(len(native_values(fields[name])) for name in
                 ("input_coefficients", "predictions", "oof_predictions") if name in fields)
    return {
        "candidate_indices": matrix("candidate_indices", (0, 1, 2)),
        "ridge_lambdas": matrix("ridge_lambdas", (3,)),
        "cv_rmse": matrix("cv_rmse", (4,)),
        "score_only": field_from_output(fields["score_only"], templates["score_only"]),
        "fitted_elements": field_from_output(
            {"name": "fitted_elements", "kind": "scalar", "value": fitted}, templates["fitted_elements"]),
    }


def category_inputs(method, params):
    """Translate the declared C ABI diagnostic profiles to the named procedure inputs."""
    categories = {}
    if method in {"diagnostics.adjusted_rand_index", "diagnostics.cluster_jaccard_matrix"}:
        categories = {"labels": params.pop("labels_a"), "groups": params.pop("labels_b")}
        if method == "diagnostics.cluster_jaccard_matrix":
            params["n_clusters_a"] = params.pop("clusters_a")
            params["n_clusters_b"] = params.pop("clusters_b")
    elif method in {"diagnostics.energy_distance", "diagnostics.group_means", "diagnostics.permdisp"}:
        groups = params.pop("codes")
        if params.pop("n_groups", len(set(groups))) != len(set(groups)):
            raise ValueError("the archived category count differs from the observed groups")
        categories = {"groups": groups}
    elif method == "diagnostics.permanova":
        categories = {"labels": params.pop("codes")}
        if groups := params.pop("strata"):
            categories["groups"] = groups
    elif method == "diagnostics.variance_components":
        categories = {"groups": params.pop("groups")}
    if "permutations" in params and method in {
        "diagnostics.energy_distance", "diagnostics.permanova", "diagnostics.permdisp",
    }:
        params["n_permutations"] = params.pop("permutations")
    return categories


def archived_procedure(root, case, native, dataset_sha256):
    """Recover the versioned call and row order from a sealed procedure, then reuse the shared source arrays."""
    from benchmarks.cross_binding.run_diagnostic_qualification import (
        archive_parameters,
        decode_tensor,
    )

    proof = json.loads((root / case["diagnosticProcedureHostReceipt"]).read_bytes())
    dataset = native["dataset"]
    for link in case.get("variantArchives", ()):
        if "sourcePath" not in link:
            continue
        path = (root / link["sourcePath"]).resolve(strict=True)
        if not path.is_relative_to(root):
            raise ValueError("procedure package leaves the qualification directory")
        with ZipFile(path) as archive:
            if "dagml/procedure_record.json" not in archive.namelist():
                continue
            manifest = json.loads(archive.read("manifest.json"))
            members = {member["path"]: member["sha256"] for member in manifest["members"]}
            document = {}
            for name in ("dagml/procedure_record.json", "recipe/dsl.json"):
                raw = archive.read(name)
                if hashlib.sha256(raw).hexdigest() != members[name]:
                    raise ValueError(f"{name} no longer matches the procedure package manifest")
                document[name] = json.loads(raw)
        record = document["dagml/procedure_record.json"]
        [result] = record["procedure_results"]
        role = result["operator"].removeprefix("n4m:")
        bindings = {binding["input_name"]: binding["request_id"].removeprefix("n4a.")
                    for binding in document["recipe/dsl.json"]["data_bindings"]
                    if binding["node_id"] == result["node_id"]}
        primary = next(item for item in record["input_data_identities"]
                       if item["requirement_key"] == f'{result["node_id"]}.{result["input_port"]}')
        if primary["data_content_fingerprint"] != dataset_sha256:
            raise ValueError("procedure inputs come from a different sealed fixture")
        if len(set(result["sample_ids"])) != len(result["sample_ids"]):
            raise ValueError("procedure sample identities are repeated")
        rows = {sample: index for index, sample in enumerate(dataset["fit"]["sample_ids"])}
        selected = [rows[sample] for sample in result["sample_ids"]]
        auxiliary = dataset.get("auxiliary", {})
        [step] = native["recipe"]["pipeline"]
        original_params = archive_parameters(step["parameters"], decode=True)
        x_source = bindings[result["input_port"]]
        if x_source == "dataset.fit.x":
            x = decode_tensor(dataset["fit"]["x"])
        elif x_source == "dataset.auxiliary.target":
            x = decode_tensor(auxiliary["target"])
        else:
            raise ValueError(f"unsupported principal procedure input {x_source!r}")
        arrays = {"X": x.reshape(len(rows), -1)[selected]}
        categories, integers = {}, {}
        for name, port in result.get("role_inputs", {}).items():
            source = bindings[port]
            roles = result.get("role_sample_ids", {}).get(name, [])
            if name in {"y", "labels", "groups", "fold_ids", "paired_target_domain"} and roles != result["sample_ids"]:
                raise ValueError(f"{name} is not aligned with the principal procedure rows")
            if name == "y" and source == x_source:
                if x_source == "dataset.auxiliary.target":
                    y = dataset["fit"]["x"]
                elif "y" in dataset["fit"]:
                    y = dataset["fit"]["y"]
                else:
                    y = auxiliary["baselines" if role == "model_selection.normalize_loss" else "target"]
                arrays["y"] = decode_tensor(y).reshape(len(rows), -1)[selected]
            elif name == "axis" and source == x_source:
                arrays["axis"] = decode_tensor(auxiliary["axis"])
            elif name in {"target_domain", "paired_target_domain"} and source == "dataset.auxiliary.target_domain":
                values = decode_tensor(auxiliary["target_domain"])
                arrays["X_target"] = values[selected] if name == "paired_target_domain" else values
                if len(arrays["X_target"]) != len(roles):
                    raise ValueError("reference-domain identities differ from the actual rows")
            elif name in {"labels", "groups", "fold_ids"} and source == f"recipe.{name}":
                if name == "fold_ids" and "fold_ids" in auxiliary:
                    values = decode_tensor(auxiliary["fold_ids"]).tolist()
                elif name == "fold_ids":
                    values = original_params["fold_ids"]
                elif role == "diagnostics.factor_association_exact" and name == "labels":
                    values = original_params["groups"]
                else:
                    values = category_inputs(role, dict(original_params))[name]
                if len(values) != len(rows) or not all(type(value) is int for value in values):
                    raise ValueError(f"{name} needs one exact integer per sample")
                destination = integers if name == "fold_ids" else categories
                destination[name] = [values[index] for index in selected]
            else:
                raise ValueError(f"unsupported role {name!r} bound to {source!r}")
        projection = next((run["runtime"].get("field_projection") for run in proof["runs"]
                           if run["runtime"].get("field_projection")), {})
        aliases = {field: value if isinstance(value, str) else value.get("native_output", value.get("native"))
                   for field, value in projection.items()}
        return role, result["params"], arrays, categories, integers, aliases
    raise ValueError("no sealed procedure package for this fixture")


def measure_generic_hosts(args, jobs, out, library):
    """Run the shared procedure roles through the standalone binding entry points."""
    from n4m.roles import manifest

    from benchmarks.cross_binding import run_matched_direct_spectral_hosts as hosts
    from benchmarks.cross_binding.run_diagnostic_procedure_hosts import (
        Refused,
        field_from_output,
        method_params,
        project_fields,
        project_output,
    )
    from benchmarks.cross_binding.run_diagnostic_qualification import (
        archive_parameters,
        decode_tensor,
    )

    available = {entry["method_id"]: entry for entry in manifest()["methods"]}
    wasm = args.wasm_package / "n4m.wasm"
    settings = vars(args) | {"node": str(args.node), "library": args.library.resolve(strict=True),
                            "library_sha256": library["sha256"],
                            "expect_wasm_sha256": hashlib.sha256(wasm.read_bytes()).hexdigest()}
    requests, eligible, refused = [], [], []
    for method, case, identity, native, portable in jobs:
        scope = f"{method}/{case['id']}"
        try:
            data = native["dataset"]
            [step] = native["recipe"]["pipeline"]
            role = method
            aliases, integers = {}, {}
            rejects = method == NORMALIZE_LOSS and step["parameters"].get("invalid") is True
            if rejects:
                fit = decode_tensor(data["fit"]["x"]).reshape(-1, 1)
                baselines = decode_tensor(data["auxiliary"]["baselines"]).reshape(-1, 1)
                if fit.shape != baselines.shape:
                    raise ValueError("normalization losses and baselines differ in length")
                params, arrays, categories = {}, {"X": fit, "y": baselines}, {}
            elif args.procedure_packages:
                role, params, arrays, categories, integers, aliases = archived_procedure(
                    args.preview.resolve(), case, native, identity["datasetSha256"])
            else:
                if (data.get("auxiliary") or set(data["fit"]) != {"sample_ids", "x"} or "evaluate" in data
                        or step["entry"] != method):
                    raise ValueError("the fixture requires a dedicated diagnostic call or auxiliary operand")
                archived = archive_parameters(step["parameters"], decode=True)
                categories = category_inputs(method, archived)
                params, _ = method_params(method, archived)
                arrays = {"X": decode_tensor(data["fit"]["x"])}
            entry = available[role]
            if entry["kind"] != "procedure":
                raise ValueError(f"{role} is not a generic procedure")
            cell = {"method": role, "scenario": {"id": scope, "parameters": params}}
            request, inputs = hosts.write_array_request(out / "inputs", cell, entry, arrays)
            if integers:
                request["fit_inputs"] = integers
            if categories:
                import numpy as np

                request["category_inputs"] = {name: [str(value) for value in values] for name, values in categories.items()}
                for name, values in categories.items():
                    if len(values) != request["rows"] or not all(type(value) is int for value in values):
                        raise ValueError(f"{name}: one exact signed integer is required per row")
                    path = inputs["directory"] / f"{name}.i64le"
                    path.write_bytes(np.asarray(values, dtype="<i8").tobytes())
                    request["files"][name] = str(path)
            request["operation"] = "procedure"
            requests.append(request)
            eligible.append((method, case, identity, portable, scope, role, aliases, rejects))
        except (KeyError, OSError, Refused, StopIteration, TypeError, ValueError) as error:
            refused.append({"scope": scope, "reason": str(error)})
    if not requests:
        return Counter(), refused
    observed = hosts.run_hosts(settings, out / "work", requests, list(hosts.ROUTES.values()), hosts.terminal_step(available))
    results = {(family, row["id"]): row for family, result in observed.items() for row in result["cases"]}
    counts = Counter()
    for method, case, identity, portable, scope, role, aliases, rejects in eligible:
        bindings = {}
        for route, family in hosts.ROUTES.items():
            try:
                row = results.get((family, scope), {"status": "missing", "reason": "the binding produced no result"})
                if rejects:
                    output = normalized_refusal(method, row, portable)
                    bindings[route] = {"output": output, "symbol": role, "runtime": observed[family]["runtime"],
                                       "rejection": row}
                    counts["pass"] += 1
                    continue
                if row["status"] != "ok":
                    raise ValueError(row["reason"])
                typed = typed_host_outputs(row)
                if aliases:
                    by_name = {field["name"]: field for field in typed}
                    fields = {name: field_from_output(by_name[aliases.get(name) or name], field)
                              for name, field in portable["fields"].items()}
                    # The scalar diagnostic ABI reports undefined RPD/RPIQ as a sentinel;
                    # the typed procedure reports infinity for the same zero-error denominator.
                    if role == "diagnostics.regression_metrics" and fields["rmse"]["values"] == [0.0]:
                        for name in ("rpd", "rpiq"):
                            if fields[name]["values"] == ["inf"] and portable["fields"][name]["values"] == [None]:
                                fields[name]["values"] = [None]
                    output = {**portable, "fields": fields}
                elif method in {"utilities.sweep", "aom_pop.aom_chain_scores"}:
                    output = {**portable, "fields": candidate_score_fields(method, typed, portable["fields"])}
                else:
                    projection = project_fields(typed, portable["fields"], role)
                    output = project_output(portable, projection, typed)
                checks = compare(output, portable)
                bindings[route] = {"output": output, "symbol": role, "runtime": observed[family]["runtime"]}
                counts["pass" if all(check["status"] == "pass" for check in checks) else "fail"] += 1
            except (KeyError, Refused, RuntimeError, TypeError, ValueError) as error:
                refused.append({"scope": scope, "binding": route, "reason": str(error)})
        if bindings:
            folder = out / method / case["id"]
            folder.mkdir(parents=True)
            write_json(folder / FILENAME, {"schema": SCHEMA, "identity": identity, "bindings": bindings})
    return counts, refused


def run(args):
    from benchmarks.cross_binding.run_matched_diagnostic_hosts import library_identity

    root, out = args.preview.resolve(strict=True), args.out.resolve()
    if out.is_relative_to(root):
        raise ValueError("--out must be outside the measured preview")
    out.mkdir()
    library = library_identity(args.library)
    if library["git_revision"] != args.revision:
        raise ValueError("the diagnostic binding and standalone baseline revisions differ")
    index = json.loads((root / "index.json").read_bytes())
    summary, refused = Counter(), []
    jobs = []
    for method, entry in index.items():
        for case in entry["cases"]:
            scope = f"{method}/{case['id']}"
            if direct.FIELD not in case or (args.scope and scope not in args.scope):
                continue
            try:
                identity, native, portable = operands(root, method, case, args.revision)
                if identity["build"]["build_profile"] != args.build:
                    continue
                if identity["build"]["methods_library_sha256"] != library["sha256"]:
                    raise ValueError("the diagnostic bindings use a different Methods binary")
                if args.generic_hosts:
                    jobs.append((method, case, identity, native, portable))
                    continue
                output = python_output(native)
                checks = compare(output, portable)
                folder = out / method / case["id"]
                folder.mkdir(parents=True)
                write_json(folder / FILENAME, {"schema": SCHEMA, "identity": identity,
                           "bindings": {"python": {"output": output, "symbol": method,
                                                   "runtime": {"python": platform.python_version(),
                                                               "package_version": library["version"]}}}})
                summary["pass" if all(check["status"] == "pass" for check in checks) else "fail"] += 1
            except (AssertionError, KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
                refused.append({"scope": scope, "reason": str(error)})
    if args.generic_hosts:
        counts, omissions = measure_generic_hosts(args, jobs, out, library)
        summary.update(counts)
        refused.extend(omissions)
    write_json(out / "summary.json", {"checks": summary, "refused": refused})
    print(json.dumps({"checks": summary, "refused": len(refused)}))
    return int(bool(refused) or not summary or bool(summary["fail"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("preview", "out", "library"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--build", required=True)
    parser.add_argument("--scope", action="append", help="Repeat the selected method/fixture only")
    parser.add_argument("--generic-hosts", action="store_true", help="Run the generic R, WASM, Octave and Rust procedures")
    parser.add_argument("--procedure-packages", action="store_true", help="Use the role contract of the sealed n4a call")
    host_args = ("node", "wasm-package", "octave-home", "octave-package", "r-library", "rust-linked", "rust-dynamic")
    for name in host_args:
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--timeout", type=int, default=600)
    args = parser.parse_args()
    if args.generic_hosts and any(getattr(args, name.replace("-", "_")) is None for name in host_args):
        parser.error("--generic-hosts requires the candidate binding runtime paths")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
