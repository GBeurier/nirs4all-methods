# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Replay archived raw-X diagnostic SDK cases through the DAG-ML procedure charts of the Octave, R, Core WASM and Core Rust hosts.

The planner (``diagnostic_typed_inventory``) selects the scopes the owners admit as X-only generic procedures and whose
archived case holds nothing but the input matrix and its sample IDs. This tool runs exactly the cells the matrix still
lacks, once per owner/runtime profile and never per method. No number is computed here: every value is a Methods result
produced by an owner host, and every comparison is bit-exact (``result_fingerprint`` hashes the doubles' bits).

Subcommands, each in the interpreter its owner needs:

``reference`` (DAG-ML Python wheel + Methods Python binding)
    Runs each scope through the owner's Python chart host (the oracle of the typed result) and derives, per archived SDK
    field, the one native output it is bit-equal to. An unnamed or ambiguous field is refused, never guessed.
``host --route octave|r|js_wasm|rust_dynamic|rust_linked`` (the same interpreter; the live Octave/R adapters, the Core WASM
driver and the Core Rust qualification example of each Methods linkage)
    Runs the scopes on one live host and requires the typed result, the input identities and the fit-free PREDICT replay to
    equal the reference and a direct Methods call. A Rust run also has the Rust-sealed results-only chart read back with the
    standard library: the signed Methods runtime, the dataset identity and the effective-input digest of the rows it sent to
    Methods must equal what this harness recomputes from the archived dataset.
``seal`` (nirs4all SDK interpreter, Core JS)
    Seals one counted ``in-n4a`` archive per scope and host: the archived dataset member byte for byte, the Python SDK
    fields projected from the host's own native outputs, the DAG-ML recipe and the host runtime.
``replay`` (the DAG-ML interpreter)
    Reopens every sealed archive in a fresh process, rebuilds the recipe from the sealed dataset alone, re-executes it on
    a new host process and requires the archived fields and result fingerprint again. A Rust archive is also cold-reproduced
    from its sealed chart against the matching rows, and the same chart must refuse rows with one bit changed.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from benchmarks.cross_binding import procedure_chart_attestation as attestation
from benchmarks.cross_binding.diagnostic_procedure_routes import (
    BY_BINDING,
    ENGINE,
    EXECUTION_API,
    PROFILE,
    ROUTES,
    RUST_LINKAGE,
)

REFERENCE_SCHEMA = "n4m-diagnostic-procedure-reference-v1"
HOST_SCHEMA = "n4m-diagnostic-procedure-host-result-v1"
HOST_ROUTES = ("js_wasm", "octave", "r", "rust_dynamic", "rust_linked")
OWNER_MODULES = ("qualify_raw_procedures_python", "qualify_terminal_procedures_python",
                 "qualify_procedure_hosts_r_octave")
ADAPTERS = ("octave_methods_roles_adapter.m", "r_methods_multimodal_adapter.R", "methods_procedure_python_controller.py")
TOKENS = {"NaN": math.nan, "Infinity": math.inf, "-Infinity": -math.inf}
WASM_REQUEST_SCHEMA = "n4m.core-wasm-procedure-charts-request.v1"
WASM_DRIVER = Path(__file__).with_name("qualification_drivers") / "core_wasm_procedure_charts.mjs"
RUST_REQUEST_SCHEMA = "n4m.core-rust-procedure-charts-request.v1"
RUST_RESULT_SCHEMA = "n4m.core-rust-procedure-charts-result.v1"
WASM_MODULES = {
    "core_index": "src/index.js", "core_n4a": "src/n4a.js", "core_archive_v2": "src/archive-v2.js",
    "core_procedure_charts": "src/procedure-charts.js", "core_native_wasm": "native/nirs4all_core_wasm_native_bg.wasm",
    "dag_ml_wasm_js": "node_modules/dag-ml-wasm/dag_ml_wasm.js", "dag_ml_wasm": "node_modules/dag-ml-wasm/dag_ml_wasm_bg.wasm",
    "dag_chart_host": "node_modules/dag-ml-wasm/n4m_procedure_chart.mjs",
    "dag_procedure_results": "node_modules/dag-ml-wasm/procedure_results.mjs",
    "methods_dist_index": "node_modules/@nirs4all/methods/dist/index.js",
    "methods_wasm": "node_modules/@nirs4all/methods/dist/n4m.wasm",
}
SCOPE_TEXT = "DAG-ML terminal procedure chart on the raw archived input (initial full refit, fit-free package, PREDICT replay)"


class Refused(Exception):
    """A scope the owners or the projection refuse; recorded with its reason, never counted."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def brief(error: BaseException) -> str:
    """A refusal message that keeps both the owner's first line and the last line of its traceback."""
    text = f"{type(error).__name__}: {error}"
    return text if len(text) <= 900 else f"{text[:300]} [...] {text[-550:]}"


def write_report(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, allow_nan=False) + "\n")


def load_owner(dag_scripts: Path):
    """Import Methods qualification drivers with the pinned DAG-ML adapters."""
    from benchmarks.cross_binding.diagnostic_dag_source import use_dag_source

    use_dag_source(dag_scripts.parent)
    modules = {name: importlib.import_module(f"benchmarks.cross_binding.{name}") for name in OWNER_MODULES}
    return tuple(modules[name] for name in OWNER_MODULES)


def key_of(row: dict) -> str:
    return f"{row['method']}/{row['scope']}"


def eligible(inventory: dict, routes: tuple[str, ...]) -> list[dict]:
    """The rows the planner marked eligible on at least one route: raw-X procedures whose cell is still missing."""
    return [row for row in inventory["rows"]
            if any(row["routes"].get(route, {}).get("decision") == "eligible" for route in routes)]


def link_archive(view: Path, method: str, scenario: str, archive: Path) -> None:
    """Expose one sealed archive in the layout the owner's ``Scope`` reads, leaving its source untouched."""
    target = view / "runs" / "python-sdk" / "preview" / method / scenario
    target.mkdir(parents=True, exist_ok=True)
    link = target / "python-binding.n4a"
    link.unlink(missing_ok=True)
    link.symlink_to(archive.resolve())


def make_view(rows: list[dict], preview: Path, view: Path) -> Path:
    for row in rows:
        link_archive(view, row["method"], row["scope"], preview / row["archive"])
    return view


def read_members(path: Path) -> dict:
    """A sealed ``.n4a`` as its verified JSON members; each member is read as stored (Core re-serialises numbers)."""
    with zipfile.ZipFile(path) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        members = {m["path"]: archive.read(m["path"]) for m in manifest["members"]}
    for member in manifest["members"]:
        if sha256_bytes(members[member["path"]]) != member["sha256"]:
            raise ValueError(f"{path}: member {member['path']} differs from its manifest digest")
    return {"container_sha256": sha256_file(path), "dataset_member_sha256": sha256_bytes(members["dataset.json"]),
            "dataset_bytes": members["dataset.json"], "manifest": manifest,
            **{name: json.loads(members[f"{name}.json"]) for name in ("recipe", "run", "result")}}


# ---- values ---------------------------------------------------------------------------------------------------


def wire_float(value) -> float:
    """A typed wire number: NaN, Infinity and -Infinity travel as strings, a JSON null is NaN."""
    if isinstance(value, str):
        return TOKENS[value]
    return math.nan if value is None else float(value)


def same_value(left, right) -> bool:
    """Exact equality of two scalars: NaN equals NaN, and the sign of zero matters."""
    if isinstance(left, bool) or isinstance(right, bool):
        return left is right
    left, right = wire_float(left) if not isinstance(left, str) or left in TOKENS else left, \
        wire_float(right) if not isinstance(right, str) or right in TOKENS else right
    if isinstance(left, str) or isinstance(right, str):
        return left == right
    if math.isnan(left) or math.isnan(right):
        return math.isnan(left) and math.isnan(right)
    return left == right and math.copysign(1.0, left) == math.copysign(1.0, right)


def wire_equal(left, right) -> bool:
    """Structural equality of two typed JSON documents; numbers compare by value and sign, not by spelling."""
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(wire_equal(left[key], right[key]) for key in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(wire_equal, left, right))
    if isinstance(left, dict | list) or isinstance(right, dict | list):
        return False
    return same_value(left, right)


def native_values(output: dict) -> list:
    """The flat wire values of one typed procedure output, row-major."""
    if output["kind"] == "scalar":
        return [output["value"]]
    if output["kind"] == "double_matrix":
        return [cell for row in output["values"] for cell in row]
    return list(output["values"])


def method_params(method: str, params: dict) -> tuple[dict, dict]:
    """Split an archived recipe's parameters into the Methods constructor parameters and expectation witnesses.

    Some SDK diagnostic cases archive the value they expect next to the method parameters (``expected_*``). Those never
    reach a Methods call; any other parameter the constructor does not accept is a refusal, not a guess.
    """
    import inspect

    from n4m.roles import method_class

    constructor = method_class(method)
    signature = inspect.signature(constructor.__init__).parameters
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in signature.values()):
        return dict(params), {}
    accepted = {name for name in signature if name != "self"}
    extra = {name: value for name, value in params.items() if name not in accepted}
    if not all(name.startswith("expected_") for name in extra):
        raise Refused(f"parameters {sorted(set(extra))} are not Methods constructor parameters of {method}")
    arguments = {name: value for name, value in params.items() if name in accepted}
    if method == "diagnostics.hdbscan":
        # The archived C++ diagnostic node used C ABI ordinals and integer flags.
        if type(choice := arguments.get("selection_method")) is int:
            choices = constructor._enum_choices["selection_method"]
            if not 0 <= choice < len(choices):
                raise Refused(f"{method}: invalid archived selection_method {choice}")
            arguments["selection_method"] = choices[choice]
        if type(flag := arguments.get("allow_single_cluster")) is int:
            if flag not in (0, 1):
                raise Refused(f"{method}: invalid archived allow_single_cluster {flag}")
            arguments["allow_single_cluster"] = bool(flag)
    return arguments, extra


RANKING_COLUMNS = {
    "average_ranks": ("candidates", 2, 10),
    "friedman_statistic": ("summary", 4, 9),
    "friedman_p_value": ("summary", 8, 9),
}


def ranking_field(name: str, outputs: dict) -> tuple[dict, dict]:
    """Read the documented ranking.h column from the measured result."""
    native_name, column, width = RANKING_COLUMNS[name]
    source = outputs.get(native_name)
    if source is None or source["kind"] != "double_matrix":
        raise Refused(f"ranking result has no {native_name} matrix")
    rows = source["values"]
    if not rows or any(len(row) != width for row in rows) or (native_name == "summary" and len(rows) != 1):
        raise Refused(f"ranking {native_name} matrix does not match the C ABI shape")
    field = {"name": name, "kind": "double_matrix", "values": [[row[column]] for row in rows]}
    return field, {"native": native_name, "column": column, "basis": "declared ranking column"}


def project_fields(outputs: list[dict], archived: dict, method: str = "") -> dict:
    """Name, per archived SDK field, the one native output it is bit-equal to; refuse an unnamed or ambiguous one."""
    by_name = {output["name"]: output for output in outputs}
    aliases = ({"assignment_rows": "row_ind", "assignment_columns": "col_ind"}
               if method == "diagnostics.linear_sum_assignment" else {})
    mapping = {}
    for name, field in archived.items():
        values = field["values"]
        if field["dtype"].startswith("float"):
            # The Python SDK diagnostic field and the DAG procedure use different infinity spellings.
            infinity = {"inf": "Infinity", "-inf": "-Infinity"}
            values = [infinity.get(value, value) for value in values]
        if method == "model_selection.ranking" and name in RANKING_COLUMNS:
            column, mapping[name] = ranking_field(name, by_name)
            native = native_values(column)
            if len(native) != len(values) or not all(map(same_value, native, values)):
                raise Refused(f"archived ranking field {name} differs from its declared C ABI column")
            continue
        native_name = aliases.get(name, name)
        if name in aliases or native_name in by_name:
            native = native_values(by_name[native_name]) if native_name in by_name else None
            basis = "declared assignment field" if name in aliases else "same name"
            if native is None or len(native) != len(values) or not all(map(same_value, native, values)):
                raise Refused(f"archived field {name} differs from native output {native_name} ({basis})")
            mapping[name] = {"native": native_name, "basis": basis}
            continue
        candidates = [output["name"] for output in outputs
                      if len(native_values(output)) == len(values) and all(map(same_value, native_values(output), values))]
        if len(candidates) != 1:
            raise Refused(f"archived field {name} equals {len(candidates)} native outputs {candidates}")
        mapping[name] = {"native": candidates[0], "basis": "unique bit-equal native output"}
    return mapping


def field_from_output(output: dict, template: dict) -> dict:
    """Re-express a native output in the archived field's dtype and shape (exact cast; a lossy one is refused)."""
    native, dtype, shape = native_values(output), template["dtype"], list(template["shape"])
    if len(native) != math.prod(shape):
        raise Refused(f"{output['name']}: {len(native)} values cannot fill the archived shape {shape}")
    if dtype.startswith(("int", "uint")):
        import numpy as np

        limits = np.iinfo(dtype)
        values = []
        for value in native:
            try:
                # The procedure wire can store exact int64 values as decimal text.
                number = int(value) if isinstance(value, (int, str)) else wire_float(value)
            except ValueError:
                number = wire_float(value)
            if (isinstance(number, float) and not number.is_integer()) or not limits.min <= number <= limits.max:
                raise Refused(f"{output['name']}: a non-integer or out-of-range value cannot be an {dtype} field")
            values.append(int(number))
    else:
        numbers = [wire_float(value) for value in native]
        values = [None if math.isnan(v) else str(v) if math.isinf(v) else v for v in numbers]
    return {"dtype": dtype, "shape": shape, "values": values}


def project_output(template_output: dict, projection: dict, outputs: list[dict]) -> dict:
    """The diagnostic output of a host: the archived output with every field projected from a native output."""
    by_name = {output["name"]: output for output in outputs}
    fields = {}
    for name, template in template_output["fields"].items():
        if template_output.get("operation") == "model_selection.ranking" and name in RANKING_COLUMNS:
            output, expected_mapping = ranking_field(name, by_name)
            if projection[name] != expected_mapping:
                raise Refused(f"ranking field {name} does not declare its C ABI column")
        else:
            output = by_name[projection[name]["native"]]
        fields[name] = field_from_output(output, template)
        if not all(map(same_value, fields[name]["values"], template["values"])) or fields[name]["dtype"] != template["dtype"]:
            raise Refused(f"projected field {name} differs from the archived Python SDK field")
    return {**template_output, "fields": fields}


# ---- reference ------------------------------------------------------------------------------------------------


def provenance(args: argparse.Namespace, raw) -> dict:
    """The DAG-ML wheel and source the owner harness runs: the wheel's own extension, the source files and commit."""
    package = Path(raw.dag_ml.__file__).resolve().parent
    extension = next(package.glob("_dag_ml*.so"))
    with zipfile.ZipFile(args.dag_wheel) as wheel:
        wheel_extension = sha256_bytes(wheel.read(f"dag_ml/{extension.name}"))
    root = args.dag_scripts.resolve().parent
    if wheel_extension != sha256_file(extension):
        raise SystemExit("the imported DAG-ML extension is not the one of the pinned wheel")
    if (root / ".git").exists():
        revision = subprocess.check_output(["git", "-C", root, "rev-parse", "HEAD"], text=True).strip()
        requested = subprocess.check_output(
            ["git", "-C", root, "rev-parse", f"{args.dag_commit}^{{commit}}"], text=True
        ).strip()
        dirty = subprocess.check_output(["git", "-C", root, "status", "--porcelain"], text=True)
        if revision != requested or dirty:
            raise SystemExit(f"{root} must be a clean checkout at DAG-ML {args.dag_commit}")
    elif not root.name.endswith(args.dag_commit):
        raise SystemExit(f"{root} is not the source export of DAG-ML {args.dag_commit}")
    methods_root = Path(__file__).resolve().parent
    qualification_files = (*OWNER_MODULES, "diagnostic_dag_source", Path(__file__).stem)
    qualification_hashes = {f"benchmarks/cross_binding/{name}.py": sha256_file(methods_root / f"{name}.py")
                            for name in qualification_files}
    files = {f"examples/adapters/{name}": sha256_file(root / "examples" / "adapters" / name) for name in ADAPTERS}
    return {"dag_ml_version": raw.dag_ml.__version__, "dag_ml_module": str(package / "__init__.py"),
            "dag_source_commit": args.dag_commit, "dag_source_dirty": False,
            "dag_wheel_sha256": sha256_file(args.dag_wheel), "dag_extension_sha256": wheel_extension,
            "dag_files_sha256": files, "qualification_files_sha256": qualification_hashes}


def reference(args: argparse.Namespace) -> int:
    raw, terminal, _ = load_owner(args.dag_scripts)
    inventory = json.loads(args.inventory.read_bytes())
    rows = eligible(inventory, HOST_ROUTES)
    view = make_view(rows, args.preview, args.work / "view")
    runtime = terminal.MethodsProcedureHost(raw.CONTROLLER, {}).runtime
    if runtime["library_sha256"] != inventory["expected_methods_library_sha256"] or not runtime["revision"].startswith(
            args.expect_revision):
        raise SystemExit(f"the Python host loaded {runtime['library_sha256']} at {runtime['revision']}")
    admitted = raw.admitted_procedures()
    report = {"schema": REFERENCE_SCHEMA, "methods_runtime": runtime, "provenance": provenance(args, raw), "scopes": {}}
    for row in rows:
        key = key_of(row)
        try:
            scope = raw.Scope(view, "preview", row["method"], row["scope"])
            if scope.dataset_identity["fingerprint"] != row["dataset_sha256"]:
                raise Refused("the archived dataset bytes differ from the matrix's")
            params, expectations = method_params(row["method"], scope.params)
            envelope = scope.envelope()
            dsl = raw.build_dsl(envelope, row["method"], params)
            manifests = raw.manifest(dsl, runtime["controller_version"], admitted)
            host = terminal.MethodsProcedureHost(raw.CONTROLLER, scope.rows)
            try:
                outcome = raw.capture(host, dsl, envelope, manifests, scope.ids,
                                      f"package:diagnostic-hosts.{row['method']}.{row['scope']}")
            except Exception as error:
                raise Refused(brief(error)) from error
            package, record = outcome["initial_full_refit_package"], outcome["procedure_record"]
            raw.dag_ml.validate_initial_full_refit_procedure_record_json(json.dumps(record), json.dumps(package))
            (result,) = record["procedure_results"]
            report["scopes"][key] = {
                "status": "measured", "method": row["method"], "scope": row["scope"],
                "result_fingerprint": result["result_fingerprint"], "record_fingerprint": record["record_fingerprint"],
                "package_fingerprint": package["package_fingerprint"],
                "input_data_identity_fingerprints": [i["identity_fingerprint"] for i in record["input_data_identities"]],
                "outputs": result["outputs"], "projection": project_fields(result["outputs"], scope.archived, row["method"]),
                "dsl": dsl, "manifests": manifests, "envelope": envelope, "params": params,
                "expectation_params": expectations, "sample_ids": scope.ids,
                "dataset_sha256": scope.dataset_identity["fingerprint"], "dataset_identity": scope.dataset_identity,
                "primary_archive": row["archive"], "primary_archive_sha256": row["archive_sha256"],
            }
        except Refused as refusal:
            report["scopes"][key] = {"status": "refused", "method": row["method"], "scope": row["scope"],
                                     "refusal": str(refusal)}
    write_report(args.out, report)
    counts = {status: sum(item["status"] == status for item in report["scopes"].values())
              for status in ("measured", "refused")}
    print(json.dumps(counts))
    return 0


# ---- hosts ----------------------------------------------------------------------------------------------------


def host_scope(owner, host: str, record: dict, scope, work: Path, version: str, python_runtime: dict) -> dict:
    """Run one scope on one live Octave or R host through the DAG chart; return the typed result and its checks."""
    import numpy as np
    from n4m.roles import method_class

    _, terminal, hosts = owner
    started = time.perf_counter()
    dsl, manifests = hosts.host_recipe(host, record["dsl"], record["manifests"], version)
    directory = work / f"{host}-{record['method']}-{record['scope']}"
    shutil.rmtree(directory, ignore_errors=True)
    config = hosts.host_config(host, manifests[0], scope, directory)
    source = config["source"]
    with hosts.HostWorker(host, config, directory) as worker:
        runtime = worker.runtime
        if (runtime["controller_version"] != version or runtime["library_sha256"] != python_runtime["library_sha256"]
                or Path(runtime["library"]).resolve() != Path(python_runtime["library_path"]).resolve()):
            raise SystemExit(f"{host} loaded another Methods library: {runtime}")
        outcome = hosts.capture(worker, dsl, record["envelope"], manifests, scope.ids,
                                f"package:diagnostic-hosts.{host}.{record['method']}.{record['scope']}")
        package, procedure = outcome["initial_full_refit_package"], outcome["procedure_record"]
        fit_free = (len(worker.calls) == 1 and worker.artifact_calls == [] and package["outputs"] == []
                    and package["artifacts"] == [] and package["raw_artifact_payloads"] == {}
                    and package["data_identities"] == [])
        hosts.dag_ml.validate_initial_full_refit_procedure_record_json(json.dumps(procedure), json.dumps(package))
        (result,) = procedure["procedure_results"]
        cohort = terminal.envelope_with_cohort(record["envelope"], scope.ids, record["envelope"]["data_content_fingerprint"])
        replay = hosts.dag_ml.replay_initial_full_refit_in_process(
            json.dumps(package), cohort, worker.operator, {}, [o["output_id"] for o in package["procedure_outputs"]],
            f"run:diagnostic-hosts.{host}.predict", artifact_callback=worker.artifact)
    (replayed,) = replay["replay_outcome"]["procedure_results"]
    rows = np.vstack([scope.rows[sample] for sample in replayed["sample_ids"]])
    direct = terminal.procedure_outputs(method_class(record["method"])(**record["params"]).run(rows))
    identities = [i["identity_fingerprint"] for i in procedure["input_data_identities"]]
    checks = {
        "result_fingerprint_equals_python_reference": result["result_fingerprint"] == record["result_fingerprint"],
        "input_identities_equal_python_reference": identities == record["input_data_identity_fingerprints"],
        "fit_free": fit_free,
        "predict_replay_equals_direct_methods": replayed["outputs"] == direct and replayed["phase"] == "PREDICT",
    }
    if record.get("outputs") is not None:
        checks["outputs_equal_python_reference"] = wire_equal(result["outputs"], record["outputs"])
    return {
        "schema": HOST_SCHEMA, "route": host, "status": "measured", "method": record["method"], "scope": record["scope"],
        "runtime": runtime, "outputs": result["outputs"], "result_fingerprint": result["result_fingerprint"],
        "record_fingerprint": procedure["record_fingerprint"], "package_fingerprint": package["package_fingerprint"],
        "input_data_identity_fingerprints": identities,
        "input_f64le_sha256": source.get("sha256", source.get("rows", {}).get("sha256")),
        "elapsed_ms": (time.perf_counter() - started) * 1000.0, "checks": checks,
    }


def selected_rows(args: argparse.Namespace, route: str) -> list[dict]:
    """Only the cells the matrix still lacks on this route: a covered cell is never re-run."""
    rows = eligible(json.loads(args.inventory.read_bytes()), (route,))
    if args.scope:
        rows = [row for row in rows if key_of(row) in set(args.scope)]
    return rows


def summarise(route: str, results: dict) -> int:
    measured = [r for r in results["scopes"].values() if r["status"] == "measured"]
    failed = [key for key, r in results["scopes"].items() if r["status"] == "measured" and not all(r["checks"].values())]
    print(json.dumps({"route": route, "measured": len(measured), "refused": len(results["scopes"]) - len(measured),
                      "failed_checks": failed}))
    return 1 if failed else 0


def host_python(args: argparse.Namespace) -> int:
    owner = load_owner(args.dag_scripts)
    raw, _, hosts = owner
    references = json.loads(args.reference.read_bytes())
    rows = selected_rows(args, args.route)
    view = make_view(rows, args.preview, args.work / "view")
    python_runtime = references["methods_runtime"]
    version = hosts.runtime_version(args.route, python_runtime)
    results = {"schema": HOST_SCHEMA, "route": args.route, "controller_version": version,
               "provenance": references["provenance"], "scopes": {}}
    for row in rows:
        key, record = key_of(row), references["scopes"][key_of(row)]
        if record["status"] != "measured":
            results["scopes"][key] = {"status": "refused", "refusal": record["refusal"], "basis": "python reference"}
            continue
        scope = raw.Scope(view, "preview", record["method"], record["scope"])
        try:
            results["scopes"][key] = host_scope(owner, args.route, record, scope, args.work, version, python_runtime)
        except Refused as refusal:
            results["scopes"][key] = {"status": "refused", "refusal": str(refusal)}
        except Exception as error:  # noqa: BLE001 - the owner host's own refusal is the outcome.
            results["scopes"][key] = {"status": "refused", "refusal": brief(error)}
    write_report(args.out, results)
    return summarise(args.route, results)


def wasm_request(args: argparse.Namespace, cases: list[dict], mode: str, seal_dir: Path | None) -> dict:
    expect = {name: sha256_file(args.core_wasm_dir / relative) for name, relative in WASM_MODULES.items()}
    expect.update(node_version=args.node_version, methods_revision=args.expect_revision_full)
    request = {"schema": WASM_REQUEST_SCHEMA, "mode": mode,
               "runtime": {"core_wasm_dir": str(args.core_wasm_dir), "core_revision": args.core_revision, "expect": expect},
               "cases": cases}
    if seal_dir is not None:
        request["seal_dir"] = str(seal_dir)
    return request


def run_wasm(args: argparse.Namespace, request: dict, directory: Path) -> dict:
    """One Node process runs the whole request; the driver's refusal of the runtime or the request is fatal."""
    directory.mkdir(parents=True, exist_ok=True)
    request_path, result_path = directory / "request.json", directory / "result.json"
    request_path.write_text(json.dumps(request, allow_nan=False) + "\n")
    completed = subprocess.run([args.node, str(WASM_DRIVER), "--request", str(request_path), "--out", str(result_path)],
                               capture_output=True, text=True, check=False)
    (directory / "driver.log").write_text(completed.stdout + completed.stderr)
    if completed.returncode:
        raise SystemExit(f"the Core WASM driver exited {completed.returncode}: {completed.stderr[-1500:]}")
    return json.loads(result_path.read_text())


def chart_package_id(route: str, method: str, scope: str) -> str:
    """The package id of a chart case. DAG-ML identifiers hold 128 bytes and its PREDICT replay id adds 12 (``run:`` and
    ``.predict``), so a Rust id takes the short prefix; any longer id is refused before a run."""
    identifier = f"{'package:dh' if route in RUST_LINKAGE else 'package:diagnostic-hosts'}.{route}.{method}.{scope}"
    if len(identifier.encode()) > 116:
        raise SystemExit(f"{identifier}: the PREDICT replay id of this package would exceed 128 bytes")
    return identifier


def chart_cases(raw, records: dict[str, dict], view: Path, directory: Path, route: str) -> list[dict]:
    """The request cases of the reference scopes, for the Core WASM and Core Rust drivers (one form): exact DSL and envelope
    texts and a binary64 input sidecar."""
    import numpy as np

    cases = []
    (directory / "x").mkdir(parents=True, exist_ok=True)
    for key, record in records.items():
        scope = raw.Scope(view, "preview", record["method"], record["scope"])
        sidecar = directory / "x" / f"{record['method']}__{record['scope']}.f64le"
        sidecar.write_bytes(np.ascontiguousarray(scope.x, dtype="<f8").tobytes())
        cases.append({
            "id": key, "method": record["method"], "params": record["params"], "sample_ids": record["sample_ids"],
            "x": {"shape": list(scope.x.shape), "f64le_file": str(sidecar), "sha256": sha256_file(sidecar)},
            "dsl_text": json.dumps(record["dsl"]), "envelope_text": json.dumps(record["envelope"]),
            "package_id": chart_package_id(route, record["method"], record["scope"]),
            "dataset_identity": record["dataset_identity"],
            "python_reference": ({"result_fingerprint": record["result_fingerprint"],
                                  "record_fingerprint": record["record_fingerprint"],
                                  "input_data_identity_fingerprints": record["input_data_identity_fingerprints"],
                                  "outputs": record["outputs"]} if "outputs" in record else None),
            "python_refusal": None,
        })
    return cases


def wasm_scope_result(case: dict, record: dict, runtime: dict, sidecar_sha256: str) -> dict:
    """The driver's case in the host-result schema; the equality checks are recomputed here, not taken on trust."""
    checks = case["checks"]
    return {
        "schema": HOST_SCHEMA, "route": "js_wasm", "status": "measured", "method": record["method"],
        "scope": record["scope"], "runtime": runtime, "outputs": case["outputs"],
        "result_fingerprint": case["result_fingerprint"], "record_fingerprint": case["record_fingerprint"],
        "package_fingerprint": case["package_fingerprint"],
        "input_data_identity_fingerprints": case["input_data_identity_fingerprints"],
        "input_f64le_sha256": sidecar_sha256, "elapsed_ms": case["elapsed_ms"], "sealed_chart": case["sealed_chart"],
        "checks": {
            "result_fingerprint_equals_python_reference":
                checks["python_result_fingerprint_equal"] and case["result_fingerprint"] == record["result_fingerprint"],
            "outputs_equal_python_reference":
                checks["python_reference_outputs_equal"] and wire_equal(case["outputs"], record["outputs"]),
            "input_identities_equal_python_reference":
                checks["python_input_identities_equal"]
                and case["input_data_identity_fingerprints"] == record["input_data_identity_fingerprints"],
            "fit_free": checks["fit_free"],
            "predict_replay_equals_direct_methods": checks["predict_replay_in_cohort_order_equal_direct"],
            "direct_methods_wasm_equal": checks["direct_methods_wasm_equal"],
            "sealed_record_equals_run_record": checks["sealed_record_equals_run_record"],
        },
    }


def host_wasm(args: argparse.Namespace) -> int:
    raw = load_owner(args.dag_scripts)[0]
    references = json.loads(args.reference.read_bytes())
    rows = selected_rows(args, "js_wasm")
    view = make_view(rows, args.preview, args.work / "view")
    directory = args.work / "wasm"
    results = {"schema": HOST_SCHEMA, "route": "js_wasm", "provenance": references["provenance"], "scopes": {}}
    measured = {}
    for row in rows:
        record = references["scopes"][key_of(row)]
        if record["status"] == "measured":
            measured[key_of(row)] = record
        else:
            results["scopes"][key_of(row)] = {"status": "refused", "basis": "python reference",
                                              "refusal": record["refusal"]}
    if measured:
        cases = chart_cases(raw, measured, view, directory, "js_wasm")
        sidecars = {case["id"]: case["x"]["sha256"] for case in cases}
        driven = run_wasm(args, wasm_request(args, cases, "run", directory / "sealed"), directory)
        results["controller_version"] = driven["runtime"]["controller_version"]
        for case in driven["cases"]:
            if case["status"] != "measured":
                results["scopes"][case["id"]] = {"status": "refused", "refusal": case["refusal"],
                                                 "refusal_source": case["refusal_source"]}
            else:
                results["scopes"][case["id"]] = wasm_scope_result(
                    case, measured[case["id"]], driven["runtime"], sidecars[case["id"]])
    write_report(args.out, results)
    return summarise("js_wasm", results)


# ---- Core Rust hosts ------------------------------------------------------------------------------------------


def route_map(items: list[str] | None, option: str) -> dict[str, str]:
    """``ROUTE=VALUE`` options of the Rust routes; any other route or a repeated one is refused."""
    mapped = {}
    for item in items or ():
        route, _, value = item.partition("=")
        if route not in RUST_LINKAGE or not value or route in mapped:
            raise SystemExit(f"{option}: expected one ROUTE=VALUE per Rust route ({sorted(RUST_LINKAGE)}), got {item!r}")
        mapped[route] = value
    return mapped


def sealed_name(case_id: str) -> str:
    """The file name the Rust driver seals a case id under: every character outside ``[A-Za-z0-9._-]`` becomes ``_``."""
    return "".join(c if c.isascii() and (c.isalnum() or c in "._-") else "_" for c in case_id)


def refuse_colliding_ids(ids: list[str]) -> None:
    """Two case ids that share one sealed chart name would overwrite each other's chart: refuse before any run."""
    seen: dict[str, str] = {}
    for case_id in ids:
        if (other := seen.setdefault(sealed_name(case_id), case_id)) != case_id:
            raise SystemExit(f"case ids {other!r} and {case_id!r} map to the same sealed chart {sealed_name(case_id)!r}")


def rust_expectations(args: argparse.Namespace, route: str, runtime: dict) -> dict:
    """The exact binaries a Rust run must use, from the Python reference's Methods runtime and the pinned driver digest.

    A library or driver whose digest differs from the pin is refused here, before the driver is started.
    """
    drivers, digests = route_map(args.rust_driver, "--rust-driver"), route_map(args.expect_driver_sha256, "--expect-driver-sha256")
    if route not in drivers or route not in digests:
        raise SystemExit(f"{route}: --rust-driver and --expect-driver-sha256 are required")
    driver, library = Path(drivers[route]), args.methods_library
    for label, path, digest in (("driver", driver, digests[route]), ("Methods library", library, runtime["library_sha256"])):
        if sha256_file(path) != digest:
            raise SystemExit(f"the {label} {path} is not the expected {digest}")
    return {"driver": driver, "driver_sha256": digests[route], "library": library, "library_sha256": runtime["library_sha256"],
            "revision": runtime["revision"], "controller_version": runtime["controller_version"]}


def rust_case(case: dict) -> dict:
    """A request case without its empty Python reference: the driver counts a null ``python_reference`` as a reference that
    is present, and then reports every comparison with it as false, so the key must be absent."""
    return {key: value for key, value in case.items() if not (key.startswith("python_") and value is None)}


def rust_request(args: argparse.Namespace, expected: dict, cases: list[dict], mode: str, seal_dir: Path | None) -> dict:
    refuse_colliding_ids([case["id"] for case in cases])
    request = {"schema": RUST_REQUEST_SCHEMA, "mode": mode,
               "runtime": {"methods_library": str(expected["library"].resolve()), "core_revision": args.core_revision,
                           "expect": {"library_sha256": expected["library_sha256"], "methods_revision": expected["revision"],
                                      "controller_version": expected["controller_version"]}},
               "cases": [rust_case(case) for case in cases]}
    if seal_dir is not None:
        request["seal_dir"] = str(seal_dir)
    return request


def run_rust(route: str, expected: dict, request: dict, directory: Path) -> dict:
    """One driver process runs the whole request; a refusal of the runtime or of the request is fatal, never a measurement."""
    directory.mkdir(parents=True, exist_ok=True)
    request_path, result_path = directory / "request.json", directory / "result.json"
    request_path.write_text(json.dumps(request, allow_nan=False) + "\n")
    result_path.unlink(missing_ok=True)
    completed = subprocess.run([str(expected["driver"]), "--request", str(request_path), "--out", str(result_path)],
                               capture_output=True, text=True, check=False)
    (directory / "driver.log").write_text(completed.stdout + completed.stderr)
    if completed.returncode:
        raise SystemExit(f"the Core Rust driver ({route}) exited {completed.returncode}: {completed.stderr[-1500:]}")
    result = json.loads(result_path.read_text())
    if result.get("schema") != RUST_RESULT_SCHEMA or result.get("mode") != request["mode"]:
        raise SystemExit(f"the Core Rust driver ({route}) answered another schema or mode")
    check_rust_runtime(route, expected, result["runtime"])
    return result


def check_rust_runtime(route: str, expected: dict, runtime: dict) -> None:
    """The runtime the driver attests must be the pinned library, in this route's linkage, signed by the pinned driver."""
    methods = runtime["methods"]
    signed = (f"n4m-abi-{methods['abi']}+methods-{methods['version']}+rev.{methods['revision']}"
              f"+lib-sha256.{methods['library_sha256']}")
    problems = [name for name, ok in {
        "linkage": runtime["linkage"] == methods["linkage"] == RUST_LINKAGE[route],
        "library digest": methods["library_sha256"] == expected["library_sha256"],
        "library file": Path(methods["source_library_path"]).resolve() == expected["library"].resolve(),
        "revision": methods["revision"] == expected["revision"],
        "signed controller version": signed == methods["controller_version"] == runtime["controller_version"]
                                     == expected["controller_version"],
        "controller id": runtime["controller_id"] == attestation.CONTROLLER_ID,
        "driver": runtime["driver"]["sha256"] == expected["driver_sha256"]
                  and Path(runtime["driver"]["path"]).resolve() == expected["driver"].resolve(),
    }.items() if not ok]
    if problems:
        raise SystemExit(f"{route}: the attested Rust runtime differs from the pins ({', '.join(problems)}): {runtime}")


def chart_attestation(case: dict, result: dict, runtime: dict, expected: dict, effective_input: str, dataset_sha256: str,
                      sample_ids: list[str], package_id: str) -> dict[str, bool]:
    """Read the sealed chart of one measured case back and compare it with independent expectations."""
    sealed = case["sealed_chart"]
    try:
        chart = attestation.read_chart(Path(sealed["path"]), sealed["sha256"])
        checks = attestation.attest(
            chart, controller_version=expected["controller_version"], controller_id=runtime["controller_id"],
            effective_input=effective_input, dataset_sha256=dataset_sha256, sample_ids=sample_ids, package_id=package_id,
            result_fingerprint=result["result_fingerprint"], record_fingerprint=result["record_fingerprint"])
    except (OSError, ValueError, KeyError) as error:
        return {"sealed_chart_readable": False, "sealed_chart_error": brief(error)}
    return {"sealed_chart_readable": True, **checks}


def rust_scope_result(route: str, case: dict, record: dict, runtime: dict, expected: dict, scope, sidecar_sha256: str,
                      dataset_sha256: str, package_id: str) -> dict:
    """The driver's case in the host-result schema. Equality checks are recomputed here, never taken on trust."""
    checks = case["checks"]
    effective = attestation.effective_input_digest(scope.ids, scope.x)
    return {
        "schema": HOST_SCHEMA, "route": route, "status": "measured", "method": record["method"], "scope": record["scope"],
        "runtime": runtime, "outputs": case["outputs"], "result_fingerprint": case["result_fingerprint"],
        "record_fingerprint": case["record_fingerprint"], "package_fingerprint": case["package_fingerprint"],
        "input_data_identity_fingerprints": case["input_data_identity_fingerprints"], "input_f64le_sha256": sidecar_sha256,
        "effective_input": case["effective_input"], "elapsed_ms": case["elapsed_ms"], "sealed_chart": case["sealed_chart"],
        "checks": {
            "result_fingerprint_equals_python_reference":
                checks["python_result_fingerprint_equal"] and case["result_fingerprint"] == record["result_fingerprint"],
            "outputs_equal_python_reference":
                checks["python_reference_outputs_equal"] and wire_equal(case["outputs"], record["outputs"]),
            "input_identities_equal_python_reference":
                checks["python_input_identities_equal"]
                and case["input_data_identity_fingerprints"] == record["input_data_identity_fingerprints"],
            "fit_free": checks["fit_free"],
            "predict_replay_equals_direct_methods": checks["predict_replay_in_cohort_order_equal_direct"],
            "direct_methods_equal": checks["direct_methods_equal"],
            "sealed_record_equals_run_record": checks["sealed_record_equals_run_record"],
            "effective_input_equals_archived_rows": case["effective_input"] == effective,
            **chart_attestation(case, case, runtime, expected, effective, dataset_sha256, scope.ids, package_id),
        },
    }


def host_rust(args: argparse.Namespace) -> int:
    raw = load_owner(args.dag_scripts)[0]
    references = json.loads(args.reference.read_bytes())
    route, rows = args.route, selected_rows(args, args.route)
    expected = rust_expectations(args, route, references["methods_runtime"])
    view = make_view(rows, args.preview, args.work / "view")
    directory = args.work / route
    results = {"schema": HOST_SCHEMA, "route": route, "provenance": references["provenance"], "scopes": {}}
    measured = {}
    for row in rows:
        record = references["scopes"][key_of(row)]
        if (beyond := attestation.operands_beyond_x(json.loads(read_members(args.preview / row["archive"])["dataset_bytes"]))):
            results["scopes"][key_of(row)] = {"status": "refused", "basis": "named role",
                                              "refusal": f"the archived case carries operands a chart does not bind: {beyond}"}
        elif record["status"] == "measured":
            measured[key_of(row)] = record
        else:
            results["scopes"][key_of(row)] = {"status": "refused", "basis": "python reference", "refusal": record["refusal"]}
    if measured:
        cases = chart_cases(raw, measured, view, directory, route)
        sidecars = {case["id"]: case["x"]["sha256"] for case in cases}
        packages = {case["id"]: case["package_id"] for case in cases}
        driven = run_rust(route, expected, rust_request(args, expected, cases, "run", directory / "sealed"), directory)
        results["runtime"], results["controller_version"] = driven["runtime"], driven["runtime"]["controller_version"]
        rows_by_key = {key_of(row): row for row in rows}
        for case in driven["cases"]:
            record = measured[case["id"]]
            if case["status"] != "measured":
                results["scopes"][case["id"]] = {"status": "refused", "refusal": case["refusal"],
                                                 "refusal_source": case["refusal_source"]}
                continue
            scope = raw.Scope(view, "preview", record["method"], record["scope"])
            results["scopes"][case["id"]] = rust_scope_result(
                route, case, record, driven["runtime"], expected, scope, sidecars[case["id"]],
                rows_by_key[case["id"]]["dataset_sha256"], packages[case["id"]])
    write_report(args.out, results)
    return summarise(route, results)


# ---- seal -----------------------------------------------------------------------------------------------------


def host_description(route: str, runtime: dict) -> str:
    if route == "js_wasm":
        return f"Node {runtime['node_version']} · Core JS/WASM {runtime['core_revision'][:8]}"
    if route in RUST_LINKAGE:
        return (f"Core Rust {runtime['core_crate_version']} ({runtime['core_revision']}) · {runtime['linkage']} libn4m "
                f"{runtime['methods']['abi']}")
    if route == "octave":
        return f"GNU Octave {runtime['octave']}"
    return str(runtime["r"])  # the host's own banner, e.g. "R version 4.3.3 (2024-02-29)"


def counted_runtime(route: str, ref: dict, host: dict, primary: dict, reference_archive: dict, evidence: dict,
                    input_sha256: str) -> dict:
    """The run record of one counted archive: what ran, where, on which bytes, and what it was checked against."""
    p_runtime = primary["run"]["runtime"]
    methods, base, host_runtime = evidence["methods_runtime"], evidence["provenance"], host["runtime"]
    runtime = {
        "route_id": BY_BINDING[route].run_id,
        "sdk": "dag-ml", "sdk_version": base["dag_ml_version"], "execution_api": EXECUTION_API,
        "entrypoint": ("Core runProcedureCharts + reproduceProcedureChartResults" if route == "js_wasm"
                       else "Core run_procedure_charts + replay_procedure_charts + reproduce_procedure_chart_results"
                       if route in RUST_LINKAGE
                       else "dag_ml.execute_phase_in_process(REFIT) + replay_initial_full_refit_in_process(PREDICT)"),
        "dag_version": base["dag_ml_version"], "dag_source_commit": base["dag_source_commit"],
        "dag_source_dirty": base["dag_source_dirty"], "dag_wheel_sha256": base["dag_wheel_sha256"],
        "dag_extension_sha256": base["dag_extension_sha256"], "dag_files_sha256": base["dag_files_sha256"],
        "methods_revision": p_runtime["methods_revision"],
        "methods_version": (host_runtime["methods"]["version"] if route == "js_wasm" or route in RUST_LINKAGE
                            else host_runtime.get("methods_version") or methods["version"]),
        "dataset_sha256": primary["dataset_member_sha256"],
        "effective_input_raw_f64le_sha256": {"x": input_sha256},
        "matched_python_sdk": {
            "binding_archive_sha256": primary["container_sha256"],
            "reference_archive_sha256": reference_archive["container_sha256"],
            "methods_revision": p_runtime["methods_revision"],
            "methods_library_sha256": p_runtime["methods_library_sha256"],
            "python_sdk_version": p_runtime["sdk_version"],
        },
        "procedure": {
            "operator": f"n4m:{ref['method']}", "params": ref["params"], "expectation_params": ref["expectation_params"],
            "result_fingerprint": host["result_fingerprint"], "record_fingerprint": host["record_fingerprint"],
            "package_fingerprint": host["package_fingerprint"],
            "input_data_identity_fingerprints": host["input_data_identity_fingerprints"],
            "controller_version": host_runtime.get("controller_version"),
        },
        "python_dag_reference": {
            "result_fingerprint": ref["result_fingerprint"], "record_fingerprint": ref["record_fingerprint"],
            "package_fingerprint": ref["package_fingerprint"], "methods_runtime": methods,
        },
        "field_projection": ref["projection"], "checks": host["checks"],
        "host_runtime": host_runtime, "host_description": host_description(route, host_runtime),
        "timing_scope": "One initial full refit and one fit-free PREDICT replay of the procedure chart through the host",
    }
    if "qualification_files_sha256" in base:
        runtime["qualification_files_sha256"] = base["qualification_files_sha256"]
    if route == "js_wasm":
        runtime.update(methodsWasmSha256=host_runtime["methods"]["wasm_sha256"],
                       coreWasmSha256=host_runtime["modules"]["core_native_wasm"]["sha256"],
                       coreSdkModuleSha256=host_runtime["modules"]["core_index"]["sha256"],
                       methodsModuleSha256=host_runtime["modules"]["methods_dist_index"]["sha256"],
                       node=host_runtime["node_version"], core_revision=host_runtime["core_revision"],
                       sealed_chart_sha256=host["sealed_chart"]["sha256"])
    elif route in RUST_LINKAGE:
        native = host_runtime["methods"]
        runtime.update(methods_binding_linkage=RUST_LINKAGE[route], native_library_sha256=native["library_sha256"],
                       methods_library_sha256=native["library_sha256"], native_library=native["source_library_path"],
                       build_profile="dev-release", controller_id=host_runtime["controller_id"],
                       core_version=host_runtime["core_crate_version"], core_revision=host_runtime["core_revision"],
                       driver_sha256=host_runtime["driver"]["sha256"], effective_input=host["effective_input"],
                       sealed_chart_sha256=host["sealed_chart"]["sha256"])
    else:
        runtime.update(native_library_sha256=host_runtime["library_sha256"],
                       methods_library_sha256=host_runtime["library_sha256"], native_library=host_runtime["library"],
                       build_profile="dev-release")
    return runtime


def counted_case(row: dict, ref: dict, hosts: dict[str, dict], preview: Path, evidence: dict) -> dict:
    """One case with one run per sealed host: every field projected from the host's own native output."""
    import numpy as np

    from benchmarks.cross_binding.run_r_diagnostic_cohort import (
        comparison,
        decode_tensor,
        member_sha256,
    )

    primary = read_members(preview / row["archive"])
    reference_archive = read_members(preview / row["archive"].replace("python-binding.n4a", "python-reference.n4a"))
    if primary["container_sha256"] != row["archive_sha256"] or primary["container_sha256"] != ref["primary_archive_sha256"]:
        raise ValueError(f"{key_of(row)}: the primary archive is not the one the matrix measured")
    inputs = json.loads(primary["dataset_bytes"])
    if member_sha256(inputs) != primary["dataset_member_sha256"]:
        raise ValueError(f"{key_of(row)}: the sealed dataset would differ from the archived bytes")
    input_sha256 = sha256_bytes(np.ascontiguousarray(decode_tensor(inputs["fit"]["x"]), dtype="<f8").tobytes())
    (primary_output,) = primary["result"]["outputs"]
    (reference_output,) = reference_archive["result"]["outputs"]
    node = primary["recipe"]["pipeline"][0]
    runs, comparisons = [], []
    for binding, host in hosts.items():
        route = BY_BINDING[binding]
        if host["input_f64le_sha256"] != input_sha256:
            raise Refused(f"{binding}: the host did not receive the archived input rows bit for bit")
        output = project_output(primary_output, ref["projection"], host["outputs"])
        runs.append({
            "id": route.run_id, "mode": "in-n4a", "role": "binding", "outputs": [output],
            "runtime": counted_runtime(binding, ref, host, primary, reference_archive, evidence, input_sha256),
            "metrics": {"elapsed_ms": host["elapsed_ms"]},
            "recipe": {
                "language": route.language, "profile": PROFILE, "engine": ENGINE, "scope": SCOPE_TEXT,
                "pipeline": [{
                    "id": "diagnostic", "kind": "chart", "operator": f"n4m:{ref['method']}",
                    "implementation": route.implementation, "role": "binding", "entry": ref["method"],
                    "label": node.get("label", ref["scope"]), "parameters": node["parameters"],
                    "procedure_params": ref["params"],
                }],
                "dag_recipe": {"dsl": ref["dsl"], "training_envelope": ref["envelope"]},
            },
        })
        for operand, archive, label in ((primary_output, primary, "binding"), (reference_output, reference_archive, "reference")):
            comparisons += [dict(edge, right_archive_sha256=archive["container_sha256"])
                            for edge in comparison(output, operand, f"{route.kind}_vs_python_sdk_{label}", route.run_id,
                                                   f"python-sdk-{label}")]
    return {"id": ref["scope"], "inputs": inputs, "runs": runs, "comparisons": comparisons}


def keep_chart(host: dict, archive: Path) -> None:
    """Keep the Rust-sealed results-only chart of a counted archive beside it (``.chart``) for the cold replay."""
    chart = host["sealed_chart"]
    shutil.copyfile(chart["path"], target := archive.with_suffix(".chart"))
    if sha256_file(target) != chart["sha256"]:
        raise SystemExit(f"{chart['path']} is not the sealed chart of the host evidence")


def seal(args: argparse.Namespace) -> int:
    from benchmarks.cross_binding.diagnostic_procedure_evidence import procedure_hosts
    from benchmarks.cross_binding.pipeline_qualification import collect, read_archive

    inventory = json.loads(args.inventory.read_bytes())
    evidence = json.loads(args.reference.read_bytes())
    results = {}
    for item in args.host:
        binding, _, path = item.partition("=")
        results[binding] = json.loads(Path(path).read_bytes())
    report = {"sealed": {}, "skipped": {}}
    methods: dict[str, list[dict]] = {}
    for row in eligible(inventory, HOST_ROUTES):
        key, ref = key_of(row), evidence["scopes"][key_of(row)]
        hosts = {}
        for binding, result in results.items():
            if row["routes"].get(binding, {}).get("decision") != "eligible":
                continue
            host = result["scopes"].get(key)
            if ref["status"] != "measured" or host is None or host["status"] != "measured":
                report["skipped"][f"{key}@{binding}"] = (host or ref).get("refusal", "not run")
            elif not all(host["checks"].values()):
                report["skipped"][f"{key}@{binding}"] = f"failed checks {[k for k, v in host['checks'].items() if not v]}"
            else:
                hosts[binding] = host
        if hosts:
            try:
                methods.setdefault(row["method"], []).append(counted_case(row, ref, hosts, args.preview, evidence))
            except Refused as refusal:
                report["skipped"][key] = str(refusal)
    args.out.mkdir(parents=True, exist_ok=True)
    for method, cases in methods.items():
        collect({"method_id": method, "cases": cases}, "diagnostic", args.out / method, args.core_sdk, args.node)
        index = json.loads((args.out / method / "comparison-index.json").read_bytes())
        for case, indexed in zip(cases, index["cases"], strict=True):
            minimal = {"id": case["id"], "kind": "diagnostics", "native": f"{method}/{case['id']}/python-binding.n4a",
                       "reference": f"{method}/{case['id']}/python-reference.n4a"}
            procedure_hosts(args.out / method, args.preview, method, minimal, indexed, args.core_sdk, args.node)
            for run in indexed["runs"]:
                sealed = read_archive(args.out / method / run["archive"], args.core_sdk, args.node)
                if (binding := ROUTES[run["id"]].binding) in RUST_LINKAGE:
                    keep_chart(results[binding]["scopes"][f"{method}/{case['id']}"], args.out / method / run["archive"])
                report["sealed"][f"{method}/{case['id']}/{run['id']}"] = {
                    "archive": f"{method}/{run['archive']}", "archive_sha256": sealed["sha256"],
                    "dataset_sha256": sealed["datasetSha256"],
                    "result_fingerprint": run["runtime"]["procedure"]["result_fingerprint"]}
    write_report(args.out / "seal-report.json", report)
    print(json.dumps({"sealed": len(report["sealed"]), "skipped": len(report["skipped"])}))
    return 0


# ---- replay ---------------------------------------------------------------------------------------------------


def archived_recipe(raw, route, record: dict, path: Path, work: Path):
    """The scope and DAG recipe rebuilt from the sealed dataset alone; any difference from the archived recipe is refused."""
    method, scenario = record["run"]["method"], record["run"]["scenario"]
    view = work / "view" / route.binding
    link_archive(view, method, scenario, path)
    scope = raw.Scope(view, "preview", method, scenario)
    params, _ = method_params(method, scope.params)
    archived = record["recipe"]["dag_recipe"]
    # The training envelope names its plan after the container of the primary Python SDK archive the case was taken from;
    # every other field (schema, relations, content fingerprint) is rebuilt from the sealed dataset bytes.
    envelope = {**scope.envelope(), "plan_fingerprint": archived["training_envelope"]["plan_fingerprint"]}
    dsl = raw.build_dsl(envelope, method, params)
    if (params != record["recipe"]["pipeline"][0]["procedure_params"] or dsl != archived["dsl"]
            or envelope != archived["training_envelope"]):
        raise Refused("the recipe rebuilt from the sealed dataset differs from the archived DAG recipe")
    return scope, params, envelope, dsl


def replay_python_host(owner, route, record: dict, path: Path, work: Path) -> dict:
    """Re-execute one sealed archive on a new Octave or R host process, from its own bytes alone."""
    raw, _, hosts = owner
    runtime = record["run"]["runtime"]
    scope, params, envelope, dsl = archived_recipe(raw, route, record, path, work)
    python_runtime = runtime["python_dag_reference"]["methods_runtime"]
    procedure = runtime["procedure"]
    ref = {"method": scope.method, "scope": scope.case, "dsl": dsl, "envelope": envelope, "params": params,
           "manifests": raw.manifest(dsl, python_runtime["controller_version"], raw.admitted_procedures()),
           "result_fingerprint": procedure["result_fingerprint"], "outputs": None,
           "input_data_identity_fingerprints": procedure["input_data_identity_fingerprints"]}
    return host_scope(owner, route.binding, ref, scope, work, hosts.runtime_version(route.binding, python_runtime),
                      python_runtime)


def replay(args: argparse.Namespace) -> int:
    owner = load_owner(args.dag_scripts)
    report = {"schema": "n4m-diagnostic-procedure-replay-v1", "archives": {}}
    wasm: dict[str, tuple[Path, dict]] = {}
    rust: dict[str, dict[str, tuple[Path, dict]]] = {}
    for path in sorted(args.sealed.glob("*/*/*.n4a")):
        route, record = ROUTES[path.stem], read_members(path)
        label = f"{path.parent.parent.name}/{path.parent.name}/{path.stem}"
        runtime = record["run"]["runtime"]
        if runtime["route_id"] != route.run_id or record["recipe"]["language"] != route.language:
            raise SystemExit(f"{label}: the archive does not belong to its route")
        if route.binding == "js_wasm":
            wasm[label] = (path, record)
            continue
        if route.binding in RUST_LINKAGE:
            rust.setdefault(route.binding, {})[label] = (path, record)
            continue
        try:
            fresh = replay_python_host(owner, route, record, path, args.work)
            (output,) = record["result"]["outputs"]
            projected = project_output(output, runtime["field_projection"], fresh["outputs"])
            report["archives"][label] = {
                "reproduced": all(fresh["checks"].values()) and wire_equal(projected["fields"], output["fields"]),
                "result_fingerprint": fresh["result_fingerprint"],
                "archived_result_fingerprint": runtime["procedure"]["result_fingerprint"], "checks": fresh["checks"]}
        except Exception as error:  # noqa: BLE001 - a failed replay is recorded, not hidden.
            report["archives"][label] = {"reproduced": False, "refusal": brief(error)}
    if wasm:
        replay_wasm(args, owner[0], wasm, report)
    for route, group in rust.items():
        replay_rust(args, owner[0], route, group, report)
    failed = [label for label, item in report["archives"].items() if not item["reproduced"]]
    write_report(args.out, report)
    print(json.dumps({"archives": len(report["archives"]), "failed": failed}))
    return 1 if failed else 0


def archived_core_revision(args: argparse.Namespace, route: str, records: list[dict]) -> argparse.Namespace:
    """The replay arguments with the Core revision the archives of this route were produced by.

    Core Rust and Core WASM come from different Core revisions, so one command-line revision cannot label both; a replay runs
    the revision its own archives name, and archives of one route that name two revisions are refused.
    """
    revisions = {record["run"]["runtime"]["core_revision"] for record in records}
    if len(revisions) != 1:
        raise SystemExit(f"{route}: the sealed archives name different Core revisions {sorted(revisions)}")
    revision = revisions.pop()
    if (pinned := getattr(args, "core_revision", None)) and pinned != revision:
        raise SystemExit(f"{route}: the sealed Core revision is {revision}, expected {pinned}")
    return argparse.Namespace(**{**vars(args), "core_revision": revision})


def verify_wasm_replay_modules(records: list[dict], expected: dict) -> None:
    for name in WASM_MODULES:
        for record in records:
            runtime = record["run"]["runtime"]["host_runtime"]
            actual = runtime["modules"].get(name, {}).get("sha256")
            if actual != expected[name]:
                raise SystemExit(f"js_wasm: replay module {name} sha256 differs from the sealed run")


def replay_wasm(args: argparse.Namespace, raw, wasm: dict, report: dict) -> None:
    """A fresh Node process re-executes the sealed WASM archives: the recipe is rebuilt from each sealed dataset."""
    records, views = {}, args.work / "view" / "js_wasm"
    for label, (path, record) in wasm.items():
        try:
            scope, params, envelope, dsl = archived_recipe(raw, ROUTES[path.stem], record, path, args.work)
        except Refused as refusal:
            report["archives"][label] = {"reproduced": False, "refusal": str(refusal)}
            continue
        records[f"{scope.method}/{scope.case}"] = {
            "method": scope.method, "scope": scope.case, "params": params, "dsl": dsl, "envelope": envelope,
            "sample_ids": scope.ids, "dataset_identity": scope.dataset_identity}
    if not records:
        return
    directory = args.work / "wasm-replay"
    archived = [record for _, record in wasm.values()]
    pinned = archived_core_revision(args, "js_wasm", archived)
    request = wasm_request(pinned, chart_cases(raw, records, views, directory, "js_wasm"), "run", directory / "sealed")
    verify_wasm_replay_modules(archived, request["runtime"]["expect"])
    driven = run_wasm(pinned, request, directory)
    fresh = {case["id"]: case for case in driven["cases"]}
    for label, (_, record) in wasm.items():
        if label in report["archives"]:
            continue
        case, runtime = fresh.get(f"{record['run']['method']}/{record['run']['scenario']}"), record["run"]["runtime"]
        if case is None or case["status"] != "measured":
            report["archives"][label] = {"reproduced": False, "refusal": (case or {}).get("refusal", "not run")}
            continue
        (output,) = record["result"]["outputs"]
        try:
            projected = project_output(output, runtime["field_projection"], case["outputs"])
        except Refused as refusal:
            report["archives"][label] = {"reproduced": False, "refusal": str(refusal)}
            continue
        # The driver gets no Python reference here (the archive is the reference), so its Python checks are not evaluated.
        checks = {name: value for name, value in case["checks"].items() if value is not None}
        checks["result_fingerprint_equals_archive"] = (
            case["result_fingerprint"] == runtime["procedure"]["result_fingerprint"])
        checks["input_identities_equal_archive"] = (
            case["input_data_identity_fingerprints"] == runtime["procedure"]["input_data_identity_fingerprints"])
        checks["fields_equal_archive"] = wire_equal(projected["fields"], output["fields"])
        report["archives"][label] = {
            "reproduced": all(checks.values()), "result_fingerprint": case["result_fingerprint"],
            "archived_result_fingerprint": runtime["procedure"]["result_fingerprint"], "checks": checks}


def flip_one_bit(source: Path, target: Path) -> str:
    """Write ``source`` to ``target`` with the lowest bit of its first binary64 changed; return the new sha256."""
    data = bytearray(source.read_bytes())
    data[0] ^= 1
    target.write_bytes(data)
    return sha256_bytes(bytes(data))


def replay_rust(args: argparse.Namespace, raw, route: str, group: dict, report: dict) -> None:
    """A fresh driver process re-executes the sealed Core Rust archives of one linkage from their sealed datasets alone.

    Each sealed chart is also cold-reproduced against the matching rows, and must refuse the same rows with one bit changed
    (the effective-input digest then differs, whatever the outputs would be).
    """
    records, charts = {}, {}
    for label, (path, record) in group.items():
        try:
            scope, params, envelope, dsl = archived_recipe(raw, ROUTES[path.stem], record, path, args.work)
        except Refused as refusal:
            report["archives"][label] = {"reproduced": False, "refusal": str(refusal)}
            continue
        key = f"{scope.method}/{scope.case}"
        records[key] = {"method": scope.method, "scope": scope.case, "params": params, "dsl": dsl, "envelope": envelope,
                        "sample_ids": scope.ids, "dataset_identity": scope.dataset_identity}
        charts[key] = (label, scope, path.with_suffix(".chart"), record)
    if not records:
        return
    python_runtimes = {json.dumps(record["run"]["runtime"]["python_dag_reference"]["methods_runtime"], sort_keys=True)
                       for _, _, _, record in charts.values()}
    if len(python_runtimes) != 1:
        raise SystemExit(f"{route}: the sealed archives name different Python Methods runtimes")
    expected = rust_expectations(args, route, json.loads(python_runtimes.pop()))
    archived = [record for _, _, _, record in charts.values()]
    args = archived_core_revision(args, route, archived)
    if any(record["run"]["runtime"].get("driver_sha256") != expected["driver_sha256"] for record in archived):
        raise SystemExit(f"{route}: replay driver sha256 differs from the sealed run")
    directory = args.work / f"{route}-replay"
    cases = chart_cases(raw, records, args.work / "view" / route, directory, route)
    fresh = run_rust(route, expected, rust_request(args, expected, cases, "run", directory / "sealed"), directory / "run")
    sealed = [dict(case, sealed_chart=str(charts[case["id"]][2]),
                   sealed_chart_sha256=charts[case["id"]][3]["run"]["runtime"]["sealed_chart_sha256"]) for case in cases]
    cold = run_rust(route, expected, rust_request(args, expected, sealed, "replay", None), directory / "cold")
    (directory / "mutated").mkdir(exist_ok=True)
    changed = [dict(case, x=dict(case["x"], f64le_file=str(directory / "mutated" / Path(case["x"]["f64le_file"]).name),
                                 sha256=flip_one_bit(Path(case["x"]["f64le_file"]),
                                                     directory / "mutated" / Path(case["x"]["f64le_file"]).name)))
               for case in sealed]
    mutated = run_rust(route, expected, rust_request(args, expected, changed, "replay", None), directory / "mutated")
    results = {mode: {case["id"]: case for case in driven["cases"]} for mode, driven in
               (("fresh", fresh), ("cold", cold), ("mutated", mutated))}
    for key, (label, scope, chart, record) in charts.items():
        runtime, procedure = record["run"]["runtime"], record["run"]["runtime"]["procedure"]
        again, reproduced, refused = (results[mode][key] for mode in ("fresh", "cold", "mutated"))
        if again["status"] != "measured" or reproduced["status"] != "measured":
            report["archives"][label] = {"reproduced": False, "refusal": (
                again["refusal"] if again["status"] != "measured" else reproduced["refusal"])}
            continue
        (output,) = record["result"]["outputs"]
        try:
            projected = project_output(output, runtime["field_projection"], again["outputs"])
        except Refused as refusal:
            report["archives"][label] = {"reproduced": False, "refusal": str(refusal)}
            continue
        # The driver gets no Python reference here (the archive is the reference), so its Python checks are not evaluated.
        checks = {name: value for name, value in again["checks"].items() if value is not None}
        checks.update(
            result_fingerprint_equals_archive=again["result_fingerprint"] == procedure["result_fingerprint"],
            input_identities_equal_archive=(
                again["input_data_identity_fingerprints"] == procedure["input_data_identity_fingerprints"]),
            fields_equal_archive=wire_equal(projected["fields"], output["fields"]),
            effective_input_equals_archive=again["effective_input"] == runtime["effective_input"],
            sealed_chart_reproduces_archive=(
                all(value for value in reproduced["checks"].values() if value is not None)
                and reproduced["result_fingerprint"] == procedure["result_fingerprint"]
                and reproduced["effective_input"] == runtime["effective_input"]
                and reproduced["sealed_chart"]["sha256"] == runtime["sealed_chart_sha256"]),
            sealed_chart_refuses_changed_input=(
                refused["status"] == "refused" and refused["refusal_source"] == "input_contract"),
            **chart_attestation(
                {"sealed_chart": {"path": chart, "sha256": runtime["sealed_chart_sha256"]}}, procedure,
                runtime["host_runtime"], expected, attestation.effective_input_digest(scope.ids, scope.x),
                scope.dataset_identity["fingerprint"], scope.ids, chart_package_id(route, scope.method, scope.case)))
        report["archives"][label] = {
            "reproduced": all(checks.values()), "result_fingerprint": again["result_fingerprint"],
            "archived_result_fingerprint": procedure["result_fingerprint"], "checks": checks}


# ---- command line ---------------------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--inventory", type=Path, required=True)
    common.add_argument("--preview", type=Path, required=True)
    common.add_argument("--out", type=Path, required=True)
    owner = argparse.ArgumentParser(add_help=False)
    owner.add_argument("--dag-scripts", type=Path, required=True, help="scripts/ of the pinned DAG-ML source export")
    owner.add_argument("--work", type=Path, required=True)
    wasm = argparse.ArgumentParser(add_help=False)
    wasm.add_argument("--node", default="node")
    wasm.add_argument("--core-wasm-dir", type=Path, help="Consolidated Core bindings/wasm tree")
    wasm.add_argument("--node-version")
    wasm.add_argument("--expect-revision-full")
    rust = argparse.ArgumentParser(add_help=False)
    rust.add_argument("--rust-driver", action="append", metavar="ROUTE=PATH", help="Core Rust qualification example per linkage")
    rust.add_argument("--expect-driver-sha256", action="append", metavar="ROUTE=SHA256")
    rust.add_argument("--methods-library", type=Path, help="the libn4m the Rust drivers must load")
    ref = commands.add_parser("reference", parents=[common, owner], help="Python DAG-ML reference and field projection")
    ref.add_argument("--expect-revision", required=True)
    ref.add_argument("--dag-commit", required=True)
    ref.add_argument("--dag-wheel", type=Path, required=True)
    ref.set_defaults(run=reference)
    runner = commands.add_parser("host", parents=[common, owner, wasm, rust], help="run the scopes on one live host")
    runner.add_argument("--route", choices=HOST_ROUTES, required=True)
    runner.add_argument("--core-revision", help="Core revision the host under test was built from (one route per run)")
    runner.add_argument("--reference", type=Path, required=True)
    runner.add_argument("--scope", action="append", help="method/scope to run (default every eligible one)")
    runner.set_defaults(run=lambda a: (host_wasm if a.route == "js_wasm" else host_rust if a.route in RUST_LINKAGE
                                       else host_python)(a))
    sealer = commands.add_parser("seal", parents=[common], help="seal one counted archive per scope and host")
    sealer.add_argument("--reference", type=Path, required=True)
    sealer.add_argument("--host", action="append", required=True, metavar="ROUTE=RESULT.json")
    sealer.add_argument("--core-sdk", type=Path, required=True)
    sealer.add_argument("--node", default="node")
    sealer.set_defaults(run=seal)
    replayer = commands.add_parser("replay", parents=[owner, wasm, rust], help="re-execute sealed archives in a fresh process")
    replayer.add_argument("--core-revision", help="Require this Core revision in each selected chart's archived runtime")
    replayer.add_argument("--sealed", type=Path, required=True)
    replayer.add_argument("--out", type=Path, required=True)
    replayer.set_defaults(run=replay)
    args = parser.parse_args(argv)
    if hasattr(args, "work"):
        args.work.mkdir(parents=True, exist_ok=True)
    return args.run(args)


if __name__ == "__main__":
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    sys.exit(main())
