# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Verify and project matched classifier cohorts from ``run_matched_classification_routes``.

A case holds the Python SDK pipeline on each CPU build and the Core WASM
pipeline. Its controls are sealed separately and attached by role:

- the live reference (``<scenario>-reference``). It is sealed on its own
  because the binding routes return every manifest-exposed per-class field,
  while the reference returns only the archived declared field;
- the archived SDK binding that the fresh portable run must reproduce exactly;
- one Rust Core result per build, each compared with that build's SDK archive;
- one R SDK and one GNU Octave DAG-ML classification result, sealed under the DAG-ML host wire and compared with
  the portable SDK pipeline field by field (``dag_classification_evidence``);
- the third-party comparators (scikit-learn compositions, stock R ``spls::splsda`` and the independent equivalence chains
  of stock R and scikit-learn packages), each run through the same Python SDK graph, sealed as ``third_party`` archives
  and compared with the portable pipeline, the live reference and (equivalence chains) the n4m C++ pipeline run at the
  declared tolerance (``classification_library_evidence``).

Verification reopens every archive through Core, checks the dataset, class
order, held-out identities, binary64 estimator inputs and build identity, and
recomputes every recorded comparison field by field. Fields are only ever
compared with the field of the same name. Projection never creates a
comparison.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from benchmarks.cross_binding.classification_library_evidence import (
    classification_library_row,
    confirm_differences,
    verify_classification_library_run,
)
from benchmarks.cross_binding.classification_third_party import (
    PROFILES as THIRD_PARTY_PROFILES,
)
from benchmarks.cross_binding.classification_third_party import (
    PROFILES_BY_RUN as THIRD_PARTY_BY_RUN,
)
from benchmarks.cross_binding.dag_classification_evidence import (
    RUN_IDS as DAG_RUN_IDS,
)
from benchmarks.cross_binding.dag_classification_evidence import (
    dag_host_row,
    verify_dag_classification_run,
)
from benchmarks.cross_binding.matched_route_evidence import read_runs
from benchmarks.cross_binding.pipeline_qualification import (
    METHODS_WIRE,
    classification_check,
    graph_shape,
    read_archive,
)
from benchmarks.cross_binding.run_sdk_prediction_variants import BUILDS

PROFILE = "python-sdk-classification-v1"
CPP_ID = "n4m-cpp-pipeline"
WASM_PROFILE = "matched-float32-class-codes-v1"
PROTOCOL = "matched-sdk-classification-routes-v1"
PORTABLE = "dev-release"
BINDING_TOLERANCE = 1e-12
CLASS_FIELDS = ("decision_scores", "prediction_probabilities")
SCOPE = "full calibration refit and ordered held-out classification"
LABEL_METRIC = "Different predicted class labels"
FIELD_NAMES = {"prediction_labels": "labels", "decision_scores": "decision scores",
               "prediction_probabilities": "probabilities"}
RECORD_KEYS = ("left", "right", "fields", "tolerance", "max_absolute_difference", "status")
# Classifier references written in the harness to mirror the Methods algorithm (registry
# ``SparsePlsDaPythonReference``: Chun-Keles sparse SIMPLS on dummy-coded labels, then argmax). Such a port is a
# same-lineage control. It is not an independent implementation and not R ``spls``, so it cannot be canonical.
PORT_CONTROLS = {"models.sparse.sparse_pls_da": "NumPy Chun–Keles sparse SIMPLS and class argmax"}
PORT_NOTE = ("Same-lineage NumPy port of the Methods algorithm, used as a control. It is not R spls and cannot be "
             "the canonical reference.")
DISCRIMINANT_REFERENCES = {
    "models.classification.pls_lda": ("MASS::lda", "decision_scores"),
    "models.classification.pls_qda": ("MASS::qda", "prediction_probabilities"),
}


def discriminant_reference_identity(method: str, symbol: str | None, versions: dict) -> dict:
    """Describe the exact R composition recorded by a verified classifier run."""
    declared = DISCRIMINANT_REFERENCES.get(method)
    if declared is None:
        return {}
    head, _ = declared
    if (symbol != f"pls::simpls.fit + {head}"
            or not all(isinstance(versions.get(name), str) and versions[name] for name in ("R", "pls", "MASS"))):
        return {}
    return {
        "name": "R pls and MASS", "symbol": symbol, "language": "R",
        "version": f"pls {versions['pls']} / MASS {versions['MASS']}",
        "composition": {
            "scope": "SIMPLS on centered dummy responses, then moment covariance and empirical class priors",
            "components": [
                {"language": "R", "package": "pls", "version": versions["pls"], "callable": "pls::simpls.fit"},
                {"language": "R", "package": "MASS", "version": versions["MASS"], "callable": f"{head}(method='moment')"},
            ],
        },
    }


def expose_discriminant_reference(row: dict, method: str, recipe: dict, runtime: dict) -> None:
    """Declare the stock R composition only for a sealed SIMPLS and MASS run."""
    declared = DISCRIMINANT_REFERENCES.get(method)
    if declared is None or recipe.get("profile") != PROFILE or recipe.get("language", "").casefold() != "python":
        return
    _, output = declared
    step = (recipe.get("pipeline") or [{}])[-1]
    if (step.get("method"), step.get("operand"), step.get("observation")) != (method, "reference", output):
        return
    versions = runtime.get("reference_versions", {})
    identity = discriminant_reference_identity(method, step.get("operator"), versions)
    if not identity:
        return
    row.update(identity)
    row.pop("analyticalControl", None)
    runtime_note = f"R {versions['R']}"
    if runtime_note not in (row.get("note") or ""):
        row["note"] = " · ".join(filter(None, (row.get("note"), runtime_note)))


def expose_port_control(row: dict, method: str, recipe: dict) -> dict:
    """Mark a reference row whose sealed recipe runs a same-lineage port of the method as non-canonical."""
    step = (recipe.get("pipeline") or [{}])[-1]
    if PORT_CONTROLS.get(method) is None or step.get("operator") != PORT_CONTROLS[method] \
            or step.get("operand") != "reference":
        return row
    row["canonicalEligible"] = False
    if PORT_NOTE not in (row.get("note") or ""):
        row["note"] = " · ".join(filter(None, (row.get("note"), PORT_NOTE)))
    return row


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _raw(values) -> str:
    return hashlib.sha256(np.asarray(values, dtype="<f8").tobytes()).hexdigest()


def _names(record: dict) -> list[str]:
    return [output["name"] for output in record["result"]["outputs"]]


def _recomputed(row: dict, left: dict, right: dict, tolerance: float, label: str) -> dict:
    check = classification_check(left["result"], right["result"], tolerance, row["left"], row["right"])
    _require({key: row[key] for key in RECORD_KEYS} == check,
             f"{label}: recorded {row['left']} vs {row['right']} differs from the archives")
    return check


def cpp_is_exact(portable: dict, cpp: dict | None) -> bool:
    """Whether the C++ pipeline run of the scope, when one is attached, reproduces the portable pipeline exactly.

    A scope whose canonical output is not shown to be the C++ one cannot confirm that a third-party difference is the
    third party's own.
    """
    if cpp is None:
        return True
    return classification_check(cpp["result"], portable["result"], 0.0, CPP_ID, "portable")["status"] == "pass"


def _controls(label: str, case_id: str, scenario: str, controls) -> tuple:
    """Sort attached control receipts into the reference, the sealed source, the Rust, DAG-ML and third-party runs."""
    reference, source, rust, dag, third = None, None, [], [], []
    for folder, control in controls:
        (run,) = control["runs"]
        if run["role"] == "reference" and control["id"] == f"{scenario}-reference":
            _require(reference is None, f"{label}: more than one reference receipt")
            reference = (folder, control)
        elif run["id"] == "python-binding" and control["id"] == scenario:
            _require(source is None, f"{label}: more than one sealed SDK source")
            source = (folder, control)
        elif run["id"].startswith(("rust-core-dynamic-", "rust-core-linked-")) and control["id"] == f"{case_id}-rust-core":
            rust.append((folder, control))
        elif run["id"] in DAG_RUN_IDS and control["id"] == scenario:
            dag.append((folder, control))
        elif run["role"] == "third_party" and control["id"].startswith(f"{scenario}-third-party"):
            third.append((folder, control))
        else:
            raise ValueError(f"{label}: unknown control receipt {control['id']}/{run['id']}")
    _require(reference is not None and source is not None,
             f"{label}: the live reference and the sealed SDK source are required")
    return reference, source, rust, dag, third


def _methods_wire_only(label: str, runs: dict) -> None:
    """A foreign wire belongs to a DAG-ML host run only: every other run of a case is Methods-sealed."""
    foreign = sorted(run_id for run_id, run in runs.items() if run.get("wire", METHODS_WIRE) != METHODS_WIRE)
    _require(not foreign, f"{label}: {foreign} declare another archive wire")


def verify_classification_case(directory, method: str, case: dict, sdk, node, controls=(),
                               replays=()) -> dict:
    """Verify every route, control and replay of one matched classifier case."""
    label = f"{method}/{case['id']}"
    scenario = case["id"].removesuffix("-matched-routes")
    _require(scenario != case["id"], f"{label}: expected a matched-routes receipt")
    runs, records = read_runs(directory, method, case, sdk, node)
    _require(set(runs) == set(records), f"{label}: every route must be a sealed SDK run")
    _methods_wire_only(label, runs)
    portable_id = f"python-{PORTABLE}"
    portable = records.get(portable_id)
    _require(portable is not None and runs[portable_id]["role"] == "binding"
             and portable["run"]["runtime"]["build_profile"] == PORTABLE,
             f"{label}: the portable Python SDK pipeline is required")
    recipe = portable["recipe"]
    step = recipe["pipeline"][-1]
    _require(recipe["profile"] == PROFILE and step["method"] == method and step["operand"] == "binding"
             and step["operator"].startswith("n4m.roles."), f"{label}: unexpected portable SDK recipe")
    dataset = portable["datasetSha256"]
    member = portable["dataset"]
    ids, classes = member["evaluate"]["sample_ids"], member["classes"]
    effective = {"x_train": _raw(member["fit"]["x"]), "y_train": _raw(member["fit"]["y"]),
                 "x_eval": _raw(member["evaluate"]["x"])}
    fields = _names(portable)
    declared = step["observation"]
    _require(fields[0] == "prediction_labels"
             and fields[1:] == [field for field in CLASS_FIELDS if field in fields]
             and (declared == "prediction_labels" or declared in fields),
             f"{label}: invalid binding output fields")
    revision = portable["run"]["runtime"]["library_revision"]

    def route(record: dict, run_id: str) -> None:
        runtime = record["run"]["runtime"]
        outputs = record["result"]["outputs"]
        _require(record["datasetSha256"] == dataset and _names(record) == fields
                 and all(output["sample_ids"] == ids and output["classes"] == classes for output in outputs)
                 and runtime["effective_input_raw_f64le_sha256"] == effective
                 and runtime.get("library_revision", runtime.get("methods_revision")) == revision,
                 f"{label}/{run_id}: dataset, fields, identities, inputs or revision differ")

    builds = {}
    for run_id, record in records.items():
        route(record, run_id)
        if record["recipe"]["language"] == "python":
            _require(record["recipe"] == recipe and runs[run_id]["role"]
                     == ("binding" if run_id == portable_id else "variant")
                     and run_id == f"python-{record['run']['runtime']['build_profile']}",
                     f"{label}/{run_id}: build routes must run the portable recipe")
            builds[record["run"]["runtime"]["build_profile"]] = run_id
    (wasm_id,) = (run_id for run_id, record in records.items() if record["recipe"]["language"] == "JavaScript")
    wasm = records[wasm_id]
    _require(wasm["recipe"] == {"language": "JavaScript", "inputProfile": WASM_PROFILE,
                                "pipeline": [{"class": f"n4m:{method}", "params": step["params"]}]}
             and runs[wasm_id]["role"] == "binding", f"{label}: unexpected Core WASM recipe")

    (reference_folder, reference_case), (source_folder, source_case), rust, dag, third = _controls(
        label, case["id"], scenario, controls)
    reference_runs, reference_records = read_runs(reference_folder, method, reference_case, sdk, node)
    _methods_wire_only(f"{label}/reference", reference_runs)
    (reference_id,) = reference_records
    reference = reference_records[reference_id]
    reference_fields = ["prediction_labels"] + ([] if declared == "prediction_labels" else [declared])
    _require(reference["datasetSha256"] == dataset and _names(reference) == reference_fields
             and reference["recipe"]["pipeline"][-1]["operand"] == "reference"
             and graph_shape(reference["recipe"], "test") == graph_shape(recipe, "test"),
             f"{label}: the reference must run the same graph on the same dataset")
    source_runs, source_records = read_runs(source_folder, method, source_case, sdk, node)
    _methods_wire_only(f"{label}/source", source_runs)
    source = source_records["python-binding"]
    source_sha = _sha(source_folder / source_case["runs"][0]["archive"])
    _require(source["datasetSha256"] == dataset and source["recipe"] == recipe,
             f"{label}: the sealed SDK source holds another dataset or recipe")
    # The original campaign fixed the reference tolerance of each declared field.
    original = {row["field"]: row for row in source_case["comparisons"]}
    expected_tolerance = original[declared]["atol"] if declared != "prediction_labels" else 0.0

    kinds = {}
    for row in case["comparisons"]:
        kind = row["comparison_kind"]
        kinds[kind] = kinds.get(kind, 0) + 1
        _require(row["dataset_sha256"] == dataset and row["comparison_scope"] == SCOPE,
                 f"{label}: {kind} has another dataset or scope")
        left = records[row["left"]]
        if kind == "pipeline_vs_sealed_binding":
            _require(row["left"] == portable_id and row["right_archive_sha256"] == source_sha
                     and portable["run"]["runtime"]["input_archive_sha256"] == source_sha,
                     f"{label}: the sealed comparison names another SDK archive")
            _recomputed(row, left, source, 0.0, label)
        elif kind == "pipeline_vs_reference":
            _require(row["left"] == portable_id and row["right"] == reference_id
                     and row["tolerance"] == expected_tolerance,
                     f"{label}: the reference comparison changed its operands or tolerance")
            _recomputed(row, left, reference, row["tolerance"], label)
        elif kind in {"pipeline_variant_vs_portable", "pipeline_binding_vs_portable"}:
            _require(row["right"] == portable_id and row["tolerance"] == BINDING_TOLERANCE
                     and (kind == "pipeline_binding_vs_portable") == (row["left"] == wasm_id),
                     f"{label}: {row['left']} must be compared with the portable pipeline")
            _recomputed(row, left, portable, BINDING_TOLERANCE, label)
        else:
            raise ValueError(f"{label}: unknown comparison kind {kind}")
    _require(kinds == {"pipeline_vs_sealed_binding": 1, "pipeline_vs_reference": 1,
                       "pipeline_binding_vs_portable": 1, "pipeline_variant_vs_portable": len(builds) - 1},
             f"{label}: every route needs exactly one comparison")

    hosts = []
    for folder, host in rust:
        host_runs, host_records = read_runs(folder, method, host, sdk, node)
        _methods_wire_only(f"{label}/rust", host_runs)
        ((run_id, record),) = host_records.items()
        runtime = record["run"]["runtime"]
        build = runtime["build_profile"]
        linkage = runtime["methods_binding_linkage"]
        operand_id = builds[build]
        operand_sha = _sha(directory / runs[operand_id]["archive"])
        (row,) = host["comparisons"]
        route(record, run_id)
        _require(linkage in {"dynamic", "linked"} and run_id == f"rust-core-{linkage}-{build}"
                 and host_runs[run_id]["role"] == runs[operand_id]["role"]
                 and runtime["native_library_sha256"] == records[operand_id]["run"]["runtime"]["native_library_sha256"]
                 and runtime["input_archive_sha256"] == operand_sha == row["right_archive_sha256"]
                 and runtime["fitted_state_replay_exact"] is True and row["dataset_sha256"] == dataset
                 and record["recipe"]["pipeline"] == [{"id": "learner", "operator": f"n4m:{method}",
                                                       "params": step["params"]}],
                 f"{label}/{run_id}: Rust host identity differs from its SDK operand")
        fields_check = classification_check(record["result"], records[operand_id]["result"],
                                            BINDING_TOLERANCE, run_id, operand_id)["fields"]
        status = "pass" if all(field["passed"] for field in fields_check) else "fail"
        _require(row["fields"] == fields_check and row["status"] == status
                 and row["tolerance"] == BINDING_TOLERANCE,
                 f"{label}/{run_id}: recorded Rust comparison differs from the archives")
        hosts.append({"run": run_id, "build": build, "linkage": linkage, "operand": operand_id, "fields": fields_check,
                      "status": status, "runs": host_runs, "record": record})
    dynamic = [host["build"] for host in hosts if host["linkage"] == "dynamic"]
    linked = [host["build"] for host in hosts if host["linkage"] == "linked"]
    _require(sorted(dynamic) == sorted(builds) and linked in ([], [PORTABLE]),
             f"{label}: expected one dynamic result per build and at most one portable linked result")
    hosts.sort(key=lambda host: (host["linkage"], list(builds).index(host["build"])))
    portable_sha = _sha(directory / runs[portable_id]["archive"])
    dag_hosts = []
    for folder, host in dag:
        host_runs, host_records = read_runs(folder, method, host, sdk, node)
        ((run_id, record),) = host_records.items()
        (row,) = host["comparisons"]
        facts = verify_dag_classification_run(label, method, host, host_runs[run_id], record, portable, row,
                                              portable_sha, host.get("replay"))
        dag_hosts.append({**facts, "run": run_id, "operand": portable_id, "runs": host_runs, "record": record})
    names = [host["host"] for host in dag_hosts]
    _require(len(set(names)) == len(names), f"{label}: one DAG-ML host classification result per host")
    dag_hosts.sort(key=lambda host: host["host"])
    reference_sha = _sha(reference_folder / reference_case["runs"][0]["archive"])
    library_comparisons = []
    cpp, cpp_sha = None, None
    for folder, control in third:
        control_runs, control_records = read_runs(folder, method, control, sdk, node)
        _methods_wire_only(f"{label}/third_party", control_runs)
        ((run_id, record),) = control_records.items()
        if cpp is None and THIRD_PARTY_BY_RUN[(method, run_id)].equivalent:
            # The n4m C++ pipeline run sealed beside the routes is the canonical reference of the scope: the same
            # reference serves the CLI C++ control and every SDK archive.
            cpp_path = (directory / runs[portable_id]["archive"]).parent / "native-cpp" / "cpp-sdk-reference.n4a"
            _require(cpp_path.is_file(), f"{label}: the n4m C++ pipeline run of the scope is missing beside the routes")
            cpp, cpp_sha = read_archive(cpp_path, sdk, node), _sha(cpp_path)
        facts = verify_classification_library_run(label, method, control, control_runs[run_id], record, portable, reference,
                                       expected_tolerance, portable_sha, reference_sha, cpp, cpp_sha)
        library_comparisons.append({**facts, "runs": control_runs, "record": record})
    order = {profile.run_id: position for position, profile in enumerate(THIRD_PARTY_PROFILES.get(method, ()))}
    library_comparisons.sort(key=lambda row: order[row["run"]])
    _require(len({row["run"] for row in library_comparisons}) == len(library_comparisons)
             and all(row["profile"].method == method for row in library_comparisons),
             f"{label}: one third-party result per declared comparator")
    primary_status = next(row["status"] for row in case["comparisons"]
                          if row["comparison_kind"] == "pipeline_vs_reference")
    confirm_differences(library_comparisons, primary_status == "pass" and cpp_is_exact(portable, cpp))
    wasm_sha = _sha(directory / runs[wasm_id]["archive"])
    _require(len(replays) == 1, f"{label}: one Core WASM replay is required")
    (replay,) = replays
    _require(replay["sourceArchiveSha256"] == wasm_sha and replay["operation"] == "refit and classify"
             and replay["tolerance"] == 0 and replay["datasetSha256"] == dataset
             and [(row["archiveSha256"], row["passed"], row["maxAbsoluteDifference"], row["differentLabels"])
                  for row in replay["comparisons"]] == [(wasm_sha, True, 0, 0)],
             f"{label}: the Core WASM replay did not reproduce its archive exactly")
    return {"type": "classification", "case": case, "runs": runs, "records": records,
            "dataset_sha256": dataset, "portable": portable_id, "wasm": wasm_id, "builds": builds,
            "reference": {"id": reference_id, "record": reference, "case": reference_case,
                          "runs": reference_runs},
            "source_sha256": source_sha, "rust": hosts, "dag_hosts": dag_hosts, "third_party": library_comparisons,
            "hosts": [], "replays": [replay]}


def _field_summary(fields: list[dict]) -> str:
    parts = []
    for field in fields:
        name = FIELD_NAMES[field["field"]]
        parts.append(f"{field['different_labels']} different {name}" if "different_labels" in field
                     else f"{name} max |Δ| {field['maximum_absolute_difference']:.3g}")
    return ", ".join(parts)


def _delta(check: dict, against: str) -> dict:
    """Show the largest per-class difference; label agreement stays in the check status and note."""
    if len(check["fields"]) == 1:
        return {"metric": f"{LABEL_METRIC}{against}", "value": check["fields"][0]["different_labels"],
                "tolerance": 0}
    return {"metric": f"Maximum per-class output difference{against}",
            "value": check["max_absolute_difference"], "tolerance": check["tolerance"]}


def project_classification_case(verified: dict, method: str, identifier: str, hardware=None) -> tuple[dict, dict]:
    """Project a verified classifier case into a classification catalog case with its route rows."""
    from benchmarks.cross_binding.stage_spectral_sdk_preview import _binding_route

    case, runs, records = verified["case"], verified["runs"], verified["records"]
    folder = f"{method}/{identifier}"
    portable = records[verified["portable"]]
    runtime = portable["run"]["runtime"]
    step = portable["recipe"]["pipeline"][-1]
    checks = {(row["comparison_kind"], row["left"]): row for row in case["comparisons"]}
    primary = checks[("pipeline_vs_reference", verified["portable"])]
    sealed = checks[("pipeline_vs_sealed_binding", verified["portable"])]
    reference_id = verified["reference"]["id"]
    reference = verified["reference"]["record"]
    versions = reference["run"]["runtime"]["reference_versions"]
    if "R" in versions:
        reference_name, release = "R pls and MASS", f"{versions['pls']} / {versions['MASS']}"
    elif "scipy" in versions:
        reference_name, release = "SciPy", versions["scipy"]
    else:
        reference_name, release = "NumPy", versions["numpy"]
    labels = primary["fields"][0]["different_labels"]
    status = primary["status"]
    fields = _names(portable)
    native = {
        "name": "n4m (Python SDK)", "symbol": step["operator"], "version": runtime["methods_version"],
        "language": "Python", "status": "measured", "referenceCheck": status,
        "referenceDelta": {"metric": LABEL_METRIC, "value": labels, "tolerance": 0},
        "note": (f"nirs4all {runtime['sdk_version']} ({runtime['engine']} engine) · Python {runtime['python']}"
                 f" · Methods library sha256 {runtime['native_library_sha256'][:12]}"
                 f" · Compared with the reference: {_field_summary(primary['fields'])}"
                 + (f" (tolerance {primary['tolerance']:g})" if len(primary["fields"]) > 1 else "")
                 + f" · Binding fields: {', '.join(FIELD_NAMES[name] for name in fields)}"
                 + f" · Reproduces the sealed SDK archive {verified['source_sha256'][:12]} "
                 + ("exactly" if sealed["status"] == "pass" and sealed["max_absolute_difference"] == 0
                    else f"({sealed['status']})")
                 + f" · Dataset sha256 {verified['dataset_sha256'][:12]}"),
    }
    reference_operand = {
        "name": reference_name, "symbol": reference["recipe"]["pipeline"][-1]["operator"], "version": release,
        "language": "R" if "R" in versions else "Python", "status": "measured",
        "note": ("Live reference in the same Python SDK graph"
                 + (f" · R {versions['R']} with package versions read from the selected R runtime" if "R" in versions
                    else "")
                 + f" · nirs4all {reference['run']['runtime']['sdk_version']}"
                 f" · Sealed separately as {verified['reference']['case']['id']} with the declared field only"),
    }
    variants, links = [], []

    def add(run_id: str, row: dict) -> None:
        variants.append(row)
        links.append({"label": f"{row['name']} archive", "path": f"{folder}/{run_id}.n4a"})

    for build, run_id in verified["builds"].items():
        if build == PORTABLE:
            continue
        row = checks[("pipeline_variant_vs_portable", run_id)]
        record_runtime = records[run_id]["run"]["runtime"]
        dispatch = record_runtime.get("backend_dispatch")
        calls = sorted({call["symbol"] for call in dispatch}) if isinstance(dispatch, list) else []
        note = ("Accelerator dispatch was not traced in this run." if not isinstance(dispatch, list)
                else "Runtime dispatch observed from libn4m during the SDK recipe." if calls
                else "The configured build executed the pipeline. No accelerator calls were observed in this run.")
        add(run_id, {
            "name": f"{BUILDS[build][0]} · {', '.join(calls)}" if calls else f"{BUILDS[build][0]} build",
            "version": record_runtime["library_revision"][:8], "implementationType": "build", "language": "Python",
            "status": "measured", "nativeCheck": row["status"], "nativeDelta": _delta(row, " vs portable"),
            "note": f"{note} {_field_summary(row['fields'])}.",
        })
    wasm_id = verified["wasm"]
    wasm_row = checks[("pipeline_binding_vs_portable", wasm_id)]
    route, identity = _binding_route(runs[wasm_id], records[wasm_id])
    add(wasm_id, {**identity, "language": "JavaScript", "implementationType": "binding", "bindingRoute": route,
                  "status": "measured", "nativeCheck": wasm_row["status"], "nativeDelta": _delta(wasm_row, ""),
                  "note": (f"{identity['note']} · {_field_summary(wasm_row['fields'])} · A fresh Core WASM refit "
                           "of the saved recipe reproduced every field exactly")})
    for portable_host in (host for host in verified["rust"] if host["build"] == PORTABLE):
        run_id = portable_host["run"]
        route, identity = _binding_route(portable_host["runs"][run_id], portable_host["record"])
        fields = portable_host["fields"]
        rust_check = {"fields": fields, "tolerance": BINDING_TOLERANCE,
                      "max_absolute_difference": max((field.get("maximum_absolute_difference", 0.0)
                                                      for field in fields), default=0.0)}
        others = [host for host in verified["rust"]
                  if host["build"] != PORTABLE and host["linkage"] == portable_host["linkage"]]
        note = f"{identity['note']} · {_field_summary(fields)}"
        if others:
            matched = sum(host["status"] == "pass" for host in others)
            worst = max((field.get("maximum_absolute_difference", 0.0)
                         for host in others for field in host["fields"]), default=0.0)
            note += f" · The same host matched {matched}/{len(others)} other-build Python SDK pipelines (max |Δ| {worst:g})"
        add(run_id, {**identity, "language": "Rust", "implementationType": "binding", "bindingRoute": route,
                     "status": "measured", "nativeCheck": portable_host["status"], "nativeDelta": _delta(rust_check, ""),
                     "note": note})
    for dag_host in verified["dag_hosts"]:
        run_id = dag_host["run"]
        fields = dag_host["fields"]
        check = {"fields": fields, "tolerance": BINDING_TOLERANCE,
                 "max_absolute_difference": max((field.get("maximum_absolute_difference", 0.0)
                                                 for field in fields), default=0.0)}
        _, row = dag_host_row(dag_host["record"], dag_host, runtime["methods_version"], _delta(check, ""))
        add(run_id, {**row, "note": f"{row['note']} · {_field_summary(fields)}"})
    libraries, library_links = [], []
    for third in verified["third_party"]:
        delta = _delta(third["pipeline"], " vs the portable pipeline")
        # A documented external difference keeps its numeric row and the tolerance it was measured against.
        row = classification_library_row(third["record"], third, delta)
        libraries.append(row)
        library_links.append({"label": third["profile"].archive_label,
                              "path": f"{folder}/{third['run']}.n4a", "sha256": third["record"]["sha256"]})
    fit, evaluate = portable["dataset"]["fit"], portable["dataset"]["evaluate"]
    label = (f"{case['id']} · {len(fit['sample_ids'])} fit + {len(evaluate['sample_ids'])} held-out × "
             f"{len(fit['x'][0])} · {len(portable['dataset']['classes'])} classes")
    scenario = {
        "id": identifier, "label": label, "comparisonProtocol": PROTOCOL, "status": status,
        "native": native, "reference": reference_operand, "libraries": libraries, "variants": variants,
        "basisNote": ("Every route fitted the same Core-verified binary32 spectra and integer class codes and "
                      "returned the held-out labels in the archived class order. Recorded estimator-input "
                      "fingerprints agree across routes. Each per-class output is compared only with the field "
                      "of the same name: labels exactly, builds and host bindings at 1e-12 against the portable "
                      "SDK pipeline, and the live reference on the archived declared field at the campaign "
                      f"tolerance. Compared scope: {SCOPE}."),
    }
    item = {
        "id": identifier, "label": label, "kind": "classification", "language": "Python",
        "comparison": {"metric": LABEL_METRIC, "value": labels, "status": status},
        "classOutputs": primary["fields"], "tolerance": 0,
        "native": f"{folder}/{verified['portable']}.n4a", "reference": f"{folder}/{reference_id}.n4a",
        "referenceScenario": verified["reference"]["case"]["id"],
        "matchedReceipt": f"{folder}/matched-receipt.json", "variantArchives": links,
        "wasmReplay": f"{folder}/{wasm_id}.n4a",
        "hostChecks": [{"left": host["run"], "right": host["operand"], "fields": host["fields"],
                        "tolerance": BINDING_TOLERANCE, "status": host["status"]}
                       for host in (*verified["rust"], *verified["dag_hosts"])],
    }
    if library_links:
        item["libraryArchives"] = library_links
    if identifier != case["id"]:
        item["archiveScenario"] = case["id"]
    return scenario, item
