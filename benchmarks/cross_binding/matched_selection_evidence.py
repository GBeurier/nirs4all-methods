# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Verify and project the matched feature-selection cohort.

Each case runs one selector followed by SIMPLS PLS through the R SDK Methods
recipe, an independent R policy through the R SDK controller, the Octave MEX
through DAG-ML and Core WASM. The cohort runner's own projection and pairwise
comparators are recomputed from the sealed archives. A third-party definition
of the same operation is projected as an external warning library row.
"""

from __future__ import annotations

from hashlib import sha256

from benchmarks.cross_binding.matched_route_evidence import read_runs
from benchmarks.cross_binding.matched_typed_evidence import (
    _archive_links,
    _one_dataset,
    _require,
)
from benchmarks.cross_binding.run_selection_pipeline_qualification import (
    DISCREPANCY,
    TOLERANCE,
    check_projection,
    compare_runs,
    outputs,
)

SELECTION_PROTOCOL = "matched-sdk-selection-routes-v1"
ROLES = ("reference", "methods", "binding", "binding")
BINDINGS = {
    "Octave": ("octave", "Octave MEX via DAG-ML"),
    "JavaScript": ("js_wasm", "Core WASM SDK"),
}
COLUMNS = "Different selected columns"


def _inputs(label: str, dataset: dict) -> list[str]:
    """Return the archived feature identities after checking both partitions use them."""
    fit, evaluate = dataset["fit"], dataset["evaluate"]
    names = fit["feature_names"]
    ids = fit["sample_ids"] + evaluate["sample_ids"]
    _require(names and evaluate["feature_names"] == names and len(set(names)) == len(names)
             and len(set(ids)) == len(ids)
             and all(len(part["x"]) == len(part["y"]) == len(part["sample_ids"]) for part in (fit, evaluate))
             and all(len(row) == len(names) for part in (fit, evaluate) for row in part["x"]),
             f"{label}: invalid archived selection inputs")
    return names


def _selection(label: str, record: dict, names: list[str]) -> dict:
    """Check that columns, feature names, mask, order and output identities agree."""
    selection, prediction = outputs({"id": label, "outputs": record["result"]["outputs"]})
    ids = record["dataset"]["evaluate"]["sample_ids"]
    columns, order = selection["selected_columns"], selection["selection_order"]
    _require(columns and columns == sorted(set(columns)) and all(type(c) is int and 0 <= c < len(names) for c in columns)
             and selection["selected_feature_names"] == [names[c] for c in columns]
             and selection["selection_mask"] == [int(c in set(columns)) for c in range(len(names))]
             and len(order) == len(columns) and sorted(order) == columns
             and selection["sample_ids"] == prediction["sample_ids"] == ids
             and len(prediction["values"]) == len(ids)
             and selection.get("fitted_feature_ids", [f"data:x/{names[c]}" for c in columns])
             == [f"data:x/{names[c]}" for c in columns],
             f"{label}: selected columns, feature names, mask or order disagree")
    return selection


def _model(record: dict) -> dict:
    return next(step for step in record["recipe"]["pipeline"] if step["id"] == "model")


def verify_selection_case(directory, method: str, case: dict, sdk, node, controls=(), replays=()) -> dict:
    """Recompute every recorded projection and pairwise comparison of one selection case."""
    label = f"{method}/{case['id']}"
    _require(not controls and not replays, f"{label}: selection cases take no separate controls or replays")
    runs, records = read_runs(directory, method, case, sdk, node)
    dataset = _one_dataset(label, records)
    order = [run["id"] for run in case["runs"]]
    roles = [run["role"] for run in case["runs"]]
    _require(set(order) == set(records) and tuple(roles[:4]) == ROLES
             and all(role == DISCREPANCY for role in roles[4:]),
             f"{label}: expected reference, R SDK Methods, two bindings and third-party definitions")
    reference, methods, *rest = order
    bindings, third_parties = rest[:2], rest[2:]
    _require(sorted(records[run_id]["recipe"]["language"] for run_id in bindings) == sorted(BINDINGS)
             and all(records[run_id]["recipe"]["language"] == "R" for run_id in (reference, methods, *third_parties)),
             f"{label}: unexpected route languages")
    native = _model(records[methods])
    (selector, _) = native["steps"]
    _require(native["entrypoint"] == "nirs4all_fit_role_recipe" and selector["class"] == f"n4m:{method}",
             f"{label}: the Methods route must be the R SDK role recipe of this selector")
    for run_id in bindings:
        (step, _) = _model(records[run_id])["steps"]
        _require(step.get("class", f"n4m:{step.get('methodId')}") == selector["class"]
                 and step["params"] == selector["params"], f"{label}/{run_id}: binding selector differs")
    for run_id in (reference, *third_parties):
        model = _model(records[run_id])
        policy = model["steps"][0]
        _require(model["entrypoint"] == "nirs4all_controller"
                 and sha256(policy["r_source"].encode()).hexdigest() == policy["r_source_sha256"]
                 and records[run_id]["run"]["runtime"].get(policy["library"]) == policy["library_version"],
                 f"{label}/{run_id}: the R policy source or library pin differs from its archive")
    names = _inputs(label, records[methods]["dataset"])
    selections = {run_id: _selection(f"{label}/{run_id}", records[run_id], names) for run_id in order}
    views = [{"id": run_id, "role": runs[run_id]["role"], "outputs": records[run_id]["result"]["outputs"]}
             for run_id in order]
    expected = [check_projection(view, records[methods]["dataset"]) for view in views]
    ids = records[methods]["dataset"]["evaluate"]["sample_ids"]
    for index, left in enumerate(views[1:], start=1):
        for right in views[:index]:
            gate = DISCREPANCY if DISCREPANCY in (left["role"], right["role"]) else None
            expected += [{**row, "gate": gate} if gate else row for row in compare_runs(left, right, ids)]
    _require(expected == case["comparisons"], f"{label}: recorded comparisons differ from the archived outputs")
    return {"type": "selection", "case": case, "runs": runs, "records": records, "dataset_sha256": dataset,
            "reference": reference, "owner": methods, "bindings": bindings, "third_parties": third_parties,
            "selections": selections, "hosts": [], "replays": []}


def _rows(case: dict, left: str, right: str) -> dict:
    found = {row["kind"]: row for row in case["comparisons"] if row["id"].endswith(f":{left}-vs-{right}")}
    _require({"selection", "selection_order", "prediction"} <= set(found), f"{case['id']}: missing {left} rows")
    return found


def _summary(rows: dict, other: str) -> str:
    state = rows.get("n4me_state")
    parts = [f"selection order {'equal' if rows['selection_order']['passed'] else 'differs'}",
             *([f"selector state {'equal' if state['passed'] else 'differs'}"] if state else []),
             f"prediction max |Δ| {rows['prediction']['max_absolute_difference']:.2g}"]
    return f"vs {other}: " + ", ".join(parts)


def _r_host(runtime: dict) -> str:
    return (f"nirs4all R {runtime['sdk_version']} · R {runtime['language_version']} · n4m R {runtime['n4m']} · "
            f"Methods library sha256 {runtime['native_sha256'][:12]}")


def _policy(record: dict) -> dict:
    policy = _model(record)["steps"][0]
    return {"name": policy["library"], "symbol": policy["call"], "version": policy["library_version"], "language": "R",
            "status": "measured",
            "note": (f"Registry R policy sha256 {policy['r_source_sha256'][:12]}, then pls::plsr SIMPLS, through "
                     f"the R SDK controller · {_r_host(record['run']['runtime'])}")}


def project_selection_case(verified: dict, method: str, identifier: str, hardware=None) -> tuple[dict, dict]:
    """Project a verified selection case into the existing selection catalog case."""
    case, records = verified["case"], verified["records"]
    reference_id, owner = verified["reference"], verified["owner"]
    folder = f"{method}/{identifier}"
    owner_record = records[owner]
    runtime = owner_record["run"]["runtime"]
    primary = _rows(case, owner, reference_id)
    check = "pass" if all(row["passed"] for row in primary.values()) else "fail"
    selected = verified["selections"][owner]
    native = {
        "name": "n4m (R SDK)", "symbol": _model(owner_record)["steps"][0]["class"], "version": runtime["n4m"],
        "language": "R", "status": "measured",
        "note": (f"{_r_host(runtime)} · Dataset sha256 {verified['dataset_sha256'][:12]} · selected "
                 f"{', '.join(selected['selected_feature_names'])} · {_summary(primary, 'reference')}"),
        "referenceCheck": check,
        "referenceDelta": {"metric": COLUMNS, "value": primary["selection"]["membership_differences"], "tolerance": 0},
    }
    variants, links = [], []
    for run_id in verified["bindings"]:
        record = records[run_id]
        route, name = BINDINGS[record["recipe"]["language"]]
        rows = _rows(case, run_id, owner)
        host = record["run"]["runtime"]
        note = (f"DAG-ML {host['dag_version']} REFIT, then a fresh target-free replay predicts the held-out rows · "
                f"Methods library sha256 {host['native_library_sha256'][:12]} · the selected spectra are the Python "
                "binding transform of the Octave-fitted selector state" if route == "octave" else
                f"nirs4all Core {host['sdk_version']} · Node {host['node']} · Methods WASM "
                f"{host['methodsWasmSha256'][:12]}")
        variants.append({
            "name": name, "symbol": _model(record)["steps"][0].get("class", f"n4m:{method}"),
            "version": host.get("methods_version", runtime["n4m"]), "language": record["recipe"]["language"],
            "implementationType": "binding", "bindingRoute": route, "status": "measured",
            "nativeCheck": "pass" if all(row["passed"] for row in rows.values()) else "fail",
            "nativeDelta": {"metric": f"{COLUMNS} vs R SDK", "value": rows["selection"]["membership_differences"],
                            "tolerance": 0},
            "note": (f"{note} · {_summary(rows, 'R SDK')} · "
                     f"{_summary(_rows(case, run_id, reference_id), 'reference')}"),
        })
        links.append((run_id, variants[-1]))
    libraries, library_links = [], []
    for run_id in verified["third_parties"]:
        rows = _rows(case, run_id, reference_id)
        agrees = all(row["passed"] for row in rows.values())
        library = _policy(records[run_id])
        library.update(
            referenceCheck="pass" if agrees else "informational", externalWarning=not agrees,
            referenceDelta={"metric": COLUMNS, "value": rows["selection"]["membership_differences"]},
            note=(f"{library['note']}. Different definition of the same operation, gated as a documented "
                  f"discrepancy: {'it agrees with' if agrees else 'it differs from'} the reference here "
                  f"({_summary(rows, 'reference')}). Selected "
                  f"{', '.join(verified['selections'][run_id]['selected_feature_names'])}."),
        )
        libraries.append(library)
        library_links.append({"label": f"{library['name']} {library['symbol']} archive",
                              "path": f"{folder}/{run_id}.n4a"})
    dataset = owner_record["dataset"]
    shape = (f"{len(dataset['fit']['sample_ids'])} calibration × {len(dataset['fit']['feature_names'])} features · "
             f"{len(dataset['evaluate']['sample_ids'])} held-out")
    scenario = {
        "id": identifier, "label": f"{case['id']} · {shape}", "comparisonProtocol": SELECTION_PROTOCOL,
        "status": check, "native": native, "reference": _policy(records[reference_id]),
        "libraries": libraries, "variants": variants,
        "basisNote": ("Every route fit the selector and SIMPLS PLS on the same Core-verified calibration rows, then "
                      "projected and predicted the held-out rows. Selected columns, feature names, masks and order "
                      f"must match exactly, and predictions within {TOLERANCE:g}."),
    }
    item = {
        "id": identifier, "label": scenario["label"], "kind": "selection", "language": "R",
        "comparison": {"metric": COLUMNS, "value": primary["selection"]["membership_differences"], "status": check},
        "tolerance": 0, "selectionOrderEqual": primary["selection_order"]["passed"],
        "predictionDifference": primary["prediction"]["max_absolute_difference"], "predictionTolerance": TOLERANCE,
        "native": f"{folder}/{owner}.n4a", "reference": f"{folder}/{reference_id}.n4a",
        "matchedReceipt": f"{folder}/matched-receipt.json", "variantArchives": _archive_links(folder, links),
    }
    if library_links:
        item["libraryArchives"] = library_links
    if identifier != case["id"]:
        item["archiveScenario"] = case["id"]
    return scenario, item
