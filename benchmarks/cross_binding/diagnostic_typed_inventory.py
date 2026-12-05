# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Join the missing diagnostic and utility binding cells of the strict release matrix with the archived typed cases.

For every diagnostics scope of the strict SDK release matrix that still has a missing binding route and whose method
is a generic procedure of the native Methods role manifest (any family, so the original ``aom_pop.*`` procedures are in
range as much as ``diagnostics.*``) or a ``diagnostics.*`` / ``utilities.*`` method (whose lack of a role is then
reported), this module reads the sealed Python SDK archive of the scope from the raw preview, the DAG-ML owner's
admission of Methods generic procedures for raw X, and the public typed-operation capability of each host, and decides
for every (scope, route) cell whether a host can run the same scientific scope or why it cannot:

* ``raw_x_procedure``: the method is an admitted generic procedure, the archived case holds only the declared input
  matrix and its sample IDs, and the matrix is float64. A host with a raw-X procedure chart runs it unchanged.
* ``reference_role_required``: the only operand beyond the input matrix is the ``target_domain`` reference population
  and the owner admits the method with that role (`n4m_terminal_procedure_role_refs`). A host runs it only if its chart
  binds ``role_inputs``.
* ``named_role_required``: the archived case carries another operand (targets, folds, an axis, a background...), or
  the method requires one the owner does not route. No chart sends it, so running it would change the scope.
* ``no_generic_procedure_role``: the method has no entry in the Methods role manifest, so no host has a generic
  terminal procedure to run.
* ``excluded_cuda_sweep``: the CUDA sweep scopes belong to another lane.

A route a host does not provide is reported as such, whatever the class. Nothing here computes a number, runs a host
or changes an archive. The result is the plan that the grouped replay drivers consume and the "before" of the
coverage report.

The admission list is the owner's (`dag_ml.n4m_terminal_procedure_refs_json` over the Methods manifest), never
re-derived: pass ``--admission`` with a file written by ``owner-admission`` or let ``plan`` call the owner in process.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import subprocess
import sys
from collections import Counter, defaultdict
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

SCHEMA = "n4m-diagnostic-typed-inventory-v1"
ADMISSION_SCHEMA = "n4m-diagnostic-admission-v1"
# Families whose methods are planned even without a role manifest entry (such a method is reported as having no generic
# procedure). Every other method is planned only when the native role manifest declares it a generic procedure.
FAMILIES = ("diagnostics.", "utilities.")
OPERATION = "diagnostics"
# The routes the strict matrix reports for a scope. Python is the primary SDK host and is never missing here.
ROUTES = ("r", "js_wasm", "octave", "rust_linked", "rust_dynamic")
RAW_FIT_KEYS = frozenset({"sample_ids", "x"})

# What each host provides at the n4a level, as source probes of the consolidated SDK candidate. A probe records the
# pattern, the files searched and every match, so the claim can be rechecked and fails visibly when the source moves.
PROBES = {
    "js_wasm": {
        "raw_x_chart": ("core", "bindings/wasm/src", r"runProcedureCharts"),
        "reference_roles": ("dag", "bindings/js/n4m_procedure_chart.mjs", r"role_inputs"),
    },
    "octave": {
        "raw_x_chart": ("dag", "examples/adapters/octave_methods_roles_adapter.m", r"terminal_procedures"),
        "reference_roles": ("dag", "examples/adapters/octave_methods_roles_adapter.m", r"role_inputs"),
    },
    "r": {
        "raw_x_chart": ("dag", "examples/adapters/r_methods_multimodal_adapter.R", r"terminal_procedures"),
        "reference_roles": ("dag", "examples/adapters/r_methods_multimodal_adapter.R", r"role_inputs"),
    },
    # One Core Rust crate hosts both linkages (`methods-linked` and `methods-dynamic`); the chart host refuses `role_inputs`
    # (it binds none), so only a construct that reads one into the task counts as the reference-role capability.
    **{route: {
        "raw_x_chart": ("core", "bindings/rust", r"terminal_procedure|procedure_chart|ProcedureChart|procedure_record"),
        "reference_roles": ("core", "bindings/rust", r"role_inputs\.(get|iter|contains_key)|for\s+\w+\s+in\s+&?\w*\.?role_inputs"),
    } for route in ("rust_linked", "rust_dynamic")},
}
HOST_ROUTE_IDS = {"js_wasm": "core-wasm-dag-procedure-chart", "octave": "octave-dag-procedure-chart",
                  "r": "r-dag-procedure-chart", "rust_linked": "core-rust-linked-dag-procedure-chart",
                  "rust_dynamic": "core-rust-dynamic-dag-procedure-chart"}


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_case(path: Path) -> dict:
    """Read one sealed archive with the standard library, checking every member against its manifest."""
    data = path.read_bytes()
    with ZipFile(BytesIO(data)) as container:
        manifest = json.loads(container.read("manifest.json"))
        members = {}
        for member in manifest["members"]:
            raw = container.read(member["path"])
            if sha256(raw) != member["sha256"]:
                raise ValueError(f"{path}: member {member['path']} differs from its manifest digest")
            members[member["path"]] = raw
    dataset, recipe, run = (json.loads(members[name]) for name in ("dataset.json", "recipe.json", "run.json"))
    [step] = recipe["pipeline"]
    x = dataset["fit"].get("x") or {}
    values = x.get("values") or []
    runtime = run["runtime"]
    return {
        "container_sha256": sha256(data),
        "dataset_member_sha256": sha256(members["dataset.json"]),
        "fit_keys": sorted(dataset["fit"]),
        "auxiliary": sorted(dataset.get("auxiliary") or {}),
        "other_sections": sorted(set(dataset) - {"fit", "auxiliary"}),
        "method": run["method"], "entry": step["entry"], "parameters": step.get("parameters") or {},
        "dtype": x.get("dtype"), "shape": x.get("shape"),
        "rows": len(dataset["fit"].get("sample_ids") or []),
        "unique_ids": len(set(dataset["fit"].get("sample_ids") or [])) == len(dataset["fit"].get("sample_ids") or []),
        "non_finite_values": sum(not (isinstance(value, (int, float)) and math.isfinite(value)) for value in values),
        "methods_revision": runtime.get("methods_revision"),
        "methods_library_sha256": runtime.get("methods_library_sha256"),
        "cuda": runtime.get("cuda_visible_devices") is not None or "cuda=1" in (runtime.get("methods_build_info") or ""),
    }


def owner_admission() -> dict:
    """Ask the owners which Methods methods are admitted generic procedures for raw X, and what each requires."""
    import dag_ml
    from n4m import _ffi
    from n4m.roles._base import manifest

    methods = manifest()
    refs = json.loads(dag_ml.n4m_terminal_procedure_refs_json(json.dumps(methods)))
    role_refs = getattr(dag_ml, "n4m_terminal_procedure_role_refs_json", None)
    return {
        "schema": ADMISSION_SCHEMA, "admitted": sorted(refs),
        "role_admitted": json.loads(role_refs(json.dumps(methods))) if role_refs else None,
        "methods": {entry["method_id"]: {"kind": entry["kind"], "roles": sorted(str(role) for role in entry["roles"]),
                                         "required_inputs": sorted(name for name, usage in entry["inputs"].items()
                                                                   if usage == "required"),
                                         "optional_inputs": sorted(name for name, usage in entry["inputs"].items()
                                                                   if usage == "optional")}
                    for entry in methods["methods"]},
        "dag_ml_module": str(Path(dag_ml.__file__).resolve()),
        "methods_library": str(Path(_ffi._loaded_path).resolve()),
        "methods_library_sha256": sha256(Path(_ffi._loaded_path).read_bytes()),
    }


def cohort_entries(admission: dict, families: tuple[str, ...], registries: dict[str, dict]) -> dict[str, list[str]]:
    """The entries of each Python SDK diagnostic suite that the native role manifest declares generic procedures.

    ``registries`` maps a suite to its profile registry, keyed ``(entry, label)``; ``families`` are the id prefixes asked
    for. The Python SDK collector takes these as ``--entry`` flags, so no method list is written by hand.
    """
    procedures = {method for method, entry in admission["methods"].items() if entry["kind"] == "procedure"}
    return {suite: sorted({entry for entry, _ in profiles if entry in procedures and entry.startswith(families)})
            for suite, profiles in registries.items()}


def list_cohort_entries(args: argparse.Namespace) -> int:
    from benchmarks.cross_binding import (
        sdk_diagnostic_profiles,
        sdk_diagnostic_supplements,
    )

    admission = json.loads(args.admission.read_bytes())
    if admission["schema"] != ADMISSION_SCHEMA:
        raise SystemExit("the admission file is not an owner admission record")
    registries = {"extended": sdk_diagnostic_profiles.profiles(), "supplemental": sdk_diagnostic_supplements.profiles()}
    print(json.dumps(cohort_entries(admission, tuple(args.family), registries), sort_keys=True))
    return 0


def git_revision(root: Path) -> str | None:
    try:
        return subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def probe_capabilities(roots: dict[str, Path]) -> dict:
    """Search the consolidated SDK sources for each host's typed procedure entry points."""
    probes = {}
    for host, capabilities in PROBES.items():
        probes[host] = {}
        for capability, (owner, relative, pattern) in capabilities.items():
            base = roots[owner] / relative
            files = [base] if base.is_file() else sorted(path for path in base.rglob("*") if path.is_file()
                                                         and path.suffix in {".js", ".mjs", ".ts", ".rs", ".m", ".R"})
            expression, matches = re.compile(pattern), []
            for path in files:
                for number, line in enumerate(path.read_text(errors="replace").splitlines(), 1):
                    if expression.search(line):
                        matches.append(f"{path.relative_to(roots[owner])}:{number}")
            probes[host][capability] = {"owner": owner, "revision": git_revision(roots[owner]), "searched": relative,
                                        "pattern": pattern, "files_searched": len(files), "matches": len(matches),
                                        "first_matches": matches[:3], "present": bool(matches)}
    return probes


def classify(method: str, case: dict, admission: dict, expected_library: str | None) -> tuple[str, list[str]]:
    """Return the scientific class of one archived case and the reasons that keep it out of the raw-X class."""
    entry = admission["methods"].get(method)
    if entry is None:
        return "no_generic_procedure_role", ["the method has no entry in the Methods role manifest"]
    beyond = sorted(set(case["fit_keys"]) - RAW_FIT_KEYS) + case["auxiliary"] + case["other_sections"]
    required = entry["required_inputs"]
    if beyond or required:
        roles = (admission.get("role_admitted") or {}).get(f"n4m:{method}")
        if roles is not None and set(beyond) | set(required) <= {"target_domain"}:
            return "reference_role_required", ["the scope binds the target_domain reference population"]
        reasons = []
        if beyond:
            reasons.append("the archived case carries operands beyond the input matrix: " + ", ".join(beyond))
        if required:
            reasons.append("the method requires " + ", ".join(required))
        return "named_role_required", reasons
    if f"n4m:{method}" not in admission["admitted"]:
        return "named_role_required", ["the owner does not admit the method as an X-only procedure"]
    problems = []
    if case["dtype"] != "float64":
        problems.append(f"the input matrix is {case['dtype']}, not float64")
    if not case["unique_ids"]:
        problems.append("sample IDs are not unique rows")
    if expected_library and case["methods_library_sha256"] != expected_library:
        problems.append("the archived run used another Methods library")
    return ("raw_x_procedure", []) if not problems else ("invalid_archive", problems)


def in_range(method: str, admission: dict) -> bool:
    """Whether a method is planned: a generic procedure of the native role manifest, whatever its family, or a
    diagnostics/utilities method (reported as having no procedure when the manifest lacks it)."""
    entry = admission["methods"].get(method)
    return method.startswith(FAMILIES) or (entry is not None and entry["kind"] == "procedure")


def route_decision(route: str, status: str, klass: str, reasons: list[str], capabilities: dict,
                   r_sdk: dict | None) -> dict:
    """Decide one cell: run it, or state exactly what it lacks."""
    if status != "missing":
        return {"decision": "not_missing", "b3_status": status}
    cell = {"b3_status": status, "class": klass}
    probe = capabilities[route]["raw_x_chart"]
    if klass == "excluded_cuda_sweep":
        return {**cell, "decision": "excluded", "reason": "CUDA sweep scopes belong to another lane"}
    if not probe["present"]:
        return {**cell, "decision": "blocked", "blocker": "no_host_procedure_chart",
                "reason": f"no terminal-procedure chart host in {probe['owner']} {probe['searched']} "
                          f"({probe['files_searched']} files searched, 0 matches)"}
    if klass == "raw_x_procedure":
        return {**cell, "decision": "eligible", "route_id": HOST_ROUTE_IDS[route],
                **({"r_sdk": r_sdk} if route == "r" and r_sdk else {})}
    if klass == "reference_role_required":
        return {**cell, "decision": "blocked", "blocker": "host_binds_no_reference_role", "reasons": reasons,
                "capability": capabilities[route]["reference_roles"],
                **({"r_sdk": r_sdk} if route == "r" and r_sdk else {})}
    return {**cell, "decision": "blocked", "blocker": klass, "reasons": reasons,
            **({"r_sdk": r_sdk} if route == "r" and r_sdk else {})}


def r_sdk_outcomes(path: Path | None) -> dict:
    """Return {(method, case): outcome} from the R SDK cohort's route scope: refusals and exclusions."""
    if path is None:
        return {}
    scope = json.loads(path.read_bytes())
    outcomes = {(row["method"], row["case"]): {"outcome": "sdk_refused", "code": row["code"]} for row in scope["refusals"]}
    outcomes.update({(row["method"], row["case"]): {"outcome": "excluded", "category": row["category"]}
                     for row in scope["exclusions"]})
    return outcomes


def build_inventory(matrix: dict, preview: Path, admission: dict, capabilities: dict, r_scope: dict,
                    expected_library: str | None) -> dict:
    rows, errors = [], []
    for method, entry in sorted(matrix["methods"].items()):
        if not in_range(method, admission):
            continue
        for scope in entry["scopes"]:
            if scope["operation"] != OPERATION:
                continue
            cells = {route: scope["bindings"][route]["status"] for route in ROUTES}
            if "missing" not in cells.values():
                continue
            path = preview / scope["primary"]["path"]
            if not path.is_file():
                errors.append(f"{method}/{scope['id']}: the sealed archive {scope['primary']['path']} is not in the preview")
                continue
            case = read_case(path)
            if case["container_sha256"] != scope["primary"]["sha256"] or case["dataset_member_sha256"] != scope["dataset_sha256"]:
                errors.append(f"{method}/{scope['id']}: the preview archive is not the one the matrix measured")
                continue
            if case["method"] != method:
                errors.append(f"{method}/{scope['id']}: the archive records method {case['method']}")
                continue
            klass, reasons = classify(method, case, admission, expected_library)
            if case["cuda"]:
                klass, reasons = "excluded_cuda_sweep", ["the archived run is a CUDA build"]
            r_sdk = r_scope.get((method, scope["id"]))
            rows.append({
                "method": method, "scope": scope["id"], "class": klass, "reasons": reasons,
                "archive": scope["primary"]["path"], "archive_sha256": case["container_sha256"],
                "dataset_sha256": case["dataset_member_sha256"], "parameters": case["parameters"],
                "shape": case["shape"], "non_finite_values": case["non_finite_values"],
                "operands": {"fit": case["fit_keys"], "auxiliary": case["auxiliary"]},
                "routes": {route: route_decision(route, status, klass, reasons, capabilities, r_sdk)
                           for route, status in cells.items()},
            })
    return {"rows": rows, "errors": errors}


def summarize(rows: list[dict]) -> dict:
    """Count the cells before any run: missing cells per family, route and decision, and the blockers."""
    by_family = defaultdict(Counter)
    decisions = defaultdict(Counter)
    blockers = Counter()
    for row in rows:
        family = row["method"].split(".")[0]
        for route, cell in row["routes"].items():
            if cell["decision"] == "not_missing":
                continue
            by_family[family][route] += 1
            decisions[route][cell["decision"]] += 1
            if cell["decision"] == "blocked":
                blockers[(route, cell["blocker"])] += 1
    return {
        "scopes": len(rows),
        "missing_cells_by_family_and_route": {family: dict(sorted(counts.items())) for family, counts in sorted(by_family.items())},
        "missing_cells": sum(sum(counts.values()) for counts in by_family.values()),
        "decisions_by_route": {route: dict(sorted(counts.items())) for route, counts in sorted(decisions.items())},
        "blockers": {f"{route}:{blocker}": count for (route, blocker), count in sorted(blockers.items())},
        "scopes_by_class": dict(sorted(Counter(row["class"] for row in rows).items())),
        "eligible_scopes_by_method": dict(sorted(Counter(row["method"] for row in rows if row["class"] == "raw_x_procedure").items())),
    }


def plan(args: argparse.Namespace) -> int:
    matrix = json.loads(args.matrix.read_bytes())
    if matrix.get("schema") != "nirs4all-methods.sdk-release-matrix.v1":
        raise SystemExit(f"{args.matrix}: not a strict SDK release matrix")
    admission = json.loads(args.admission.read_bytes()) if args.admission else owner_admission()
    if admission["schema"] != ADMISSION_SCHEMA:
        raise SystemExit("the admission file is not an owner admission record")
    capabilities = probe_capabilities({"core": args.core_root, "dag": args.dag_root})
    expected = args.expect_library or admission.get("methods_library_sha256")
    inventory = build_inventory(matrix, args.preview, admission, capabilities, r_sdk_outcomes(args.r_route_scope), expected)
    document = {
        "schema": SCHEMA, "release_sha": matrix["release_sha"], "sdk_index_sha256": matrix["sdk_index_sha256"],
        "matrix": {"path": str(args.matrix), "sha256": sha256(args.matrix.read_bytes())},
        "preview": str(args.preview), "expected_methods_library_sha256": expected,
        "admission": {key: admission[key] for key in ("admitted", "methods_library_sha256", "dag_ml_module") if key in admission},
        "capabilities": capabilities, "summary": summarize(inventory["rows"]),
        "rows": inventory["rows"], "errors": inventory["errors"],
    }
    args.out.write_text(json.dumps(document, indent=1, sort_keys=True) + "\n")
    print(json.dumps({**document["summary"], "errors": len(document["errors"])}, indent=1))
    return 1 if document["errors"] else 0


def write_admission(args: argparse.Namespace) -> int:
    record = owner_admission()
    args.out.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")
    print(f"{len(record['admitted'])} admitted procedures of {len(record['methods'])} manifest methods")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    admission = commands.add_parser("owner-admission", help="write the owner's admitted-procedure record")
    admission.add_argument("--out", type=Path, required=True)
    admission.set_defaults(run=write_admission)
    cohort = commands.add_parser("cohort-entries", help="list the Python SDK suite entries that are role-manifest procedures")
    cohort.add_argument("--admission", type=Path, required=True)
    cohort.add_argument("--family", action="append", required=True, help="method id prefix, e.g. aom_pop.")
    cohort.set_defaults(run=list_cohort_entries)
    planner = commands.add_parser("plan", help="join the matrix, the raw preview and the host capabilities")
    planner.add_argument("--matrix", type=Path, required=True)
    planner.add_argument("--preview", type=Path, required=True)
    planner.add_argument("--core-root", type=Path, required=True, help="consolidated Core SDK checkout")
    planner.add_argument("--dag-root", type=Path, required=True, help="consolidated DAG-ML checkout")
    planner.add_argument("--admission", type=Path, help="owner admission record; default asks the owners in process")
    planner.add_argument("--r-route-scope", type=Path, help="route-scope.json of the R SDK diagnostic cohort")
    planner.add_argument("--expect-library", help="sha256 of the Methods library the archives must have used")
    planner.add_argument("--out", type=Path, required=True)
    planner.set_defaults(run=plan)
    args = parser.parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
