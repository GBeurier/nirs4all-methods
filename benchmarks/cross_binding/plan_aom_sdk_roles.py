# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Plan the host-route qualification of the original AOM and POP SDK scopes.

The strict release matrix lists, per SDK scope, the binding routes that no archive covers.
The raw staged preview holds the sealed Python SDK archive of each scope, and the generated
role manifest of the candidate library says which Methods roles a host SDK can fit and
predict. This tool joins the three and groups the open scopes by the owner route that
really exists:

* ``generated-role``: a predicting regressor role of the manifest. Every host SDK can fit
  it from the archived calibration rows, so one reusable batch covers all five routes.
* ``generated-generic-role``: a manifest entry that is not a predicting regressor. The
  Core role pipelines refuse it.
* ``python-dedicated-estimator``: the archived operator is a Python facade over a dedicated
  C ABI procedure (a campaign, a search or a stack) and no host SDK declares a role for it.

Scopes of the diagnostics protocol keep their own host runners and are reported apart.
The tool reads only; it never changes an archive and never decides a verdict.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

SCHEMA = "n4m-aom-sdk-role-plan-v1"
ROUTES = ("r", "js_wasm", "octave", "rust_linked", "rust_dynamic")
GENERATED_ROLE = "generated-role"
GENERIC_ROLE = "generated-generic-role"
DEDICATED = "python-dedicated-estimator"
ROLE_OPERATOR_PREFIX = "n4m.roles."
DIAGNOSTICS = "python-sdk-diagnostics-v1"
PREDICTION = "python-sdk-prediction-v1"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_recipe(archive: Path) -> dict:
    with ZipFile(archive) as package:
        return json.loads(package.read("recipe.json"))


def operator(step: dict) -> str:
    """Name the archived callable: SDK recipes record an operator, diagnostics a class or call."""
    return step.get("operator") or step.get("class") or step.get("call") or "unrecorded"


def manifest_entry(manifest: dict | None, method: str) -> dict | None:
    return None if manifest is None else manifest.get(method)


def owner_route(entry: dict | None) -> str:
    if entry is None:
        return DEDICATED
    if "regressor" in entry["roles"] and "predict" in entry["capabilities"]:
        return GENERATED_ROLE
    return GENERIC_ROLE


def required_inputs(entry: dict) -> list[str]:
    return sorted(name for name, level in entry["inputs"].items() if name != "y" and level == "required")


def refusal(method: str, recipe: dict, entry: dict | None, protocol: str, limitation) -> str | None:
    """Return why the generated host roles cannot carry this scope, or None when they can."""
    if protocol != PREDICTION:
        return f"{protocol}: the diagnostics host runners own this protocol"
    step = recipe["pipeline"][-1]
    if entry is None:
        return (f"{operator(step)} is a Python facade over a dedicated procedure; "
                f"no generated host role declares {method}")
    if owner_route(entry) == GENERIC_ROLE:
        return f"{method} is a generic role without a predict capability, so Core role pipelines refuse it"
    return limitation(method, recipe)


def wasm_declares(wasm: dict | None, method: str) -> bool | None:
    return None if wasm is None else method in wasm


def plan(matrix: dict, preview: Path, manifest: dict | None, wasm: dict | None, limitation, prefixes: tuple[str, ...],
         methods: tuple[str, ...] = ()) -> dict:
    """Join the matrix gaps of the selected methods with their archives and generated roles."""
    index = json.loads((preview / "index.json").read_bytes())
    document = {"schema": SCHEMA, "release_sha": matrix["release_sha"], "matrix_index_sha256": matrix["sdk_index_sha256"],
                "preview_index_sha256": sha256_file(preview / "index.json"), "methods": {}}
    wanted = [name for name in sorted(matrix["methods"]) if name.startswith(prefixes) or name in methods]
    for method in wanted:
        entry = manifest_entry(manifest, method)
        cases = {case["id"]: case for case in index.get(method, {}).get("cases", [])}
        scopes, step = [], None
        for scope in matrix["methods"][method]["scopes"]:
            missing = [route for route in ROUTES if scope["bindings"][route]["status"] == "missing"]
            if not missing:
                continue
            case = cases[scope["id"]]
            archive = preview / case["native"]
            if scope["primary"]["path"] != case["native"] or sha256_file(archive) != scope["primary"]["sha256"]:
                raise ValueError(f"{method}/{scope['id']}: the preview archive is not the matrix primary")
            recipe = read_recipe(archive)
            step = recipe["pipeline"][-1]
            cause = refusal(method, recipe, entry, scope["protocol"], limitation)
            scopes.append({
                "id": scope["id"], "protocol": scope["protocol"], "operation": scope["operation"],
                "basis": step.get("qualification_route"), "archive": case["native"],
                "archive_sha256": scope["primary"]["sha256"], "dataset_sha256": scope["dataset_sha256"],
                "missing": missing, "cpp_native": scope["cpp_native"]["status"],
                "executable": cause is None, "refusal": cause,
            })
        if not scopes:
            continue
        route = owner_route(entry)
        document["methods"][method] = {
            "operator": operator(step),
            "family": "single-role" if operator(step).startswith(ROLE_OPERATOR_PREFIX) else "procedure-or-stack",
            "owner_route": route,
            "manifest_roles": entry["roles"] if entry else None,
            "manifest_capabilities": entry["capabilities"] if entry else None,
            "required_fit_inputs": required_inputs(entry) if entry else None,
            "wasm_declares": wasm_declares(wasm, method),
            "parameters": sorted(step.get("params") or {}),
            "scopes": scopes,
        }
    document["summary"] = summarize(document["methods"])
    return document


def summarize(methods: dict) -> dict:
    gaps, causes = Counter(), defaultdict(Counter)
    scopes = Counter()
    for entry in methods.values():
        for scope in entry["scopes"]:
            key = f"{entry['owner_route']}/{entry['family']}"
            scopes[key, scope["executable"]] += 1
            for route in scope["missing"]:
                gaps[key, "executable" if scope["executable"] else "owner"] += 1
                if scope["refusal"]:
                    causes[key][scope["refusal"]] += 1
    return {
        "scopes": {f"{key}|{'executable' if state else 'owner'}": count for (key, state), count in sorted(scopes.items())},
        "missing_route_checks": {f"{key}|{state}": count for (key, state), count in sorted(gaps.items())},
        "totals": {"scopes": sum(scopes.values()), "missing_route_checks": sum(gaps.values()),
                   "executable_route_checks": sum(c for (_, s), c in gaps.items() if s == "executable")},
        "owner_causes": {key: dict(counter) for key, counter in sorted(causes.items())},
    }


def executable_cases(document: dict) -> list[tuple[str, str]]:
    return [(method, scope["id"]) for method, entry in sorted(document["methods"].items())
            for scope in entry["scopes"] if scope["executable"]]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", type=Path, required=True, help="strict sdk_release_matrix JSON")
    parser.add_argument("--preview", type=Path, required=True, help="raw staged preview whose index the matrix audited")
    parser.add_argument("--out", type=Path, required=True, help="plan JSON")
    parser.add_argument("--prefix", action="append", default=[], help="method ID prefix (default aom_pop.)")
    parser.add_argument("--method", action="append", default=[], help="additional exact method ID")
    parser.add_argument("--wasm-methods-sdk", type=Path, help="Methods WASM index.js whose manifest is compared")
    parser.add_argument("--node", default="node")
    args = parser.parse_args(argv)
    from n4m import roles

    from benchmarks.cross_binding.run_matched_pls_routes import core_role_limitation

    manifest = {entry["method_id"]: entry for entry in roles.manifest()["methods"]}
    wasm = None
    if args.wasm_methods_sdk:
        from benchmarks.cross_binding.run_archived_wasm_transforms import (
            methods_manifest,
        )

        wasm = methods_manifest(argparse.Namespace(node=args.node, methods_sdk=args.wasm_methods_sdk))

    def limitation(method, recipe):
        return core_role_limitation(method, recipe, manifest)

    document = plan(json.loads(args.matrix.read_bytes()), args.preview, manifest, wasm, limitation,
                    tuple(args.prefix or ["aom_pop."]), tuple(args.method))
    args.out.write_text(json.dumps(document, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(document["summary"], indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
