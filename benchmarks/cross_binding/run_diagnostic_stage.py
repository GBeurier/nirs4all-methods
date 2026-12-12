# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Collect the real diagnostic SDK runs of one Methods candidate into a verified staged preview.

The Python SDK (``run_diagnostic_qualification``), the R SDK (``run_r_diagnostic_cohort``) and the matched
direct-binding cohort (``run_matched_diagnostic_hosts``) each seal their own evidence. Nothing joined them
into a preview the release matrix can read. This driver reads that evidence and calls the existing stager
and C++ pipeline runner; it changes no archive and computes no number.

* ``plan``    reads every sealed archive through Core, checks the candidate identity of each scope, and
              writes one table per scope: the build, the binding and reference archives, the reference
              identity, the R SDK outcome, the direct-binding scenario that provably used the same inputs
              and the routes without an admitted archived run among the inputs (not measured in this stage).
* ``stage``   links the planned roots (a subset by ``--method``), runs the stager once over them and
              re-verifies every staged claim from its own archives. The index must not change. A plan with
              identity errors is refused.
* ``compose`` projects the staged scenarios through the site's canonical-reference selection, with and
              without the published direct (CLI) scenarios, and lists the methods whose canonical
              identity differs between the two execution modes.
* ``cpp``     runs the existing portable C++ pipeline runner on the staged preview.
* ``direct``  proves, per scope, that a matched direct-binding scenario used the sealed inputs and that its
              standalone C++ output equals the sealed binding output; it records the host outcomes.
* ``summary`` counts scopes by method, host and reference role and lists every gap with its cause.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

from benchmarks.cross_binding.pipeline_qualification import (
    path_key,
    read_archives,
    write_json,
)

PLAN_SCHEMA = "n4m-diagnostic-stage-plan-v1"
DIAGNOSTIC_PROFILE = "python-sdk-diagnostics-v1"
R_PROFILE = "r-sdk-diagnostics-v1"
R_HOST = "r-sdk-cohort"
ROLE_ARCHIVES = {"binding": "python-binding.n4a", "reference": "python-reference.n4a"}
# Each suite of the Python SDK collector, its directory below the run root and the library it runs on.
SUITES = {
    "initial": ("python-sdk/initial", "dev-release"),
    "extended": ("python-sdk/extended", "dev-release"),
    "supplemental": ("python-sdk/supplemental", "dev-release"),
    "sweep": ("python-sdk-extra/sweep", "dev-release"),
    "survival": ("python-sdk-extra/survival", "dev-release"),
    "analysis": ("python-sdk-extra/analysis", "analysis-all"),
    "cuda": ("python-sdk-extra/cuda", "cuda-on"),
}
R_SUITES = {"initial", "extended", "supplemental"}
# Routes with no admitted archived diagnostic run among this stage's inputs. The stage measures what the sealed runs
# contain. It assesses no capability of these routes and closes no matrix requirement for them.
N4A_HOSTS_NOT_MEASURED = {
    "js_wasm": "Core WASM role pipeline or DAG-ML v1 terminal-procedure",
    "octave": "typed Octave procedure",
    "rust_linked": "Core Rust archive replay",
    "rust_dynamic": "dynamically linked Core Rust archive replay",
}
HOST_ROUTES = ("python", "r", "octave", "js_wasm", "rust_linked", "rust_dynamic")


def build_key(suite: str) -> str:
    return SUITES[suite][1]


def discover(runs: Path, suites=None) -> dict:
    """Return {(method, case): scope} from the comparison indexes of the Python SDK suites."""
    scopes = {}
    for suite, (relative, build) in SUITES.items():
        if suites and suite not in suites:
            continue
        root = runs / relative
        for index in sorted(root.glob("*/comparison-index.json")):
            record = json.loads(index.read_bytes())
            method = path_key(record["method_id"])
            for case in record["cases"]:
                identifier = path_key(case["id"])
                key = (method, identifier)
                if key in scopes:
                    raise ValueError(f"{method}/{identifier}: sealed by two suites ({scopes[key]['suite']}, {suite})")
                directory = index.parent / identifier
                scopes[key] = {
                    "method": method, "case": identifier, "suite": suite, "build": build, "directory": directory,
                    "comparisons": case["comparisons"],
                    "archives": {role: directory / name for role, name in ROLE_ARCHIVES.items()},
                }
    return scopes


def comparison_status(comparisons: list[dict]) -> dict:
    failed = [edge["field"] for edge in comparisons if edge["status"] not in {"pass", "warning"}]
    warnings = [edge["field"] for edge in comparisons if edge["status"] == "warning"]
    status = "fail" if failed else "warning" if warnings else "pass"
    return {
        "fields": len(comparisons), "failed": failed, "status": status,
        **({"warnings": warnings} if warnings else {}),
    }


def identity_errors(binding: dict, reference: dict, expected: dict, build: str) -> list[str]:
    """Check that two sealed Python SDK archives are one fresh run of the candidate on one dataset."""
    errors = []
    for role, record in (("binding", binding), ("reference", reference)):
        run, runtime, recipe = record["run"], record["run"]["runtime"], record["recipe"]
        if (run["role"], run["mode"]) != (role, "in-n4a"):
            errors.append(f"{role}: archived role/mode is {run['role']}/{run['mode']}")
        if (recipe.get("profile"), recipe.get("language"), recipe.get("engine")) != (DIAGNOSTIC_PROFILE, "Python", "legacy"):
            errors.append(f"{role}: recipe is not the {DIAGNOSTIC_PROFILE} legacy-engine recipe")
        if runtime.get("methods_revision") != expected["revision"]:
            errors.append(f"{role}: Methods revision {runtime.get('methods_revision')} is not {expected['revision']}")
        library = expected["libraries"].get(build)
        if library is not None and runtime.get("methods_library_sha256") != library:
            errors.append(f"{role}: libn4m {runtime.get('methods_library_sha256')} is not the {build} build {library}")
        for field in ("sdk_revision",):
            if expected.get(field) and runtime.get(field) != expected[field]:
                errors.append(f"{role}: {field} {runtime.get(field)} differs from {expected[field]}")
        if runtime.get("sdk_source_dirty") or runtime.get("qualification_source_dirty"):
            errors.append(f"{role}: the SDK or the qualification source was dirty")
    if binding["datasetSha256"] != reference["datasetSha256"]:
        errors.append("binding and reference sealed different datasets")
    keys = ("sdk_version", "sdk_revision", "methods_library_sha256", "methods_build_info")
    if any(binding["run"]["runtime"].get(key) != reference["run"]["runtime"].get(key) for key in keys):
        errors.append("binding and reference ran on different SDK or libn4m builds")
    return errors


def reference_identity(reference: dict) -> dict:
    runtime, [step] = reference["run"]["runtime"], reference["recipe"]["pipeline"]
    return {
        "implementation": step["implementation"],
        "language": runtime.get("reference_language") or "Python",
        "versions": dict(sorted((runtime.get("reference_versions") or {}).items())),
    }


def r_outcomes(runs: Path, scopes: dict) -> tuple[dict, dict]:
    """Return ({(method, case): R SDK outcome}, receipt header) for the sealed R SDK cohort of the same run root."""
    root = runs / R_HOST
    scope = json.loads((root / "route-scope.json").read_bytes())
    sealed = {}
    for index in sorted(root.glob("*/comparison-index.json")):
        record = json.loads(index.read_bytes())
        for case in record["cases"]:
            sealed[(record["method_id"], case["id"])] = {
                "runs": {run["id"]: run["archive"] for run in case["runs"]},
                "comparisons": case["comparisons"],
            }
    refused = {(row["method"], row["case"]): row for row in scope["refusals"]}
    excluded = {(row["method"], row["case"]): row for row in scope["exclusions"]}
    outcomes = {}
    for key, python in scopes.items():
        if key in sealed:
            outcomes[key] = {"outcome": "sealed", **comparison_status(sealed[key]["comparisons"]),
                             "archives": sealed[key]["runs"]}
        elif key in refused:
            row = refused[key]
            outcomes[key] = {"outcome": "sdk_refused", "code": row["code"], "reason": row["message"],
                             "direct_probe": row.get("direct_binding_probe")}
        elif key in excluded:
            outcomes[key] = {"outcome": "excluded", "category": excluded[key]["category"], "reason": excluded[key]["reason"]}
        elif python["suite"] not in R_SUITES:
            outcomes[key] = {"outcome": "not_in_cohort",
                             "reason": f"the R cohort replays the default suites only; this scope is in the {python['suite']} suite"}
        else:
            outcomes[key] = {"outcome": "missing", "reason": "the default-suite scope has no R receipt, refusal or exclusion"}
    header = {key: scope[key] for key in ("profile", "r_sdk_revision", "methods_library_sha256", "scope")}
    return outcomes, header


def wasm_accounting(path: Path | None) -> dict:
    """Return {(method, case): category} from the DAG-ML v1 terminal-procedure accounting of the sealed SDK cohort."""
    if path is None:
        return {}
    record = json.loads(path.read_bytes())
    return {(row["method"], row["scenario"]): row["category"] for row in record["rows"]}


def hosts_not_measured(wasm: dict, key: tuple) -> dict:
    """Return, per route without an admitted archived run in the inputs, that it was not measured in this stage.

    The optional DAG-ML v1 accounting category of the scope is recorded as a fact of that accounting only.
    """
    hosts = {}
    for host, route in N4A_HOSTS_NOT_MEASURED.items():
        row = {"outcome": "not_measured",
               "reason": f"no admitted archived {route} run of this scope is among this stage's inputs; "
                         "not measured or admitted in this stage"}
        if host == "js_wasm" and key in wasm:
            row["dag_terminal_procedure_category"] = wasm[key]
        hosts[host] = row
    return hosts


def normalized(value):
    if isinstance(value, dict):
        return {key: normalized(item) for key, item in sorted(value.items())}
    if isinstance(value, (list, tuple)):
        return [normalized(item) for item in value]
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return float(value)
    return value


def tensor_digest(field: dict) -> str | None:
    """Digest of a JSON tensor as contiguous little-endian binary64, or None when it has no values."""
    import numpy as np

    if field is None:
        return None
    array = np.asarray([np.nan if value is None else value for value in field["values"]], dtype="<f8")
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def exact_members(archive: Path, record: dict, names=("dataset.json", "recipe.json", "result.json")) -> dict:
    """Read members of a Core-verified archive as stored, so that -0.0 and every binary64 survive.

    Core's reader re-serializes JSON, which turns -0.0 into 0. The container digest must equal the one Core verified
    and each member digest must equal the one the container's manifest records.
    """
    data = archive.read_bytes()
    if hashlib.sha256(data).hexdigest() != record["sha256"]:
        raise ValueError(f"{archive}: the file is not the container Core verified")
    with ZipFile(BytesIO(data)) as container:
        digests = {member["path"]: member["sha256"] for member in json.loads(container.read("manifest.json"))["members"]}
        members = {}
        for name in names:
            raw = container.read(name)
            if hashlib.sha256(raw).hexdigest() != digests[name]:
                raise ValueError(f"{archive}: member {name} differs from its manifest digest")
            members[name.removesuffix(".json")] = json.loads(raw)
    return members


# Where each named input of a matched direct scenario lives in a sealed dataset.
SEALED_OPERANDS = (
    ("X", "fit", "x"), ("y", "fit", "y"), ("y", "auxiliary", "target"), ("X_target", "auxiliary", "target_domain"),
    ("X_eval", "evaluate", "x"), ("y_eval", "evaluate", "y"), ("baselines", "auxiliary", "baselines"),
)


def sealed_operands(dataset: dict) -> tuple[dict, list]:
    """Return ({scenario input name: digest}, [sealed operands no scenario input name covers])."""
    operands, covered = {}, set()
    for name, section, key in SEALED_OPERANDS:
        field = dataset.get(section, {}).get(key)
        if field is not None:
            operands[name] = tensor_digest(field)
            covered.add((section, key))
    ignored = {"sample_ids", "target_columns"}
    leftover = [(section, key) for section in ("fit", "evaluate", "auxiliary") for key in dataset.get(section, {})
                if key not in ignored and (section, key) not in covered]
    return operands, leftover


def direct_scenario(record: dict, scenarios: list[dict], arrays: Path) -> dict | None:
    """Return the matched direct scenario that used the sealed operands and parameters, bit for bit.

    Every sealed operand must be a scenario input of the same digest and every scenario input a sealed operand; a
    sealed operand that no scenario input covers (folds, groups, backgrounds) leaves the identity unproven.
    """
    import numpy as np

    operands, leftover = sealed_operands(record["dataset"])
    [step] = record["recipe"]["pipeline"]
    if leftover or "X" not in operands:
        return None
    parameters = normalized(step["parameters"])
    for scenario in scenarios:
        if scenario["method"] != step["entry"] or set(scenario["inputs"]) != set(operands):
            continue
        stored = {name: hashlib.sha256(np.ascontiguousarray(np.load(arrays / item["path"]), dtype="<f8").tobytes()).hexdigest()
                  for name, item in scenario["inputs"].items()}
        if stored == operands and normalized(scenario.get("parameters") or {}) == parameters:
            return scenario
    return None


def sealed_output_link(record: dict, scenario: dict, arrays: Path) -> dict:
    """Compare the sealed binding fields, concatenated in archive order, with the standalone C++ output of the scenario.

    Without a per-method adapter only an identical flat layout can be proven. Any other result is reported as an
    unmapped layout: a table with counts in a column and the same fields in another order differs element by
    element although both outputs agree, so a difference of unmapped layouts is not a discrepancy.
    """
    import numpy as np

    [output] = record["result"]["outputs"]
    parts = [np.asarray([np.nan if value is None else float(value) for value in field["values"]], dtype="<f8").ravel()
             for field in output["fields"].values()]
    sealed = np.concatenate(parts) if parts else np.empty(0, dtype="<f8")
    native = np.asarray(np.load(arrays / scenario["native"]["output"]["path"]), dtype="<f8").ravel()
    same = (sealed.size == native.size and np.array_equal(sealed, native, equal_nan=True)
            and np.array_equal(np.signbit(sealed), np.signbit(native)))
    return {"status": "bit_identical" if same else "layout_unmapped",
            "sealed_values": int(sealed.size), "native_values": int(native.size)}


def direct_row(scenario: dict, cells: dict, link: dict) -> dict:
    """Record the direct-binding scenario that used the sealed operands and what each route measured on it.

    A route equals the sealed binding output only through the standalone C++ output of the same operands: it must be
    bit-identical to that output and the sealed output must be bit-identical to it in an identical layout.
    """
    proven = link["status"] == "bit_identical"
    return {
        "basis": "bit-identical X and y and equal parameters, machine-checked against the sealed dataset",
        "scenario": scenario["id"], "build": scenario.get("build"),
        "native_output_sha256": scenario["native"]["output"]["sha256"],
        "sealed_binding_vs_standalone_cpp": link,
        "reference": {key: scenario["reference"].get(key) for key in ("symbol", "packages", "language", "version")},
        "routes": {route: {"outcome": cell["outcome"],
                           "bitwise_identical_to_native": (cell.get("vs_native") or {}).get("bitwise_identical"),
                           "equals_sealed_binding": ((cell.get("vs_native") or {}).get("bitwise_identical") is True)
                           if proven else None}
                   for route, cell in sorted(cells.items())},
    }


def read_pairs(scopes: dict, core_sdk: Path, node: str) -> dict:
    """Read each method's archives in one Core process and return {(method, case): {role: record}}."""
    by_method = defaultdict(list)
    for key in scopes:
        by_method[key[0]].append(key)
    records = {}
    missing = [str(path) for scope in scopes.values() for path in scope["archives"].values() if not path.is_file()]
    if missing:
        raise ValueError(f"{len(missing)} sealed archives are missing, first {missing[0]}")
    for method, keys in sorted(by_method.items()):
        paths = [scopes[key]["archives"][role] for key in keys for role in ROLE_ARCHIVES]
        read = read_archives(paths, core_sdk, node)
        for index, key in enumerate(keys):
            records[key] = {"binding": read[2 * index], "reference": read[2 * index + 1]}
    return records


def plan(args) -> int:
    scopes = discover(args.runs, args.suite)
    if args.method:
        scopes = {key: scope for key, scope in scopes.items() if key[0] in args.method}
    if not scopes:
        raise SystemExit("no sealed diagnostic scope selected")
    expected = {"revision": args.revision, "sdk_revision": args.sdk_revision,
                "libraries": dict(pair.split("=", 1) for pair in args.library)}
    records = read_pairs(scopes, args.core_sdk, args.node)
    r_by_scope, r_header = r_outcomes(args.runs, scopes)
    wasm = wasm_accounting(args.wasm_accounting)
    matched = json.loads((args.runs / "matched-hosts" / "matched-diagnostic-hosts-v1.json").read_bytes())
    cells = defaultdict(dict)
    for cell in matched["cells"]:
        cells[cell["scenario_id"]][cell["route"]] = cell
    rows, errors, libraries = [], [], defaultdict(set)
    from benchmarks.cross_binding.run_diagnostic_qualification import (
        supports_native_diagnostic,
    )

    for key, scope in sorted(scopes.items()):
        pair = records[key]
        binding, reference = pair["binding"], pair["reference"]
        problems = identity_errors(binding, reference, expected, scope["build"])
        libraries[scope["build"]].add(binding["run"]["runtime"].get("methods_library_sha256"))
        if (binding["run"]["method"], binding["run"]["scenario"]) != key:
            problems.append("the archive names another method or scenario")
        [step] = binding["recipe"]["pipeline"]
        params = step["parameters"]
        exact = exact_members(scope["archives"]["binding"], binding)
        direct = direct_scenario(exact, matched["scenarios"], args.runs / "matched-hosts") if not args.skip_direct else None
        row = {
            "method": key[0], "case": key[1], "suite": scope["suite"], "build": scope["build"],
            "binding": {"archive": scope["archives"]["binding"].relative_to(args.runs).as_posix(),
                        "sha256": binding["sha256"]},
            "reference": {"archive": scope["archives"]["reference"].relative_to(args.runs).as_posix(),
                          "sha256": reference["sha256"], **reference_identity(reference)},
            "dataset_sha256": binding["datasetSha256"],
            "comparison": comparison_status(scope["comparisons"]),
            "cpp_pipeline": {"supported_by_probe": supports_native_diagnostic(step["entry"], params)},
            "r_sdk": r_by_scope[key],
            "direct_hosts": (direct_row(direct, cells[direct["id"]],
                                        sealed_output_link(exact, direct, args.runs / "matched-hosts"))
                             if direct else None),
            "n4a_hosts": hosts_not_measured(wasm, key),
            "errors": problems,
        }
        rows.append(row)
        errors += [f"{key[0]}/{key[1]}: {problem}" for problem in problems]
    for build, shas in libraries.items():
        if len(shas) != 1:
            errors.append(f"{build}: scopes ran on {len(shas)} different libraries {sorted(map(str, shas))}")
    document = {
        "schema": PLAN_SCHEMA, "revision": args.revision, "runs": str(args.runs), "r_cohort": r_header,
        "observed_libraries": {build: sorted(shas) for build, shas in sorted(libraries.items())},
        "scopes": rows, "errors": errors, "summary": summarize(rows),
    }
    write_json(args.out, document)
    print(json.dumps({"scopes": len(rows), "errors": len(errors), **document["summary"]["roles"]}, indent=2))
    return 1 if errors else 0


def summarize(rows: list[dict]) -> dict:
    by_method = defaultdict(Counter)
    for row in rows:
        by_method[row["method"]]["scopes"] += 1
        by_method[row["method"]]["r_sealed"] += row["r_sdk"]["outcome"] == "sealed"
        by_method[row["method"]]["direct"] += row["direct_hosts"] is not None
    return {
        "roles": {
            "python_binding": len(rows),
            "python_reference": len(rows),
            "binding_vs_reference_pass": sum(row["comparison"]["status"] == "pass" for row in rows),
            "r_sdk": dict(Counter(row["r_sdk"]["outcome"] for row in rows)),
            "direct_hosts_identical_inputs": sum(row["direct_hosts"] is not None for row in rows),
            "cpp_pipeline_probe_supported": sum(row["cpp_pipeline"]["supported_by_probe"] for row in rows),
            "by_build": dict(Counter(row["build"] for row in rows)),
        },
        "methods": {method: dict(counter) for method, counter in sorted(by_method.items())},
    }


def link_roots(plan_document: dict, out: Path, methods: set | None) -> tuple[list[Path], Path | None]:
    """Link the planned method directories into one root per suite, and one R host root, below ``out``."""
    runs = Path(plan_document["runs"])
    roots, hosts = {}, out / "inputs" / "r"
    wanted = defaultdict(set)
    for row in plan_document["scopes"]:
        if methods and row["method"] not in methods:
            continue
        wanted[row["suite"]].add(row["method"])
    for suite, names in sorted(wanted.items()):
        root = out / "inputs" / suite
        root.mkdir(parents=True)
        for method in sorted(names):
            (root / method).symlink_to((runs / SUITES[suite][0] / method).resolve(strict=True))
        roots[suite] = root
    r_methods = sorted({row["method"] for row in plan_document["scopes"]
                        if (not methods or row["method"] in methods) and row["r_sdk"]["outcome"] == "sealed"})
    if r_methods:
        hosts.mkdir(parents=True)
        for method in r_methods:
            (hosts / method).symlink_to((runs / R_HOST / method).resolve(strict=True))
    return list(roots.values()), hosts if r_methods else None


def stage(args) -> int:
    document = json.loads(args.plan.read_bytes())
    if document["errors"]:
        raise SystemExit(f"the plan has {len(document['errors'])} identity errors; fix them and plan again")
    out = args.out.resolve()
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    work = out.parent / f".{out.name}.work"
    if work.exists():
        raise SystemExit(f"refusing to reuse {work}")
    work.mkdir(parents=True)
    base = work / "base"
    base.mkdir()
    (base / "index.json").write_text("{}\n")
    roots, hosts = link_roots(document, work, set(args.method) if args.method else None)
    command = [sys.executable, "-m", "benchmarks.cross_binding.stage_spectral_sdk_preview",
               "--preview", str(base), "--out", str(out), "--core-sdk", str(args.core_sdk), "--node", args.node]
    for root in roots:
        command += ["--diagnostic-recorded", str(root)]
    if hosts:
        command += ["--diagnostic-hosts", str(hosts)]
    code = subprocess.run(command, check=False).returncode
    shutil.rmtree(work)
    if code:
        return code
    return reverify(out, args.core_sdk, args.node)


def reverify(stage_root: Path, core_sdk: Path, node: str) -> int:
    """Re-project every staged diagnostic claim from its own archives and require an unchanged index."""
    from benchmarks.cross_binding import stage_spectral_sdk_preview as stager

    index = stage_root / "index.json"
    catalog = json.loads(index.read_bytes())
    before = json.dumps(catalog, sort_keys=True)
    with ThreadPoolExecutor(max_workers=2) as executor:
        stager.verify_preview_results(stage_root, catalog, core_sdk, node, executor)
    if json.dumps(catalog, sort_keys=True) != before:
        raise SystemExit("re-verification changed the staged index")
    print(json.dumps({"verified_methods": len(catalog), "verified_cases": sum(len(e["cases"]) for e in catalog.values())}))
    return 0


def build_compositions(stage_root: Path, site: Path, out: Path, repo: Path) -> dict:
    """Project the staged scenarios through the site's canonical selection, with and without the CLI scenarios."""
    sys.path.insert(0, str(repo))
    from docs._extras.comparison_reference import attach_canonical_reference

    staged = json.loads((stage_root / "index.json").read_bytes())
    published = {method["id"]: method for method in json.loads(site.read_bytes())["methods"]}
    variants = {"with-direct": [], "pipeline-only": []}
    ledger = {}
    for method_id, entry in staged.items():
        base = published[method_id]
        for variant, methods in variants.items():
            method = {"id": method_id, "validation": base["validation"],
                      "scenarios": copy.deepcopy(base["scenarios"]) if variant == "with-direct" else [],
                      "pipelineScenarios": copy.deepcopy(entry["scenarios"])}
            attach_canonical_reference(method)
            methods.append(method)
            canonical = method.get("canonicalReference") or {}
            measurement = canonical.get("measurement", {})
            ledger.setdefault(method_id, {})[variant] = {
                "kind": canonical.get("kind"),
                "reference": {key: measurement.get(key) for key in ("name", "language", "version")},
                "operands": dict(Counter(s.get("canonicalReferenceOperand") for s in method["pipelineScenarios"])),
            }
        published_canonical = base.get("canonicalReference") or {}
        ledger[method_id]["published_cli"] = {
            "kind": published_canonical.get("kind"),
            "reference": {key: published_canonical.get("measurement", {}).get(key) for key in ("name", "language", "version")},
        }
        both = ledger[method_id]
        both["status"] = identity_status(both)
    for variant, methods in variants.items():
        write_json(out / f"comparison-predict.{variant}.json", {"schema": "staged-composition-v1", "methods": methods})
    return ledger


def identity_status(row: dict) -> str:
    """Classify how the CLI canonical reference and the references executed in the n4a pipelines relate.

    A standalone oracle is admissible standalone only. The pipeline scopes are credited with the canonical reference
    (``canonicalReferenceOperand == "reference"``) only when the site selects the executed reference as that operand.
    """
    cli, mixed, pipeline = row["published_cli"], row["with-direct"], row["pipeline-only"]
    operands = mixed["operands"].get("reference", 0)
    if mixed["kind"] == "native":
        return "cli_native_reference"
    if cli["kind"] != "external":
        return "canonical_set_by_pipeline_reference_only" if operands else "no_pipeline_operand"
    if cli["reference"] != mixed["reference"]:
        return "canonical_moved_by_pipeline_reference"
    if operands:
        return "same_reference_executed_in_pipeline"
    return "standalone_only_version_or_callable_split" if pipeline["reference"] != mixed["reference"] else "no_pipeline_operand"


def compose(args) -> int:
    out = args.out.resolve()
    out.mkdir(parents=True)
    ledger = build_compositions(args.preview, args.site_composition, out, args.repo)
    write_json(out / "composition-report.json", ledger)
    print(json.dumps(dict(Counter(row["status"] for row in ledger.values())), indent=2))
    return 0


def cpp(args) -> int:
    """Run the existing portable C++ pipeline runner in this interpreter.

    The runner replays each sealed SDK run, so the interpreter must be the one that sealed it (its Python, SDK and
    libn4m identity are compared). ``--append-site-packages`` adds the SDK's dependencies after the interpreter's own,
    as the Python SDK collector did, so that no package of the sealed run is shadowed.
    """
    import runpy

    for path in args.append_site_packages:
        sys.path.append(str(path))
    argv = ["run_cpp_pipeline_reference", "--kind", "diagnostics",
            "--preview", str(args.preview), "--composition", str(args.composition), "--out", str(args.out.resolve()),
            "--build-root", str(args.build_root), "--core-sdk", str(args.core_sdk), "--node", args.node,
            "--revision", args.revision, "--diagnostic-build", args.build]
    for method in args.method or ():
        argv += ["--method", method]
    sys.argv = argv
    try:
        runpy.run_module("benchmarks.cross_binding.run_cpp_pipeline_reference", run_name="__main__")
    except SystemExit as stop:
        return int(stop.code or 0)
    return 0


def summary(args) -> int:
    """Count the staged evidence by method, host and reference role and list every gap with its cause."""
    document = json.loads(args.plan.read_bytes())
    rows = document["scopes"]
    staged = json.loads((args.preview / "index.json").read_bytes())
    ledger = json.loads(args.composition_report.read_bytes()) if args.composition_report else {}
    cases = {(method, case["id"]): case for method, entry in staged.items() for case in entry["cases"]}
    methods = defaultdict(Counter)
    routes = defaultdict(Counter)
    for row in rows:
        key = (row["method"], row["case"])
        case = cases.get(key)
        counter = methods[row["method"]]
        counter["scopes"] += 1
        counter["staged"] += case is not None
        counter["python_binding_vs_reference_pass"] += case is not None and case["comparison"]["status"] == "pass"
        counter["r_sdk_binding"] += case is not None and "diagnosticHostReceipt" in case
        counter["r_sdk_reference"] += case is not None and any(
            link["path"].endswith("r-sdk-reference.n4a") for link in case.get("libraryArchives", ()))
        counter["cpp_native_vs_external_reference"] += case is not None and "cppNative" in case
        counter["cpp_as_reference"] += case is not None and "cppReference" in case
        counter["direct_scope"] += row["direct_hosts"] is not None
        if row["direct_hosts"]:
            for route, cell in row["direct_hosts"]["routes"].items():
                routes[route][cell["outcome"]] += 1
    report = {
        "revision": document["revision"], "plan_errors": document["errors"],
        "scopes": len(rows), "staged_cases": len(cases), "methods_staged": len(staged),
        "by_role": {
            "python_sdk_binding": sum(c["staged"] for c in methods.values()),
            "python_sdk_reference_executed_in_pipeline": sum(c["staged"] for c in methods.values()),
            "r_sdk_binding": sum(c["r_sdk_binding"] for c in methods.values()),
            "r_sdk_reference": sum(c["r_sdk_reference"] for c in methods.values()),
            "cpp_native_vs_external_reference": sum(c["cpp_native_vs_external_reference"] for c in methods.values()),
            "cpp_as_reference": sum(c["cpp_as_reference"] for c in methods.values()),
            "direct_binding_scopes": sum(c["direct_scope"] for c in methods.values()),
        },
        "direct_binding_routes": {route: dict(counter) for route, counter in sorted(routes.items())},
        "direct_sealed_output_link": dict(Counter(
            row["direct_hosts"]["sealed_binding_vs_standalone_cpp"]["status"] for row in rows if row["direct_hosts"])),
        "reference_identity": dict(Counter(row["status"] for row in ledger.values())),
        "by_method": {method: dict(counter) for method, counter in sorted(methods.items())},
        "gaps": gaps(rows, cases, ledger),
    }
    write_json(args.out, report)
    print(json.dumps({key: value for key, value in report.items() if key not in {"gaps", "by_method"}}, indent=2))
    print(json.dumps({gap: {cause: len(scopes) for cause, scopes in causes.items()} for gap, causes in report["gaps"].items()}, indent=2))
    return 0


def gaps(rows: list[dict], cases: dict, ledger: dict) -> dict:
    result = defaultdict(lambda: defaultdict(list))
    for row in rows:
        scope = f"{row['method']}/{row['case']}"
        case = cases.get((row["method"], row["case"]), {})
        if row["r_sdk"]["outcome"] != "sealed":
            result["r_sdk"][f"{row['r_sdk']['outcome']}: {row['r_sdk'].get('reason') or row['r_sdk'].get('category')}"].append(scope)
        if row["direct_hosts"] is None:
            result["direct_hosts"]["no matched direct scenario with bit-identical sealed operands and parameters"].append(scope)
        elif row["direct_hosts"]["sealed_binding_vs_standalone_cpp"]["status"] != "bit_identical":
            result["direct_hosts_output_link"][
                "the matched native output has another layout than the sealed fields (a per-method adapter would be needed)"
            ].append(scope)
        if "cppNative" not in case and "cppReference" not in case:
            status = ledger.get(row["method"], {}).get("status")
            if status == "standalone_only_version_or_callable_split":
                cause = ("the standalone CLI oracle and the executed n4a reference differ in version, so the n4a reference is not "
                         "the canonical operand and a C++ comparison with it is not required")
            elif not row["cpp_pipeline"]["supported_by_probe"]:
                cause = "no standalone C++ diagnostic fixture for this profile in the pipeline probe (n4m_diagnostics_live_native)"
            else:
                cause = "not replayed: the scope is not the canonical operand of its method"
            result["cpp_native"][cause].append(scope)
        for host, state in row["n4a_hosts"].items():
            result[f"n4a_{host}"][state["reason"]].append(scope)
    return {gap: dict(causes) for gap, causes in result.items()}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    def common(sub, **names):
        for name, required in names.items():
            sub.add_argument(f"--{name.replace('_', '-')}", type=Path, required=required)

    plan_parser = commands.add_parser("plan")
    common(plan_parser, runs=True, core_sdk=True, out=True, wasm_accounting=False)
    plan_parser.add_argument("--node", default="node")
    plan_parser.add_argument("--revision", required=True)
    plan_parser.add_argument("--sdk-revision")
    plan_parser.add_argument("--library", action="append", default=[], metavar="BUILD=SHA256")
    plan_parser.add_argument("--suite", action="append", choices=sorted(SUITES))
    plan_parser.add_argument("--method", action="append")
    plan_parser.add_argument("--skip-direct", action="store_true")
    stage_parser = commands.add_parser("stage")
    common(stage_parser, plan=True, core_sdk=True, out=True)
    stage_parser.add_argument("--node", default="node")
    stage_parser.add_argument("--method", action="append")
    compose_parser = commands.add_parser("compose")
    common(compose_parser, preview=True, site_composition=True, out=True, repo=True)
    cpp_parser = commands.add_parser("cpp")
    common(cpp_parser, preview=True, composition=True, out=True, build_root=True, core_sdk=True)
    cpp_parser.add_argument("--node", default="node")
    cpp_parser.add_argument("--revision", required=True)
    cpp_parser.add_argument("--build", choices=("dev-release", "analysis-all"), default="dev-release")
    cpp_parser.add_argument("--method", action="append")
    cpp_parser.add_argument("--append-site-packages", type=Path, action="append", default=[])
    summary_parser = commands.add_parser("summary")
    common(summary_parser, plan=True, preview=True, out=True, composition_report=False)
    args = parser.parse_args()
    return {"plan": plan, "stage": stage, "compose": compose, "cpp": cpp, "summary": summary}[args.command](args)


if __name__ == "__main__":
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    raise SystemExit(main())
