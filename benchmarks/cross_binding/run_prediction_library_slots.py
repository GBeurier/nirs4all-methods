# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Run declared third-party libraries on archived Python SDK prediction scopes.

``run_prediction_qualification --third-party`` fits the registered library learners
(IKPLS, R ``pls``, mixOmics) beside the reference on six fixed witness scenarios. This
runner applies the same profiles to any archived prediction scope: the scope's own
``python-reference.n4a`` recipe keeps its graph and only the learner is replaced by the
declared library adapter, fitted by ``nirs4all.run`` on the exact ``dataset.json`` bytes of
that archive. Each result is sealed beside the reference as a library slot
(``<route>.n4a``), which ``prediction_library_evidence.prediction_libraries`` and the
staged-preview verifier read unchanged.

A scope is refused, with the reason recorded, when the library has no exact counterpart of
the reference learner (``library_implementation``) or when the archive was produced by
another SDK version. A multi-response PLS stays measured and is reported with the external
warning of the profile, never as a pass.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import zipfile
from collections import Counter
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

from benchmarks.cross_binding.execution_host import execution_host
from benchmarks.cross_binding.pipeline_qualification import (
    collect,
    read_archive,
    recipe_alternatives,
    write_json,
)
from benchmarks.cross_binding.prediction_library_evidence import (
    IKPLS_NUMPY,
    IKPLS_SYMBOL,
    MBPLS_SYMBOL,
    PYTHON_SYMBOLS,
    R_SLOT_DEPENDENCIES,
    SKLEARN_ENSEMBLES,
    TENSORLY_HOLDOUT,
    block_widths,
    compare_library,
    library_implementation,
    library_profile,
    library_profiles,
    library_row,
    prediction_libraries,
    project_matched_prediction_slots,
)

TIMING_SCOPE = "One nirs4all.run call including CV, calibration refit and prediction"


def slot_routes(method: str, wanted: list[str]) -> dict[str, str]:
    """Return the declared library slots of a method, restricted to the requested ones."""
    declared = {
        route: profile[0] for route, profile in library_profiles(method).items()
    }
    unknown = sorted(set(wanted) - set(declared))
    if unknown:
        raise ValueError(
            f"{method}: no declared library slot {unknown}; declared {sorted(declared)}"
        )
    return {route: declared[route] for route in wanted}


def dataset_bytes(archive: Path) -> bytes:
    """Return the sealed ``dataset.json`` member exactly as stored."""
    with zipfile.ZipFile(archive) as bundle:
        return bundle.read("dataset.json")


def plan_slot(
    method: str,
    case: str,
    folder: Path,
    routes: dict[str, str],
    core_sdk: Path,
    node: str,
    sdk_version: str,
) -> dict:
    """Read one reference archive and derive the recipe of every requested library, or refuse it."""
    reference = read_archive(folder / "python-reference.n4a", core_sdk, node)
    run = reference["run"]
    if (run["method"], run["scenario"], run["role"], run["mode"]) != (
        method,
        case,
        "reference",
        "in-n4a",
    ):
        raise ValueError(
            "python-reference.n4a does not hold this scope's in-n4a reference"
        )
    raw = dataset_bytes(folder / "python-reference.n4a")
    if sha256(raw).hexdigest() != reference["datasetSha256"]:
        raise ValueError("dataset.json differs from the Core-verified dataset digest")
    if run["runtime"].get("sdk_version") != sdk_version:
        raise ValueError(
            f"the reference ran in SDK {run['runtime'].get('sdk_version')}, this run uses {sdk_version}"
        )
    alternatives = [
        {
            "id": route,
            "role": "third_party",
            "implementation": library_implementation(
                method, reference["recipe"], symbol
            ),
        }
        for route, symbol in routes.items()
    ]
    return {
        "method": method,
        "case": case,
        "folder": folder,
        "reference": reference,
        "data": json.loads(raw),
        "recipes": recipe_alternatives(reference["recipe"], "learner", alternatives),
    }


def measure_slot(plan: dict, runtime: dict, pins, sdk_predictions) -> dict:
    """Fit each planned library through the SDK and compare it with the archived reference."""
    method, reference = plan["method"], plan["reference"]
    (expected,) = reference["result"]["outputs"]
    runs, comparisons = [], []
    for alternative in plan["recipes"]:
        result = sdk_predictions(plan["case"], plan["data"], alternative["recipe"])
        receipt, elapsed = result.pop("engine_receipt"), result.pop("elapsed_ms")
        symbol = alternative["recipe"]["pipeline"][-1]["operator"]
        run = {
            **alternative,
            **result,
            "mode": "in-n4a",
            "runtime": {
                **runtime,
                **pins(symbol),
                "engine_receipt": receipt,
                "elapsed_ms": elapsed,
                "timing_scope": TIMING_SCOPE,
            },
        }
        delta, status = compare_library(
            method,
            run["outputs"][0],
            expected,
            symbol,
            block_widths(reference["recipe"], plan["data"]),
        )
        runs.append(run)
        comparisons.append(
            {"left": run["id"], "right": "python-reference", "status": status, **delta}
        )
    return {
        "id": plan["case"],
        "inputs": plan["data"],
        "runs": runs,
        "comparisons": comparisons,
    }


def library_pins(symbol: str, r_pins: dict) -> dict:
    """Pins an archive records for one library: IKPLS or mbpls and their scikit-learn compatibility, or R versions."""
    if symbol == IKPLS_SYMBOL:
        return {"ikpls": version("ikpls")}
    if symbol == MBPLS_SYMBOL:
        from benchmarks.parity_timing.registry import mbpls_scikit_learn_compat

        return {"mbpls": version("mbpls"), "mbpls_scikit_learn": mbpls_scikit_learn_compat()}
    if symbol in SKLEARN_ENSEMBLES:
        return {"scikit_learn": version("scikit-learn")}
    if symbol == TENSORLY_HOLDOUT:
        return {"tensorly": version("tensorly"), "scikit_learn": version("scikit-learn")}
    return {"r_latent_reference": r_pins}


def measure(args) -> int:
    from benchmarks.cross_binding import run_prediction_qualification as stock

    runtime = campaign_runtime(args.core_sdk, stock)
    selection = json.loads(args.selection.read_bytes())
    methods = {
        target.split("=")[0]: body for target, body in selection["targets"].items()
    }
    routes = {method: slot_routes(method, args.route) for method in methods}
    symbols = {symbol for chosen in routes.values() for symbol in chosen.values()}
    if IKPLS_SYMBOL in symbols and runtime["numpy"] != IKPLS_NUMPY:
        raise SystemExit(
            f"IKPLS routes require NumPy {IKPLS_NUMPY}, found {runtime['numpy']}"
        )
    packages = {
        library_profile(method, symbol)[1]
        for method, chosen in routes.items()
        for symbol in chosen.values()
        if symbol not in PYTHON_SYMBOLS
    }
    packages.update(dependency for symbol in symbols for dependency in R_SLOT_DEPENDENCIES.get(symbol, {}))
    r_pins = stock.r_latent_runtime(packages) if packages else {}
    args.out.mkdir(parents=True)
    rejected, plans, cases = [], {}, {}
    for method, body in methods.items():
        for case in body[
            "slot_cases_without_receipt" if args.without_receipt else "slot_cases"
        ]:
            try:
                plan = plan_slot(
                    method,
                    case,
                    args.preview / method / case,
                    routes[method],
                    args.core_sdk,
                    args.node,
                    runtime["sdk_version"],
                )
            except (ValueError, KeyError) as error:
                rejected.append({"method": method, "case": case, "reason": str(error)})
                continue
            row = measure_slot(
                plan,
                runtime,
                lambda symbol: library_pins(symbol, r_pins),
                stock.sdk_predictions,
            )
            plans.setdefault(method, {})[case] = plan
            cases.setdefault(method, []).append(row)
            print(
                f"{method}/{case}: {[c['status'] for c in row['comparisons']]}",
                flush=True,
            )
    counts = {}
    for method, rows in cases.items():
        collect(
            {"method_id": method, "cases": rows},
            "learner",
            args.out / method,
            args.core_sdk,
            args.node,
        )
        counts[method] = dict(
            Counter(c["status"] for row in rows for c in row["comparisons"])
        )
        verify_sealed(
            method,
            plans[method],
            routes[method],
            args.out / method,
            args.core_sdk,
            args.node,
        )
    write_json(
        args.out / "summary.json",
        {
            "runtime": runtime,
            "routes": args.route,
            "methods": counts,
            "rejected": rejected,
            "r_latent_reference": r_pins,
        },
    )
    print(json.dumps({"methods": counts, "rejected": len(rejected)}, indent=2))
    return (
        1
        if any(status == "fail" for found in counts.values() for status in found)
        else 0
    )


def verify_sealed(
    method: str, plans: dict, routes: dict, directory: Path, core_sdk: Path, node: str
) -> None:
    """Read every sealed slot back through Core and derive its library row against the reference."""
    for case, plan in plans.items():
        for route, symbol in routes.items():
            archive = read_archive(directory / case / f"{route}.n4a", core_sdk, node)
            if archive["datasetSha256"] != plan["reference"]["datasetSha256"]:
                raise ValueError(
                    f"{method}/{case}/{route}: the sealed dataset differs from the reference's bytes"
                )
            library_row(method, archive, plan["reference"], symbol)


def campaign_runtime(core_sdk: Path, stock) -> dict:
    """The SDK, Methods build and adapter provenance shared by every slot of this run."""
    import ctypes
    import hashlib
    import platform
    import subprocess

    import n4m
    import nirs4all
    from n4m._ffi import lib, library_path

    sdk_root = Path(nirs4all.__file__).resolve().parents[1]
    head = subprocess.run(
        ["git", "-C", str(sdk_root), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    runner = Path(__file__).resolve()
    git = ["git", "-C", str(runner.parent)]
    return {
        "python": platform.python_version(),
        "sdk": "nirs4all.run",
        "sdk_version": nirs4all.__version__,
        "sdk_source_revision": head.stdout.strip() if head.returncode == 0 else None,
        "scikit_learn": version("scikit-learn"),
        "scipy": version("scipy"),
        "numpy": version("numpy"),
        "methods_version": n4m.version(),
        "methods_revision": ctypes.string_at(lib.n4m_get_git_revision()).decode(),
        "methods_library_sha256": hashlib.sha256(
            Path(library_path()).read_bytes()
        ).hexdigest(),
        "runner_sha256": hashlib.sha256(runner.read_bytes()).hexdigest(),
        "runner_revision": subprocess.check_output(
            [*git, "rev-parse", "HEAD"], text=True
        ).strip(),
        "runner_source_dirty": bool(
            subprocess.check_output([*git, "status", "--porcelain"], text=True)
        ),
        "reference_adapter_sha256": hashlib.sha256(
            Path(stock.reference_registry.__file__).read_bytes()
        ).hexdigest(),
        "core_archive_module_sha256": hashlib.sha256(core_sdk.read_bytes()).hexdigest(),
        "timing_host": execution_host(),
    }


def _stage_slots(args, output: Path) -> Counter[str]:
    """Copy a preview and derive the library rows from its measured slot archives."""
    results = {path.name: path for path in args.results.iterdir() if path.is_dir()}
    copy = os.link if args.preview.stat().st_dev == output.parent.stat().st_dev else shutil.copy2
    shutil.copytree(args.preview, output, copy_function=copy)
    catalog = json.loads((output / "index.json").read_bytes())
    added = Counter()
    for method, directory in sorted(results.items()):
        entry = catalog[method]
        scenarios = {row["id"]: row for row in entry["scenarios"]}
        cases = {row["id"]: row for row in entry["cases"]}
        for source in sorted(path for path in directory.iterdir() if path.is_dir()):
            case, scenario = cases[source.name], scenarios[source.name]
            if case.get("kind") not in {None, "prediction"}:
                raise ValueError(
                    f"{method}/{source.name}: library slots belong to prediction scopes"
                )
            target = output / method / source.name
            for member in sorted(source.iterdir()):
                if (target / member.name).exists():
                    raise ValueError(
                        f"{method}/{source.name}/{member.name}: slot already staged"
                    )
                shutil.copyfile(member, target / member.name)
            if "matchedReceipt" in case:
                added[method] += project_matched_prediction_slots(
                    output, method, case, scenario, args.core_sdk, args.node
                )
                continue
            reference = read_archive(
                target / "python-reference.n4a", args.core_sdk, args.node
            )
            rows, links = prediction_libraries(
                output,
                method,
                Path(method) / source.name,
                reference,
                args.core_sdk,
                args.node,
                case=case,
            )
            scenario["libraries"], case["libraryArchives"] = rows, links
            added[method] += len(rows)
    (output / "index.json").unlink()  # Do not rewrite the source inode when hard-linked.
    write_json(output / "index.json", catalog)
    return added


def stage(args) -> int:
    """Publish the new preview only after every requested slot has verified."""
    if args.out.exists():
        raise FileExistsError(args.out)
    with TemporaryDirectory(dir=args.out.parent) as temporary:
        output = Path(temporary) / "preview"
        added = _stage_slots(args, output)
        output.rename(args.out)
    print(json.dumps(dict(added)))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    measuring = commands.add_parser(
        "measure", help="Fit the libraries and seal one slot archive per scope"
    )
    measuring.add_argument("--preview", required=True, type=Path)
    measuring.add_argument(
        "--selection",
        required=True,
        type=Path,
        help="select_cells.py output (slot_cases per target)",
    )
    measuring.add_argument(
        "--route",
        action="append",
        required=True,
        help="Library slot, for example python-third-party-ikpls",
    )
    for name in ("core-sdk", "out"):
        measuring.add_argument(f"--{name}", required=True, type=Path)
    measuring.add_argument("--node", default="node")
    measuring.add_argument(
        "--without-receipt",
        action="store_true",
        help="Only scopes without a matched-route receipt (those no host library runner can reach)",
    )
    staging = commands.add_parser(
        "stage", help="Copy a preview and attach the measured slots"
    )
    for name in ("preview", "results", "core-sdk", "out"):
        staging.add_argument(f"--{name}", required=True, type=Path)
    staging.add_argument("--node", default="node")
    args = parser.parse_args()
    return measure(args) if args.command == "measure" else stage(args)


if __name__ == "__main__":
    raise SystemExit(main())
