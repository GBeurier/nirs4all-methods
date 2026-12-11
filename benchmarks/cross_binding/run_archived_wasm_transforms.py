# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Run archived Python SDK spectral transforms through the Core WASM SDK.

For every Python SDK spectral case of a staged qualification preview, the
collector reopens the ``python-binding`` archive with Core. A recipe made of
one Methods role step becomes the Core ``N4mRolePipeline`` recipe of the
matched WASM transform route: the same catalog method with the same
parameters, then the terminal Ridge whose input is the compared spectra. The
WASM SDK fits it on the exact archived dataset with the targets of the
archived run (stored responses, or the SDK's row-ordinal bookkeeping target).
The held-out spectra, rounded to the binary32 storage of the archive, must
equal the archived spectra exactly.

Each WASM run is sealed as a results-only Core archive with the source
dataset bytes. Its receipt names the source archive by hash and is verified
as an attachable host receipt; a fresh Core WASM process then refits the
sealed recipe and must reproduce its spectra exactly.

Cases that this route cannot run are classified from the source recipe and
the frozen Methods manifest, executed when a role recipe exists to record the
observed refusal, and reported apart from the measured comparisons.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import subprocess
import sys
import zipfile
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from benchmarks.cross_binding.execution_host import execution_host
from benchmarks.cross_binding.matched_route_evidence import edge, verify_host_receipt
from benchmarks.cross_binding.pipeline_qualification import (
    collect,
    path_key,
    read_archives,
    write_json,
)
from benchmarks.cross_binding.run_matched_transform_routes import (
    EXACT,
    WASM_TERMINAL,
    digest,
)
from benchmarks.cross_binding.spectral_replay_evidence import (
    NAMED_AXIS_PROFILE,
    PAIRED_PROFILE,
    POSITIONAL_PROFILE,
    named_axis_inputs,
    positional_kind,
)

HERE = Path(__file__).resolve().parent
REPOSITORY = HERE.parents[1]
DRIVER = HERE / "run_pipeline_qualification.mjs"
REPLAY = HERE / "replay_pipeline_archive.mjs"
ROLES = "bindings/python/src/n4m/roles/_generated.py"
SOURCE = "python-binding"
HOST = "core-wasm-sdk"
PROFILE = "archived-python-sdk-spectra-v1"
OBSERVER = "qualification_capture_spectra"
SCOPE = "calibration fit and ordered held-out spectra"
GAPS = {
    "generated_calibration_output": "The archived run outputs generated calibration rows of a "
    "training-time augmentation, not transformed held-out spectra; N4mRolePipeline returns "
    "transformed input rows only.",
    "unsupported_fit_input_profile": "The archive requires named fit inputs beyond the qualified paired target domain.",
    "no_owner_role_recipe": "The archived recipe is not one Methods role step on the fit and "
    "evaluation partitions, so no Core role recipe has the same meaning.",
    "owner_not_column_aligned": "The frozen Methods manifest does not declare column_aligned for "
    "this transformer, so the pipeline step info cannot establish that output column j is input "
    "axis position j. The same-axis profile does not label the output with the evaluation axis.",
}
# Only reachable with --named-axis; kept apart so the collectors that share GAPS keep their gap classes.
NAMED_AXIS_GAPS = {
    "invalid_named_axis_input": "The archive requires only the axis fit input but is not a strict archived "
    "named-axis case, so the typed Core route would not reproduce its meaning.",
}


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# Methods-backed SDK operators of the qualification harness (run_transform_qualification.py). Each
# forwards the archived recipe's native invocation unchanged to the Methods role of its method.
SDK_WRAPPERS = {
    "MethodsSdkResampler": "preprocessing.resampling.resampler",
    "MethodsSdkSplice": "preprocessing.signal_conversion.splice_correction",
}


def role_methods(revision: str) -> dict[str, str]:
    """Map each generated Python role class of the frozen revision to its catalog method."""
    source = subprocess.check_output(
        ["git", "show", f"{revision}:{ROLES}"], cwd=REPOSITORY, text=True
    )
    roles = {}
    for node in ast.parse(source).body:
        if isinstance(node, ast.ClassDef):
            for item in node.body:
                if isinstance(item, ast.Assign) and [
                    target.id for target in item.targets if isinstance(target, ast.Name)
                ] == ["_method_id"]:
                    roles[f"n4m.roles.{node.name}"] = item.value.value
    return roles


def methods_manifest(args) -> dict[str, dict]:
    script = (
        "const m = await import(process.argv[1]); await m.loadModule();"
        "process.stdout.write(JSON.stringify(m.manifest()));"
    )
    output = subprocess.check_output(
        [args.node, "--input-type=module", "-e", script, args.methods_sdk.as_uri()],
        text=True,
    )
    return {entry["method_id"]: entry for entry in json.loads(output)["methods"]}


def source_cases(args) -> list[tuple[str, dict, Path]]:
    """List every archived Python SDK case whose single output is spectra.

    With ``args.positional`` a single positional output of the SDK (component scores, wavelet coefficients,
    filter-bank or positional features) is listed too: it states no axis, only the one-based output order.
    """
    positional = getattr(args, "positional", False)
    cases = []
    for receipt in sorted(args.evidence.glob("*/comparison-index.json")):
        index = json.loads(receipt.read_bytes())
        method = path_key(index["method_id"])
        if args.method and method not in args.method:
            continue
        for case in index["cases"]:
            run = next((run for run in case["runs"] if run["id"] == SOURCE), None)
            if run is None:
                continue
            archive = receipt.parent / run["archive"]
            with zipfile.ZipFile(archive) as package:
                outputs = json.loads(package.read("result.json"))["outputs"]
            if [output["name"] for output in outputs] == ["spectra"] or (
                positional and len(outputs) == 1 and positional_kind(outputs[0]) is not None
            ):
                cases.append((method, case, archive))
    return cases


def plan(
    method: str, source: dict, manifest: dict, roles: dict, axis_profile: bool = False, positional: bool = False
) -> tuple[str | None, dict]:
    """Return a gap name, or None, and the Core role recipe when one has the archived meaning.

    ``axis_profile`` admits a method whose only extra required input is ``axis``: its archived
    declared axis and unit go to a typed fit and the host states the output axis (no
    column-aligned premise). Other collectors keep it off and report the fit-input gap.

    ``positional`` admits an archived positional output (see ``positional_kind``): the host compares the
    owner role pipeline's transform by row and one-based output position and claims no axis, so the
    column-aligned premise does not apply. A method that does not state the archived width is refused later.
    """
    (output,) = source["result"]["outputs"]
    if "partition" in output:
        return "generated_calibration_output", {}
    kind = positional_kind(output) if positional else None
    entry = manifest[method]
    steps = [
        step
        for step in source["recipe"]["pipeline"]
        if step.get("operator") != OBSERVER
    ]
    required = sorted(name for name, need in entry["inputs"].items() if need == "required" and name != "y")
    paired = (required == ["target_domain"] and set(source["dataset"]) == {"fit", "evaluate", "target_domain"}
              and len(steps) == 1 and steps[0].get("controller") == "qualification_paired_calibration")
    named = axis_profile and required == ["axis"]
    recipe = {}
    if (
        len(steps) == 1
        and roles.get(steps[0]["operator"]) == method
        and (set(source["dataset"]) == {"fit", "evaluate"} or paired)
    ):
        params = steps[0].get("params") or {}
        unknown = set(params) - {param["name"] for param in entry["params"]}
        if unknown:
            raise ValueError(
                f"{method}: parameters {sorted(unknown)} are not in the manifest"
            )
        recipe = {
            "language": "JavaScript",
            "inputProfile": NAMED_AXIS_PROFILE if named else PAIRED_PROFILE if paired else POSITIONAL_PROFILE if kind else PROFILE,
            "pipeline": [{"class": f"n4m:{method}", "params": params}, WASM_TERMINAL],
        }
        if kind:
            recipe["outputKind"] = kind
    if required and not (paired or named):
        return "unsupported_fit_input_profile", {"recipe": recipe, "inputs": required}
    if not recipe:
        return "no_owner_role_recipe", {
            "operators": [step.get("operator") for step in steps],
            "dataset_partitions": sorted(source["dataset"]),
        }
    if named:
        try:
            named_axis_inputs(source["dataset"], source["result"]["outputs"][0])
        except ValueError as error:
            return "invalid_named_axis_input", {"reason": str(error)}
        return None, {"recipe": recipe}
    aom_bank = (method == "aom_pop.aom_preprocessing"
                and {key: params.get(key) for key in ("op_kinds", "param_offsets", "op_params")}
                == {"op_kinds": [0, 15], "param_offsets": [0, 0, 1], "op_params": [1]}
                and params.get("gating_mode") in {"hard", "soft"})
    if not (paired or aom_bank or kind or "column_aligned" in entry["capabilities"]):
        return "owner_not_column_aligned", {"recipe": recipe}
    return None, {"recipe": recipe}


def execute(recipe: dict, data: bytes, method: str, case_id: str, work: Path, args):
    """Run one recipe through the Core WASM SDK driver; return its run or its error."""
    from time import perf_counter

    dataset, plan_path = work / "dataset.json", work / "plan.json"
    dataset.write_bytes(data)
    write_json(plan_path, [{"id": HOST, "role": "binding", "recipe": recipe}])
    started = perf_counter()
    response = subprocess.run(
        [
            args.node,
            str(DRIVER),
            "--core-sdk",
            str(args.core_sdk),
            "--methods-sdk",
            str(args.methods_sdk),
            "--plan",
            str(plan_path),
            "--dataset",
            str(dataset),
            "--method",
            method,
            "--scenario",
            case_id,
            "--operation",
            "transform",
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=600,
    )
    elapsed_ms = (perf_counter() - started) * 1000
    if response.returncode:
        lines = [line.strip() for line in response.stderr.splitlines()]
        return None, next(
            (line for line in lines if "Error:" in line), lines[-1] if lines else ""
        )
    ((run,),) = (case["runs"] for case in json.loads(response.stdout)["cases"])
    run["runtime"].update(
        elapsed_ms=elapsed_ms, timing_scope="CLI process running the Core WASM SDK recipe"
    )
    return run, None


def host_case(source: dict, run: dict, case_id: str, args) -> dict:
    """Verify one WASM run against its source identities and compare its spectra."""
    data = source["dataset"]
    fit = np.asarray(data["fit"]["x"], dtype="<f8")
    evaluate = np.asarray(data["evaluate"]["x"], dtype="<f8")
    targets = data["fit"].get("y", range(len(fit)))
    # The Python SDK holds the archived targets in binary32.
    y = np.asarray(
        [value if isinstance(value, list) else [value] for value in targets],
        dtype="<f4",
    ).astype("<f8")
    expected = {"x_train": digest(fit), "y_train": digest(y), "x_eval": digest(evaluate)}
    named = run.get("recipe", {}).get("inputProfile") == NAMED_AXIS_PROFILE
    if named:
        expected = {key: digest(value) for key, value in named_axis_inputs(data, source["result"]["outputs"][0]).items()}
    if run.get("recipe", {}).get("inputProfile") == PAIRED_PROFILE:
        domain = data["target_domain"]
        rows = dict(zip(domain["source_sample_ids"], domain["x"], strict=True))
        target = np.asarray([rows[identifier] for identifier in data["fit"]["sample_ids"]], dtype="<f8")
        expected["x_target"] = digest(target)
    runtime = run["runtime"]
    if runtime["methods_revision"] != args.revision or runtime[
        "effective_input_raw_f64le_sha256"
    ] != expected:
        raise ValueError(
            f"{case_id}: Core WASM did not fit the archived inputs on the frozen build"
        )
    if run.get("recipe", {}).get("inputProfile") == POSITIONAL_PROFILE and runtime.get(
        "owner_output_width"
    ) != source["result"]["outputs"][0]["shape"][1]:
        raise ValueError(f"{case_id}: the Methods role pipeline did not state the archived output width")
    runtime.update(
        engine="core-wasm-sdk",
        semantic_role="core_wasm_sdk",
        input_archive_sha256=source["sha256"],
        source_archive_sha256=source["sha256"],
        source_dataset_sha256=source["datasetSha256"],
        scope=SCOPE,
    )
    run["id"] = HOST
    operands = {SOURCE: {"outputs": source["result"]["outputs"]}, HOST: run}
    # The Python SDK stores its spectra in binary32; the WASM spectra are rounded to it.
    check = edge(
        operands,
        SOURCE,
        HOST,
        "pipeline_binding_vs_portable",
        EXACT,
        binary32_right=True,
        named_axis=named,
    )
    (stored,), (fresh,) = source["result"]["outputs"], run["outputs"]
    check.update(
        left_archive_sha256=source["sha256"],
        left_role="portable_python_sdk",
        right_role="core_wasm_sdk",
        max_abs_error_unrounded=float(
            np.max(np.abs(np.subtract(fresh["values"], stored["values"])))
        ),
    )
    return {"id": case_id, "inputs": data, "runs": [run], "comparisons": [check]}


def run_replay(script: Path, archive: Path, args, *extra: str) -> dict:
    """Run a Core replay script on a sealed WASM archive in a fresh process; return its exact (tolerance 0) receipt."""
    response = subprocess.run(
        [
            args.node,
            str(script),
            "--core-sdk",
            str(args.core_sdk),
            "--methods-sdk",
            str(args.methods_sdk),
            "--archive",
            str(archive),
            "--tolerance",
            "0",
            *extra,
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=600,
    )
    if response.returncode not in (0, 1):
        raise RuntimeError(f"{archive}: WASM replay failed: {response.stderr[-2000:]}")
    return json.loads(response.stdout)


def replay_row(archive: Path, args, replayed: dict) -> dict:
    """Return the summary row of one replay receipt."""
    (check,) = replayed["comparisons"]
    return {
        "archive": str(archive.relative_to(args.output)),
        "archive_sha256": replayed["sourceArchiveSha256"],
        "dataset_sha256": replayed["datasetSha256"],
        "methods_revision": replayed["runtime"]["methods_revision"],
        "max_abs_error": check["maxAbsoluteDifference"],
        "status": "pass" if check["passed"] else "fail",
    }


def replay(archive: Path, args, operation: str = "transform") -> dict:
    """Refit a sealed WASM archive in a fresh Core process and compare it exactly."""
    return replay_row(
        archive, args, run_replay(REPLAY, archive, args, "--operation", operation)
    )


def campaign(args) -> int:
    roles = role_methods(args.revision)
    if getattr(args, "named_axis", False):
        roles = {**roles, **SDK_WRAPPERS}
    manifest = methods_manifest(args)
    selected = source_cases(args)
    measured, gaps, execution_errors, checks, replays, attached = {}, [], [], [], [], 0
    sources = {}
    by_method: dict[str, list] = {}
    for method, case, archive in selected:
        by_method.setdefault(method, []).append((case, archive))
    with TemporaryDirectory(
        prefix="archived-wasm-transforms-", dir=args.output.parent
    ) as temp:
        work = Path(temp)
        for method, items in by_method.items():
            records = read_archives(
                [archive for _, archive in items], args.core_sdk, args.node
            )
            for (case, archive), source in zip(items, records, strict=True):
                with zipfile.ZipFile(archive) as package:
                    data = package.read("dataset.json")
                # Node's JSON round trip drops the ".0" of integral binary64 values;
                # the WASM SDK and the sealed archive use the Core-verified bytes.
                if (
                    sha(data) != source["datasetSha256"]
                    or source["run"]["method"] != method
                ):
                    raise ValueError(
                        f"{archive}: dataset or method differs from the Core record"
                    )
                source["dataset"] = json.loads(data)
                gap, detail = plan(
                    method, source, manifest, roles, getattr(args, "named_axis", False),
                    getattr(args, "positional", False),
                )
                label = f"{method}/{case['id']}"
                if gap is None:
                    run, error = execute(
                        detail["recipe"], data, method, case["id"], work, args
                    )
                    if error is not None:
                        execution_errors.append({"method": method, "case": case["id"], "error": error})
                        continue
                    try:
                        matched = host_case(source, run, case["id"], args)
                    except ValueError as error:
                        execution_errors.append({"method": method, "case": case["id"], "error": str(error)})
                        continue
                    measured.setdefault(method, []).append(matched)
                    sources[method, case["id"]] = source
                    continue
                row = {
                    "method": method,
                    "case": case["id"],
                    "status": gap,
                    "source_archive_sha256": source["sha256"],
                    **detail,
                }
                if detail.get("recipe"):
                    run, error = execute(
                        detail["recipe"], data, method, case["id"], work, args
                    )
                    if run is not None:
                        raise ValueError(
                            f"{label}: classified as {gap} but the WASM route ran"
                        )
                    row["observed_refusal"] = error
                gaps.append(row)
        (args.output / "evidence").mkdir()
        for method, cases in measured.items():
            directory = args.output / "evidence" / method
            collect(
                {"method_id": method, "cases": cases},
                "transform",
                directory,
                args.core_sdk,
                args.node,
                language_nodes={"JavaScript": "0"},
            )
            index = json.loads((directory / "comparison-index.json").read_bytes())
            for case, indexed in zip(cases, index["cases"], strict=True):
                source = sources[method, case["id"]]
                primary = {
                    "dataset_sha256": source["datasetSha256"],
                    "records": {SOURCE: source},
                    "outputs": {SOURCE: {"outputs": source["result"]["outputs"]}},
                }
                verified = verify_host_receipt(
                    directory, method, indexed, primary, args.core_sdk, args.node
                )
                attached += len(verified["comparisons"])
                checks.extend(case["comparisons"])
                replays.append(replay(directory / indexed["runs"][0]["archive"], args))
    return summarize(args, selected, measured, gaps, execution_errors, checks, replays, attached)


def environment(args, collector: Path) -> dict:
    """Identify the Node, Core and Methods WASM assets and the collector of a WASM replay."""
    return {
        "node": subprocess.check_output([args.node, "--version"], text=True).strip(),
        "core_sdk_module": str(args.core_sdk),
        "methods_wasm_module": str(args.methods_sdk),
        "python": sys.version.split()[0],
        "core_sdk_module_sha256": sha(args.core_sdk.read_bytes()),
        "named_axis_profile": NAMED_AXIS_PROFILE if getattr(args, "named_axis", False) else None,
        "positional_profile": POSITIONAL_PROFILE if getattr(args, "positional", False) else None,
        "methods_wasm_module_sha256": sha(args.methods_sdk.read_bytes()),
        "methods_wasm_sha256": sha(args.methods_sdk.with_name("n4m.wasm").read_bytes()),
        "collector_sha256": sha(collector.read_bytes()),
        "driver_sha256": sha(DRIVER.read_bytes()),
        "sdk_operations_sha256": sha(
            HERE.joinpath("sdk_pipeline_prediction.mjs").read_bytes()
        ),
    }


def summarize(args, selected, measured, gaps, execution_errors, checks, replays, attached) -> int:
    summary = {
        "schema_version": 1,
        "profile": "archived-python-sdk-transforms-core-wasm-v1",
        "revision": args.revision,
        "host": execution_host(),
        "source_evidence": str(args.evidence),
        "source_index_sha256": sha((args.evidence / "index.json").read_bytes()),
        "environment": environment(args, Path(__file__)),
        "comparison_rule": "WASM held-out spectra rounded to binary32 equal the archived "
        "binary32 Python SDK spectra exactly, on the same ordered sample IDs, axis and unit.",
        "counts": {
            "source_cases": len(selected),
            "source_methods": len({method for method, _, _ in selected}),
            "measured_cases": sum(len(cases) for cases in measured.values()),
            "measured_methods": len(measured),
            "comparisons": Counter(check["status"] for check in checks),
            "attached_host_comparisons": attached,
            "replays": Counter(row["status"] for row in replays),
            "not_run": Counter(row["status"] for row in gaps),
            "execution_errors": len(execution_errors),
        },
        "max_abs_error": max(
            (check["max_abs_error"] for check in checks), default=None
        ),
        "max_abs_error_unrounded": max(
            (check["max_abs_error_unrounded"] for check in checks), default=None
        ),
        "measured": {
            method: [case["id"] for case in cases] for method, cases in measured.items()
        },
        "failures": [check for check in checks if check["status"] != "pass"],
        "execution_errors": execution_errors,
        "gap_reasons": {**GAPS, **NAMED_AXIS_GAPS},
        "not_run": gaps,
        "replays": replays,
    }
    write_json(args.output / "summary.json", summary)
    print(
        json.dumps(
            {"counts": summary["counts"], "max_abs_error": summary["max_abs_error"]},
            indent=2,
        )
    )
    return (
        1
        if execution_errors or summary["failures"] or any(row["status"] != "pass" for row in replays)
        else 0
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--evidence", type=Path, required=True, help="Staged preview evidence root"
    )
    parser.add_argument(
        "--revision", required=True, help="Methods revision of the source archives"
    )
    parser.add_argument(
        "--core-sdk", type=Path, required=True, help="Core JS SDK entry module"
    )
    parser.add_argument(
        "--methods-sdk", type=Path, required=True, help="Methods WASM index.js"
    )
    parser.add_argument("--node", default="node")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--method", action="append", help="Restrict to these catalog IDs"
    )
    parser.add_argument(
        "--named-axis", action="store_true",
        help="Also run methods that require only the axis fit input through Core typed fitSpectra "
        "(--core-sdk must provide it); the host states the output axis and unit",
    )
    parser.add_argument(
        "--positional-outputs", dest="positional", action="store_true",
        help="Also run archived positional outputs (component scores, wavelet coefficients, filter-bank and "
        "positional features) through the Methods role pipeline's own transform; the host states only the "
        "one-based output order and the width its owner reports",
    )
    args = parser.parse_args()
    args.core_sdk, args.methods_sdk = (
        args.core_sdk.resolve(),
        args.methods_sdk.resolve(),
    )
    args.output.mkdir(parents=True)
    return campaign(args)


if __name__ == "__main__":
    raise SystemExit(main())
