# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Replay archived Python SDK regressions with named Methods fit inputs through the Core WASM SDK.

``run_archived_wasm_predictions`` replays the archived regressions that the Core role pipelines
can carry from X and y alone and reports the others as ``core_role_limitation``. This driver
takes exactly those cases and fits them through the public ``N4mRolePipeline.fit`` route with
``dataset.fitInputs``. It never runs a case of the existing route and changes nothing of it. It
shares the existing route's reading, sealing, host-receipt and comparison components.

``named_fit_input_policy`` owns which archived operands are mapped to which fit inputs (blocks,
feature groups, the attested sample weights, the calibration sidecar and missing spectra under
the archived ``na_policy``); any other archived operand, param or policy is reported as
``named_input_capability_gap`` with the reason, and is not run. Per case the summary records the
pipeline (one Methods step, archived params), the inputs (archived effective fingerprints, named
fit-input fingerprints, ordered held-out IDs), the results-only sealed archive
(dataset/recipe/run/result members, no fitted state) and a fresh-process replay at tolerance 0
that rebuilds the operands from the sealed recipe and dataset alone.

This route needs a Core whose ``N4mRolePipeline.fit`` forwards ``dataset.fitInputs`` and that
reads and replays what it seals, so it runs on its own pinned Core (``--core-revision``), not on
the Core of the existing route.
"""

from __future__ import annotations

import argparse
import json
import zipfile
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from benchmarks.cross_binding import run_archived_wasm_predictions as baseline
from benchmarks.cross_binding.matched_route_evidence import verify_replay_receipt
from benchmarks.cross_binding.named_fit_input_policy import (
    GAP,
    PARAM_FIT_INPUTS,
    named_plan,
)
from benchmarks.cross_binding.qualify_predict import BINDING_TOLERANCE
from benchmarks.cross_binding.run_archived_wasm_transforms import (
    HOST,
    methods_manifest,
    replay_row,
    role_methods,
    run_replay,
    sha,
)
from benchmarks.cross_binding.run_matched_pls_routes import (
    raw_binary64_sha256,
    run_core_driver,
)

HERE = Path(__file__).resolve().parent
DRIVER = HERE / "run_named_fit_inputs.mjs"
REPLAY = HERE / "replay_named_fit_inputs.mjs"
OPERATIONS = HERE / "named_fit_inputs.mjs"
PROFILE = "archived-python-sdk-named-fit-input-predictions-core-wasm-v1"
ROUTE = "named_fit_inputs"
EXISTING_ROUTE = "existing_route"
RESULTS_ONLY_MEMBERS = {
    "manifest.json",
    "dataset.json",
    "recipe.json",
    "run.json",
    "result.json",
}
GAPS = {
    **baseline.GAPS,
    GAP: "The archive needs a fit operand that is not archived or that the executing Methods "
    "manifest does not consume; the reason names it. No value is inferred.",
}


def plan_case(method, archive, source, reference, manifest, roles, args):
    """Return the dataset bytes, a status and the plan of one archived case.

    The status is None when the named route can run the case, ``existing_route`` when the Core
    role pipelines already carry it, or the gap that keeps it out.
    """
    raw = baseline.source_dataset(method, archive, source, reference)
    data = json.loads(raw)
    sdk_runtime = getattr(args, "sdk_runtime", None)
    gap, detail = baseline.plan(method, source, data, manifest, roles, args.revision, sdk_runtime)
    if gap is None:
        return raw, EXISTING_ROUTE, {}
    if gap == "core_role_limitation":
        gap, detail = named_plan(method, source, data, manifest, roles, args.revision, sdk_runtime)
    return raw, gap, detail


def run_named(args, method: str, dataset_path: Path, detail: dict) -> dict:
    """Execute one planned case through ``N4mRolePipeline.fit`` and check what the build observed."""
    run = run_core_driver(
        args,
        DRIVER,
        detail["recipe"],
        dataset_path,
        method,
        f"{args.scenario}-matched-routes",
        timeout=600,
    )
    runtime = run["runtime"]
    if (
        runtime["methods_revision"] != args.revision
        or runtime["effective_input_raw_f64le_sha256"]
        != raw_binary64_sha256(detail["arrays"])
        or runtime["fit_input_raw_f64le_sha256"] != detail["fit_hashes"]
        or run["recipe"] != detail["recipe"]
    ):
        raise ValueError(
            "Core WASM did not execute the candidate build on the archived operands"
        )
    if detail["attestation"] is not None:
        runtime["weight_refit_replay"] = detail["attestation"]
    return run


def run_case(method, case, archive, source, reference, manifest, roles, work, args):
    """Plan and execute one archived case.

    Return the gap or ``existing_route`` status that keeps the case out, or None with the entry
    that holds its host case.
    """
    raw, status, detail = plan_case(
        method, archive, source, reference, manifest, roles, args
    )
    if status is not None:
        return status, detail
    work.mkdir(parents=True)
    (work / "dataset.json").write_bytes(raw)
    scoped = SimpleNamespace(
        **{**vars(args), "out": work, "scenario": source["run"]["scenario"]}
    )
    run = run_named(scoped, method, work / "dataset.json", detail)
    hosted = baseline.host_case(
        source, json.loads(raw), run, detail["effective"], args.revision, args.source_run, detail["refit"]
    )
    return None, {
        "case": case,
        "source": source,
        "reference": reference,
        "detail": detail,
        "hosted": hosted,
    }


def named_checks(
    record: dict,
    source: dict,
    detail: dict,
    members: set,
    sealed_dataset: bytes,
    replayed: dict,
) -> dict[str, bool]:
    """Check one sealed named-input run against what the archive alone yields."""
    recipe, runtime = record["recipe"], record["run"]["runtime"]
    (output,) = record["result"]["outputs"]
    (check,) = replayed["comparisons"]
    learner_params = dict(detail["learner"].get("params") or {})
    moved = {
        name: value
        for name, value in recipe["fit_inputs"].items()
        if name in PARAM_FIT_INPUTS
    }
    return {
        "pipeline": recipe["pipeline"]
        == [
            {
                "class": f"n4m:{record['run']['method']}",
                "params": {k: v for k, v in learner_params.items() if k not in moved},
            }
        ]
        and all(learner_params.get(name) == value for name, value in moved.items()),
        # The sealed recipe is exactly the one that the archive alone yields.
        "recipe": recipe == detail["recipe"],
        "inputs": runtime["effective_input_sha256"] == detail["effective"]
        and runtime.get("python_refit_replay") == detail["refit"]
        and runtime["fit_input_raw_f64le_sha256"] == detail["fit_hashes"]
        and output["sample_ids"] == source["result"]["outputs"][0]["sample_ids"],
        "weights": runtime.get("weight_refit_replay") == detail["attestation"],
        "results_only": members == RESULTS_ONLY_MEMBERS
        and sha(sealed_dataset) == source["datasetSha256"]
        and [item["name"] for item in record["result"]["outputs"]] == ["prediction"],
        "replay": check["passed"]
        and check["maxAbsoluteDifference"] == 0
        and replayed["replayedInputs"]["sameAsSealed"] is True,
    }


def verify_named(
    directory: Path, indexed: dict, record: dict, source: dict, detail: dict, args
) -> tuple[dict, dict]:
    """Verify the pipeline, inputs and results-only archive of one sealed named-input run; replay it."""
    archive = directory / indexed["runs"][0]["archive"]
    with zipfile.ZipFile(archive) as package:
        members, sealed_dataset = set(package.namelist()), package.read("dataset.json")
    replayed = run_replay(REPLAY, archive, args)
    verify_replay_receipt(replayed, {"records": {HOST: record}})
    checks = named_checks(record, source, detail, members, sealed_dataset, replayed)
    recipe, runtime = record["recipe"], record["run"]["runtime"]
    row = {
        **replay_row(archive, args, replayed),
        "status": "pass" if all(checks.values()) else "fail",
    }
    verification = {
        "fit_inputs": sorted(recipe["fit_inputs"])
        + (["missing_values"] if recipe.get("na_policy") else []),
        "fit_input_raw_f64le_sha256": runtime["fit_input_raw_f64le_sha256"],
        "missing_values": runtime.get("missing_values"),
        "weight_refit_replay": runtime.get("weight_refit_replay"),
        "checks": checks,
    }
    return row, verification


def seal_case(directory: Path, method: str, entry: dict, indexed: dict, args) -> dict:
    """Verify one sealed run as a host receipt, its named inputs and replay, and recompute its controls."""
    source, case = entry["source"], entry["case"]
    verified = baseline.attach_host(directory, method, indexed, source, args)
    record = verified["records"][HOST]
    row, verification = verify_named(
        directory, indexed, record, source, entry["detail"], args
    )
    if row["methods_revision"] != args.revision:
        row["status"] = "fail"
    scenario = source["run"]["scenario"]
    matched = json.loads((args.preview / case["matchedReceipt"]).read_bytes()) if case.get("matchedReceipt") else None
    controls = baseline.controls(
        {"outputs": record["result"]["outputs"]},
        case,
        matched,
        source,
        entry["reference"],
        args,
    )
    return {
        "attached": len(verified["comparisons"]),
        "checks": [
            {"method": method, "case": scenario, "route": ROUTE, **comparison}
            for comparison in verified["comparisons"]
        ],
        "controls": [
            {"method": method, "case": case["id"], "route": ROUTE, **control}
            for control in controls
        ],
        "replays": [{"method": method, "case": scenario, "route": ROUTE, **row}],
        "verifications": [{"method": method, "case": scenario, **verification}],
    }


def seal(method: str, entries: list[dict], args) -> dict:
    """Seal the runs of one method, verify their host receipts and named inputs, and replay them exactly."""
    directory, index = baseline.seal_hosted(
        method, [entry["hosted"] for entry in entries], args
    )
    sealed = {"checks": [], "controls": [], "replays": [], "verifications": []}
    attached = 0
    for entry, indexed in zip(entries, index["cases"], strict=True):
        one = seal_case(directory, method, entry, indexed, args)
        attached += one.pop("attached")
        for key, rows in one.items():
            sealed[key] += rows
    return {**sealed, "attached": attached}


def campaign(args) -> int:
    args.sdk_runtime = baseline.refit_runtime(args)
    roles = role_methods(args.revision)
    manifest = methods_manifest(args)
    selected = baseline.source_cases(args)
    gaps, errors, existing, measured = [], [], Counter(), {}
    results = {
        "checks": [],
        "controls": [],
        "replays": [],
        "verifications": [],
        "attached": 0,
    }
    with TemporaryDirectory(
        prefix="named-input-predictions-", dir=args.output.parent
    ) as temp:
        (args.output / "evidence").mkdir()
        for method, items in baseline.group_by_method(selected).items():
            entries = []
            for case, archive, source, reference in baseline.read_cases(items, args):
                try:
                    status, detail = run_case(
                        method,
                        case,
                        archive,
                        source,
                        reference,
                        manifest,
                        roles,
                        Path(temp) / method / case["id"],
                        args,
                    )
                except (KeyError, ValueError) as error:
                    errors.append(baseline.execution_error(method, case["id"], error))
                    continue
                if status == EXISTING_ROUTE:
                    existing[method] += 1
                elif status is not None:
                    gaps.append(
                        {
                            "method": method,
                            "case": case["id"],
                            "status": status,
                            "route": ROUTE,
                            "source_archive_sha256": source["sha256"],
                            **detail,
                        }
                    )
                else:
                    entries.append(detail)
            if not entries:
                continue
            try:
                sealed = seal(method, entries, args)
            except (KeyError, ValueError, RuntimeError) as error:
                errors.append(baseline.execution_error(method, "<seal>", error))
                continue
            measured[method] = [row["case"] + "-core-wasm" for row in sealed["replays"]]
            for key, value in sealed.items():
                results[key] += value
    return summarize(args, selected, existing, measured, gaps, errors, results)


def summarize(args, selected, existing, measured, gaps, errors, results) -> int:
    checks, controls_rows, replays, verifications = (
        results[key] for key in ("checks", "controls", "replays", "verifications")
    )
    failures = [row for row in checks + controls_rows if row["status"] != "pass"]
    summary = {
        **baseline.summary_head(
            args,
            PROFILE,
            Path(__file__),
            core_revision=args.core_revision,
            named_driver_sha256=sha(DRIVER.read_bytes()),
            named_replay_sha256=sha(REPLAY.read_bytes()),
            named_operations_sha256=sha(OPERATIONS.read_bytes()),
        ),
        "comparison_rule": "Sealed: the WASM predictions equal the archived Python SDK dev-release predictions "
        f"within rmse_rel {BINDING_TOLERANCE:g} on the same ordered held-out sample IDs. Recomputed from archived "
        "outputs and not sealed: the live reference, within the tolerance of the matched pipeline-vs-reference "
        "comparison, and the standalone C++ operand. Replays refit each sealed recipe in a fresh Core process "
        "and must reproduce its predictions exactly.",
        "counts": {
            "source_cases": len(selected),
            "source_methods": len({method for method, _, _ in selected}),
            "left_to_existing_route": sum(existing.values()),
            "measured_cases": sum(len(ids) for ids in measured.values()),
            "measured_methods": len(measured),
            "sealed_comparisons": dict(
                Counter(f"{row['route']}/{row['status']}" for row in checks)
            ),
            "recomputed_comparisons": dict(
                Counter(
                    f"{row['route']}/{row['comparison_kind']}/{row['status']}"
                    for row in controls_rows
                )
            ),
            "attached_host_comparisons": results["attached"],
            "replays": dict(
                Counter(f"{row['route']}/{row['status']}" for row in replays)
            ),
            "named_input_verifications": dict(
                Counter(
                    "pass" if all(row["checks"].values()) else "fail"
                    for row in verifications
                )
            ),
            "not_run": dict(Counter(row["status"] for row in gaps)),
            "execution_errors": len(errors),
        },
        "max_abs_error": max(
            (row["max_absolute_difference"] for row in checks), default=None
        ),
        "measured": measured,
        "failures": failures,
        "execution_errors": errors,
        "gap_reasons": GAPS,
        "not_run": gaps,
        "comparisons": controls_rows,
        "replays": replays,
        "named_input_verifications": verifications,
    }
    baseline.publish(summary, args)
    refused = [row for row in gaps if row["status"] == GAP]
    return (
        1
        if (
            errors
            or failures
            or refused
            or any(row["status"] != "pass" for row in replays)
            or any(not all(row["checks"].values()) for row in verifications)
        )
        else 0
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--preview", type=Path, required=True, help="Staged matched SDK preview root"
    )
    parser.add_argument(
        "--revision", required=True, help="Methods revision of the source archives"
    )
    parser.add_argument(
        "--core-sdk",
        type=Path,
        required=True,
        help="Core JS SDK entry module (executes and seals)",
    )
    parser.add_argument(
        "--core-revision", required=True, help="Git revision of the Core sources"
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
        "--case",
        action="append",
        metavar="METHOD/SCENARIO",
        help="Restrict to these cases",
    )
    baseline.add_source_options(parser)
    args = parser.parse_args()
    if args.attest_python_refit and args.native_library is None:
        parser.error("--attest-python-refit requires --native-library")
    args.core_sdk, args.methods_sdk = (
        args.core_sdk.resolve(),
        args.methods_sdk.resolve(),
    )
    args.preview = args.preview.resolve(strict=True)
    args.output.mkdir(parents=True)
    return campaign(args)


if __name__ == "__main__":
    raise SystemExit(main())
