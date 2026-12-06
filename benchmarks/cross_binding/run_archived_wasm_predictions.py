# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Replay archived Python SDK regressions through the Core WASM SDK.

For every portable ``python-dev-release`` regression archive of a staged matched
preview, the collector reopens the archive with Core: the sealed input that the R
and Rust hosts replay. The archived final fit of one Methods role becomes the Core
``N4mRolePipeline`` recipe of the matched WASM prediction route, with the same
catalog method and parameters. The WASM SDK fits the exact archived calibration
rows and targets (binary32 storage, binary64 fit) and predicts the ordered
held-out rows. The effective inputs must equal both the fingerprints that the
Python SDK recorded and the ones the WASM driver observed, and the WASM runtime
revision must be the candidate revision.

Each WASM run is sealed as a results-only Core archive with the source dataset
bytes. Its receipt names the source archive by hash and is verified as an
attachable host receipt (``--matched-hosts``); a fresh Core WASM process then
refits the sealed recipe and must reproduce its predictions exactly. The sealed
comparison is the same-build pipeline check (``rmse_rel <= 1e-12``). The live
reference and, where the matched receipt records one, the standalone C++ operand
are recomputed from the archived outputs and reported in the summary; they are not
copied into the receipt.

Cases of another Methods revision are filtered. Recipes that the Core role
pipelines cannot carry (required fit inputs beyond X and y, SDK row weights or
missing values) are reported with the owner limitation and are not executed.
"""

from __future__ import annotations

import argparse
import json
import zipfile
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from benchmarks.cross_binding.archived_prediction_sources import (
    archived_cases,
    attest_effective_inputs,
)
from benchmarks.cross_binding.execution_host import execution_host
from benchmarks.cross_binding.matched_route_evidence import (
    PORTABLE,
    recompute,
    verify_host_receipt,
)
from benchmarks.cross_binding.pipeline_qualification import (
    collect,
    prediction_runtime_identity,
    read_archives,
    write_json,
)
from benchmarks.cross_binding.qualify_predict import (
    BINDING_TOLERANCE,
    digest,
    encode_array,
)
from benchmarks.cross_binding.run_archived_wasm_transforms import (
    HOST,
    environment,
    methods_manifest,
    replay,
    role_methods,
    sha,
)
from benchmarks.cross_binding.run_matched_pls_routes import (
    core_role_limitation,
    run_wasm,
)

SOURCE = f"python-{PORTABLE}"
PROFILE = "archived-python-sdk-predictions-core-wasm-v1"
SCOPE = "final calibration refit and ordered held-out predictions"
FINAL_FIT = "sklearn.model_selection.KFold"
GAPS = {
    "other_revision": "The archive was produced with another Methods revision than the candidate.",
    "core_role_limitation": "The Core role pipelines pass only X and y to Methods; the reason "
    "names the fit input, SDK row weights or missing values that the recipe needs.",
}


def source_cases(args) -> list[tuple[str, dict, Path]]:
    """List portable Python SDK regressions, including untyped older entries in the opt-in cohort."""
    preview = args.preview.resolve(strict=True)
    index = json.loads((preview / "index.json").read_bytes())
    requested = set(args.case or ())
    cases = []
    unmatched = getattr(args, "unmatched", False)
    for method, case in archived_cases(
        index,
        methods=args.method,
        cases=args.case,
        source_run=getattr(args, "source_run", SOURCE),
        matched=not unmatched,
        kinds=("prediction", None) if unmatched else ("prediction",),
    ):
        archive = (preview / case["native"]).resolve(strict=True)
        if not archive.is_relative_to(preview):
            raise ValueError(f"{method}/{case['id']}: source archive leaves the preview")
        cases.append((method, case, archive))
    unknown = requested - {f"{method}/{case['id']}" for method, case, _ in cases}
    if unknown:
        raise ValueError(
            f"No portable regression archive for {sorted(unknown)}"
        )
    return cases


def group_by_method(selected: list) -> dict[str, list]:
    """Group the selected (method, case, archive) rows by method."""
    grouped: dict[str, list] = {}
    for method, case, archive in selected:
        grouped.setdefault(method, []).append((case, archive))
    return grouped


def read_cases(items: list, args) -> list[tuple[dict, Path, dict, dict]]:
    """Open the source and live-reference archives of (case, archive) pairs with Core."""
    records = read_archives(
        [archive for _, archive in items]
        + [args.preview / case["reference"] for case, _ in items],
        args.core_sdk,
        args.node,
    )
    sources, references = records[: len(items)], records[len(items) :]
    return [
        (case, archive, source, reference)
        for (case, archive), source, reference in zip(
            items, sources, references, strict=True
        )
    ]


def source_dataset(method: str, archive: Path, source: dict, reference: dict) -> bytes:
    """Return the dataset member of a source archive after checking that its reference ran the same data."""
    with zipfile.ZipFile(archive) as package:
        raw = package.read("dataset.json")
    # Node's JSON round trip turns integral binary64 targets into integers; the WASM SDK
    # and the sealed archive use the Core-verified bytes.
    ref = reference["run"]
    if (
        sha(raw) != source["datasetSha256"]
        or reference["datasetSha256"] != source["datasetSha256"]
        or (ref["method"], ref["scenario"], ref["role"])
        != (method, source["run"]["scenario"], "reference")
    ):
        raise ValueError(
            "The dataset bytes or the reference differ from the source archive"
        )
    return raw


def archived_final_fit(method: str, source: dict, roles: dict) -> dict:
    """Return the learner step of an archived legacy Python SDK final fit of one Methods role."""
    run, recipe = source["run"], source["recipe"]
    steps = recipe["pipeline"]
    if (
        run["method"],
        run["mode"],
        run["role"],
        recipe["language"],
        recipe.get("engine"),
    ) != (
        method,
        "in-n4a",
        "binding",
        "Python",
        "legacy",
    ):
        raise ValueError(
            "Expected the archived legacy Python SDK binding run of the method"
        )
    if (
        len(steps) != 2
        or steps[0].get("operator") != FINAL_FIT
        or roles.get(steps[1].get("operator")) != method
    ):
        raise ValueError(
            "Expected the archived final fit of one Methods role after fold selection"
        )
    return steps[1]


def estimator_inputs(data: dict, runtime: dict) -> tuple[dict, dict]:
    """Return the binary64 arrays of an archived fit and their fingerprints, which the archive must have recorded."""
    fit, evaluate = data["fit"], data["evaluate"]
    arrays = {
        # JSON null becomes NaN; the archived recipe decides whether it may occur.
        "x_train": np.asarray(fit["x"], dtype="<f8"),
        # The Python SDK holds numeric targets in binary32.
        "y_train": np.asarray(fit["y"], dtype="<f4").astype("<f8"),
        "x_eval": np.asarray(evaluate["x"], dtype="<f8"),
    }
    effective = {key: digest(encode_array(values)) for key, values in arrays.items()}
    if arrays["y_train"].ndim != 2 or effective != runtime.get(
        "effective_input_sha256"
    ):
        raise ValueError("The archive did not record the same estimator inputs")
    return arrays, effective


def attested_estimator_inputs(
    source: dict, data: dict, sdk_runtime: dict | None
) -> tuple[dict, dict, dict | None]:
    """Return the arrays, their fingerprints and the Python refit receipt of an archive that recorded none.

    An archive that recorded its fingerprints keeps the strict check; one that did not (a staged SDK
    archive) is proven by the exact Python refit of the pinned SDK runtime.
    """
    runtime = prediction_runtime_identity(source["run"]["runtime"])
    if runtime.get("effective_input_sha256") is not None:
        return (*estimator_inputs(data, runtime), None)
    fit, evaluate = data["fit"], data["evaluate"]
    arrays = {
        "x_train": np.asarray(fit["x"], dtype="<f8"),
        "y_train": np.asarray(fit["y"], dtype="<f4").astype("<f8"),
        "x_eval": np.asarray(evaluate["x"], dtype="<f8"),
    }
    effective = {key: digest(encode_array(values)) for key, values in arrays.items()}
    if arrays["y_train"].ndim != 2:
        raise ValueError("The archived calibration targets are not a response matrix")
    return arrays, effective, attest_effective_inputs(source, data, sdk_runtime, effective)


def plan(
    method: str, source: dict, data: dict, manifest: dict, roles: dict, revision: str, sdk_runtime: dict | None = None
) -> tuple[str | None, dict]:
    """Return a gap name, or None, with the estimator inputs of one archived regression."""
    runtime = prediction_runtime_identity(source["run"]["runtime"])
    learner = archived_final_fit(method, source, roles)
    if runtime.get("library_revision") != revision:
        return "other_revision", {"library_revision": runtime.get("library_revision")}
    if reason := core_role_limitation(method, source["recipe"], manifest):
        return "core_role_limitation", {"reason": reason}
    unknown = set(learner.get("params") or {}) - {
        param["name"] for param in manifest[method]["params"]
    }
    if unknown:
        from benchmarks.cross_binding.named_fit_input_policy import PARAM_FIT_INPUTS, consumed

        if any(name in unknown and consumed(manifest[method], fit_input) for name, fit_input in PARAM_FIT_INPUTS.items()):
            return "core_role_limitation", {"reason": "The archived learner passes named Methods fit inputs"}
        raise ValueError(f"Parameters {sorted(unknown)} are not in the manifest")
    arrays, effective, refit = attested_estimator_inputs(source, data, sdk_runtime)
    return None, {"learner": learner, "arrays": arrays, "effective": effective, "refit": refit}


def host_case(
    source: dict, data: dict, run: dict, effective: dict, revision: str, source_run: str = SOURCE, refit: dict | None = None
) -> dict:
    """Verify one WASM run against its source identities and compare its predictions."""
    runtime, (output,) = run["runtime"], run["outputs"]
    if (
        runtime["methods_revision"] != revision
        or output["sample_ids"] != data["evaluate"]["sample_ids"]
    ):
        raise ValueError(
            "Core WASM did not run the candidate build on the ordered held-out rows"
        )
    if len(data["fit"]["y"][0]) == 1:
        # One response is a column, as the Python SDK and the other hosts store it.
        output["values"] = [[value] for value in output["values"]]
    runtime.update(
        engine="core-wasm-sdk",
        semantic_role="core_wasm_sdk",
        input_archive_sha256=source["sha256"],
        dataset_sha256=source["datasetSha256"],
        effective_input_sha256=effective,
        scope=SCOPE,
    )
    if refit:
        runtime["python_refit_replay"] = refit
    run["id"] = HOST
    check = recompute(
        {
            "left": HOST,
            "right": source_run,
            "metric": "rmse_rel",
            "tolerance": BINDING_TOLERANCE,
        },
        {source_run: source["result"], HOST: run},
    )
    check.update(
        right_archive_sha256=source["sha256"],
        dataset_sha256=source["datasetSha256"],
        scope=SCOPE,
    )
    scenario = source["run"]["scenario"]
    return {
        "id": f"{scenario}-core-wasm",
        "inputs": data,
        "runs": [run],
        "comparisons": [check],
    }


def controls(
    run: dict, case: dict, matched: dict, source: dict, reference: dict, args
) -> list[dict]:
    """Recompute the live reference and standalone C++ comparisons from archived outputs."""
    source_run = getattr(args, "source_run", SOURCE)
    runs = {HOST: run, source_run: source["result"], "reference": reference["result"]}
    limits = {"reference": case["tolerance"]}
    for direct in matched["case"]["runs"] if matched else ():
        if direct["mode"] != "out-n4a":
            continue
        used = direct["runtime"]
        if (
            used["dataset_sha256"],
            used["library_revision"],
            used["effective_input_sha256"],
        ) != (
            source["datasetSha256"],
            args.revision,
            source["run"]["runtime"]["effective_input_sha256"],
        ):
            raise ValueError(
                f"{direct['id']}: the standalone operand used other inputs or another build"
            )
        runs[direct["id"]] = {"outputs": direct["outputs"]}
        limits[direct["id"]] = BINDING_TOLERANCE
    return [
        {
            **recompute(
                {
                    "left": HOST,
                    "right": right,
                    "metric": "rmse_rel",
                    "tolerance": limit,
                },
                runs,
            ),
            "comparison_kind": "wasm_vs_reference"
            if right == "reference"
            else "wasm_vs_standalone",
        }
        for right, limit in limits.items()
    ]


def measure(method, case, archive, source, reference, manifest, roles, work, args):
    """Run one archived case; return a gap row, or the host case and its recomputed controls."""
    raw = source_dataset(method, archive, source, reference)
    data = json.loads(raw)
    gap, detail = plan(method, source, data, manifest, roles, args.revision, args.sdk_runtime)
    if gap is not None:
        return {
            "method": method,
            "case": case["id"],
            "status": gap,
            "source_archive_sha256": source["sha256"],
            **detail,
        }, []
    work.mkdir(parents=True)
    (work / "dataset.json").write_bytes(raw)
    run = run_wasm(
        SimpleNamespace(
            **{**vars(args), "out": work, "scenario": source["run"]["scenario"]}
        ),
        method,
        work / "dataset.json",
        detail["learner"],
        detail["arrays"],
    )
    hosted = host_case(source, data, run, detail["effective"], args.revision, args.source_run, detail["refit"])
    matched = (
        json.loads((args.preview / case["matchedReceipt"]).read_bytes())
        if case.get("matchedReceipt")
        else None
    )
    return hosted, controls(run, case, matched, source, reference, args)


def seal_hosted(method: str, hosted: list, args) -> tuple[Path, dict]:
    """Seal the WASM host cases of one method as results-only Core archives; return their directory and index."""
    directory = args.output / "evidence" / method
    collect(
        {"method_id": method, "cases": hosted},
        "learner",
        directory,
        args.core_sdk,
        args.node,
        language_nodes={"JavaScript": "0"},
    )
    return directory, json.loads((directory / "comparison-index.json").read_bytes())


def attach_host(
    directory: Path, method: str, indexed: dict, source: dict, args
) -> dict:
    """Verify one sealed WASM run as an attachable host receipt of its source archive."""
    primary = {
        "dataset_sha256": source["datasetSha256"],
        "records": {getattr(args, "source_run", SOURCE): source},
        "outputs": {getattr(args, "source_run", SOURCE): {"outputs": source["result"]["outputs"]}},
    }
    return verify_host_receipt(
        directory, method, indexed, primary, args.core_sdk, args.node
    )


def seal(method: str, measured: list, args) -> tuple[list, int]:
    """Seal the WASM runs of one method, verify their host receipts and replay them exactly."""
    directory, index = seal_hosted(method, [hosted for hosted, _ in measured], args)
    replays, attached = [], 0
    for (hosted, source), indexed in zip(measured, index["cases"], strict=True):
        verified = attach_host(directory, method, indexed, source, args)
        attached += len(verified["comparisons"])
        row = replay(
            directory / indexed["runs"][0]["archive"], args, operation="predict"
        )
        if row["methods_revision"] != args.revision:
            row["status"] = "fail"
        replays.append({"method": method, "case": source["run"]["scenario"], **row})
    return replays, attached


def execution_error(method: str, case: str, error: Exception) -> dict:
    """Return the summary row of a case or seal that raised."""
    return {"method": method, "case": case, "error": f"{type(error).__name__}: {error}"}


def refit_runtime(args) -> dict | None:
    """Identify the optional exact Python runtime used to attest unrecorded fit inputs."""
    if not args.attest_python_refit:
        return None
    from benchmarks.cross_binding.run_transform_qualification import runtime_versions

    return runtime_versions(args.native_library.resolve(strict=True))[1]


def campaign(args) -> int:
    args.sdk_runtime = refit_runtime(args)
    roles = role_methods(args.revision)
    manifest = methods_manifest(args)
    selected = source_cases(args)
    gaps, errors, checks, controls_rows, replays, measured, attached = (
        [],
        [],
        [],
        [],
        [],
        {},
        0,
    )
    with TemporaryDirectory(
        prefix="archived-wasm-predictions-", dir=args.output.parent
    ) as temp:
        (args.output / "evidence").mkdir()
        for method, items in group_by_method(selected).items():
            sealed = []
            for case, archive, source, reference in read_cases(items, args):
                try:
                    result, rows = measure(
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
                    errors.append(execution_error(method, case["id"], error))
                    continue
                if "status" in result:
                    gaps.append(result)
                    continue
                sealed.append((result, source))
                checks.extend(result["comparisons"])
                controls_rows.extend(
                    {"method": method, "case": case["id"], **row} for row in rows
                )
            if sealed:
                rows, count = seal(method, sealed, args)
                measured[method] = [hosted["id"] for hosted, _ in sealed]
                replays.extend(rows)
                attached += count
    return summarize(
        args, selected, measured, gaps, errors, checks, controls_rows, replays, attached
    )


def summary_head(args, profile: str, collector: Path, **environment_extra) -> dict:
    """Return the identity of a run: profile, candidate build, host, source preview and pinned runtime."""
    return {
        "schema_version": 1,
        "profile": profile,
        "revision": args.revision,
        "host": execution_host(),
        "source_preview": str(args.preview),
        "source_index_sha256": sha((args.preview / "index.json").read_bytes()),
        "environment": {**environment(args, collector), **environment_extra},
    }


def publish(summary: dict, args) -> None:
    """Write the summary of a run and print its counts."""
    write_json(args.output / "summary.json", summary)
    print(
        json.dumps(
            {"counts": summary["counts"], "max_abs_error": summary["max_abs_error"]},
            indent=2,
        )
    )


def summarize(
    args, selected, measured, gaps, errors, checks, controls_rows, replays, attached
) -> int:
    failures = [row for row in checks + controls_rows if row["status"] != "pass"]
    summary = {
        **summary_head(args, PROFILE, Path(__file__)),
        "comparison_rule": f"Sealed: the WASM predictions equal the archived Python SDK dev-release "
        f"predictions within rmse_rel {BINDING_TOLERANCE:g} on the same ordered held-out sample IDs. "
        "Recomputed from archived outputs and not sealed: the live reference, within the tolerance "
        "of the matched pipeline-vs-reference comparison, and the standalone C++ operand.",
        "counts": {
            "source_cases": len(selected),
            "source_methods": len({method for method, _, _ in selected}),
            "measured_cases": sum(len(ids) for ids in measured.values()),
            "measured_methods": len(measured),
            "sealed_comparisons": dict(Counter(row["status"] for row in checks)),
            "recomputed_comparisons": dict(
                Counter(
                    f"{row['comparison_kind']}/{row['status']}" for row in controls_rows
                )
            ),
            "attached_host_comparisons": attached,
            "replays": dict(Counter(row["status"] for row in replays)),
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
    }
    publish(summary, args)
    return (
        1
        if errors or failures or any(row["status"] != "pass" for row in replays)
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
        "--case",
        action="append",
        metavar="METHOD/SCENARIO",
        help="Restrict to these cases",
    )
    add_source_options(parser)
    args = parser.parse_args()
    if args.attest_python_refit and args.native_library is None:
        parser.error("--attest-python-refit requires --native-library")
    args.core_sdk, args.methods_sdk = (
        args.core_sdk.resolve(),
        args.methods_sdk.resolve(),
    )
    args.output.mkdir(parents=True)
    return campaign(args)


def add_source_options(parser: argparse.ArgumentParser) -> None:
    """Expose the same portable source and attestation options in both WASM replay commands."""
    parser.add_argument("--source-run", default=SOURCE, help="Run name of the archived Python operand")
    parser.add_argument("--unmatched", action="store_true", help="Also replay cases without a matched receipt")
    parser.add_argument(
        "--attest-python-refit",
        action="store_true",
        help="Replay the Python refit of archives that recorded no effective inputs (pinned SDK runtime)",
    )
    parser.add_argument("--native-library", type=Path, help="Methods library of the pinned Python runtime")


if __name__ == "__main__":
    raise SystemExit(main())
