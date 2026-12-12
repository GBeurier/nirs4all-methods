# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Run the Rust Core transform route on archived spectra and seal it with Core.

With ``--evidence``, for every case of a ``run_matched_transform_routes``
evidence directory, the Rust host reopens the portable Python SDK archive,
fits the same owner transform in a Core ``N4mRolePipeline`` and returns the
held-out spectra. The collector checks the archive, dataset, library and
effective-input identities, then compares the Rust spectra with the portable
standalone C++ operand, the live third-party reference and the portable
Python SDK pipeline.

With ``--preview``, the Rust host replays the archived Python SDK spectra
cases of a staged qualification preview, planned with the manifest of the
loaded Methods library by the rules of the Core WASM archived-spectra route
(``run_archived_wasm_transforms``). The held-out spectra, rounded to the
binary32 storage of the archive, must equal the archived spectra exactly.
Each Rust run is sealed as a results-only Core archive with the source
dataset bytes and verified as an attachable host receipt. Cases that the
route cannot run are classified, executed when a role recipe exists to
record the observed refusal, and reported apart from the comparisons.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import zipfile
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from benchmarks.cross_binding.execution_host import execution_host
from benchmarks.cross_binding.matched_route_evidence import verify_host_receipt
from benchmarks.cross_binding.pipeline_qualification import (
    IN_N4A_SDK_ENGINES,
    collect,
    path_key,
    read_archive,
    read_archives,
    write_json,
)
from benchmarks.cross_binding.run_archived_wasm_transforms import (
    GAPS,
    NAMED_AXIS_GAPS,
    PAIRED_PROFILE,
    SDK_WRAPPERS,
    plan,
    role_methods,
    source_cases,
)
from benchmarks.cross_binding.run_archived_wasm_transforms import (
    SOURCE as ARCHIVED_SOURCE,
)
from benchmarks.cross_binding.run_matched_transform_routes import (
    EXACT,
    PORTABLE,
    REFERENCE_TOLERANCE,
    edge,
)
from benchmarks.cross_binding.rust_pls_qualification.collect_rust import (
    verify_runtime_attestation,
)
from benchmarks.cross_binding.spectral_replay_evidence import (
    AXIS_STEP_BASES,
    NAMED_AXIS_PROFILE,
    POSITIONAL_PROFILE,
    RUST_NAMED_AXIS_API,
    RUST_NAMED_AXIS_FIT_INPUT,
    WASM_TERMINAL,
    archived_inputs,
    digest,
    named_axis_inputs,
    positional_inputs,
    positional_output,
    verify_positional_run,
)
from benchmarks.cross_binding.spectral_replay_evidence import (
    RUST_TRANSFORM_API as TRANSFORM_API,
)

SOURCE = f"python-binding-{PORTABLE}"
DIRECT = f"cpp-{PORTABLE}"
LIVE = "python-reference-direct"
SCOPE = "calibration fit and ordered held-out spectra"
ARCHIVED_PROFILE = "archived-python-sdk-transforms-core-rust-v1"
AOM_METHOD = "aom_pop.aom_preprocessing"
# Variables that would choose another Methods image than the argument.
LIBRARY_SELECTORS = {"N4M_LIBRARY_PATH", "LD_PRELOAD", "LD_LIBRARY_PATH"}


def run_rust(args, *arguments, executable: Path | None = None) -> subprocess.CompletedProcess:
    """Run the Rust host in a fresh process with its own temporary directory.

    A dynamic Core process keeps its private libn4m snapshot in TMPDIR, so the
    directory sits beside the output, not in the system temporary directory.
    """
    with TemporaryDirectory(prefix="rust-transform-", dir=args.output.parent) as directory:
        environment = {key: value for key, value in os.environ.items() if key not in LIBRARY_SELECTORS}
        return subprocess.run(
            [executable or args.rust_executable, *map(str, arguments)],
            capture_output=True,
            check=False,
            timeout=600,
            env=environment | {"TMPDIR": directory},
        )


def refusal(response: subprocess.CompletedProcess) -> str:
    """The Rust host's error line (``main`` returns ``Err`` as ``Error: ...``)."""
    lines = [line.strip() for line in response.stderr.decode(errors="replace").splitlines() if line.strip()]
    return next((line for line in lines if line.startswith("Error:")), lines[-1] if lines else "")


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_executables(executable_digests: dict[Path, str]) -> None:
    for path, digest_before in executable_digests.items():
        if file_sha(path) != digest_before:
            raise ValueError(f"{path}: Rust executable changed during qualification")


def archived_dataset(archive: Path, verified: dict) -> dict:
    """Parse the exact dataset bytes that Core verified, preserving their JSON numbers."""
    with zipfile.ZipFile(archive) as package:
        data = package.read("dataset.json")
    if sha(data) != verified["datasetSha256"]:
        raise ValueError(
            f"{archive}: dataset member differs from the Core-verified digest"
        )
    return json.loads(data)


def rust_case(source: dict, raw: dict, indexed: dict, args, library_sha: str,
              executable_sha: str) -> dict:
    """Verify one Rust output against its source identities and compare its spectra."""
    identity, recorded = raw["runtime"], source["run"]["runtime"]
    if (
        source["run"]["mode"] != "in-n4a"
        or source["run"]["role"] != "binding"
        or recorded["engine"] not in IN_N4A_SDK_ENGINES
        or recorded["build_profile"] != PORTABLE
        or raw["id"] != f"rust-core-{args.linkage}-{PORTABLE}"
        or raw["role"] != "binding"
    ):
        raise ValueError("Expected the measured portable Python SDK transform operand")
    expected = {
        "input_archive_sha256": source["sha256"],
        "dataset_sha256": source["datasetSha256"],
        "native_library_sha256": library_sha,
        "library_revision": args.revision,
        "build_profile": PORTABLE,
        "methods_binding_linkage": args.linkage,
        "scope": SCOPE,
    }
    for key, value in expected.items():
        if identity[key] != value:
            raise ValueError(f"Rust did not verify the required {key}")
    if (
        recorded["native_library_sha256"] != library_sha
        or recorded["library_revision"] != args.revision
    ):
        raise ValueError("Python and Rust loaded different Methods binaries")
    if "runtime_attestation" in identity:
        verify_runtime_attestation(identity, args.native_library, library_sha, args.linkage)
    elif args.linkage == "dynamic":
        loaded = identity["loaded_libn4m"]
        if loaded["before_configure"] or loaded["after_run"] != [str(args.native_library.resolve())]:
            raise ValueError("Rust did not load exactly the requested libn4m dynamically")
    else:
        raise ValueError("Linked Rust requires Core's mapped-library attestation")
    terminal = raw["recipe"]["pipeline"][1]
    if (terminal["operator"], terminal["params"]) != (
        WASM_TERMINAL["class"],
        WASM_TERMINAL["params"],
    ):
        raise ValueError(
            "Rust terminal learner differs from the Core WASM transform route"
        )
    data = source["dataset"]
    fit = np.asarray(data["fit"]["x"], dtype="<f8")
    evaluate = np.asarray(data["evaluate"]["x"], dtype="<f8")
    y_fit = np.asarray(data["fit"]["y"], dtype="<f4").astype("<f8")
    direct = next(run for run in indexed["runs"] if run["id"] == DIRECT)
    live = next(run for run in indexed["runs"] if run["id"] == LIVE)
    shared = {"x_fit": digest(fit), "x_evaluate": digest(evaluate)}
    for run in (recorded, direct["runtime"], live["runtime"]):
        if run["effective_input_raw_f64le_sha256"] != shared:
            raise ValueError("The comparators did not use the archived inputs")
    rust_inputs = {"x_train": fit, "y_train": y_fit, "x_eval": evaluate}
    if identity["effective_input_raw_f64le_sha256"] != {
        key: digest(value) for key, value in rust_inputs.items()
    } or identity["effective_input_shapes"] != {
        key: list(value.shape) for key, value in rust_inputs.items()
    }:
        raise ValueError("Rust did not fit and transform the archived inputs")
    if not identity["fitted_state_replay_exact"]:
        raise ValueError(
            "Rust Core did not reproduce its spectra from its fitted state"
        )
    identity["rust_executable_sha256"] = executable_sha
    runs = {
        raw["id"]: raw,
        DIRECT: direct,
        LIVE: live,
        SOURCE: {"outputs": source["result"]["outputs"]},
    }
    checks = [
        # Same library bytes and owner kernel as the standalone C ABI probe.
        edge(runs, raw["id"], DIRECT, "alternate_sdk_vs_standalone", EXACT),
        edge(
            runs,
            raw["id"],
            LIVE,
            "alternate_sdk_vs_live_reference",
            REFERENCE_TOLERANCE,
        ),
        # The Python SDK stores its spectra in binary32.
        {
            **edge(
                runs,
                SOURCE,
                raw["id"],
                "portable_sdk_vs_alternate_sdk",
                EXACT,
                binary32_right=True,
            ),
            "left_archive_sha256": source["sha256"],
        },
    ]
    return {
        "id": indexed["id"],
        "inputs": data,
        "runs": [raw, direct, live],
        "comparisons": checks,
    }


def rust_manifest(args, library_sha: str) -> tuple[dict[str, dict], dict]:
    """Manifest of the attested Methods library, read by the Rust host itself."""
    response = run_rust(args, "--manifest", args.native_library, args.revision)
    if response.returncode:
        raise RuntimeError(f"Rust manifest: {refusal(response)}")
    document = json.loads(response.stdout)
    runtime = document["runtime"]
    if runtime["native_library_sha256"] != library_sha or runtime["library_revision"] != args.revision:
        raise ValueError("The Rust manifest names another Methods library")
    verify_runtime_attestation(runtime, args.native_library, library_sha, args.linkage)
    return {entry["method_id"]: entry for entry in document["manifest"]["methods"]}, runtime


def axis_basis(method: str, params: dict, entry: dict, paired: bool) -> str:
    """The same-axis basis that the Rust host must record, in its order of precedence."""
    if paired:
        return "paired_target_domain"
    if (method == AOM_METHOD
            and {key: params.get(key) for key in ("op_kinds", "param_offsets", "op_params")}
            == {"op_kinds": [0, 15], "param_offsets": [0, 0, 1], "op_params": [1]}
            and params.get("gating_mode") in {"hard", "soft"}):
        return "aom_identity_first_difference_bank"
    if "column_aligned" in entry["capabilities"]:
        return "manifest_column_aligned"
    raise ValueError(f"{method}: the planned recipe has no same-axis basis")


def archived_rust_case(source: dict, raw: dict, detail: dict, manifest: dict, case_id: str,
                       args, library_sha: str, executable_sha: str) -> dict:
    """Verify one Rust run of an archived Python SDK spectra case and compare its spectra."""
    method = source["run"]["method"]
    identity, recorded = raw["runtime"], source["run"]["runtime"]
    build = getattr(args, "build", PORTABLE)
    fixture_sha = getattr(args, "fixture_library_sha256", None) or library_sha
    role = "binding" if build == PORTABLE else "variant"
    run_id = f"rust-core-{args.linkage}-{build}"
    if (
        source["run"]["mode"] != "in-n4a"
        or source["run"]["role"] != "binding"
        or recorded.get("build_profile", PORTABLE) != PORTABLE
        or recorded["native_library_sha256"] != fixture_sha
        or recorded["library_revision"] != args.revision
        or raw["id"] != run_id
        or raw["role"] != role
        or raw["mode"] != "in-n4a"
    ):
        raise ValueError(f"{case_id}: expected the portable Python SDK operand of the requested library")
    expected = {
        "input_archive_sha256": source["sha256"],
        "dataset_sha256": source["datasetSha256"],
        "native_library_sha256": library_sha,
        "library_revision": args.revision,
        "build_profile": build,
        "methods_binding_linkage": args.linkage,
        "execution_api": RUST_NAMED_AXIS_API if detail["recipe"]["inputProfile"] == NAMED_AXIS_PROFILE
        else TRANSFORM_API,
        "scope": SCOPE,
        "fitted_state_replay_exact": True,
    }
    if build != PORTABLE:
        expected["fixture_library_sha256"] = fixture_sha
    for key, value in expected.items():
        if identity.get(key) != value:
            raise ValueError(f"{case_id}: Rust did not verify the required {key}")
    verify_runtime_attestation(identity, args.native_library, library_sha, args.linkage)
    planned = detail["recipe"]
    steps = raw["recipe"]["pipeline"]
    if ([(step["operator"], step["params"]) for step in steps]
            != [(step["class"], step["params"]) for step in planned["pipeline"]]
            or [step["id"] for step in steps] != ["transform", "terminal"]):
        raise ValueError(f"{case_id}: Rust ran another recipe than the planned Core role recipe")
    paired = planned["inputProfile"] == PAIRED_PROFILE
    named = planned["inputProfile"] == NAMED_AXIS_PROFILE
    positional = planned["inputProfile"] == POSITIONAL_PROFILE
    data = source["dataset"]
    if positional:
        # The host returns the owner role pipeline's own held-out rows with their kind and width; the labels
        # are the archived kind's (one-based output order, no axis), checked later by ``verify_positional_run``.
        inputs = positional_inputs(data, source["result"]["outputs"][0])
        (output,) = raw["outputs"]
        if (
            raw["recipe"].get("input_profile") != POSITIONAL_PROFILE
            or raw["recipe"].get("output_kind") != planned["outputKind"]
            or output.get("name") != planned["outputKind"]
            or raw["recipe"].get("fit_inputs")
            or set(identity) & {"spectra_axis_basis", "axis_steps", "fit_input_raw_f64le_sha256",
                                "fit_input_raw_i64le_sha256"}
            or identity.get("calibration_target") != ("archived_binary32" if "y" in data["fit"] else "row_ordinal")
            or identity["effective_input_raw_f64le_sha256"] != {key: digest(value) for key, value in inputs.items()}
            or identity["effective_input_shapes"] != {key: list(value.shape) for key, value in inputs.items()}
            or identity.get("owner_output_width") != output["shape"][1]
        ):
            raise ValueError(f"{case_id}: Rust did not fit and transform the archived positional inputs")
        raw["outputs"] = [positional_output(planned["outputKind"], output["sample_ids"], output["values"])]
    elif named:
        # The typed Core spectra route: the owner states the output axis and unit.
        inputs = named_axis_inputs(data, source["result"]["outputs"][0])
        steps_verified = bool(identity.get("axis_steps")) and all(
            step.get("basis") in AXIS_STEP_BASES and step.get("fit_axis_verified") is True
            and step.get("method_id") == method for step in identity["axis_steps"])
        if (
            raw["recipe"].get("input_profile") != NAMED_AXIS_PROFILE
            or raw["recipe"].get("fit_inputs") != {"axis": RUST_NAMED_AXIS_FIT_INPUT}
            or identity["effective_input_raw_f64le_sha256"] != {key: digest(value) for key, value in inputs.items()}
            or identity["effective_input_shapes"] != {key: list(value.shape) for key, value in inputs.items()}
            or identity.get("calibration_target") != ("archived_binary32" if "y" in data["fit"] else "row_ordinal")
            or not steps_verified
            or "spectra_axis_basis" in identity
            or "fit_input_raw_f64le_sha256" in identity
            or "fit_input_raw_i64le_sha256" in identity
        ):
            raise ValueError(f"{case_id}: Rust did not fit and transform the archived named-axis inputs")
    else:
        inputs = archived_inputs(data, paired)
    if not named and not positional and (
        identity["effective_input_raw_f64le_sha256"] != {key: digest(value) for key, value in inputs.items()}
        or identity["effective_input_shapes"] != {key: list(value.shape) for key, value in inputs.items()}
        or identity.get("calibration_target") != ("archived_binary32" if "y" in data["fit"] else "row_ordinal")
        or identity.get("spectra_axis_basis") != axis_basis(method, steps[0]["params"], manifest[method], paired)
        or set(raw["recipe"].get("fit_inputs", {})) != ({"X_target"} if paired else set())
        or "fit_input_raw_f64le_sha256" in identity
        or "fit_input_raw_i64le_sha256" in identity
    ):
        raise ValueError(f"{case_id}: Rust did not fit and transform the archived inputs")
    identity.update(
        rust_executable_sha256=executable_sha,
        source_archive_sha256=source["sha256"],
        source_dataset_sha256=source["datasetSha256"],
    )
    operands = {ARCHIVED_SOURCE: {"outputs": source["result"]["outputs"]}, run_id: raw}
    # The Python SDK stores its spectra in binary32; the Rust spectra are rounded to it.
    check = edge(operands, ARCHIVED_SOURCE, run_id, "pipeline_binding_vs_portable", EXACT,
                 binary32_right=True, named_axis=named)
    (stored,), (fresh,) = source["result"]["outputs"], raw["outputs"]
    check.update(
        left_archive_sha256=source["sha256"],
        left_role="portable_python_sdk",
        right_role=f"core_rust_sdk_{args.linkage}",
        max_abs_error_unrounded=float(np.max(np.abs(np.subtract(fresh["values"], stored["values"])))),
    )
    return {"id": case_id, "inputs": data, "runs": [raw], "comparisons": [check]}


def archived_campaign(args) -> int:
    library_sha = file_sha(args.native_library.resolve())
    executables = dict.fromkeys([args.rust_executable, *(path for _, path in args.cold_executable)])
    executable_digests = {path: file_sha(path) for path in executables}
    executable_sha = executable_digests[args.rust_executable]
    roles = role_methods(args.revision)
    if args.named_axis:
        roles = {**roles, **SDK_WRAPPERS}
    host_flags = (["--named-axis"] if args.named_axis else []) + (["--positional-outputs"] if args.positional else [])
    if args.build != PORTABLE:
        host_flags += ["--fixture-build", args.build, args.fixture_library_sha256]
    manifest, manifest_runtime = rust_manifest(args, library_sha)
    selected = source_cases(SimpleNamespace(evidence=args.preview, method=args.method, positional=args.positional))
    by_method: dict[str, list] = {}
    for method, case, archive in selected:
        by_method.setdefault(method, []).append((case, archive))
    measured, sources, gaps, execution_errors, checks, reopened, cold = {}, {}, [], [], [], [], []
    for method, items in by_method.items():
        records = read_archives([archive for _, archive in items], args.core_sdk, args.node)
        for (case, archive), source in zip(items, records, strict=True):
            # Node's JSON round trip drops the ".0" of integral binary64 values;
            # the sealed archive keeps the Core-verified dataset bytes.
            source["dataset"] = archived_dataset(archive, source)
            if source["run"]["method"] != method:
                raise ValueError(f"{archive}: method differs from the Core record")
            gap, detail = plan(method, source, manifest, roles, args.named_axis, args.positional)
            label = f"{method}/{case['id']}"
            if gap is None:
                started = perf_counter()
                response = run_rust(args, *host_flags, archive, args.native_library, args.revision)
                elapsed_ms = (perf_counter() - started) * 1000
                raw_path = args.output / "raw" / method / f"{path_key(case['id'])}.json"
                raw_path.parent.mkdir(parents=True, exist_ok=True)
                raw_path.write_bytes(response.stdout)
                if response.returncode:
                    execution_errors.append({"method": method, "case": case["id"], "error": refusal(response)})
                    continue
                try:
                    matched = archived_rust_case(source, json.loads(response.stdout), detail, manifest,
                                                 case["id"], args, library_sha, executable_sha)
                except ValueError as error:
                    execution_errors.append({"method": method, "case": case["id"], "error": str(error)})
                    continue
                matched["runs"][0]["runtime"].update(elapsed_ms=elapsed_ms, timing_scope="CLI process running the Rust SDK recipe")
                measured.setdefault(method, []).append(matched)
                sources[method, case["id"]] = source
                continue
            row = {"method": method, "case": case["id"], "status": gap,
                   "source_archive_sha256": source["sha256"], **detail}
            if detail.get("recipe"):
                response = run_rust(args, *host_flags, archive, args.native_library, args.revision)
                if not response.returncode:
                    raise ValueError(f"{label}: classified as {gap} but the Rust route ran")
                row["observed_refusal"] = refusal(response)
            gaps.append(row)
    (args.output / "evidence").mkdir()
    attached = 0
    for method, cases in measured.items():
        directory = args.output / "evidence" / method
        collect({"method_id": method, "cases": cases}, "transform", directory, args.core_sdk, args.node)
        index = json.loads((directory / "comparison-index.json").read_bytes())
        for case, indexed in zip(cases, index["cases"], strict=True):
            source = sources[method, case["id"]]
            primary = {
                "dataset_sha256": source["datasetSha256"],
                "records": {ARCHIVED_SOURCE: source},
                "outputs": {ARCHIVED_SOURCE: {"outputs": source["result"]["outputs"]}},
            }
            verified = verify_host_receipt(directory, method, indexed, primary, args.core_sdk, args.node)
            (rust,) = case["runs"]
            sealed = verified["records"][rust["id"]]
            if (sealed["datasetSha256"] != source["datasetSha256"]
                    or sealed["result"]["outputs"] != rust["outputs"]
                    or sealed["run"]["runtime"] != rust["runtime"]):
                raise ValueError(f"{method}/{case['id']}: sealed Rust archive differs from the verified run")
            attached += len(verified["comparisons"])
            checks.extend(case["comparisons"])
            sealed_path = directory / indexed["runs"][0]["archive"]
            reopened.append({"archive": str(sealed_path.relative_to(args.output)),
                             "archive_sha256": sealed["sha256"], "dataset_sha256": sealed["datasetSha256"]})
            if sealed["recipe"].get("input_profile") == POSITIONAL_PROFILE:
                verify_positional_run(method, source, sealed, case["comparisons"][0], WASM_TERMINAL)
            if sealed["recipe"].get("input_profile") in {NAMED_AXIS_PROFILE, POSITIONAL_PROFILE}:
                cold.extend(cold_verify(args, sealed_path, sealed, library_sha, executable_digests))
    verify_executables(executable_digests)
    summary = {
        "schema_version": 1,
        "profile": ARCHIVED_PROFILE,
        "revision": args.revision,
        "linkage": args.linkage,
        "host": execution_host(),
        "source_evidence": str(args.preview),
        "source_index_sha256": sha((args.preview / "index.json").read_bytes()),
        "environment": {
            "python": sys.version.split()[0],
            "native_library": str(args.native_library.resolve()),
            "native_library_sha256": library_sha,
            "rust_executable_sha256": executable_sha,
            "core_version": manifest_runtime["core_version"],
            "core_revision": manifest_runtime["core_revision"],
            "methods_crate_version": manifest_runtime["methods_crate_version"],
            "collector_sha256": sha(Path(__file__).read_bytes()),
        },
        "comparison_rule": "Rust held-out spectra rounded to binary32 equal the archived binary32 Python "
        "SDK spectra exactly, on the same ordered sample IDs, axis and unit.",
        "counts": {
            "source_cases": len(selected),
            "source_methods": len(by_method),
            "measured_cases": sum(len(cases) for cases in measured.values()),
            "measured_methods": len(measured),
            "comparisons": Counter(check["status"] for check in checks),
            "attached_host_comparisons": attached,
            "not_run": Counter(row["status"] for row in gaps),
            "observed_refusals": sum("observed_refusal" in row for row in gaps),
            "execution_errors": len(execution_errors),
            "cold_verifications": Counter(row["status"] for row in cold),
        },
        "max_abs_error": max((check["max_abs_error"] for check in checks), default=None),
        "max_abs_error_unrounded": max((check["max_abs_error_unrounded"] for check in checks), default=None),
        "measured": {method: [case["id"] for case in cases] for method, cases in measured.items()},
        "failures": [check for check in checks if check["status"] != "pass"],
        "execution_errors": execution_errors,
        "gap_reasons": {**GAPS, **NAMED_AXIS_GAPS} if args.named_axis else GAPS,
        "named_axis_profile": NAMED_AXIS_PROFILE if args.named_axis else None,
        "positional_profile": POSITIONAL_PROFILE if args.positional else None,
        "not_run": gaps,
        "reopened_archives": reopened,
        "cold_verifications": cold,
    }
    write_json(args.output / "summary.json", summary)
    print(json.dumps({"counts": summary["counts"], "max_abs_error": summary["max_abs_error"]}, indent=2))
    failed_cold = any(row["status"] != "pass" for row in cold)
    return 1 if execution_errors or summary["failures"] or failed_cold else 0


def cold_verify(args, sealed_path: Path, sealed: dict, library_sha: str,
                executable_digests: dict[Path, str]) -> list[dict]:
    """Refit each sealed named-axis receipt from its stored recipe and dataset in fresh processes.

    The archive holds the pipeline and its results only. Every given executable (this linkage, and
    the other one when supplied) reruns the stored recipe on the stored dataset, declared axis and
    unit with the recorded Methods library and revision, and must reproduce the sealed result
    exactly. A standalone rerun is not a qualification receipt; it checks the sealed one.
    """
    rows = []
    for linkage, executable in [(args.linkage, args.rust_executable), *args.cold_executable]:
        response = run_rust(args, "--replay", sealed_path, args.native_library, args.revision,
                            executable=executable)
        row = {"archive": str(sealed_path.relative_to(args.output)), "archive_sha256": sealed["sha256"],
               "replay_linkage": linkage, "executable_sha256": executable_digests[executable],
               "exit": response.returncode}
        try:
            report = json.loads(response.stdout)
        except json.JSONDecodeError:
            rows.append({**row, "status": "error", "error": refusal(response)})
            continue
        runtime = sealed["run"]["runtime"]
        attested = report["runtime_attestation"]
        identity = (
            report["sealed_archive_sha256"] == sealed["sha256"]
            and report["dataset_sha256"] == sealed["datasetSha256"]
            and report["replay_linkage"] == linkage
            and report["recorded_linkage"] == args.linkage
            and report["native_library_sha256"] == runtime["native_library_sha256"] == library_sha
            and report["library_revision"] == runtime["library_revision"] == args.revision
            and report["core_revision"] == runtime["core_revision"]
            and attested["library_sha256"] == library_sha
        )
        try:
            verify_runtime_attestation({**report, "methods_binding_linkage": report["replay_linkage"]},
                                       args.native_library, library_sha, linkage)
            attestation = True
        except ValueError:
            attestation = False
        rows.append({**row, "status": "pass" if response.returncode == 0 and report["passed"] and identity
                     and attestation else "fail", "identity_verified": identity,
                     "attestation_verified": attestation, "pid": report["pid"], "checks": report["checks"]})
    return rows


def matched_campaign(args) -> int:
    summary = json.loads((args.evidence / "summary.json").read_bytes())
    library_sha = file_sha(args.native_library.resolve())
    executable_sha = file_sha(args.rust_executable)
    if (
        summary["revision"] != args.revision
        or summary["environment"]["builds"][PORTABLE]["library_sha256"] != library_sha
    ):
        raise ValueError("The library is not the frozen portable build of the cohort")
    args.output.mkdir(parents=True)
    (args.output / "evidence").mkdir()
    checks, reopened = [], []
    for method in sorted(summary["methods"]):
        if args.method and method not in args.method:
            continue
        root = args.evidence / "evidence" / path_key(method)
        index = json.loads((root / "comparison-index.json").read_bytes())
        cases = []
        for indexed in index["cases"]:
            archive = root / path_key(indexed["id"]) / f"{SOURCE}.n4a"
            source = read_archive(archive, args.core_sdk, args.node)
            # Node's JSON round trip drops the trailing ".0" of integral binary64
            # values; the sealed Rust archive must keep the source dataset bytes.
            source["dataset"] = archived_dataset(archive, source)
            response = run_rust(args, archive, args.native_library, args.revision)
            raw_path = args.output / "raw" / method / f"{indexed['id']}.json"
            raw_path.parent.mkdir(parents=True, exist_ok=True)
            raw_path.write_bytes(response.stdout)
            if response.returncode:
                raise RuntimeError(
                    f"{method}/{indexed['id']}: {response.stderr.decode()}"
                )
            case = rust_case(
                source, json.loads(response.stdout), indexed, args, library_sha, executable_sha
            )
            cases.append((case, source))
            checks.extend(case["comparisons"])
        output = args.output / "evidence" / method
        collect(
            {"method_id": method, "cases": [case for case, _ in cases]},
            "transform",
            output,
            args.core_sdk,
            args.node,
        )
        for case, source in cases:
            (rust, *_) = case["runs"]
            sealed = output / case["id"] / f"{rust['id']}.n4a"
            replayed = read_archive(sealed, args.core_sdk, args.node)
            if (
                replayed["datasetSha256"] != source["datasetSha256"]
                or replayed["result"]["outputs"] != rust["outputs"]
                or replayed["run"]["runtime"] != rust["runtime"]
            ):
                raise ValueError(
                    f"{sealed}: sealed Rust archive differs from the verified run"
                )
            reopened.append(
                {
                    "archive": str(sealed.relative_to(args.output)),
                    "archive_sha256": replayed["sha256"],
                    "dataset_sha256": replayed["datasetSha256"],
                }
            )
    verify_executables({args.rust_executable: executable_sha})
    kinds = sorted({check["comparison_kind"] for check in checks})
    result = {
        "schema_version": 1,
        "profile": "matched-spectral-transform-rust-core-v1",
        "revision": args.revision,
        "source_evidence": str(args.evidence),
        "source_summary_sha256": sha((args.evidence / "summary.json").read_bytes()),
        "native_library": str(args.native_library.resolve()),
        "native_library_sha256": library_sha,
        "rust_executable_sha256": executable_sha,
        "counts": {
            "methods": len(
                {path.parent.name for path in (args.output / "raw").glob("*/*.json")}
            ),
            "cases": len(reopened),
            "rust_archives": len(reopened),
            "comparisons": Counter(check["status"] for check in checks),
            "comparisons_by_kind": {
                kind: dict(
                    Counter(c["status"] for c in checks if c["comparison_kind"] == kind)
                )
                for kind in kinds
            },
        },
        "max_abs_error_by_kind": {
            kind: max(
                c["max_abs_error"] for c in checks if c["comparison_kind"] == kind
            )
            for kind in kinds
        },
        "failures": [check for check in checks if check["status"] != "pass"],
        "linkage": args.linkage,
        "reopened_archives": reopened,
    }
    write_json(args.output / "summary.json", result)
    print(
        json.dumps(
            {key: result[key] for key in ("counts", "max_abs_error_by_kind")}, indent=2
        )
    )
    return 1 if result["failures"] else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--evidence", type=Path, help="run_matched_transform_routes output directory")
    source.add_argument("--preview", type=Path,
                        help="Staged preview evidence root with archived python-binding spectra cases")
    parser.add_argument("--rust-executable", type=Path, required=True)
    parser.add_argument("--native-library", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--core-sdk", type=Path, required=True)
    parser.add_argument("--node", required=True)
    parser.add_argument("--linkage", choices=("linked", "dynamic"), default="dynamic")
    parser.add_argument("--build", default=PORTABLE, help="Native build under test for archived fixtures")
    parser.add_argument("--fixture-library-sha256", help="Pinned portable library of the source archive for a variant")
    parser.add_argument(
        "--named-axis", action="store_true",
        help="Also run methods that require only the axis fit input through Core's typed spectra API "
        "(the profile of run_archived_wasm_transforms --named-axis) and cold-verify each sealed receipt",
    )
    parser.add_argument(
        "--positional-outputs", dest="positional", action="store_true",
        help="Also run archived positional outputs (component scores, wavelet coefficients, filter-bank and "
        "positional features) through the owner role pipeline's own transform at the width the owner states, "
        "and cold-verify each sealed receipt",
    )
    parser.add_argument(
        "--cold-executable", nargs=2, action="append", default=[], metavar=("LINKAGE", "EXECUTABLE"),
        help="Another Rust host that also refits each sealed named-axis receipt (for example the other linkage)",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--method", action="append", help="Restrict to these catalog IDs"
    )
    args = parser.parse_args()
    if args.build != PORTABLE and not (args.preview and args.fixture_library_sha256):
        parser.error("--build variants require --preview and --fixture-library-sha256")
    args.cold_executable = [(linkage, Path(path)) for linkage, path in args.cold_executable]
    if args.preview is None:
        return matched_campaign(args)
    args.output.mkdir(parents=True)
    return archived_campaign(args)


if __name__ == "__main__":
    raise SystemExit(main())
