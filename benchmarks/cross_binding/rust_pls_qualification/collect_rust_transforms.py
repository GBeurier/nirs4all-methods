# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Run the Rust Core transform route on a matched spectral cohort and seal it with Core.

For every case of a ``run_matched_transform_routes`` evidence directory, the
Rust host reopens the portable Python SDK archive, fits the same owner
transform in a Core ``N4mRolePipeline`` and returns the held-out spectra. The
collector checks the archive, dataset, library and effective-input identities,
then compares the Rust spectra with the portable standalone C++ operand, the
live third-party reference and the portable Python SDK pipeline.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import zipfile
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from benchmarks.cross_binding.pipeline_qualification import (
    collect,
    path_key,
    read_archive,
    write_json,
)
from benchmarks.cross_binding.rust_pls_qualification.collect_rust import verify_runtime_attestation
from benchmarks.cross_binding.run_matched_transform_routes import (
    EXACT,
    PORTABLE,
    REFERENCE_TOLERANCE,
    WASM_TERMINAL,
    digest,
    edge,
)

SOURCE = f"python-binding-{PORTABLE}"
DIRECT = f"cpp-{PORTABLE}"
LIVE = "python-reference-direct"
SCOPE = "calibration fit and ordered held-out spectra"


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def archived_dataset(archive: Path, verified: dict) -> dict:
    """Parse the exact dataset bytes that Core verified, preserving their JSON numbers."""
    with zipfile.ZipFile(archive) as package:
        data = package.read("dataset.json")
    if sha(data) != verified["datasetSha256"]:
        raise ValueError(
            f"{archive}: dataset member differs from the Core-verified digest"
        )
    return json.loads(data)


def rust_case(source: dict, raw: dict, indexed: dict, args, library_sha: str) -> dict:
    """Verify one Rust output against its source identities and compare its spectra."""
    identity, recorded = raw["runtime"], source["run"]["runtime"]
    if (
        source["run"]["mode"] != "in-n4a"
        or source["run"]["role"] != "binding"
        or recorded["engine"] != "legacy"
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
    identity["rust_executable_sha256"] = sha(args.rust_executable.read_bytes())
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--evidence",
        type=Path,
        required=True,
        help="run_matched_transform_routes output directory",
    )
    parser.add_argument("--rust-executable", type=Path, required=True)
    parser.add_argument("--native-library", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--core-sdk", type=Path, required=True)
    parser.add_argument("--node", required=True)
    parser.add_argument("--linkage", choices=("linked", "dynamic"), default="dynamic")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--method", action="append", help="Restrict to these catalog IDs"
    )
    args = parser.parse_args()
    summary = json.loads((args.evidence / "summary.json").read_bytes())
    library_sha = sha(args.native_library.resolve().read_bytes())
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
            with TemporaryDirectory(prefix="rust-transform-") as directory:
                environment = {key: value for key, value in os.environ.items()
                               if key not in {"N4M_LIBRARY_PATH", "LD_PRELOAD", "LD_LIBRARY_PATH"}}
                response = subprocess.run(
                    [args.rust_executable, archive, args.native_library, args.revision],
                    capture_output=True,
                    check=False,
                    timeout=600,
                    env=environment | {"TMPDIR": directory},
                )
            raw_path = args.output / "raw" / method / f"{indexed['id']}.json"
            raw_path.parent.mkdir(parents=True, exist_ok=True)
            raw_path.write_bytes(response.stdout)
            if response.returncode:
                raise RuntimeError(
                    f"{method}/{indexed['id']}: {response.stderr.decode()}"
                )
            case = rust_case(
                source, json.loads(response.stdout), indexed, args, library_sha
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
    kinds = sorted({check["comparison_kind"] for check in checks})
    result = {
        "schema_version": 1,
        "profile": "matched-spectral-transform-rust-core-v1",
        "revision": args.revision,
        "source_evidence": str(args.evidence),
        "source_summary_sha256": sha((args.evidence / "summary.json").read_bytes()),
        "native_library": str(args.native_library.resolve()),
        "native_library_sha256": library_sha,
        "rust_executable_sha256": sha(args.rust_executable.read_bytes()),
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


if __name__ == "__main__":
    raise SystemExit(main())
