# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Verify a matched classifier sweep and its Rust and WASM host results.

Every sealed archive is reopened through Core. The verifier checks that each
route used the case's dataset, frozen revision and build library, received the
recorded binary64 inputs, and returned the held-out sample IDs in order with
the archived class order and the expected fields. It also requires every
recorded comparison, Rust collection and exact WASM replay to pass, and
summarizes the largest per-field differences by comparison kind.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from benchmarks.cross_binding.pipeline_qualification import read_archive
from benchmarks.cross_binding.run_sdk_prediction_variants import sha

BUILDS = ("dev-release", "blas-on", "omp-on", "blas-omp")
PORTABLE = BUILDS[0]


def verify(sweep: Path, hosts: Path, libraries: Path, revision: str, core: Path, node: str) -> dict:
    problems: list[str] = []
    counts: Counter = Counter()
    worst: dict = defaultdict(float)
    library_sha = {b: sha(libraries / b / "cpp/src/libn4m.so") for b in BUILDS}

    def expect(condition: bool, message: str) -> None:
        if not condition:
            problems.append(message)

    for case_dir in sorted(path for path in sweep.iterdir() if path.is_dir()):
        name = case_dir.name
        routes = json.loads((case_dir / "routes.json").read_bytes())
        dataset = json.loads((case_dir / "dataset.json").read_bytes())
        ids = dataset["evaluate"]["sample_ids"]
        declared = routes["declared_field"]
        reference_fields = ["prediction_labels"] + (
            [] if declared == "prediction_labels" else [declared]
        )

        def check_archive(
            path: Path, fields: list[str], build: str | None, routes=routes, ids=ids
        ) -> dict:
            evidence = read_archive(path, core, node)
            runtime = evidence["run"]["runtime"]
            outputs = evidence["result"]["outputs"]
            expect(evidence["datasetSha256"] == routes["dataset_sha256"], f"{path}: dataset")
            expect([o["name"] for o in outputs] == fields, f"{path}: fields")
            expect(
                all(o["sample_ids"] == ids and o["classes"] == routes["class_order"]
                    for o in outputs),
                f"{path}: held-out order or class order",
            )
            if build is not None:
                expect(
                    runtime.get("library_revision", runtime.get("methods_revision")) == revision,
                    f"{path}: revision",
                )
                if "methods_revision" not in runtime:
                    expect(runtime["native_library_sha256"] == library_sha[build], f"{path}: library")
                expect(
                    runtime["effective_input_raw_f64le_sha256"]
                    == routes["effective_input_raw_f64le_sha256"],
                    f"{path}: effective inputs",
                )
            counts["archives"] += 1
            return evidence

        index = json.loads((case_dir / "evidence/comparison-index.json").read_bytes())
        (case,) = index["cases"]
        for run in case["runs"]:
            build = run["runtime"].get("build_profile", "dev-release")
            check_archive(case_dir / "evidence" / run["archive"], routes["binding_fields"], build)
        expect(
            {run["id"] for run in case["runs"]}
            == {f"python-{b}" for b in routes["builds"]} | {"wasm-core-sdk"},
            f"{name}: route set",
        )
        (reference_case,) = json.loads(
            (case_dir / "reference-evidence/comparison-index.json").read_bytes()
        )["cases"]
        (reference,) = reference_case["runs"]
        check_archive(case_dir / "reference-evidence" / reference["archive"], reference_fields, None)
        expect(
            set(routes["excluded_routes"]) == {"standalone_cpp"}, f"{name}: excluded routes"
        )
        for check in case["comparisons"]:
            kind = check["comparison_kind"]
            counts[kind] += 1
            expect(check["status"] == "pass", f"{name}: {kind} {check['left']} failed")
            for field in check["fields"]:
                key = f"{kind}/{field['field']}"
                worst[key] = max(
                    worst[key],
                    field.get("maximum_absolute_difference", field.get("different_labels")),
                )
        for build in routes["builds"]:
            rust = hosts / "rust" / name / build
            expect((rust / "exit").read_text().strip() == "0", f"{name}/{build}: Rust exit")
            result = json.loads((rust / "check.json").read_bytes())
            expect(result["status"] == "pass", f"{name}/{build}: Rust comparison")
            for field in result["fields"]:
                key = f"rust_vs_python_build/{field['field']}"
                worst[key] = max(
                    worst[key],
                    field.get("maximum_absolute_difference", field.get("different_labels")),
                )
            (sealed,) = (rust / "sealed").glob("*/*.n4a")
            check_archive(sealed, routes["binding_fields"], build)
            counts["rust"] += 1
        # The linked image is fixed when the host is built, so its result is the portable build's.
        linked = hosts / "rust-linked" / name
        if linked.is_dir():
            expect((linked / "exit").read_text().strip() == "0", f"{name}: Rust linked exit")
            result = json.loads((linked / "check.json").read_bytes())
            expect(result["status"] == "pass", f"{name}: Rust linked comparison")
            for field in result["fields"]:
                key = f"rust_linked_vs_python_build/{field['field']}"
                worst[key] = max(
                    worst[key],
                    field.get("maximum_absolute_difference", field.get("different_labels")),
                )
            (sealed,) = (linked / "sealed").glob("*/*.n4a")
            runtime = check_archive(sealed, routes["binding_fields"], PORTABLE)["run"]["runtime"]
            expect(runtime["methods_binding_linkage"] == "linked", f"{sealed}: linkage")
            counts["rust_linked"] += 1
        replay = json.loads((hosts / "wasm-replay" / name / "replay.json").read_bytes())
        expect(
            [c["passed"] and c["maxAbsoluteDifference"] == 0 and c["differentLabels"] == 0
             for c in replay["comparisons"]] == [True],
            f"{name}: WASM replay",
        )
        counts["wasm_replay"] += 1
        counts["cases"] += 1
    return {"problems": problems, "counts": dict(counts), "worst": dict(worst)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweep", type=Path, required=True)
    parser.add_argument("--hosts", type=Path, required=True)
    parser.add_argument("--builds", type=Path, required=True, help="Root of the build profiles")
    parser.add_argument("--revision", required=True)
    parser.add_argument("--core-sdk", type=Path, required=True)
    parser.add_argument("--node", default="node")
    args = parser.parse_args()
    report = verify(args.sweep, args.hosts, args.builds, args.revision, args.core_sdk, args.node)
    print(json.dumps(report, indent=2))
    return int(bool(report["problems"]))


if __name__ == "__main__":
    raise SystemExit(main())
