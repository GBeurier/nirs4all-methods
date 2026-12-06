# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Seal an independent stock-package chain as the reference run of staged PLS-logistic classifier cases.

The chain is the one ``classification_third_party`` proves equivalent on the matched scopes: stock R
``pls::simpls.fit`` scores followed by stock R ``mgcv::gam(family=multinom)`` with the baseline-class ridge on the slopes
and free intercepts. For every staged classification case of the method (earlier and matched scopes alike) this runs
the chain through the same Python SDK graph as the portable binding (the dataset, class order, stratified folds, refit
rows and declared observation field are those of the sealed portable archive, read byte for byte) and seals it as one
n4a whose run role is ``reference`` and whose scenario is the scenario of the portable run, so the C++ pipeline run can
be compared with it on the same terms as with any external reference.

The chain is also executed directly, outside the SDK graph, and its outputs must equal the SDK outputs byte for byte;
the digest of that direct run is recorded. The comparisons recorded in the receipt are the chain with the portable
pipeline, with the previous live reference and with the n4m C++ pipeline run sealed beside the routes, each at the
declared tolerance of the case. Nothing is tuned after a measurement; a result outside the tolerance is recorded as
measured. The earlier archives of the case stay where they are and are read only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from benchmarks.cross_binding.classification_third_party import (
    LOGISTIC,
    MGCV_LOGISTIC,
    PROFILES_BY_RUN,
    Recorder,
    direct_blocks,
    identity_of,
    match_output_fields,
    observation_of,
    outputs_sha256,
    python_identity,
    third_party_recipe,
)
from benchmarks.cross_binding.pipeline_qualification import (
    classification_check,
    collect,
    read_archive,
    write_json,
)
from benchmarks.cross_binding.run_classification_qualification import sdk_classify
from benchmarks.cross_binding.run_classification_third_party import (
    SCOPE,
    _git,
    _members,
    _sdk_attr,
    _sdk_provenance,
)

RUN_ID = "r-reference"
PROFILE = PROFILES_BY_RUN[(LOGISTIC, f"python-third-party-{MGCV_LOGISTIC}")]


def shared_fields(result: dict, other: dict) -> dict:
    """The output blocks of ``result`` whose field the ``other`` result also carries (all of them, in their own order)."""
    names = {block["name"] for block in other["outputs"]}
    return {"outputs": [block for block in result["outputs"] if block["name"] in names]}


def declared_tolerance(case: dict) -> float:
    """The campaign tolerance of the declared per-class field of a staged case; labels are always exact."""
    return max((field["atol"] for field in case["classOutputs"] if "atol" in field), default=0.0)


def cpp_archive(root: Path, method: str, case: dict) -> Path:
    """The C++ operand for the independent-chain measurement, confined to its case directory."""
    folder = root / method / case["id"]
    if operand := case.get("cppReference") or case.get("cppNative"):
        path = root / operand["archive"]
    else:
        path = folder / "native-cpp" / "cpp-sdk-reference.n4a"
    if not path.resolve().is_relative_to(folder.resolve()) or path.suffix != ".n4a":
        raise ValueError(f"{method}/{case['id']}: invalid C++ operand path")
    return path


def run_case(root: Path, method: str, case: dict, core_sdk: Path, node: str) -> dict:
    """Run, compare and describe the reference-chain run of one staged classification case."""
    label = f"{method}/{case['id']}"
    primary_path = root / case["native"]
    primary = _members(primary_path)
    read_archive(primary_path, core_sdk, node)  # Core verifies the container before its members are trusted
    previous = _members(root / case["reference"])
    cpp_path = cpp_archive(root, method, case)
    cpp = _members(cpp_path)
    read_archive(cpp_path, core_sdk, node)
    if cpp["dataset_sha256"] != primary["dataset_sha256"] or previous["dataset_sha256"] != primary["dataset_sha256"]:
        raise ValueError(f"{label}: the archives of the case do not share one dataset")
    scenario = primary["run"]["scenario"]
    inputs = primary["dataset"]
    if hashlib.sha256((json.dumps(inputs, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode()
                      ).hexdigest() != primary["dataset_sha256"]:
        raise ValueError(f"{label}: the archived dataset does not reserialize to its own bytes")
    recipe = third_party_recipe(primary["recipe"], PROFILE)
    step = recipe["pipeline"][1]
    declared = step["observation"]
    tolerance = declared_tolerance(case)
    recorder = Recorder(PROFILE, np.array(inputs["fit"]["x"]), np.array(inputs["evaluate"]["x"]))
    blocks, engine_receipt, elapsed = sdk_classify(scenario, inputs, recipe, third_party=recorder)
    expected = ["prediction_labels"] + ([] if declared == "prediction_labels" else [declared])
    if [block["name"] for block in blocks] != expected:
        raise ValueError(f"{label}: the chain returned {[block['name'] for block in blocks]}, expected {expected}")
    adapter = recorder.final()
    # A direct run of the same chain on the archived rows, outside the SDK graph, must give the same bytes.
    direct = direct_blocks(PROFILE, inputs, step["params"], declared)
    if direct != blocks:
        raise ValueError(f"{label}: the direct {PROFILE.run_id} run differs from its SDK run")
    # The archive exposes the fields of the portable archive it is compared with (class probabilities of the matched
    # cases are the inverse link of the chain's own scores); the digest of the direct run covers the chain's own outputs.
    blocks = match_output_fields(blocks, [output["name"] for output in primary["result"]["outputs"]])
    identity = identity_of(PROFILE, adapter.receipt)
    runtime = {
        "python": python_identity()["Python"], "numpy": python_identity()["numpy"],
        "sdk": "nirs4all", "sdk_version": _sdk_attr("__version__"), "engine": recipe["engine"],
        "entrypoint": "nirs4all.run", **_sdk_provenance(), "engine_receipt": engine_receipt,
        "elapsed_ms": elapsed, "timing_scope": "Full Python SDK stratified CV, refit and classification output capture",
        "reference_versions": identity, "third_party_observation": observation_of(PROFILE, adapter.receipt),
        "dataset_sha256": primary["dataset_sha256"], "direct_outputs_sha256": outputs_sha256(direct),
        "derived_outputs": [block["name"] for block in blocks[len(direct):]],
        "qualification_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "qualification_git_commit": _git("rev-parse", "HEAD"),
        "qualification_source_dirty": bool(_git("status", "--porcelain")),
    }
    tested = {"outputs": blocks}

    def check(kind: str, other: dict, name: str, other_key: str) -> dict:
        # The previous reference of a matched case archived no probabilities: it is compared on the fields it has.
        return {**classification_check(other["result"], shared_fields(tested, other["result"]), tolerance, name, RUN_ID),
                "comparison_kind": kind,
                "dataset_sha256": primary["dataset_sha256"], "comparison_scope": SCOPE,
                other_key: other["sha256"]}

    comparisons = [
        check("reference_chain_vs_pipeline", primary, "python-binding", "left_archive_sha256"),
        check("reference_chain_vs_previous_reference", previous, "python-reference", "reference_archive_sha256"),
        check("reference_chain_vs_cpp_reference", cpp, "n4m-cpp-pipeline", "cpp_reference_archive_sha256"),
    ]
    return {"id": scenario, "inputs": inputs, "comparisons": comparisons,
            "runs": [{"id": RUN_ID, "mode": "in-n4a", "role": "reference", "recipe": recipe,
                      "outputs": blocks, "runtime": runtime}]}


def staged_cases(preview: Path, method: str) -> list[dict]:
    """The staged classification cases of a method that carry a sealed C++ pipeline reference."""
    catalog = json.loads((preview / "index.json").read_bytes())
    return [case for case in catalog[method]["cases"]
            if case.get("kind") == "classification" and cpp_archive(preview, method, case).is_file()]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core-sdk", required=True, type=Path)
    parser.add_argument("--node", default="node")
    parser.add_argument("--preview", required=True, type=Path, help="staged preview that holds the classification cases")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--case", action="append", help="staged case id (default: every case of the method)")
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"refusing to overwrite {args.out}")
    root = args.preview.resolve(strict=True)
    cases = [case for case in staged_cases(root, LOGISTIC) if not args.case or case["id"] in args.case]
    if not cases:
        parser.error("no staged PLS-logistic classification case")
    sealed = [run_case(root, LOGISTIC, case, args.core_sdk, args.node) for case in cases]
    args.out.mkdir(parents=True)
    collect({"method_id": LOGISTIC, "cases": sealed}, "test", args.out / LOGISTIC, args.core_sdk, args.node)
    summary = [{"case": case["id"], "run": RUN_ID,
                "direct_outputs_sha256": case["runs"][0]["runtime"]["direct_outputs_sha256"],
                "comparisons": [{key: row[key] for key in ("comparison_kind", "status", "fields")}
                                for row in case["comparisons"]]} for case in sealed]
    write_json(args.out / "summary.json", summary)
    print(json.dumps(summary, indent=1))
    return int(any(row["status"] != "pass" for case in sealed for row in case["comparisons"]))


if __name__ == "__main__":
    sys.exit(main())
