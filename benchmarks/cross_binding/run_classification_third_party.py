# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Run the independent third-party comparators of the matched classifier cases and seal them as SDK archives.

For every matched classification case of a staged preview (``<case>-matched-routes``) this runs the declared package of
``classification_third_party`` in its own language through the same Python SDK graph as the portable binding and the
live reference: the dataset, class order, stratified folds, refit rows and declared observation field are those of the
sealed portable archive, read byte for byte. The run is sealed as one ``third_party`` n4a (the case
``<scenario>-third-party`` for a declared composition, ``<scenario>-third-party-<slug>`` for an independent equivalence
chain, run ``python-third-party-<slug>``), and the comparisons are recorded with the shared per-field check, each at the
case's declared tolerance: the portable Methods pipeline, the live reference and, for an equivalence chain, the n4m C++
pipeline run sealed beside the routes (the canonical reference that the CLI C++ control shares). An equivalence chain is
also executed directly, outside the SDK graph, and its outputs must equal the SDK outputs byte for byte; the digest of
that direct run is recorded. Nothing is tuned after a measurement, and a result outside the tolerance is recorded as
measured.

``--replay`` re-runs sealed archives from their own recipe and dataset and reports whether the outputs are reproduced.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from benchmarks.cross_binding.classification_third_party import (
    PROFILES,
    PROFILES_BY_RUN,
    Profile,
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

PORTABLE_RUN = "python-dev-release"
REFERENCE_RUN = "python-reference"
CPP_RUN = "n4m-cpp-pipeline"
SCOPE = "full calibration refit and ordered held-out classification"


def _members(path: Path) -> dict:
    """Return the JSON members of a sealed archive after checking them against its manifest digests."""
    with ZipFile(path) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        digests = {item["path"]: item["sha256"] for item in manifest["members"]}
        found = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "dataset_bytes": archive.read("dataset.json")}
        for member, digest in digests.items():
            if hashlib.sha256(archive.read(member)).hexdigest() != digest:
                raise ValueError(f"{path}: member {member} differs from its manifest digest")
        for name in ("dataset", "recipe", "run", "result"):
            found[name] = json.loads(archive.read(f"{name}.json"))
        found["dataset_sha256"] = digests["dataset.json"]
    return found


def _git(*arguments) -> str:
    return subprocess.run(["git", "-C", str(Path(__file__).resolve().parent), *arguments],
                          capture_output=True, text=True, check=True).stdout.strip()


def declared_tolerance(case: dict) -> float:
    """Use the declared tolerance for per-class fields and compare labels exactly."""
    return max((row["atol"] for row in case["classOutputs"] if "atol" in row), default=0.0)


def cpp_archive(root: Path, method: str, case: dict) -> Path:
    """Locate the staged C++ operand inside its own case directory."""
    folder = root / method / case["id"]
    if operand := case.get("cppReference") or case.get("cppNative"):
        path = root / operand["archive"]
    else:
        path = folder / "native-cpp" / "cpp-sdk-reference.n4a"
    if not path.resolve().is_relative_to(folder.resolve()) or path.suffix != ".n4a":
        raise ValueError(f"{method}/{case['id']}: invalid C++ operand path")
    return path


def case_operands(preview: Path, method: str, case: dict) -> tuple[Path, Path, Path, float]:
    """Locate the staged operands and use the case's declared field tolerance."""
    directory = preview / method / case["id"]
    if relative := case.get("matchedReceipt"):
        receipt = json.loads((preview / relative).read_bytes())
        if PORTABLE_RUN not in {run["id"] for run in receipt["case"]["runs"]}:
            raise ValueError(f"{case['id']}: the matched receipt has no {PORTABLE_RUN} run")
        reference_run, = (run for host in receipt["hosts"] for run in host["runs"] if run["role"] == "reference")
        comparison, = (row for row in receipt["case"]["comparisons"]
                       if row["comparison_kind"] == "pipeline_vs_reference")
        return (directory / f"{PORTABLE_RUN}.n4a", directory / f"{reference_run['id']}.n4a",
                cpp_archive(preview, method, case), comparison["tolerance"])
    return preview / case["native"], preview / case["reference"], cpp_archive(preview, method, case), declared_tolerance(case)


def run_case(profile: Profile, case: dict, preview: Path, core_sdk: Path, node: str) -> dict:
    """Run and seal one third-party profile against the staged reference."""
    identifier = case["id"]
    scenario = case.get("archiveScenario", identifier.removesuffix("-matched-routes"))
    portable_path, reference_path, cpp_path, tolerance = case_operands(preview, profile.method, case)
    portable = _members(portable_path)
    read_archive(portable_path, core_sdk, node)  # Core verifies the container before its members are trusted
    reference = _members(reference_path)
    read_archive(reference_path, core_sdk, node)
    if portable["dataset_sha256"] != reference["dataset_sha256"]:
        raise ValueError(f"{identifier}: the reference archive holds another dataset")
    recipe = third_party_recipe(portable["recipe"], profile)
    step = recipe["pipeline"][1]
    declared = step["observation"]
    inputs = portable["dataset"]
    ids = inputs["evaluate"]["sample_ids"]
    recorder = Recorder(profile, np.array(inputs["fit"]["x"]), np.array(inputs["evaluate"]["x"]))
    blocks, engine_receipt, elapsed = sdk_classify(scenario, inputs, recipe, third_party=recorder)
    names = [block["name"] for block in blocks]
    expected = ["prediction_labels"] + ([] if declared == "prediction_labels" else [declared])
    if names != expected:
        raise ValueError(f"{identifier}: the third-party run returned {names}, expected {expected}")
    adapter = recorder.final()
    adapter_receipt = adapter.receipt if adapter is not None else None
    identity = identity_of(profile, adapter_receipt)
    observation = observation_of(profile, adapter_receipt)
    runtime = {
        "python": python_identity()["Python"], "numpy": python_identity()["numpy"],
        "sdk": "nirs4all", "sdk_version": _sdk_attr("__version__"), "engine": recipe["engine"],
        "entrypoint": "nirs4all.run", **_sdk_provenance(), "engine_receipt": engine_receipt,
        "elapsed_ms": elapsed, "timing_scope": "Full Python SDK stratified CV, refit and classification output capture",
        "reference_versions": identity, "third_party_observation": observation,
        "dataset_sha256": portable["dataset_sha256"],
        "qualification_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "qualification_git_commit": _git("rev-parse", "HEAD"),
        "qualification_source_dirty": bool(_git("status", "--porcelain")),
    }
    if hashlib.sha256((json.dumps(inputs, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode()
                      ).hexdigest() != portable["dataset_sha256"]:
        raise ValueError(f"{identifier}: the archived dataset does not reserialize to its own bytes")
    portable_result, reference_result = portable["result"], reference["result"]
    checks = [
        {**classification_check(portable_result, {"outputs": blocks}, tolerance, PORTABLE_RUN, profile.run_id),
         "comparison_kind": "third_party_vs_pipeline", "dataset_sha256": portable["dataset_sha256"],
         "comparison_scope": SCOPE, "left_archive_sha256": portable["sha256"]},
        {**classification_check(reference_result, {"outputs": blocks}, tolerance, REFERENCE_RUN, profile.run_id),
         "comparison_kind": "third_party_vs_reference", "dataset_sha256": portable["dataset_sha256"],
         "comparison_scope": SCOPE, "reference_archive_sha256": reference["sha256"]},
    ]
    if profile.equivalent:
        if not cpp_path.is_file():
            raise ValueError(f"{identifier}: the equivalence profile requires the C++ pipeline archive")
        cpp = _members(cpp_path)
        read_archive(cpp_path, core_sdk, node)
        if cpp["dataset_sha256"] != portable["dataset_sha256"]:
            raise ValueError(f"{identifier}: the C++ pipeline run holds another dataset")
        checks.append({
            **classification_check(cpp["result"], {"outputs": blocks}, tolerance, CPP_RUN, profile.run_id),
            "comparison_kind": "third_party_vs_cpp_reference", "dataset_sha256": portable["dataset_sha256"],
            "comparison_scope": SCOPE, "cpp_reference_archive_sha256": cpp["sha256"]})
    if profile.stages:
        # A direct run of the same chain on the archived rows, outside the SDK graph, must give the same bytes.
        direct = direct_blocks(profile, inputs, step["params"], declared)
        if direct != blocks:
            raise ValueError(f"{identifier}: the direct {profile.run_id} run differs from its SDK run")
        runtime["direct_outputs_sha256"] = outputs_sha256(direct)
    return {
        "id": profile.case_id(scenario), "inputs": inputs, "comparisons": checks,
        "runs": [{"id": profile.run_id, "mode": "in-n4a", "role": "third_party", "recipe": recipe,
                  "outputs": blocks, "runtime": runtime}],
        "_ids": ids,
    }


def _sdk_attr(name: str):
    import nirs4all

    return getattr(nirs4all, name)


def _sdk_provenance() -> dict:
    import nirs4all

    package = Path(nirs4all.__file__).resolve().parent
    top = subprocess.run(["git", "-C", str(package), "rev-parse", "--show-prefix"], capture_output=True, text=True,
                         check=False)
    if top.returncode != 0 or top.stdout.strip() != "nirs4all/":
        return {}
    return {
        "sdk_git_commit": subprocess.check_output(["git", "-C", str(package), "rev-parse", "HEAD"], text=True).strip(),
        "sdk_source_dirty": bool(subprocess.check_output(
            ["git", "-C", str(package), "status", "--porcelain", "--untracked-files=no", "--", "."], text=True)),
    }


def staged_cases(preview: Path, method: str) -> list[dict]:
    """Read the classifier scopes already staged for this method."""
    catalog = json.loads((preview / "index.json").read_bytes())
    cases = [case for case in catalog[method]["cases"] if case.get("kind") == "classification"]
    if not cases:
        raise ValueError(f"{method}: the preview has no staged classifier scopes")
    return cases


def replay(archives: list[Path], core_sdk: Path, node: str, factories: dict) -> list[dict]:
    """Re-run sealed third-party archives from their own recipe and dataset."""
    report = []
    for path in archives:
        archived = read_archive(path, core_sdk, node)
        recipe, run = archived["recipe"], archived["run"]
        scenario = run["scenario"].rsplit("-third-party", 1)[0]
        (profile,) = (item for item in PROFILES[run["method"]] if item.call == recipe["pipeline"][1]["operator"]
                      and (run["role"] == "reference" or item.case_id(scenario) == run["scenario"]))
        inputs = archived["dataset"]
        recorder = Recorder(profile, np.array(inputs["fit"]["x"]), np.array(inputs["evaluate"]["x"]))
        fresh, _, _ = sdk_classify(scenario, inputs, recipe, third_party=recorder)
        adapter = recorder.final()
        if identity_of(profile, adapter.receipt if adapter is not None else None) != run["runtime"]["reference_versions"]:
            raise ValueError(f"{path}: the installed third-party versions differ from the archive")
        if run["runtime"].get("derived_outputs"):
            fresh = match_output_fields(fresh, [block["name"] for block in archived["result"]["outputs"]])
        report.append({"archive": str(path), "exact_replay": fresh == archived["result"]["outputs"]})
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core-sdk", required=True, type=Path)
    parser.add_argument("--node", default="node")
    parser.add_argument("--preview", type=Path, help="staged preview that holds the matched classification cases")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--method", choices=sorted(PROFILES), action="append")
    parser.add_argument("--profile", choices=sorted({run_id for _, run_id in PROFILES_BY_RUN}), action="append",
                        help="run id of a profile to run; by default every independent equivalence chain")
    parser.add_argument("--replay", type=Path, action="append")
    args = parser.parse_args()
    if args.replay:
        report = replay(args.replay, args.core_sdk, args.node, {})
        print(json.dumps(report, indent=2))
        return int(not all(item["exact_replay"] for item in report))
    if args.preview is None or args.out is None:
        parser.error("--preview and --out are required")
    if args.out.exists():
        parser.error(f"refusing to overwrite {args.out}")
    methods = args.method or sorted(PROFILES)
    args.out.mkdir(parents=True)
    summary = []
    for method in methods:
        profiles = [profile for profile in PROFILES[method]
                    if (profile.run_id in args.profile if args.profile else profile.equivalent)]
        for profile in profiles:
            cases = [run_case(profile, case, args.preview, args.core_sdk, args.node)
                     for case in staged_cases(args.preview, method)]
            for case in cases:
                case.pop("_ids")
            (args.out / method).mkdir(parents=True, exist_ok=True)
            collect({"method_id": method, "cases": cases}, "test", args.out / method / profile.slug, args.core_sdk,
                    args.node)
            for case in cases:
                summary.append({"method": method, "case": case["id"], "run": case["runs"][0]["id"],
                                "comparisons": [{key: row[key] for key in ("comparison_kind", "status", "fields")}
                                                for row in case["comparisons"]]})
    write_json(args.out / "summary.json", summary)
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
