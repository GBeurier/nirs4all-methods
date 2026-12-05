# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Pair sealed SDK Mixup/LocalMixup archives with the n4m C++ role runner in the same SDK recipe.

For each sealed ``python-binding`` archive of the supported SDK ``sample_augmentation`` mixture
step, this runner (1) checks the archive against the two-parent contract and reruns its recipe,
which must reproduce it exactly, (2) runs the same recipe with the standalone C ABI role runner as
the augmenter inside the unchanged SDK controller (``cpp-sdk-reference``, sealed in-n4a), and
(3) records two controls outside the SDK: the role runner called directly and the independent
two-parent equation. Only the C++ SDK run is sealed; the binding archives are never rewritten.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from importlib.metadata import version
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from n4m import roles

from benchmarks.cross_binding.cpp_pipeline_reference_evidence import (
    PYTHON_SDK_IDENTITY,
    native_comparison,
)
from benchmarks.cross_binding.cpp_pipeline_spectral import run_spectral_pipeline
from benchmarks.cross_binding.pipeline_qualification import (
    MIXTURE_VALUE_TOLERANCE,
    collect,
    read_archives,
    validate_mixed_calibration,
    write_json,
)
from benchmarks.cross_binding.qualify_spectral_variants import identify_build
from benchmarks.cross_binding.run_mixup_qualification import independent_mix
from benchmarks.cross_binding.run_transform_qualification import runtime_versions
from benchmarks.cross_binding.sdk_mixture_route import (
    lineage_output,
    sdk_mixture,
    standalone_mixture,
)


def mixture_edge(runs: dict, left: str, right: str, kind: str, atol: float, *, binary32_right: bool = False) -> dict:
    """Compare two mixtures row by row: identities and lineage exactly, values, weights and targets within ``atol``."""
    (a,), (b,) = runs[left]["outputs"], runs[right]["outputs"]
    for key in ("name", "axis", "axis_unit", "sample_ids", "shape", "partition", "parent_ids"):
        if a[key] != b[key]:
            raise ValueError(f"{left} vs {right}: different {key}")
    sdk_rows = all("sdk_sample_ids" in output for output in (a, b))
    if sdk_rows and any(a[key] != b[key] for key in ("sdk_sample_ids", "sdk_parent_sample_ids")):
        raise ValueError(f"{left} vs {right}: different SDK row identities")
    expected = np.asarray(b["values"], dtype=np.float64)
    if binary32_right:
        expected = expected.astype(np.float32).astype(np.float64)
    errors = {
        "max_abs_error": float(np.max(np.abs(np.asarray(a["values"], dtype=np.float64) - expected))),
        "max_target_error": float(np.max(np.abs(np.asarray(a["y"]) - np.asarray(b["y"])))),
        "max_weight_error": float(np.max(np.abs(np.asarray(a["parent_weights"]) - np.asarray(b["parent_weights"])))),
    }
    return {"left": left, "right": right, "comparison_kind": kind, "atol": atol, "rtol": 0.0,
            "right_rounded_to_binary32": binary32_right, **errors, "sdk_row_identities_equal": sdk_rows,
            "status": "pass" if all(value <= atol for value in errors.values()) else "fail"}


def _lineage_facts(output: dict, inputs: dict, method: str) -> dict:
    """Parent order, self-parent rows and held-out segregation of one archived SDK mixture."""
    fit_ids, held_out = inputs["fit"]["sample_ids"], set(inputs["evaluate"]["sample_ids"])
    parents = output["parent_ids"]
    self_rows = [i for i, (primary, partner) in enumerate(parents) if primary == partner]
    return {
        "primary_parents_in_fit_order": [pair[0] for pair in parents] == fit_ids,
        "parents_outside_held_out": not any(parent in held_out for pair in parents for parent in pair),
        "generated_ids_outside_inputs": not (set(output["sample_ids"]) & (set(fit_ids) | held_out)),
        "self_parent_rows": self_rows,
        "self_parents_expected": not self_rows or method == "augmentation.mixup.mixup",
        "second_parents_permutation": sorted(pair[1] for pair in parents) == sorted(fit_ids),
    }


def compose_recorded(out: Path, sources: dict) -> None:
    """Write the stager root: the unchanged binding archives beside the sealed C++ runs, one receipt per method."""
    for method, cases in sources.items():
        sealed = json.loads((out / "cpp" / method / "comparison-index.json").read_bytes())
        target = out / "recorded" / method
        index = []
        for case in sealed["cases"]:
            path, binding_run = cases[case["id"]]
            directory = target / case["id"]
            directory.mkdir(parents=True)
            for source in (path, path.with_suffix(".receipt.json"),
                           *(out / "cpp" / method / case["id"]).iterdir()):
                shutil.copyfile(source, directory / source.name)
                if (directory / source.name).read_bytes() != source.read_bytes():
                    raise ValueError(f"{source}: the staged copy differs")
            index.append({**case, "runs": [binding_run, *case["runs"]]})
        write_json(target / "comparison-index.json", {"method_id": method, "cases": index})


def qualify(args) -> int:
    """Pair each sealed SDK mixture with C++ in its recipe, standalone C++ and the independent equation."""
    build = identify_build(args.build_root, "native_c_abi", "dev-release", args.revision)
    metadata = build["metadata"]
    runner = {"executable": str(args.cpp_role_runner), "library": str(build["library_path"]),
              "revision": args.revision, "version": metadata["library_version"]}
    build["role_runner"] = runner
    build["role_runner_sha256"] = hashlib.sha256(args.cpp_role_runner.read_bytes()).hexdigest()
    sdk_runtime = runtime_versions(build["library_path"])[1]
    args.out.mkdir(parents=False)
    report, sealed, bindings, sources = [], {}, {}, {}
    for root in args.binding_root:
        for index_path in sorted(root.glob("*/comparison-index.json")):
            index = json.loads(index_path.read_bytes())
            method = index["method_id"]
            for case in index["cases"]:
                path = index_path.parent / case["id"] / "python-binding.n4a"
                (record,) = read_archives([path], args.core_sdk, args.node)
                # The member bytes Core verified, parsed as written, so the C++ archive holds the same dataset.
                with ZipFile(path) as bundle:
                    inputs = json.loads(bundle.read("dataset.json"))
                run, recipe = record["run"], record["recipe"]
                (output,) = record["result"]["outputs"]
                source = run["runtime"]
                if ((run["method"], run["scenario"], run["role"], run["mode"]) != (method, case["id"], "binding", "in-n4a")
                        or any(source.get(key) != sdk_runtime.get(key) for key in PYTHON_SDK_IDENTITY)
                        or source.get("sdk_source_dirty") is not False
                        or source["native_library_sha256"] != metadata["library_sha256"]
                        or source["library_revision"] != args.revision
                        or recipe["pipeline"][1]["operator"] != f"n4m.roles.{roles.method_class(method).__name__}"):
                    raise ValueError(f"{method}/{case['id']}: the archive is not this SDK, library and binding route")
                validate_mixed_calibration(output, inputs, method_id=method)
                # Fresh-process-equivalent rerun of the binding route of this module on the archived recipe.
                rerun, receipt, _, _ = sdk_mixture(case["id"], inputs, recipe)
                keys = ("sample_ids", "axis", "axis_unit", "values", "parent_ids", "parent_weights", "y",
                        "sdk_sample_ids", "sdk_parent_sample_ids")
                rerun_exact = {key: rerun[key] == output[key] for key in keys}
                if not all(rerun_exact.values()) or receipt != source["route"]:
                    raise ValueError(f"{method}/{case['id']}: this route does not reproduce the sealed archive {rerun_exact}")
                cpp = run_spectral_pipeline(method, record, inputs, build, sdk_runtime, as_reference=True)
                params = recipe["pipeline"][1]["params"]
                standalone = standalone_mixture(case["id"], inputs, method, params, runner)
                fit = inputs["fit"]
                x64 = np.asarray(fit["x"], dtype=np.float32).astype(np.float64)
                y64 = np.asarray(fit["y"], dtype=np.float32).astype(np.float64)[:, None]
                mixed, targets, partners, weights = independent_mix(x64, y64, params)
                control = lineage_output(case["id"], inputs, mixed, targets, partners, weights, "Recorded calibration axis")
                standalone_run = {
                    "id": "cpp-standalone", "mode": "out-n4a", "role": "control", "outputs": [standalone],
                    "recipe": {"language": "C++", "engine": "standalone", "compute_dtype": "float64",
                               "pipeline": [{"id": "augmenter", "operator": "n4m_standalone_role_runner.procedure",
                                             "method": method, "params": {**params, "return_lineage": True}}]},
                    "runtime": {"implementation_language": "C++", "engine": "standalone", "build_profile": "dev-release",
                                "library_revision": metadata["library_revision"],
                                "library_version": metadata["library_version"],
                                "native_library_sha256": metadata["library_sha256"],
                                "native_probe_sha256": build["role_runner_sha256"],
                                "symbol": "n4m_method_procedure (public C ABI)"},
                }
                control_run = {
                    "id": "independent-equation", "mode": "out-n4a", "role": "control", "outputs": [control],
                    "recipe": {"language": "Python", "engine": "direct", "compute_dtype": "float64",
                               "pipeline": [{"id": "augmenter", "operator": "independent_mix", "method": method,
                                             "params": params}]},
                    "runtime": {"python": sdk_runtime["python"], "numpy": sdk_runtime["numpy"],
                                **({"scipy": version("scipy")} if "k_neighbors" in params else {}),
                                "reference": "benchmarks.cross_binding.run_mixup_qualification.independent_mix",
                                "basis": "NumPy PCG64 permutation, choice and beta draws; SciPy squared-Euclidean "
                                         "neighbours; Zhang et al. convex mixing"},
                }
                runs = {"python-binding": {"outputs": [output]}, "cpp-sdk-reference": cpp,
                        "cpp-standalone": standalone_run, "independent-equation": control_run}
                primary = mixture_edge(runs, "python-binding", "cpp-sdk-reference", "pipeline_vs_native_cpp", 0.0)
                primary["basis_note"] = (
                    "Each mixed calibration spectrum, both parent sample IDs, the convex weights and the mixed target "
                    "of the Python SDK step against the same SDK recipe with the n4m C++ role runner as its augmenter.")
                controls = [
                    mixture_edge(runs, "python-binding", "cpp-standalone", "sdk_binding_vs_standalone", 0.0,
                                 binary32_right=True),
                    mixture_edge(runs, "cpp-sdk-reference", "cpp-standalone", "sdk_reference_vs_standalone", 0.0,
                                 binary32_right=True),
                    mixture_edge(runs, "python-binding", "independent-equation", "sdk_binding_vs_live_reference",
                                 MIXTURE_VALUE_TOLERANCE),
                ]
                facts = {role: _lineage_facts(runs[role]["outputs"][0], inputs, method)
                         for role in ("python-binding", "cpp-sdk-reference", "cpp-standalone", "independent-equation")}
                receipt_check, _, _ = native_comparison({"kind": "spectra"}, record["result"], {"outputs": cpp["outputs"]})
                bindings[method, case["id"]] = record
                (binding_run,) = (route for route in case["runs"] if route["id"] == "python-binding")
                sources.setdefault(method, {})[case["id"]] = (path, binding_run)
                sealed.setdefault(method, []).append({
                    "id": case["id"], "inputs": inputs, "runs": [cpp, standalone_run, control_run],
                    "comparisons": [primary, *controls]})
                report.append({
                    "method": method, "scenario": case["id"], "params": params, "binding_archive_sha256": record["sha256"],
                    "dataset_sha256": record["datasetSha256"], "binding_rerun_exact": rerun_exact,
                    "cpp_role_calls": cpp["runtime"]["estimator_calls"], "primary": primary, "controls": controls,
                    "native_comparison": receipt_check, "lineage": facts,
                    "ok": (primary["status"] == "pass" and receipt_check["status"] == "pass"
                           and all(row["status"] == "pass" for row in controls)
                           and all(fact["primary_parents_in_fit_order"] and fact["parents_outside_held_out"]
                                   and fact["generated_ids_outside_inputs"] and fact["self_parents_expected"]
                                   and (fact["second_parents_permutation"] or method != "augmentation.mixup.mixup")
                                   for fact in facts.values())
                           and len({tuple(fact["self_parent_rows"]) for fact in facts.values()}) == 1),
                })
    (args.out / "cpp").mkdir()
    rows = {(row["method"], row["scenario"]): row for row in report}
    for method, cases in sealed.items():
        collect({"method_id": method, "cases": cases}, "augmenter", args.out / "cpp" / method, args.core_sdk, args.node)
        paths = [args.out / "cpp" / method / case["id"] / "cpp-sdk-reference.n4a" for case in cases]
        for case, path, fresh in zip(cases, paths, read_archives(paths, args.core_sdk, args.node), strict=True):
            row = rows[method, case["id"]]
            binding = bindings[method, case["id"]]
            runtime = fresh["run"]["runtime"]
            if (fresh["datasetSha256"] != binding["datasetSha256"] or runtime["source_archive_sha256"] != binding["sha256"]
                    or fresh["recipe"] != case["runs"][0]["recipe"]):
                raise ValueError(f"{method}/{case['id']}: the sealed C++ run holds another dataset, source or recipe")
            # Exact replay of the sealed C++ SDK run from its own archived dataset.
            with ZipFile(path) as bundle:
                archived = json.loads(bundle.read("dataset.json"))
            replay = run_spectral_pipeline(method, binding, archived, build, sdk_runtime, as_reference=True)
            if (replay["outputs"] != fresh["result"]["outputs"] or replay["recipe"] != fresh["recipe"]
                    or replay["runtime"]["estimator_calls"] != runtime["estimator_calls"]):
                raise ValueError(f"{method}/{case['id']}: the sealed C++ SDK run failed exact replay")
            row.update(cpp_archive_sha256=fresh["sha256"], cpp_replay_exact=True)
    compose_recorded(args.out, sources)
    write_json(args.out / "report.json", {"library": metadata, "role_runner_sha256": build["role_runner_sha256"],
                                         "sdk": sdk_runtime, "cases": report})
    for row in report:
        print(row["method"], row["scenario"], "self-parent rows", row["lineage"]["python-binding"]["self_parent_rows"],
              "| C++ in SDK:", row["primary"]["status"], "| controls:", [c["status"] for c in row["controls"]],
              "OK" if row["ok"] else "NOT OK")
    return int(not report or not all(row["ok"] for row in report))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binding-root", type=Path, action="append", required=True,
                        help="directory of <method>/comparison-index.json and sealed python-binding archives")
    for name in ("out", "core-sdk", "build-root", "cpp-role-runner"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--node", default="node")
    args = parser.parse_args()
    args.cpp_role_runner = args.cpp_role_runner.resolve(strict=True)
    return qualify(args)


if __name__ == "__main__":
    raise SystemExit(main())
