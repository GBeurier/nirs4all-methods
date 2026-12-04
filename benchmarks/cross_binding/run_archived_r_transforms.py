# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Reproduce indexed Python SDK spectra through the R SDK role pipeline."""

import argparse
import json
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from benchmarks.cross_binding.matched_route_evidence import edge, verify_host_receipt
from benchmarks.cross_binding.pipeline_qualification import (
    collect,
    read_archives,
    write_json,
)
from benchmarks.cross_binding.run_archived_wasm_transforms import (
    GAPS,
    PAIRED_PROFILE,
    methods_manifest,
    plan,
    role_methods,
    source_cases,
)
from benchmarks.cross_binding.run_matched_transform_hosts import (
    archive_member,
    host_run,
    run_host,
    sha,
    stage,
)
from benchmarks.cross_binding.run_matched_transform_routes import EXACT, digest
from benchmarks.cross_binding.run_r_prediction_qualification import source_sha256


def sources(args):
    audit = json.loads(args.matrix.read_bytes())
    if audit["errors"] or audit["release_sha"] != args.revision:
        raise ValueError("Expected an audited release matrix for the candidate revision")
    index = json.loads((args.preview / "index.json").read_bytes())
    for method, entry in sorted(audit["methods"].items()):
        if args.method and method not in args.method:
            continue
        by_id = {case["id"]: case for case in index[method]["cases"]}
        for scope in entry["scopes"]:
            cell = scope["bindings"]["r"]
            if scope["operation"] != "spectra" or scope["host"] != "Python" or cell["status"] != "missing":
                continue
            case = by_id[scope["id"]]
            if case["native"] != scope["primary"]["path"]:
                raise ValueError(f"{method}/{case['id']}: different source archive from the matrix")
            yield method, case, scope["primary"]["sha256"]


def preview_sources(args, withheld):
    """Select the staged preview's own Python SDK spectra cases, without a release matrix.

    This is the selection of the Rust and Core WASM archived routes: the cases of
    ``source_cases`` whose ``python-binding`` archive holds one ``spectra`` output.
    Each must be listed by ``index.json`` and by its method's comparison index at the
    same path. The expected archive digest is the SHA-256 of the archive bytes, which
    must equal the container digest of the receipt staged beside it; the campaign then
    requires Core to verify the same digest. Indexed cases with another output are
    appended to ``withheld`` with their output names.
    """
    if not re.fullmatch(r"[0-9a-f]{40}", args.revision):
        raise ValueError("A preview selection needs the full 40-hex Methods revision")
    index = json.loads((args.preview / "index.json").read_bytes())
    listed = {(method, case["id"]): archive for method, case, archive in source_cases(
        SimpleNamespace(evidence=args.preview, method=args.method))}
    for method, entry in sorted(index.items()):
        if args.method and method not in args.method:
            continue
        for case in entry["cases"]:
            path = (args.preview / case["native"]).resolve()
            if (case["kind"], case["language"]) != ("spectra", "Python") or not path.is_relative_to(args.preview):
                raise ValueError(f"{method}/{case['id']}: not a Python SDK spectra case of this preview")
            if (archive := listed.pop((method, case["id"]), None)) is None:
                with zipfile.ZipFile(path) as package:
                    outputs = [row["name"] for row in json.loads(package.read("result.json"))["outputs"]]
                withheld.append({"method": method, "case": case["id"], "outputs": outputs,
                                 "reason": "the python-binding archive does not hold one spectra output"})
                continue
            digest = sha(path.read_bytes())
            receipt = json.loads(path.with_suffix(".receipt.json").read_bytes())
            if archive.resolve() != path or receipt["container_sha256"] != digest:
                raise ValueError(f"{method}/{case['id']}: archive differs from the index or its staged receipt")
            yield method, case, digest
    if listed:
        raise ValueError(f"Comparison indexes list cases absent from index.json: {sorted(listed)[:3]}")


def describe(method, case, source, raw, detail):
    data = source["dataset"]
    fit, evaluate = data["fit"], data["evaluate"]
    y = np.asarray(fit.get("y", list(range(len(fit["x"])))), dtype="<f4").astype("<f8")
    if y.ndim == 1:
        y = y[:, None]
    arrays = {"x_train": np.asarray(fit["x"], dtype="<f8"), "y_train": y,
              "x_eval": np.asarray(evaluate["x"], dtype="<f8")}
    route = detail["recipe"]
    paired = route["inputProfile"] == PAIRED_PROFILE
    observation = {"method": method, "id": case["id"], "source": source, "dataset": data,
                   "dataset_bytes": raw, "steps": route["pipeline"],
                   "terminal_row_targets": "y" not in fit,
                   "inputs": {"sha256": {key: digest(value) for key, value in arrays.items()},
                              "shapes": {key: list(value.shape) for key, value in arrays.items()}}}
    if paired:
        domain = data["target_domain"]
        rows = dict(zip(domain["source_sample_ids"], domain["x"], strict=True))
        target = np.asarray([rows[key] for key in fit["sample_ids"]], dtype="<f8")
        observation["paired_target_sha256"] = digest(target)
    return observation


def measure(case, result, runtime, args):
    source = case["source"]
    binding = host_run("r", case, result, runtime, args)
    if case["terminal_row_targets"]:
        binding["recipe"]["terminal_target_policy"] = "zero_based_calibration_row_index"
    if target := case.get("paired_target_sha256"):
        if result["fit_input_raw_f64le_sha256"] != {"X_target": target}:
            raise ValueError("R did not receive the paired target rows in calibration order")
        binding["recipe"]["fit_inputs"] = {"X_target": "paired_target_domain"}
        binding["runtime"]["fit_input_raw_f64le_sha256"] = result["fit_input_raw_f64le_sha256"]
    original, = source["result"]["outputs"]
    output, = binding["outputs"]
    output["axis_unit"] = case["dataset"]["evaluate"]["axis_unit"]
    route = source["run"].get("id", "python-binding")
    rounded = original["dtype"] == "float32"
    comparison = edge({route: source["result"], binding["id"]: binding}, route, binding["id"],
                      "pipeline_binding_vs_portable", EXACT, binary32_right=rounded)
    comparison["left_archive_sha256"] = source["sha256"]
    return {"id": case["id"], "inputs": case["dataset"], "runs": [binding], "comparisons": [comparison]}


def campaign(args):
    args.library_sha = sha(args.native_library.read_bytes())
    manifest, roles = methods_manifest(args), role_methods(args.revision)
    withheld, eligible = [], []
    requested = list(sources(args) if args.matrix is not None else preview_sources(args, withheld))
    indexed = len(requested) + len(withheld)
    for start in range(0, len(requested), 12):
        batch = requested[start:start + 12]
        paths = [(args.preview / case["native"]).resolve() for _, case, _ in batch]
        if any(not archive.is_relative_to(args.preview) for archive in paths):
            raise ValueError("A source archive leaves the preview")
        for (method, case, expected), path, source in zip(
            batch, paths, read_archives(paths, args.core_sdk, args.node), strict=True
        ):
            raw = archive_member(path, "dataset.json")
            source["dataset"] = json.loads(raw)
            run = source["run"]
            runtime = run["runtime"]
            if (source["sha256"] != expected or source["datasetSha256"] != sha(raw)
                    or run["method"] != method or run["mode"] != "in-n4a"
                    or run["role"] not in {"binding", "methods"}):
                raise ValueError(f"{path}: different or invalid source SDK operand")
            reason = None
            if method not in manifest:
                reason = "method absent from the frozen role manifest"
            elif (runtime.get("library_revision"), runtime.get("native_library_sha256")) != (
                args.revision, args.library_sha
            ):
                reason = "different source build"
            elif case.get("matchedReceipt"):
                reason = "handled by the matched-route host collector"
            else:
                reason, detail = plan(method, source, manifest, roles)
                if reason is None:
                    output, = source["result"]["outputs"]
                    evaluate = source["dataset"]["evaluate"]
                    if (output["axis"] != evaluate["axis"] or output["axis_unit"] != evaluate["axis_unit"]
                            or output.get("dtype") not in {"float32", "float64"}):
                        reason = "source output uses a different spectral axis or storage profile"
                    elif ("y" not in source["dataset"]["fit"]
                          and manifest[method]["inputs"].get("y") == "required"):
                        reason = "the transform requires an archived calibration target"
            if reason:
                withheld.append({"method": method, "case": case["id"], "reason": reason})
            else:
                eligible.append(describe(method, case, source, raw, detail))

    measured = defaultdict(list)
    failures = []
    with TemporaryDirectory(prefix="r-archived-spectra-", dir=args.out.parent) as temp:
        work = Path(temp)
        items, options = [], {}
        for case in eligible:
            name = f"{case['method']}--{case['id']}"
            items.append((name, *stage(work, name, "r", case["dataset_bytes"], case["steps"])))
            options[name] = {"binary32_targets": True, "record_refusal": True,
                             "terminal_row_targets": case["terminal_row_targets"]}
            if "paired_target_sha256" in case:
                options[name].update(paired_target=True, fit_inputs={"X_target": "paired_target_domain"})
        if items:
            capture = run_host("r", work, items, args, options)
            replay = run_host("r", work, items, args, options)
            if capture != replay:
                raise ValueError("Fresh R process did not reproduce the archived spectra or their refusals")
            for case, result in zip(eligible, capture["results"], strict=True):
                if refusal := result.get("refusal"):
                    withheld.append({"method": case["method"], "case": case["id"], "reason": refusal})
                    continue
                outcome = measure(case, result, capture["runtime"], args)
                measured[case["method"]].append((case, outcome))
                if outcome["comparisons"][0]["status"] != "pass":
                    failures.append({"method": case["method"], "case": case["id"],
                                     "comparison": outcome["comparisons"][0]})
        args.out.mkdir()
        for method, observations in measured.items():
            directory = args.out / method
            collect({"method_id": method, "cases": [outcome for _, outcome in observations]},
                    "0", directory, args.core_sdk, args.node)
            index = json.loads((directory / "comparison-index.json").read_bytes())
            for (case, outcome), recorded in zip(observations, index["cases"], strict=True):
                source = case["source"]
                route = outcome["comparisons"][0]["left"]
                anchored = {"dataset_sha256": source["datasetSha256"], "records": {route: source},
                            "outputs": {route: source["result"]}}
                verify_host_receipt(directory, method, recorded, anchored, args.core_sdk, args.node)
    summary = {"requested": indexed, "measured": sum(map(len, measured.values())),
               "refusals": withheld, "failures": failures}
    if args.matrix is None:
        summary |= {"selection": {
            "mode": "preview", "revision": args.revision, "native_library_sha256": args.library_sha,
            "index_sha256": sha((args.preview / "index.json").read_bytes()),
            "r_sdk_revision": args.r_sdk_revision, "r_sdk_source_sha256": source_sha256(args.r_sdk_source),
            "gap_reasons": {key: GAPS[key] for key in sorted({row["reason"] for row in withheld} & GAPS.keys())},
        }}
    write_json(args.out / "summary.json", summary)
    print(json.dumps({**{key: summary[key] for key in ("requested", "measured")},
                      "refusals": dict(Counter(row["reason"] for row in withheld)), "failures": len(failures)}, indent=2))
    return int(bool(failures) or not measured)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("preview", "methods-sdk", "native-library", "r-sdk-source", "core-sdk", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--matrix", type=Path,
                        help="Audited release matrix; without it the preview's own spectra cases are selected")
    parser.add_argument("--revision", required=True)
    parser.add_argument("--r-sdk-revision", required=True)
    parser.add_argument("--rscript", default="Rscript")
    parser.add_argument("--node", default="node")
    parser.add_argument("--method", action="append")
    args = parser.parse_args()
    args.preview = args.preview.resolve(strict=True)
    args.native_library = args.native_library.resolve(strict=True)
    args.methods_sdk = args.methods_sdk.resolve(strict=True)
    args.out = args.out.resolve()
    if args.out.exists() or args.out.is_relative_to(args.preview):
        parser.error("--out must be a new directory outside the preview")
    return campaign(args)


if __name__ == "__main__":
    raise SystemExit(main())
