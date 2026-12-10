# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Reproduce indexed Python SDK spectra through the R SDK role pipeline.

With ``--named-axis``, a method whose only extra required fit input is ``axis``
(resampler, axis unit conversion, splice correction) is fitted through the typed
R SDK route of the strict archived named-axis profile: the archive's calibration
axis and declared unit go to ``nirs4all_fit_role_recipe(fit_inputs = list(axis),
axis_unit)``, and ``nirs4all_spectral_axis`` states the output axis and unit from
the fitted Methods states. After Core seals the R archives, a fresh R process
replays each sealed archive's own recipe and dataset and must reproduce its
result exactly.
"""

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
    NAMED_AXIS_GAPS,
    PAIRED_PROFILE,
    SDK_WRAPPERS,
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
from benchmarks.cross_binding.spectral_replay_evidence import (
    NAMED_AXIS_PROFILE,
    POSITIONAL_PROFILE,
    named_axis_inputs,
)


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
        SimpleNamespace(evidence=args.preview, method=args.method, positional=getattr(args, "positional", False)))}
    for method, entry in sorted(index.items()):
        if args.method and method not in args.method:
            continue
        for case in entry["cases"]:
            archive = listed.pop((method, case["id"]), None)
            if (case.get("kind"), case["language"]) != ("spectra", "Python"):
                if archive is not None:
                    raise ValueError(f"{method}/{case['id']}: not a Python SDK spectra case of this preview")
                continue
            path = (args.preview / case["native"]).resolve()
            if not path.is_relative_to(args.preview):
                raise ValueError(f"{method}/{case['id']}: source archive leaves the preview")
            if archive is None:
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
    if route["inputProfile"] == NAMED_AXIS_PROFILE:
        # The strict profile's binary64 inputs, the calibration axis included.
        arrays = named_axis_inputs(data, source["result"]["outputs"][0])
    observation = {"method": method, "id": case["id"], "source": source, "dataset": data,
                   "dataset_bytes": raw, "steps": route["pipeline"], "input_profile": route["inputProfile"],
                   **({"output_kind": route["outputKind"], "output_width": source["result"]["outputs"][0]["shape"][1]}
                      if route["inputProfile"] == POSITIONAL_PROFILE else {}),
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
    if "elapsed_ms" in result:
        binding["runtime"].update(elapsed_ms=result["elapsed_ms"], sdk_recipe_sha256=result["sdk_recipe_sha256"],
                                  timing_scope="Public R SDK role recipe fit and held-out preprocessing")
    if case["terminal_row_targets"]:
        binding["recipe"]["terminal_target_policy"] = "zero_based_calibration_row_index"
    if target := case.get("paired_target_sha256"):
        if result["fit_input_raw_f64le_sha256"] != {"X_target": target}:
            raise ValueError("R did not receive the paired target rows in calibration order")
        binding["recipe"]["fit_inputs"] = {"X_target": "paired_target_domain"}
        binding["runtime"]["fit_input_raw_f64le_sha256"] = result["fit_input_raw_f64le_sha256"]
    original, = source["result"]["outputs"]
    output, = binding["outputs"]
    named = case["input_profile"] == NAMED_AXIS_PROFILE
    if not named and case["input_profile"] != POSITIONAL_PROFILE:
        output["axis_unit"] = case["dataset"]["evaluate"]["axis_unit"]
    route = source["run"].get("id", "python-binding")
    rounded = original["dtype"] == "float32"
    comparison = edge({route: source["result"], binding["id"]: binding}, route, binding["id"],
                      "pipeline_binding_vs_portable", EXACT, binary32_right=rounded, named_axis=named)
    comparison["left_archive_sha256"] = source["sha256"]
    return {"id": case["id"], "inputs": case["dataset"], "runs": [binding], "comparisons": [comparison]}


def plan_options(case):
    """The driver options of one staged case: its storage, target and fit-input profile."""
    options = {"binary32_targets": True, "record_refusal": True,
               "terminal_row_targets": case["terminal_row_targets"]}
    if "paired_target_sha256" in case:
        options.update(paired_target=True, fit_inputs={"X_target": "paired_target_domain"})
    if case["input_profile"] == NAMED_AXIS_PROFILE:
        options["axis_profile"] = True
    if case["input_profile"] == POSITIONAL_PROFILE:
        options["positional_profile"] = True
    return options


def replay_sealed(args, sealed):
    """Replay each sealed R archive's own recipe and dataset in a fresh R process.

    ``sealed`` holds (method, case ID, archive path) triples. Core reopens each
    archive; the R driver receives only its stored dataset bytes and recipe, with
    the options that recipe and dataset imply, and must return the sealed spectra,
    axis, unit and sample IDs exactly.
    """
    if not sealed:
        return []
    records = read_archives([path for _, _, path in sealed], args.core_sdk, args.node)
    rows = []
    with TemporaryDirectory(prefix="r-archived-replay-", dir=args.out.parent) as temp:
        work, items, options = Path(temp), [], {}
        for (method, case_id, path), record in zip(sealed, records, strict=True):
            raw = archive_member(path, "dataset.json")
            recipe, run = record["recipe"], record["run"]
            if (record["datasetSha256"] != sha(raw) or run["mode"] != "in-n4a" or recipe["language"] != "R"
                    or run["runtime"].get("engine") != "nirs4all-r-sdk"):
                raise ValueError(f"{path}: not a sealed R SDK pipeline archive")
            name = f"{method}--{case_id}"
            items.append((name, *stage(work, name, "r", raw, recipe["pipeline"])))
            data = json.loads(raw)
            options[name] = plan_options({
                "terminal_row_targets": recipe.get("terminal_target_policy") == "zero_based_calibration_row_index",
                "input_profile": recipe.get("inputProfile"),
                **({"paired_target_sha256": True} if recipe.get("fit_inputs") else {})})
            if options[name]["terminal_row_targets"] == ("y" in data["fit"]):
                raise ValueError(f"{path}: the recipe target policy differs from the archived dataset")
        result = run_host("r", work, items, args, options)
        for (method, case_id, path), record, row in zip(sealed, records, result["results"], strict=True):
            (stored,) = record["result"]["outputs"]
            values = np.asarray([float(value) for value in row.get("values", [])], dtype="<f8")
            fresh = {"sample_ids": row.get("sample_ids"), "shape": row.get("shape"),
                     "axis": [float(value) for value in row["axis"]] if "axis" in row else stored["axis"],
                     "axis_unit": row.get("axis_unit", stored["axis_unit"])}
            exact = ("refusal" not in row and all(fresh[key] == stored[key] for key in fresh)
                     and values.tobytes() == np.asarray(stored["values"], dtype="<f8").reshape(-1).tobytes()
                     and {key: row.get(key) for key in ("effective_input_raw_f64le_sha256", "fitted_envelope_sha256")}
                     == {key: record["run"]["runtime"].get(key)
                         for key in ("effective_input_raw_f64le_sha256", "fitted_envelope_sha256")})
            rows.append({"method": method, "case": case_id, "archive_sha256": record["sha256"],
                         "status": "pass" if exact else "fail", **({"refusal": row["refusal"]} if "refusal" in row else {})})
    return rows


def campaign(args):
    args.library_sha = sha(args.native_library.read_bytes())
    fixture_library_sha = args.fixture_library_sha256 or args.library_sha
    manifest, roles = methods_manifest(args), role_methods(args.revision)
    if args.named_axis:
        roles = {**roles, **SDK_WRAPPERS}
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
                args.revision, fixture_library_sha
            ):
                reason = "different source build"
            elif case.get("matchedReceipt"):
                reason = "handled by the matched-route host collector"
            else:
                reason, detail = plan(method, source, manifest, roles, args.named_axis, args.positional)
                if reason is None:
                    output, = source["result"]["outputs"]
                    evaluate = source["dataset"]["evaluate"]
                    # A named-axis output is on the axis its fitted state states, checked later; a positional
                    # output states no axis (its kind and one-based positions are checked by ``plan``).
                    same_axis = (detail["recipe"]["inputProfile"] in {NAMED_AXIS_PROFILE, POSITIONAL_PROFILE}
                                 or (output["axis"], output["axis_unit"]) == (evaluate["axis"], evaluate["axis_unit"]))
                    if not same_axis or output.get("dtype") not in {"float32", "float64"}:
                        reason = "source output uses a different spectral axis or storage profile"
                    elif ("y" not in source["dataset"]["fit"]
                          and manifest[method]["inputs"].get("y") == "required"):
                        reason = "the transform requires an archived calibration target"
            if reason:
                withheld.append({"method": method, "case": case["id"], "reason": reason})
            else:
                eligible.append(describe(method, case, source, raw, detail))

    measured = defaultdict(list)
    failures, sealed = [], []
    with TemporaryDirectory(prefix="r-archived-spectra-", dir=args.out.parent) as temp:
        work = Path(temp)
        items, options = [], {}
        for case in eligible:
            name = f"{case['method']}--{case['id']}"
            items.append((name, *stage(work, name, "r", case["dataset_bytes"], case["steps"])))
            options[name] = plan_options(case)
        if items:
            capture = run_host("r", work, items, args, options)
            replay = run_host("r", work, items, args, options)
            same_runtime = capture["runtime"] == replay["runtime"]
            same_outputs = [{k: v for k, v in row.items() if k != "elapsed_ms"} for row in capture["results"]] == [
                {k: v for k, v in row.items() if k != "elapsed_ms"} for row in replay["results"]
            ]
            if not same_runtime or not same_outputs:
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
                (host,) = recorded["runs"]
                sealed.append((method, case["id"], directory / host["archive"]))
    replays = replay_sealed(args, sealed)
    failures += [row for row in replays if row["status"] != "pass"]
    summary = {"requested": indexed, "measured": sum(map(len, measured.values())),
               "refusals": withheld, "failures": failures,
               "replays": dict(Counter(row["status"] for row in replays)), "replayed": replays}
    reasons = {**GAPS, **NAMED_AXIS_GAPS}
    if args.matrix is None:
        summary |= {"selection": {
            "mode": "preview", "revision": args.revision, "native_library_sha256": args.library_sha,
            "fixture_library_sha256": fixture_library_sha,
            "index_sha256": sha((args.preview / "index.json").read_bytes()),
            "r_sdk_revision": args.r_sdk_revision, "r_sdk_source_sha256": source_sha256(args.r_sdk_source),
            "named_axis_profile": NAMED_AXIS_PROFILE if args.named_axis else None,
            "positional_profile": POSITIONAL_PROFILE if args.positional else None,
            "gap_reasons": {key: reasons[key] for key in sorted({row["reason"] for row in withheld} & reasons.keys())},
        }}
    write_json(args.out / "summary.json", summary)
    print(json.dumps({**{key: summary[key] for key in ("requested", "measured", "replays")},
                      "refusals": dict(Counter(row["reason"] for row in withheld)), "failures": len(failures)}, indent=2))
    return int(bool(failures) or not measured)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("preview", "methods-sdk", "native-library", "r-sdk-source", "core-sdk", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--matrix", type=Path,
                        help="Audited release matrix; without it the preview's own spectra cases are selected")
    parser.add_argument("--revision", required=True)
    parser.add_argument("--fixture-library-sha256",
                        help="Exact source build hash when reusing the portable build's fixtures for a variant")
    parser.add_argument("--r-sdk-revision", required=True)
    parser.add_argument("--rscript", default="Rscript")
    parser.add_argument("--node", default="node")
    parser.add_argument("--method", action="append")
    parser.add_argument(
        "--named-axis", action="store_true",
        help="Also fit methods that require only the axis fit input through the typed R SDK route "
        "(nirs4all_fit_role_recipe with axis_unit, nirs4all_spectral_axis); the fitted state states the output axis and unit",
    )
    parser.add_argument(
        "--positional-outputs", dest="positional", action="store_true",
        help="Also fit archived positional outputs (component scores, wavelet coefficients, filter-bank and positional "
        "features) and compare nirs4all_preprocess rows by sample ID and one-based position, at the width the owner states",
    )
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
