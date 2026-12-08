# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Run the portable C++ selector and its canonical reference outside n4a on archived selector inputs.

The sealed Python SDK reference archive of a selection case names the R ``pls`` selection policy it ran and the package
versions it recorded. This runner calls that same policy again, live, through the registry adapter, on the exact fit
matrix and targets of the archive. The column-filter profile instead calls its declared stock Python reference. The
portable C++ role runner uses the same arrays and fold identities. Every live reference must reproduce the sealed SDK
selection exactly with the same package versions. The receipt has the layout of the
classification direct receipt, so the staged-preview aggregator keeps and checks it the same way.
"""

import argparse
import hashlib
import json
import os
import shutil
import zipfile
from collections import Counter, defaultdict
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from benchmarks.cross_binding.hosted_reference import (
    DIRECT_SELECTOR_ALTERNATIVE,
    alternative_identity,
    parameters_agree,
    reference_identity,
    refusal,
)
from benchmarks.cross_binding.pipeline_qualification import write_json
from benchmarks.cross_binding.qualify_spectral_variants import identify_build
from benchmarks.cross_binding.run_selector_qualification import (
    PROFILE,
    MeasuredSelector,
    alternative_versions,
    read_sealed,
    source_proof,
)
from benchmarks.cross_binding.selector_library_evidence import (
    COLUMN_FILTER_PROFILE,
    COLUMN_REFERENCES,
    R_ALTERNATIVE_DEPENDENCIES,
    STANDALONE_LIBRARY_FIELD,
    STANDALONE_LIBRARY_RECEIPT,
    STANDALONE_LIBRARY_SCHEMA,
)
from benchmarks.cross_binding.spectral_estimator_probe import probe_transform
from benchmarks.parity_timing import registry

SCHEMA = "direct-selection-cli-receipt-v1"
PORTABLE = "dev-release"
BUILD_KEY = "native_c_abi"
DIRECT = "direct_vs_live_reference"
LINK = "sdk_reference_vs_live_reference"
RECEIPT = "native-cpp/direct-receipt.json"
SYMBOL = "n4m_estimator_fit + n4m_estimator_selected_indices"
LIVE, SEALED, CLI = "r-reference-direct", "python-reference", f"cli-cpp-{PORTABLE}"


def raw_sha256(values):
    return hashlib.sha256(np.asarray(values, dtype="<f8").tobytes()).hexdigest()


def _node(recipe, operand):
    nodes = [node for node in recipe["pipeline"] if node.get("id") == "test"]
    if len(nodes) != 1 or nodes[0].get("kind") != "selector" or nodes[0].get("operand") != operand:
        raise ValueError(f"the archive holds no single {operand} selector node")
    return nodes[0]


def _selected(output):
    columns = output["selected_columns"]
    if not columns or columns != sorted(set(columns)):
        raise ValueError("selected columns are empty, unsorted or repeated")
    return columns


def _comparison(kind, left, right, left_columns, right_columns):
    different = sorted(set(left_columns) ^ set(right_columns))
    return {"comparison_kind": kind, "left": left, "right": right, "metric": "selected_columns", "tolerance": 0,
            "different_columns": different, "membership_differences": len(different),
            "status": "pass" if not different else "fail"}


def _measure_alternatives(method, case, root, alternatives, reference, train, target, folds, live_columns):
    """Run requested stock comparators directly and match their sealed SDK outputs."""
    recorded = []
    for link in case.get("libraryArchives", ()):
        path = (root / link["path"]).resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"{case['id']}: an alternate archive leaves the preview")
        archive = read_sealed(path)
        runtime = archive["run"]["runtime"]
        name = runtime.get("alternative")
        if alternatives != "all" and name not in alternatives:
            continue
        recipe = archive["recipe"]
        identity = alternative_identity(method, recipe, runtime)
        if not identity or archive["dataset"] != reference["dataset"]:
            raise ValueError(f"{case['id']}/{name}: the archive is not a qualified alternate on this dataset")
        node = _node(recipe, "third_party")
        MeasuredSelector.fit_rows = None
        live = MeasuredSelector(method, node["registry_id"], node["params"], "third_party", folds,
                                alternative=name).fit(train, target.ravel())
        package, language = identity["name"], identity["language"]
        versions = alternative_versions(package, language, live.selector_)
        dependencies = {key: registry.R_PACKAGE_VERSIONS.get(key.lower())
                        for key in R_ALTERNATIVE_DEPENDENCIES.get(package, {})}
        provenance = {}
        if language == "Python":
            provenance[package] = source_proof(package)
        elif dependencies:
            provenance[package] = {"dependencies": dependencies}
        columns = live.columns_.tolist()
        if (versions != runtime["reference_versions"] or dependencies != R_ALTERNATIVE_DEPENDENCIES.get(package, {})
                or provenance != runtime.get("reference_provenance", {})
                or columns != _selected(archive["result"]["outputs"][0])
                or MeasuredSelector.score_receipt != runtime.get("reference_scores")):
            raise ValueError(f"{case['id']}/{name}: the direct alternate did not reproduce its SDK archive and runtime")
        recorded.append({"alternative": name, "archive": link["path"], "sha256": archive["sha256"],
                         "versions": versions, "provenance": provenance, "selected_columns": columns,
                         "comparison": _comparison(DIRECT_SELECTOR_ALTERNATIVE, f"direct-{name}", LIVE, columns, live_columns)})
    if alternatives != "all" and {row["alternative"] for row in recorded} != set(alternatives):
        raise ValueError(f"{case['id']}: requested direct alternatives are missing from the SDK case")
    return recorded


def _measure(method, case, root, build, revision, live_versions, alternatives=()):
    """One case: the receipt case body, or the reason the case cannot be measured directly."""
    reference = read_sealed(root / case["reference"])
    binding = read_sealed(root / case["native"])
    recipe, run = reference["recipe"], reference["run"]
    archived = run["runtime"]["reference_versions"]
    node, native = _node(recipe, "reference"), _node(binding["recipe"], "binding")
    if recipe.get("profile") == COLUMN_FILTER_PROFILE and method in COLUMN_REFERENCES:
        operator, package = COLUMN_REFERENCES[method]
        if node["operator"] != operator or alternatives:
            return "the archived column filter does not use the declared stock reference"
        language, live_id, installed = "Python", "python-reference-direct", {package: version(package)}
    elif recipe.get("profile") == PROFILE and (identity := reference_identity(recipe, run["runtime"])):
        language, live_id, installed = "R", LIVE, live_versions(identity["name"])
    else:
        return f"the sealed reference does not prove a supported selector: {refusal(recipe, run['runtime'])}"
    if installed != archived:
        return "installed package versions differ from the archived reference versions"
    # The role also takes parameters its R policy has no use for (the fold count of the supervised C++ selectors).
    if (native["method"], native["registry_id"]) != (method, node["registry_id"]) or not parameters_agree(
            node["params"], native["params"]):
        return "the sealed binding and reference run different methods or parameters"
    if binding["dataset"] != reference["dataset"]:
        return "the sealed binding and reference archives hold different datasets"
    fit = reference["dataset"]["fit"]
    folds = fit.get("fold_ids")
    # The SDK stores the calibration matrix and targets as float32 and hands that array to the selector.
    train = np.asarray(fit["x"], dtype=np.float32)
    target = np.asarray(fit["y"], dtype=np.float32)
    if train.ndim != 2 or len(target) != len(train) or (folds is not None and len(folds) != len(train)):
        return "the archived calibration arrays do not align"
    sealed = _selected(reference["result"]["outputs"][0])
    if _selected(binding["result"]["outputs"][0]) != sealed:
        return "the sealed binding and reference selected different columns"

    MeasuredSelector.fit_rows = None
    live = MeasuredSelector(method, node["registry_id"], node["params"], "reference", folds).fit(train, target.ravel())
    live_columns = [int(column) for column in live.columns_]
    mask, elapsed = probe_transform(
        build["probe"], build["library_path"], revision, build["metadata"]["library_version"], method, native["params"],
        train, None, target.ravel(), None, False, env=build["env"], role="selected_indices", threads=1,
        fold_ids=None if folds is None else np.asarray(folds, dtype=np.int64),
    )
    support = mask[0]
    if support.shape != (train.shape[1],) or not np.isin(support, (0, 1)).all() or not support.any():
        return "the C++ selector did not emit a nonempty binary support mask"
    cpp_columns = [int(column) for column in np.flatnonzero(support)]

    dataset_sha = hashlib.sha256(_member(root / case["reference"], "dataset.json")).hexdigest()
    fingerprints = {"x_train": raw_sha256(train), "y_train": raw_sha256(target)}
    if folds is not None:
        fingerprints["fold_ids"] = hashlib.sha256(np.asarray(folds, dtype="<i8").tobytes()).hexdigest()
    shared = {"dataset_sha256": dataset_sha, "effective_input_sha256": fingerprints}
    runs = [
        {"id": live_id, "mode": "out-n4a", "role": "reference", "recipe": {"language": language, "pipeline": [node]},
         "runtime": {**shared, "reference_versions": archived}, "selected_columns": live_columns},
        {"id": CLI, "mode": "out-n4a", "role": "direct", "recipe": {"language": "C++", "pipeline": [
            {**native, "operator": SYMBOL, "operand": "direct"}]},
         "runtime": {**build["metadata"], "symbol": SYMBOL, **shared, "build_profile": PORTABLE, "elapsed_ms": elapsed},
         "selected_columns": cpp_columns},
    ]
    link = _comparison(LINK, SEALED, live_id, sealed, live_columns)
    if link["status"] != "pass":
        return "the live reference does not reproduce the sealed SDK reference selection"
    result = {
        "id": case["id"], "method": method,
        "reference_archive": {"path": case["reference"], "sha256": reference["sha256"], "dataset_sha256": dataset_sha},
        "runs": runs,
        "comparisons": [link, _comparison(DIRECT, CLI, live_id, cpp_columns, live_columns)],
    }
    if alternatives:
        result["alternatives"] = _measure_alternatives(
            method, case, root, alternatives, reference, train, target, folds, live_columns)
    return result


def _member(archive, name):
    with zipfile.ZipFile(archive) as container:
        return container.read(name)


def _live_versions(package):
    return {"R": registry.R_PACKAGE_VERSIONS.get("base"), package: registry.R_PACKAGE_VERSIONS.get(package.lower())}


def _without_timing(receipt):
    return {
        **{key: value for key, value in receipt.items() if key != "alternatives"},
        "runs": [
            {**run, "runtime": {key: value for key, value in run["runtime"].items() if key != "elapsed_ms"}}
            for run in receipt["runs"]
        ],
    }


def attach_live_alternatives(root, method, case, observation):
    """Keep the original C++ anchor when adding new standalone third-party observations."""
    relative = Path(method) / case["id"]
    controls = case["directControls"]
    if controls["receipt"] != (relative / RECEIPT).as_posix():
        raise ValueError(f"{relative}: unexpected selector anchor path")
    data = (root / controls["receipt"]).read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    document = json.loads(data)
    original, = document["cases"]
    if (digest != controls["sha256"] or document["schema"] != SCHEMA
            or _without_timing(original) != _without_timing(observation)):
        raise ValueError(f"{relative}: the new measurements do not replicate the selector anchor")
    target = relative / STANDALONE_LIBRARY_RECEIPT
    alternatives = {}
    if previous := case.get(STANDALONE_LIBRARY_FIELD):
        if previous != target.as_posix():
            raise ValueError(f"{relative}: unexpected selector library receipt path")
        document = json.loads((root / previous).read_bytes())
        if document["schema"] != STANDALONE_LIBRARY_SCHEMA or document["directReceiptSha256"] != digest:
            raise ValueError(f"{relative}: selector libraries name another anchor")
        alternatives = {row["alternative"]: row for row in document["alternatives"]}
    original_alternatives = {row["alternative"]: row for row in original.get("alternatives", ())}
    for row in observation.get("alternatives", ()):
        key = row["alternative"]
        if row != original_alternatives.get(key, alternatives.get(key, row)):
            raise ValueError(f"{relative}/{key}: the standalone selector observation changed")
        if key not in original_alternatives:
            alternatives[key] = row
    if alternatives:
        destination = root / target
        pending = destination.with_suffix(".next")
        write_json(pending, {"schema": STANDALONE_LIBRARY_SCHEMA, "directReceiptSha256": digest,
                             "alternatives": list(alternatives.values())})
        pending.replace(destination)
        case[STANDALONE_LIBRARY_FIELD] = target.as_posix()


def campaign(args):
    root = args.preview
    index = json.loads((root / "index.json").read_bytes())
    build = identify_build(args.build_root, BUILD_KEY, PORTABLE, args.revision)
    jobs = [(method, case) for method, entry in index.items() if not args.method or method in args.method
            for case in entry["cases"]
            if case.get("kind") == "selection" and case.get("reference") and case.get("native")
            and ((args.all_alternatives and case.get("libraryArchives"))
                 or (not args.all_alternatives and "directControls" not in case))]
    alternatives = "all" if args.all_alternatives else args.alternative
    outcomes = []
    for method, case in jobs:
        try:
            outcomes.append(_measure(method, case, root, build, args.revision, _live_versions, alternatives))
        except Exception as error:  # noqa: BLE001 - a refusal is reported with its case, never hidden
            outcomes.append(f"{type(error).__name__}: {error}"[:300])
    counts, omissions, methods = Counter(), defaultdict(list), set()
    with TemporaryDirectory(dir=args.out.parent) as work:
        stage = Path(work) / "preview"
        stage.mkdir()
        link = os.link if root.stat().st_dev == Path(work).stat().st_dev else shutil.copy2
        for method in sorted({method for (method, _), outcome in zip(jobs, outcomes, strict=True)
                              if not isinstance(outcome, str)}):
            shutil.copytree(root / method, stage / method, copy_function=link)
        for (method, case), outcome in zip(jobs, outcomes, strict=True):
            if isinstance(outcome, str):
                omissions[outcome].append(f"{method}/{case['id']}")
                continue
            if "directControls" in case:
                attach_live_alternatives(stage, method, case, outcome)
                methods.add(method)
                counts.update(row["status"] for row in outcome["comparisons"] if row["comparison_kind"] == DIRECT)
                continue
            destination = stage / method / case["id"] / RECEIPT
            destination.parent.mkdir(exist_ok=True)
            pending = destination.with_suffix(".next")
            write_json(pending, {"schema": SCHEMA, "cases": [outcome]})
            pending.replace(destination)
            case["directControls"] = {
                "receipt": f"{method}/{case['id']}/{RECEIPT}",
                "sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
                "comparisons": [{key: row[key] for key in ("comparison_kind", "left", "right", "status")}
                                for row in outcome["comparisons"] if row["left"].startswith("cli-cpp-")],
            }
            methods.add(method)
            counts.update(row["status"] for row in outcome["comparisons"] if row["comparison_kind"] == DIRECT)
        if methods:
            write_json(stage / "index.json", {method: index[method] for method in sorted(methods)})
            stage.rename(args.out)
    print(json.dumps({"methods": sorted(methods), "comparisons": dict(counts),
                      "omissions": {reason: sorted(cases) for reason, cases in omissions.items()}}, indent=2))
    return 1 if counts["fail"] or not methods else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("preview", "out", "build-root"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--method", action="append")
    alternatives = parser.add_mutually_exclusive_group()
    alternatives.add_argument("--alternative", action="append", default=[], help="Run this sealed SDK comparator directly")
    alternatives.add_argument("--all-alternatives", action="store_true",
                              help="Replay every sealed third-party comparator of the selected fixtures")
    args = parser.parse_args()
    args.out, args.preview = args.out.resolve(), args.preview.resolve()
    if args.out.exists() or args.out.is_relative_to(args.preview):
        parser.error("--out must be a new directory outside the preview")
    return campaign(args)


if __name__ == "__main__":
    raise SystemExit(main())
