# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Run the portable C++ selector and its canonical R reference outside n4a on archived selector inputs.

The sealed Python SDK reference archive of a selection case names the R ``pls`` selection policy it ran and the package
versions it recorded. This runner calls that same policy again, live, through the registry adapter, on the exact fit
matrix and targets of the archive, and calls the portable C++ role runner (a plain executable over the public C ABI) on the
same arrays and fold identities. A case is refused, with its reason, unless the live reference reproduces the sealed SDK
selection exactly and the installed R and package versions equal the archived ones. The receipt has the layout of the
classification direct receipt, so the staged-preview aggregator keeps and checks it the same way.
"""

import argparse
import hashlib
import json
import os
import shutil
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from benchmarks.cross_binding.hosted_reference import reference_identity, refusal
from benchmarks.cross_binding.pipeline_qualification import write_json
from benchmarks.cross_binding.qualify_spectral_variants import identify_build
from benchmarks.cross_binding.run_selector_qualification import (
    PROFILE,
    MeasuredSelector,
    read_sealed,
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


def _measure(method, case, root, build, revision, live_versions):
    """One case: the receipt case body, or the reason the case cannot be measured directly."""
    reference = read_sealed(root / case["reference"])
    binding = read_sealed(root / case["native"])
    recipe, run = reference["recipe"], reference["run"]
    if recipe.get("profile") != PROFILE:
        return "not a Python SDK supervised selection archive"
    if (identity := reference_identity(recipe, run["runtime"])) is None:
        return f"the sealed reference does not prove an R implementation: {refusal(recipe, run['runtime'])}"
    package = identity["name"]
    archived = run["runtime"]["reference_versions"]
    if live_versions(package) != archived:
        return "installed R or package versions differ from the archived reference versions"
    node, native = _node(recipe, "reference"), _node(binding["recipe"], "binding")
    # The role also takes parameters its R policy has no use for (the fold count of the supervised C++ selectors).
    if (native["method"], native["registry_id"]) != (method, node["registry_id"]) or any(
            native["params"].get(key, object()) != value for key, value in node["params"].items()):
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
        {"id": LIVE, "mode": "out-n4a", "role": "reference", "recipe": {"language": "R", "pipeline": [node]},
         "runtime": {**shared, "reference_versions": archived}, "selected_columns": live_columns},
        {"id": CLI, "mode": "out-n4a", "role": "direct", "recipe": {"language": "C++", "pipeline": [
            {**native, "operator": SYMBOL, "operand": "direct"}]},
         "runtime": {**build["metadata"], "symbol": SYMBOL, **shared, "build_profile": PORTABLE, "elapsed_ms": elapsed},
         "selected_columns": cpp_columns},
    ]
    link = _comparison(LINK, SEALED, LIVE, sealed, live_columns)
    if link["status"] != "pass":
        return "the live reference does not reproduce the sealed SDK reference selection"
    return {
        "id": case["id"], "method": method,
        "reference_archive": {"path": case["reference"], "sha256": reference["sha256"], "dataset_sha256": dataset_sha},
        "runs": runs,
        "comparisons": [link, _comparison(DIRECT, CLI, LIVE, cpp_columns, live_columns)],
    }


def _member(archive, name):
    with zipfile.ZipFile(archive) as container:
        return container.read(name)


def _live_versions(package):
    return {"R": registry.R_PACKAGE_VERSIONS.get("base"), package: registry.R_PACKAGE_VERSIONS.get(package.lower())}


def campaign(args):
    root = args.preview
    index = json.loads((root / "index.json").read_bytes())
    build = identify_build(args.build_root, BUILD_KEY, PORTABLE, args.revision)
    jobs = [(method, case) for method, entry in index.items() if not args.method or method in args.method
            for case in entry["cases"]
            if case.get("kind") == "selection" and case.get("reference") and case.get("native")
            and "directControls" not in case]
    outcomes = []
    for method, case in jobs:
        try:
            outcomes.append(_measure(method, case, root, build, args.revision, _live_versions))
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
            destination = stage / method / case["id"] / RECEIPT
            destination.parent.mkdir(exist_ok=True)
            write_json(destination, {"schema": SCHEMA, "cases": [outcome]})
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
    args = parser.parse_args()
    args.out, args.preview = args.out.resolve(), args.preview.resolve()
    if args.out.exists() or args.out.is_relative_to(args.preview):
        parser.error("--out must be a new directory outside the preview")
    return campaign(args)


if __name__ == "__main__":
    raise SystemExit(main())
