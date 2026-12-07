# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Run the portable C++ splitter and its stock reference outside n4a on archived splitter inputs.

The sealed Python SDK reference archive of a folds case names the stock callable it ran (scikit-learn, or an R package
through ``Rscript``) and the package versions it recorded. This runner calls that same independent splitter again, live, on
the exact calibration rows of the archive, and runs the portable C++ role runner (a plain executable over the public C ABI)
on the same arrays. A case is refused, with its reason, unless the installed versions equal the archived ones and the live
reference reproduces the sealed SDK folds exactly. The receipt has the layout of the classification direct receipt, so the
staged-preview aggregator keeps and checks it the same way.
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

from benchmarks.cross_binding.pipeline_qualification import write_json
from benchmarks.cross_binding.qualify_spectral_variants import identify_build
from benchmarks.cross_binding.run_selector_qualification import read_sealed
from benchmarks.cross_binding.run_splitter_qualification import (
    CppMethodsSplitter,
    IndependentSplitter,
    XOnlyMethodsSplitter,
    splitter_group_sha256,
    splitter_input_sha256,
)
from benchmarks.parity_timing import registry

SCHEMA = "direct-folds-cli-receipt-v1"
PORTABLE = "dev-release"
PROFILE = "sdk-fold-membership-v1"
DIRECT = "direct_vs_live_reference"
LINK = "sdk_reference_vs_live_reference"
RECEIPT = "native-cpp/direct-receipt.json"
SYMBOL = "n4m_procedure (C ABI role runner)"
LIVE, SEALED, CLI = "reference-direct", "python-sdk-reference", f"cli-cpp-{PORTABLE}"
PYTHON_PACKAGES = {"numpy": "numpy", "scipy": "scipy", "scikit-learn": "scikit-learn"}


def ranks(sample_ids, train, validation):
    """The SDK's fold encoding: the 1-based train order is positive, the validation order negative."""
    found = {sample_ids[row]: sign * rank for rows, sign in ((train, 1), (validation, -1))
             for rank, row in enumerate(rows, start=1)}
    if len(found) != len(sample_ids) or set(found) != set(sample_ids):
        raise ValueError("a fold must partition the calibration rows")
    return [found[identifier] for identifier in sample_ids]


def live_versions(archived):
    """The installed versions of the packages an archive recorded, in the archive's own naming."""
    if "R" in archived:
        return {"R": registry.R_PACKAGE_VERSIONS.get("base"),
                **{name: registry.R_PACKAGE_VERSIONS.get(name.lower()) for name in archived if name != "R"}}
    return {name: version(PYTHON_PACKAGES[name]) if name in PYTHON_PACKAGES else None for name in archived}


def _comparison(kind, left, right, left_values, right_values):
    membership = sum((a > 0) != (b > 0) for a, b in zip(left_values, right_values, strict=True))
    order = sum(a != b for a, b in zip(left_values, right_values, strict=True))
    return {"comparison_kind": kind, "left": left, "right": right, "metric": "fold_membership", "tolerance": 0,
            "membership_differences": membership, "order_differences": order,
            "status": "pass" if not membership else "fail"}


def _measure(method, case, root, runner, metadata, revision):
    """One case: the receipt case body, or the reason the case cannot be measured directly."""
    reference = read_sealed(root / case["reference"])
    binding = read_sealed(root / case["native"])
    recipe, run = reference["recipe"], reference["run"]
    if recipe.get("profile") != PROFILE or recipe.get("language") != "python":
        return "not a Python SDK fold-membership archive"
    split = next(node for node in recipe["pipeline"] if node.get("id") == "test")
    native = next(node for node in binding["recipe"]["pipeline"] if node.get("id") == "test")
    if {split.get("method"), native.get("method")} != {method.rpartition(".")[2]}:
        return "foreign splitter archive"
    archived = run["runtime"].get("reference_versions")
    if not archived or live_versions(archived) != archived:
        return "installed reference packages differ from the archived reference versions"
    if (native["params"] != split["params"] or binding["dataset"] != reference["dataset"]
            or native.get("group_by") != split.get("group_by")):
        return "the sealed binding and reference run other parameters, groups or datasets"
    fit = reference["dataset"]["fit"]
    train_x = np.asarray(fit["x"], dtype=np.float32)
    target = np.asarray(fit["y"], dtype=np.float32)
    ids = fit["sample_ids"]
    groups = np.asarray(fit["groups"], dtype="<i8") if split.get("group_by") else None
    group_hash = splitter_group_sha256(groups) if groups is not None else None
    if split["adapter"] == "x-only":
        return "the sealed reference splitter takes no targets"
    cpp_x_only = native["adapter"] == "x-only"
    sealed = reference["result"]["outputs"]
    if not sealed or any(fold["sample_ids"] != ids or fold["input_partition"] != "fit" for fold in sealed):
        return "the sealed reference holds another candidate partition"
    sealed_values = [value for fold in sealed for value in fold["values"]]

    name = method.rpartition(".")[2]
    reference_splitter = IndependentSplitter(name, split["params"], split.get("quantile_method"))
    cpp_splitter = CppMethodsSplitter(method, native["params"], runner, splitter_input_sha256(fit["x"]),
                                      None if cpp_x_only else splitter_input_sha256(target), group_hash)
    live_folds = list(reference_splitter.split(train_x, target, groups))
    cpp_folds = list(XOnlyMethodsSplitter(cpp_splitter).split(train_x) if cpp_x_only
                     else cpp_splitter.split(train_x, target, groups))
    if len(live_folds) != len(sealed) or len(cpp_folds) != len(sealed):
        return "the direct splitters do not reproduce the archived fold count"
    live_values = [rank for train, validation in live_folds for rank in ranks(ids, train, validation)]
    cpp_values = [rank for train, validation in cpp_folds for rank in ranks(ids, train, validation)]

    dataset_sha = hashlib.sha256(_member(root / case["reference"], "dataset.json")).hexdigest()
    shared = {"dataset_sha256": dataset_sha, "effective_input_sha256": {
        "x_train": splitter_input_sha256(train_x), "y_train": splitter_input_sha256(target)}}
    if group_hash is not None:
        shared["effective_input_sha256"]["groups"] = group_hash
    link = _comparison(LINK, SEALED, LIVE, sealed_values, live_values)
    if link["membership_differences"] or link["order_differences"]:
        return "the live reference does not reproduce the sealed SDK folds"
    runs = [
        {"id": LIVE, "mode": "out-n4a", "role": "reference", "recipe": {"language": "Python", "pipeline": [split]},
         "runtime": {**shared, "reference_versions": archived}, "values": live_values},
        {"id": CLI, "mode": "out-n4a", "role": "direct", "recipe": {"language": "C++", "pipeline": [
            {**native, "method": method, "operator": SYMBOL, "operand": "direct"}]},
         "runtime": {**metadata, "symbol": SYMBOL, **shared, "build_profile": PORTABLE}, "values": cpp_values},
    ]
    return {
        "id": case["id"], "method": method,
        "reference_archive": {"path": case["reference"], "sha256": reference["sha256"], "dataset_sha256": dataset_sha},
        "sealed_outputs": [{key: fold[key] for key in ("name", "values")} for fold in sealed],
        "runs": runs,
        "comparisons": [link, _comparison(DIRECT, CLI, LIVE, cpp_values, live_values)],
    }


def _member(archive, name):
    with zipfile.ZipFile(archive) as container:
        return container.read(name)


def campaign(args):
    root = args.preview
    index = json.loads((root / "index.json").read_bytes())
    build = identify_build(args.build_root, "native_c_abi", PORTABLE, args.revision)
    runner = {"executable": str(args.cpp_role_runner), "library": str(build["library_path"]),
              "revision": args.revision, "version": build["metadata"]["library_version"]}
    metadata = {**build["metadata"], "native_probe_sha256": hashlib.sha256(args.cpp_role_runner.read_bytes()).hexdigest()}
    jobs = [(method, case) for method, entry in index.items() if not args.method or method in args.method
            for case in entry["cases"]
            if case.get("kind") == "folds" and case.get("reference") and case.get("native")
            and "directControls" not in case]
    outcomes = []
    for method, case in jobs:
        try:
            outcomes.append(_measure(method, case, root, runner, metadata, args.revision))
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
    for name in ("preview", "out", "build-root", "cpp-role-runner"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--method", action="append")
    args = parser.parse_args()
    args.out, args.preview = args.out.resolve(), args.preview.resolve()
    args.cpp_role_runner = args.cpp_role_runner.resolve(strict=True)
    if args.out.exists() or args.out.is_relative_to(args.preview):
        parser.error("--out must be a new directory outside the preview")
    return campaign(args)


if __name__ == "__main__":
    raise SystemExit(main())
