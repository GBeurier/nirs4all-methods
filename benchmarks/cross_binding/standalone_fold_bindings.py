# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Replay the shared fold fixtures through each standalone Methods binding."""

import argparse
import hashlib
import json
import platform
from collections import Counter
from pathlib import Path

import numpy as np

from benchmarks.cross_binding import splitter_host_routes as hosts
from benchmarks.cross_binding.pipeline_qualification import (
    splitter_group_sha256,
    write_json,
)
from benchmarks.cross_binding.reference_identity_proof import read_sealed
from benchmarks.cross_binding.run_shared_spectral_bindings import LANGUAGES, _version
from benchmarks.cross_binding.run_splitter_cohort import host_output
from benchmarks.cross_binding.run_splitter_qualification import splitter_input_sha256

FIELD = "standaloneFoldBindingsReceipt"
SCHEMA = "nirs4all-methods.standalone-fold-bindings.v1"
FILENAME = "standalone-fold-bindings.json"
ROUTES = {"js_wasm": ("js-wasm", "js-wasm-role"),
          "octave": ("octave", "octave-procedure"),
          "rust_linked": ("rust-linked", "rust-linked-procedure"),
          "rust_dynamic": ("rust-dynamic", "rust-dynamic-procedure"), "r": ("r", "r")}


def _scope(root, method, case, revision):
    control = case["directControls"]
    path = (root / control["receipt"]).resolve(strict=True)
    if not path.is_relative_to(root):
        raise ValueError("the fold receipt leaves the preview directory")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != control["sha256"]:
        raise ValueError("the standalone fold receipt digest differs")
    document = json.loads(raw)
    [source] = document["cases"]
    [cpp] = [row for row in source["runs"] if row["role"] == "direct"]
    [node] = cpp["recipe"]["pipeline"]
    reference = read_sealed(root / case["reference"])
    runtime = cpp["runtime"]
    if (document["schema"] != "direct-folds-cli-receipt-v1"
            or (source["method"], source["id"], node["method"]) != (method, case["id"], method)
            or (cpp["recipe"]["language"], cpp["mode"], runtime["library_revision"]) != ("C++", "out-n4a", revision)
            or runtime["dataset_sha256"] != reference["dataset_sha256"]):
        raise ValueError("the fold binding baseline names another experiment")
    fit = reference["dataset"]["fit"]
    x, y = (np.asarray(fit[key], dtype=np.float32).astype(np.float64) for key in ("x", "y"))
    groups = np.asarray(fit["groups"], dtype="<i8") if node.get("group_by") else None
    expected = {"x_train": splitter_input_sha256(x), "y_train": splitter_input_sha256(y)}
    if groups is not None:
        expected["groups"] = splitter_group_sha256(groups)
    if runtime["effective_input_sha256"] != expected:
        raise ValueError("the fold binding operands differ from the standalone C++ run")
    identity = {"receipt": control["sha256"], "dataset": reference["dataset_sha256"],
                "library": runtime["library_sha256"], "revision": revision}
    ids = fit["sample_ids"]
    return identity, cpp["values"], ids, node["params"], x, y.reshape(len(ids), -1), groups


def _counts(base, values):
    if len(base) != len(values) or any(type(value) is not int or value == 0 for value in values):
        raise ValueError("the binding returned an invalid fold count or rank")
    membership = sum((a > 0) != (b > 0) for a, b in zip(base, values, strict=True))
    order = sum(a != b for a, b in zip(base, values, strict=True))
    return membership, order


def project(root, method, case, revision):
    path = (root / case[FIELD]).resolve()
    if path != root / method / case["id"] / FILENAME:
        raise ValueError("invalid standalone fold binding receipt path")
    receipt = json.loads(path.read_bytes())
    identity, portable, *_ = _scope(root, method, case, revision)
    if receipt["schema"] != SCHEMA or receipt["identity"] != identity:
        raise ValueError("the fold bindings name a different experiment")
    rows = []
    for route, row in receipt["bindings"].items():
        membership, order = _counts(portable, row["values"])
        rows.append({"name": "n4m", "language": LANGUAGES[route], "symbol": row["symbol"],
                     "bindingRoute": route, "implementationType": "binding", "status": "measured",
                     "version": _version(route, row["runtime"]), "nativeCheck": "fail" if membership else "pass",
                     "nativeDelta": {"metric": "Different fold memberships", "value": membership, "tolerance": 0},
                     "note": f"Within-fold order differences: {order}."})
    return rows


def _python(method, params, x, y, groups, version):
    from n4m.roles import method_class

    folds = method_class(method)(**params).split(x, y, groups)
    return [{"train": train.tolist(), "test": test.tolist()} for train, test in folds], {
        "python": platform.python_version(), "package_version": version}


def run(args):
    from benchmarks.cross_binding.run_matched_diagnostic_hosts import library_identity

    root, out = args.preview.resolve(strict=True), args.out.resolve()
    if out.is_relative_to(root):
        raise ValueError("--out must be outside the measured preview")
    out.mkdir()
    library = library_identity(args.library)
    settings = vars(args) | {"node": str(args.node), "library": args.library.resolve(strict=True),
                            "library_sha256": library["sha256"], "expect_wasm_sha256": hashlib.sha256(
                                (args.wasm_package / "n4m.wasm").read_bytes()).hexdigest()}
    if library["git_revision"] != args.revision:
        raise ValueError("the host library and standalone baseline revisions differ")
    index = json.loads((root / "index.json").read_bytes())
    jobs = []
    counts, refused = Counter(), []
    for method, entry in index.items():
        short = method.rpartition(".")[2]
        for case in entry["cases"]:
            if case.get("kind") != "folds":
                continue
            identifier = case["id"]
            try:
                identity, portable, ids, params, x, y, groups = _scope(root, method, case, args.revision)
                if identity["library"] != library["sha256"]:
                    raise ValueError("the fold bindings use another Methods binary")
                use_y = short not in hosts.X_ONLY_METHODS
                data = {"x": x, "y": y, "groups": groups}
                written = hosts.write_inputs(out / "inputs" / method / identifier, data, short,
                                             y=use_y, groups=groups is not None)
                request = {"id": f"{method}/{identifier}", "method_id": method, **written,
                           "params": hosts.typed_params(short, params), "probe": False, "operation": "split"}
                if groups is not None:
                    request["groups_decimal"] = [str(group) for group in groups]
                jobs.append((method, identifier, identity, portable, ids, request, params, x,
                             y if use_y else None, groups))
            except (KeyError, OSError, TypeError, ValueError) as error:
                refused.append({"scope": f"{method}/{identifier}", "reason": str(error)})
    work = out / "work"
    work.mkdir()
    requests = [job[5] for job in jobs]
    drivers = {**hosts.SPLITTER_DRIVERS, "r": "direct_spectral.R"}
    results = {family: hosts.run_family(family, settings, work, requests, drivers=drivers)
               for family, _ in ROUTES.values()}
    for method, identifier, identity, portable, ids, request, params, x, y, groups in jobs:
        bindings = {}
        for route in LANGUAGES:
            try:
                if route == "python":
                    folds, runtime = _python(method, params, x, y, groups, library["version"])
                    symbol = method
                else:
                    family, procedure = ROUTES[route]
                    # The stock typed splitter API accepts a response matrix.
                    # The generated convenience role accepts a single vector.
                    if route == "js_wasm" and request["y_cols"] > 1:
                        procedure = "js-wasm-split-native"
                    symbol = "@nirs4all/methods.splitNative" if procedure == "js-wasm-split-native" else method
                    result = results[family]
                    outcome = next((row for row in result["cases"]
                                    if row["id"] == request["id"] and row.get("route", procedure) == procedure),
                                   {"status": "missing", "reason": "the binding produced no fold result"})
                    if outcome["status"] != "ok":
                        raise ValueError(outcome["reason"])
                    folds, runtime = outcome["folds"], result["runtime"]
                values = [value for fold in host_output(ids, folds) for value in fold["values"]]
                membership, _ = _counts(portable, values)
                bindings[route] = {"values": values, "runtime": runtime, "symbol": symbol}
                counts["fail" if membership else "pass"] += 1
            except (KeyError, RuntimeError, TypeError, ValueError) as error:
                refused.append({"scope": request["id"], "binding": route, "reason": str(error)})
        folder = out / method / identifier
        folder.mkdir(parents=True)
        write_json(folder / FILENAME, {"schema": SCHEMA, "identity": identity, "bindings": bindings})
    write_json(out / "summary.json", {"checks": counts, "refused": refused})
    print(json.dumps({"cases": len(jobs), "checks": counts, "refused": len(refused)}))
    return int(bool(refused) or not jobs or bool(counts["fail"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("preview", "out", "library", "node", "wasm-package", "octave-home", "octave-package",
                 "r-library", "rust-linked", "rust-dynamic"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--timeout", type=int, default=600)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
