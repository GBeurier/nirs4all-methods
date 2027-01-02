#!/usr/bin/env python3
# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Recover same-SDK timing pairs from the reference campaign's executed recipes."""

import argparse
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path

SCHEMA = "nirs4all-methods.reference-sdk-timings.v1"
SDK_ENTRY_POINTS = {
    "python": "nirs4all.run",
    "r": "nirs4all::nirs4all_run / nirs4all::nirs4all_predict",
    "gnu octave": "nirs4all.run",
}
OPERATOR_SLOTS = {
    "augmenter",
    "estimator",
    "exclude",
    "model",
    "operator",
    "split",
    "splitter",
    "transformer",
}
BRIDGED_OPERATORS = {
    "preprocessing.resampling.resampler": {
        "benchmarks.cross_binding.run_transform_qualification.MethodsSdkResampler",
    },
    "filters.composite": {
        "benchmarks.cross_binding.run_filter_qualification.CompositeSampleFilter",
        "benchmarks.cross_binding.sdk_operators.CompositeSampleFilter",
    },
    "preprocessing.signal_conversion.splice_correction": {
        "benchmarks.cross_binding.sdk_operators.MethodsSdkSplice",
        "benchmarks.cross_binding.run_transform_qualification.MethodsSdkSplice",
    },
}
ROLE_PARAMETERS = {
    "benchmarks.cross_binding.run_selector_qualification.MeasuredSelector": "role",
    "benchmarks.cross_binding.run_classification_qualification.QualifiedClassifier": "operand",
}
MULTIBLOCK_OPERATORS = {
    "models.multiblock.on_pls": {("pls4all.on_pls_fit", "OnPLS.estimators.OnPLS")},
    "models.multiblock.so_pls": {
        ("pls4all.so_pls_fit", "numpy.sopls_holdout"),
        ("n4m.roles.SOPLS", "numpy.sopls_holdout"),
    },
}


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def json_bytes(data):
    return json.dumps(data, sort_keys=True, ensure_ascii=False).encode()


def is_methods_operator(value, method):
    operator = value.get("class", "") if isinstance(value, dict) else value
    return isinstance(operator, str) and (
        operator.startswith("n4m.outlier_detection.")
        or operator
        in (
            {
                f"n4m:{method}",
                "Methods Python binding",
            }
            | BRIDGED_OPERATORS.get(method, set())
        )
    )


def reference_operator(value):
    if isinstance(value, dict):
        return "class" in value or "function" in value
    return isinstance(value, str) and value.startswith(
        (
            "sklearn.",
            "numpy.",
            "scipy.",
            "benchmarks.cross_binding.run_transform_qualification.",
        )
    )


def same_equal_blocks(binding, reference, method):
    if (
        not method.startswith("models.multiblock.")
        or "estimator" not in binding
        or "estimator" not in reference
    ):
        return False
    name = "fit_operands" if "fit_operands" in binding else "fit_inputs"
    native = binding.get(name)
    if (
        not isinstance(native, dict)
        or set(native) != {"blocks"}
        or reference.get(name) != {}
    ):
        return False
    blocks = native["blocks"]
    estimator = reference["estimator"]
    if (
        not isinstance(estimator, dict)
        or estimator.get("class")
        != "benchmarks.cross_binding.run_prediction_qualification.LatentReference"
    ):
        return False
    params = estimator.get("params", {})
    if params.get("symbol") not in {
        "r_reference.CovarianceMBPLS",
        "r_reference.StandardizedMBPLS",
        "numpy_reference.ROSA",
    }:
        return False
    count = params.get("parameters", {}).get("n_blocks")
    if not blocks or count != len(blocks):
        return False
    # Both reference callables use registry._split_into_blocks, assigning the
    # remainder to the last block.
    width = sum(blocks)
    uniform, remainder = divmod(width, count)
    return blocks == [uniform] * (count - 1) + [uniform + remainder]


def substitutions(binding, reference, method, slot=None):
    """Count verified operator substitutions or refuse unmatched pipeline configuration."""
    if binding == reference:
        return 0
    if (
        slot in OPERATOR_SLOTS
        and is_methods_operator(binding, method)
        and reference_operator(reference)
    ):
        return 1
    if (
        slot == "operator"
        and isinstance(binding, str)
        and isinstance(reference, str)
        and (
            binding.startswith("n4m.roles.")
            or (binding, reference) in MULTIBLOCK_OPERATORS.get(method, ())
        )
    ):
        return 1
    if slot == "step" and isinstance(binding, dict) and isinstance(reference, dict):
        operator = binding.get("operator", "")
        common = set(binding) - {"operator", "params"}
        if (
            binding.keys() == reference.keys()
            and binding.get("method") == method
            and operator.startswith(
                ("n4m.roles.", "n4m._impl.", "n4m._spectral_encoding.")
            )
            and isinstance(reference.get("operator"), str)
            and all(binding[key] == reference[key] for key in common)
        ):
            return 1
    if (
        slot == "model"
        and isinstance(binding, dict)
        and isinstance(reference, dict)
        and (binding.get("class"), reference.get("class"))
        == ("r.qualification.methods", "r.qualification.reference")
    ):
        return 1 if binding.get("params", {}).get("method") == method else None
    if isinstance(binding, dict) and isinstance(reference, dict):
        wrapper = binding.get("class")
        if (
            slot in {"model", "split"}
            and method == "splitters.kmeans"
            and (
                wrapper
                == "benchmarks.cross_binding.run_splitter_qualification.XOnlyMethodsSplitter"
                and reference.get("class")
                == "benchmarks.cross_binding.run_splitter_qualification.IndependentSplitter"
                and is_methods_operator(
                    binding.get("params", {}).get("splitter"), method
                )
                and reference.get("params", {}).get("method") == "kmeans"
            )
        ):
            left = binding["params"]["splitter"]["params"]
            right = reference["params"]["params"]
            return (
                1
                if all(right.get(key) == value for key, value in left.items())
                else None
            )
        role = ROLE_PARAMETERS.get(wrapper)
        if role and reference.get("class") == wrapper:
            left = binding.get("params", {})
            right = reference.get("params", {})
            if left.get(role) == "binding" and right.get(role) == "reference":
                return (
                    1
                    if {key: value for key, value in left.items() if key != role}
                    == {key: value for key, value in right.items() if key != role}
                    else None
                )
        if slot == "params" and same_equal_blocks(binding, reference, method):
            reference = {**reference, **{key: binding[key] for key in ("fit_inputs", "fit_operands") if key in binding}}
    if slot == "node" and isinstance(binding, str) and isinstance(reference, str):
        try:
            binding, reference = json.loads(binding), json.loads(reference)
        except ValueError:
            return None
        if (
            isinstance(binding, dict)
            and isinstance(reference, dict)
            and binding.get("implementation") == "Methods Python binding"
            and reference.get("implementation")
        ):
            left = {
                key: value for key, value in binding.items() if key != "implementation"
            }
            right = {
                key: value
                for key, value in reference.items()
                if key != "implementation"
            }
            if right.get("reference_runtime") == "current-sdk":
                right.pop("reference_runtime")
            return 1 if left == right else None
    if (
        isinstance(binding, dict)
        and isinstance(reference, dict)
        and binding.keys() == reference.keys()
    ):
        changes = [
            substitutions(binding[key], reference[key], method, key) for key in binding
        ]
    elif (
        isinstance(binding, list)
        and isinstance(reference, list)
        and len(binding) == len(reference)
    ):
        changes = [
            substitutions(left, right, method, "model")
            for left, right in zip(binding, reference)
        ]
    else:
        return None
    return None if any(change is None for change in changes) else sum(changes)


def plain_names(value):
    """A recipe as the SDK records it, with plain dictionaries, and with the method identifier for a class of ``n4m.roles``."""
    if isinstance(value, list):
        return [plain_names(item) for item in value]
    if not isinstance(value, dict):
        return value
    if value.keys() == {"dict"}:
        return {key: plain_names(item) for key, item in value["dict"]}
    value = {key: plain_names(item) for key, item in value.items()}
    name = value.get("class")
    if isinstance(name, str):
        name = name.removeprefix("python:")
        if name.startswith("n4m.roles."):
            from n4m import roles

            name = f"n4m:{getattr(roles, name.removeprefix('n4m.roles.'))._method_id}"
        value["class"] = name
    return value


def executed_recipe(run, recipes=None):
    receipt = run.get("sdk_execution", {})
    recipe = receipt.get("recipe")
    if not isinstance(recipe, str) and recipes is not None:
        recipe = recipes.get(receipt.get("recipe_sha256"))
    if not isinstance(recipe, str) or receipt.get("recipe_format") != "json":
        return None
    if sha256(recipe.encode()) != receipt.get("recipe_sha256"):
        return None
    return plain_names(json.loads(recipe))


def published_operand(published, original):
    """Link an execution receipt to the exact operand in the published campaign."""
    return (
        published["id"] == original["id"]
        and published["implementation"] == original["implementation"]
        and published["language"].casefold() == original["language"].casefold()
        and published["elapsed_ms"] == original["elapsed_ms"]
        and published["timing_scope"] == original["timing_scope"]
        and published.get("build") == original.get("build")
        and published.get("recipe_sha256")
        == original.get("sdk_execution", {}).get("recipe_sha256")
        and published["output_sha256"]
        == sha256(json.dumps(original["output"], sort_keys=True).encode())
    )


def read_r_job_recipes(paths):
    """Index only the two executed recipes from each R timing job."""
    recipes, pairs = {}, set()
    for path in paths:
        for job in json.loads(path.read_bytes()):
            digests = []
            for arm in ("methods", "reference"):
                raw = Path(job["recipes"][arm]).read_bytes()
                digest = sha256(raw)
                recipes[digest] = raw.decode()
                digests.append(digest)
            pairs.add((job["method"], job["scenario"], job["fixture_sha256"], *digests))
    return recipes, pairs


def recover_pairs(campaign, directories, r_jobs=()):
    recipes, r_pairs = read_r_job_recipes(r_jobs)
    published = {
        (case["method"], case["scenario"], case["fixture_sha256"]): case
        for case in campaign["scopes"]
    }
    pairs = defaultdict(dict)
    for directory in directories:
        for path in sorted(directory.glob("[0-9][0-9][0-9][0-9].json")):
            original = json.loads(path.read_bytes())
            key = original["method"], original["scenario"], original["fixture_sha256"]
            case = published.get(key)
            if case is None or case["host"] != original["host"]:
                continue
            measured = {run["id"]: run for run in original["runs"].get("sdk", ())}
            candidates = []
            for run in case["runs"]:
                if run["mode"] != "sdk" or run["role"] not in {"binding", "reference"}:
                    continue
                entry_point = SDK_ENTRY_POINTS.get(run["language"].casefold())
                if not entry_point or run.get("entry_point") != entry_point:
                    continue
                original_run = measured.get(run["id"])
                if original_run is None or not published_operand(run, original_run):
                    continue
                recipe = executed_recipe(original_run, recipes)
                if recipe is not None and run["elapsed_ms"] > 0:
                    candidates.append((run, recipe))
            for reference, ref_recipe in candidates:
                if reference["role"] != "reference":
                    continue
                eligible = [
                    binding
                    for binding, binding_recipe in candidates
                    if binding["role"] == "binding"
                    and binding.get("build") in {None, "dev-release", "analysis-all"}
                    and binding["language"].casefold()
                    == reference["language"].casefold()
                    and binding["entry_point"] == reference["entry_point"]
                    and binding["timing_scope"] == reference["timing_scope"]
                    and (
                        binding["language"].casefold() != "r"
                        or (*key, binding["recipe_sha256"], reference["recipe_sha256"])
                        in r_pairs
                    )
                    and substitutions(binding_recipe, ref_recipe, key[0]) == 1
                ]
                if len(eligible) == 1:
                    binding = eligible[0]
                    pair = {
                        "reference": reference["id"],
                        "binding": binding["id"],
                        "reference_recipe": reference["recipe_sha256"],
                        "binding_recipe": binding["recipe_sha256"],
                    }
                    previous = pairs[key].setdefault(reference["id"], pair)
                    if previous != pair:
                        raise ValueError(f"Conflicting paired executions for {key[:2]}")
    return [
        {
            "method": method,
            "fixture": fixture,
            "fixture_sha256": digest,
            "pairs": list(by_ref.values()),
        }
        for (method, fixture, digest), by_ref in sorted(pairs.items())
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--r-jobs", type=Path, action="append", default=[])
    parser.add_argument("directories", type=Path, nargs="+")
    args = parser.parse_args()
    raw = args.campaign.read_bytes()
    cases = recover_pairs(
        json.loads(gzip.decompress(raw)), args.directories, args.r_jobs
    )
    data = {"schema": SCHEMA, "campaign_sha256": sha256(raw), "cases": cases}
    args.out.write_bytes(gzip.compress(json_bytes(data) + b"\n", mtime=0))


if __name__ == "__main__":
    main()
