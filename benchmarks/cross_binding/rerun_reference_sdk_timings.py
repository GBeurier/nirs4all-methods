#!/usr/bin/env python3
# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Rerun the unresolved R and Octave timing pairs on their recorded fixtures."""

import argparse
import gzip
import json
import os
import subprocess
from copy import deepcopy
from pathlib import Path
from statistics import median

import numpy as np

from benchmarks.cross_binding.pair_reference_sdk_timings import (
    SCHEMA,
    SDK_ENTRY_POINTS,
    json_bytes,
    sha256,
)
from benchmarks.cross_binding.qualification_fixture_inventory import read_record

DRIVERS = Path(__file__).with_name("qualification_drivers")
R_OPERATIONS = {"folds", "selection", "classification"}
PYTHON_MIXTURES = {"augmentation.mixup.local_mixup", "augmentation.mixup.mixup"}


def unresolved(campaign, previous):
    covered = {
        (case["method"], case["fixture"], case["fixture_sha256"], pair["reference"])
        for case in previous["cases"]
        for pair in case["pairs"]
    }
    for case in campaign["scopes"]:
        key = case["method"], case["scenario"], case["fixture_sha256"]
        for reference in case["runs"]:
            if reference["mode"] != "sdk" or reference["role"] != "reference":
                continue
            if (*key, reference["id"]) in covered:
                continue
            language = reference["language"].casefold()
            if reference.get("entry_point") == SDK_ENTRY_POINTS["r"]:
                language = "r"
            if language not in {"r", "gnu octave"} and key[0] not in PYTHON_MIXTURES:
                continue
            bindings = [
                run
                for run in case["runs"]
                if run["role"] == "binding"
                and run["mode"] == "sdk"
                and run["language"].casefold() == language
                and run.get("build") in {None, "dev-release"}
            ]
            if bindings:
                binding = next(
                    (run for run in bindings if run.get("build") == "dev-release"),
                    bindings[0],
                )
                yield key, reference, binding, language


def requests(paths, key):
    by_digest = {}
    for path in paths:
        for job in json.loads(path.read_bytes()):
            recipe = key(job)
            if recipe and Path(recipe).is_file():
                by_digest[sha256(Path(recipe).read_bytes()), job["scenario"]] = job
    return by_digest


def fixture_records(manifests):
    result = {}
    for manifest in manifests:
        for scope in json.loads(manifest.read_bytes())["scenarios"]:
            route = next(
                (route for route in scope["routes"] if route["route"] == "methods"),
                None,
            )
            if route:
                key = scope["method"], scope["scenario"], route["dataset"]["sha256"]
                result.setdefault(key, (manifest.parent, route))
    return result


def r_jobs(items, fixtures, originals, output):
    for key, reference, binding, language in items:
        old = originals.get((reference["recipe_sha256"], key[1]))
        if (
            language != "r"
            or old is None
            or old["operation"] not in R_OPERATIONS
            or key not in fixtures
        ):
            continue
        root, route = fixtures[key]
        inputs = read_record(root, route["dataset"])
        fit, query = inputs["fit"], inputs["evaluate"]
        np.testing.assert_array_equal(
            old["x"], np.asarray(fit["x"], dtype=np.float32).astype(float)
        )
        np.testing.assert_array_equal(
            old["y"], np.asarray(fit["y"], dtype=np.float32).ravel().astype(float)
        )
        if "query" in old:
            np.testing.assert_array_equal(
                old["query"], np.asarray(query["x"], dtype=np.float32).astype(float)
            )
        if (
            old["fit_ids"] != fit["sample_ids"]
            or old["query_ids"] != query["sample_ids"]
        ):
            raise ValueError(
                f"Reference job used other sample identities for {key[:2]}"
            )
        recipe = read_record(root, route["recipe"])
        node = recipe["pipeline"][-1 if old["operation"] == "classification" else 0]
        binding_options = {
            "constructor": "n4m_" + key[0].rsplit(".", 1)[-1],
            "parameters": node["params"],
            "fold_ids": fit.get("fold_ids"),
        }
        pair_recipe = output / f"r-binding-{sha256(json_bytes(key))[:16]}.json"
        pair_recipe.write_bytes(
            json_bytes(
                {
                    "pipeline": [
                        {
                            "model": {
                                "class": "r.qualification.methods",
                                "params": binding_options,
                            }
                        }
                    ]
                }
            )
        )
        yield (
            (key, reference, binding, language),
            {
                **old,
                "binding_recipe": str(pair_recipe),
                "binding_options": binding_options,
            },
        )


def cox_jobs(items, fixtures, recipes, output):
    from benchmarks.cross_binding.run_diagnostic_qualification import decode_tensor

    originals = {sha256(path.read_bytes()): path for path in recipes}
    for key, reference, binding, language in items:
        path = originals.get(reference["recipe_sha256"])
        if key[0] != "models.heads.pls_cox" or path is None or key not in fixtures:
            continue
        root, route = fixtures[key]
        inputs = read_record(root, route["dataset"])
        fit, query = inputs["fit"], inputs["evaluate"]
        outcomes = decode_tensor(fit["y"])
        options = json.loads(path.read_bytes())["pipeline"][0]["model"]["params"]
        if options["event_sample_ids"] != fit["sample_ids"]:
            raise ValueError(f"Cox event identities differ for {key[:2]}")
        np.testing.assert_array_equal(options["events"], outcomes[:, 1])
        node = read_record(root, route["recipe"])["pipeline"][0]
        binding_options = {
            "constructor": "n4m_pls_cox",
            "parameters": node["parameters"],
        }
        pair_recipe = output / f"r-binding-{sha256(json_bytes(key))[:16]}.json"
        pair_recipe.write_bytes(
            json_bytes(
                {
                    "pipeline": [
                        {
                            "model": {
                                "class": "r.qualification.methods",
                                "params": binding_options,
                            }
                        }
                    ]
                }
            )
        )
        yield (
            (key, reference, binding, "r"),
            {
                "scenario": key[1],
                "operation": "survival",
                "recipe": str(path),
                "options": options,
                "x": decode_tensor(fit["x"]).tolist(),
                "y": outcomes[:, 0].tolist(),
                "query": decode_tensor(query["x"]).tolist(),
                "fit_ids": fit["sample_ids"],
                "query_ids": query["sample_ids"],
                "folds": [],
                "binding_recipe": str(pair_recipe),
                "binding_options": binding_options,
                "reference_source": str(DRIVERS / "r_pls_cox_reference.R"),
            },
        )


def octave_jobs(items, fixtures, originals, output):
    for key, reference, binding, language in items:
        old = originals.get((reference["recipe_sha256"], key[1]))
        if language != "gnu octave" or old is None or key not in fixtures:
            continue
        if (
            old["fixture_sha256"] != key[2]
            or sha256(Path(old["input_path"]).read_bytes()) != old["input_sha256"]
        ):
            raise ValueError(f"Octave input mismatch for {key[:2]}")
        job = {
            **old,
            "recipes": dict(old["recipes"]),
            "parameters": dict(old["parameters"]),
        }
        if "methods" not in job["recipes"]:
            root, route = fixtures[key]
            params = read_record(root, route["recipe"])["pipeline"][0]["params"]
            pair_recipe = output / f"octave-binding-{sha256(json_bytes(key))[:16]}.json"
            pair_recipe.write_bytes(
                json_bytes(
                    {
                        "pipeline": [
                            {
                                "operator": "octave.qualification.methods",
                                "params": params,
                            }
                        ]
                    }
                )
            )
            job["recipes"]["methods"] = str(pair_recipe)
            job["parameters"]["methods"] = params
        yield (key, reference, binding, language), job


def run_jobs(output, family, jobs, command, env=None):
    if not jobs:
        return []
    request, response = (
        output / f"{family}-{part}.json" for part in ("request", "response")
    )
    request.write_bytes(json_bytes([job for _, job in jobs]))
    if env is None:
        command = [*command, str(request), str(response)]
    else:
        env = {
            **env,
            "N4M_TIMING_REQUEST": str(request),
            "N4M_TIMING_RESPONSE": str(response),
        }
    with (output / f"{family}.log").open("w") as log:
        subprocess.run(
            command, env=env, check=True, stdout=log, stderr=subprocess.STDOUT
        )
    return json.loads(response.read_bytes())


def collect(jobs, results):
    cases, failures = [], []
    for (identity, job), measured in zip(jobs, results, strict=True):
        key, reference, binding, language = identity
        if "error" in measured:
            failures.append(
                {"method": key[0], "fixture": key[1], "reason": measured["error"]}
            )
            continue
        is_r = language == "r"
        binding_path = job["binding_recipe"] if is_r else job["recipes"]["methods"]
        ref_path = job["recipe"] if is_r else job["recipes"]["reference"]
        paths = {"reference": ref_path, "binding": binding_path}
        digests = {
            role: sha256(Path(path).read_bytes()) for role, path in paths.items()
        }
        if is_r:
            expected_ids = (
                job["fit_ids"] if job["operation"] == "folds" else job["query_ids"]
            )
            if measured["sample_ids"] != expected_ids:
                raise ValueError(f"Sample identity mismatch for {key[:2]}")
        elif measured["matrix_sha256"] != job["input_sha256"]:
            raise ValueError(f"Octave processed a different fixture for {key[:2]}")
        trials = {role: [] for role in paths}
        for pair in measured["pairs"]:
            for role, observation in pair.items():
                if observation["recipe_sha256"] != digests[role]:
                    raise ValueError(f"Recipe identity mismatch for {key[:2]}")
                trials[role].append(observation["elapsed_ms"])
            left, right = (pair[role]["values"] for role in ("binding", "reference"))
            if job["operation"] == "selection":
                equal = left["selected_columns"] == right[
                    "selected_columns"
                ] and np.array_equal(left["values"], right["values"])
            elif job["operation"] == "classification":
                equal = np.array_equal(
                    np.argmax(left, axis=1), np.argmax(right, axis=1)
                )
            elif job["operation"] == "folds":
                equal = np.array_equal(np.asarray(left) > 0, np.asarray(right) > 0)
            elif key[0] == "preprocessing.baselines.beads":
                equal = np.max(np.abs(np.asarray(left) - np.asarray(right))) <= 1e-3
            else:
                equal = np.allclose(left, right, atol=1e-8, rtol=1e-8)
            if not equal:
                break
        else:
            if all(
                len(values) == 3 and np.isfinite(values).all() and min(values) > 0
                for values in trials.values()
            ):
                cases.append(
                    {
                        "method": key[0],
                        "fixture": key[1],
                        "fixture_sha256": key[2],
                        "pairs": [
                            {
                                "reference": reference["id"],
                                "binding": binding["id"],
                                "reference_recipe": digests["reference"],
                                "binding_recipe": digests["binding"],
                                "sdk": "R" if is_r else "GNU Octave",
                                "entry_point": SDK_ENTRY_POINTS[language],
                                "timing_scope": "Declared pipeline execution through the public host SDK",
                                "reference_ms": median(trials["reference"]),
                                "binding_ms": median(trials["binding"]),
                                "samples": 3,
                            }
                        ],
                    }
                )
                continue
        failures.append(
            {
                "method": key[0],
                "fixture": key[1],
                "reason": "Rerun outputs or timing samples did not match",
            }
        )
    return cases, failures


def rerun_mixtures(items, manifests):
    from benchmarks.cross_binding.run_mixup_qualification import (
        compare_mixtures,
        sdk_mixture,
    )

    requested = {
        key: (reference, binding)
        for key, reference, binding, _ in items
        if key[0] in PYTHON_MIXTURES
    }
    for manifest in manifests:
        for case in json.loads(manifest.read_bytes())["scenarios"]:
            if case["method"] not in PYTHON_MIXTURES:
                continue
            routes = {route["route"]: route for route in case["routes"]}
            key = (
                case["method"],
                case["scenario"],
                routes["methods"]["dataset"]["sha256"],
            )
            if (
                key not in requested
                or routes["reference"]["dataset"]["sha256"] != key[2]
            ):
                continue
            reference, binding = requested.pop(key)
            root = manifest.parent
            inputs = read_record(root, routes["methods"]["dataset"])
            recipes = {
                arm: read_record(root, routes[route]["recipe"])
                for arm, route in (("binding", "methods"), ("reference", "reference"))
            }
            trials = {arm: [] for arm in recipes}
            recipe_digests = {}
            for i in range(4):
                outputs = {}
                for arm in (
                    ("reference", "binding") if i % 2 == 0 else ("binding", "reference")
                ):
                    result, receipt, elapsed = sdk_mixture(
                        key[1], inputs, deepcopy(recipes[arm])
                    )
                    outputs[arm] = result
                    if i:
                        trials[arm].append(elapsed)
                        recipe_digests[arm] = receipt["sdk_execution"]["recipe_sha256"]
                comparison = compare_mixtures(
                    outputs["binding"], outputs["reference"], case["tolerance"] or 1e-8
                )
                if comparison["status"] != "pass":
                    raise ValueError(f"Mixture outputs differ for {key[:2]}")
            yield {
                "method": key[0],
                "fixture": key[1],
                "fixture_sha256": key[2],
                "pairs": [
                    {
                        "reference": reference["id"],
                        "binding": binding["id"],
                        "reference_recipe": recipe_digests["reference"],
                        "binding_recipe": recipe_digests["binding"],
                        "sdk": "Python",
                        "entry_point": SDK_ENTRY_POINTS["python"],
                        "timing_scope": "Declared pipeline execution through the public host SDK",
                        "reference_ms": median(trials["reference"]),
                        "binding_ms": median(trials["binding"]),
                        "samples": 3,
                    }
                ],
            }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("campaign", "previous", "out"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    for arg in ("manifest", "r-request", "octave-request", "cox-recipe"):
        parser.add_argument(f"--{arg}", type=Path, action="append", default=[])
    parser.add_argument("--rscript", default="Rscript")
    parser.add_argument("--octave", default="octave-cli")
    parser.add_argument("--octave-path", type=Path, action="append", default=[])
    parser.add_argument("--python-mixture", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    raw = args.campaign.read_bytes()
    previous = json.loads(gzip.decompress(args.previous.read_bytes()))
    if previous["schema"] != SCHEMA or previous["campaign_sha256"] != sha256(raw):
        raise ValueError("The existing pairs name a different reference campaign")
    items = list(unresolved(json.loads(gzip.decompress(raw)), previous))
    fixtures = fixture_records(args.manifest)
    r = list(
        r_jobs(
            items,
            fixtures,
            requests(args.r_request, lambda job: job["recipe"]),
            args.out,
        )
    )
    r.extend(cox_jobs(items, fixtures, args.cox_recipe, args.out))
    octave = list(
        octave_jobs(
            items,
            fixtures,
            requests(args.octave_request, lambda job: job["recipes"].get("reference")),
            args.out,
        )
    )
    r_results = run_jobs(
        args.out,
        "r",
        r,
        [
            args.rscript,
            "--vanilla",
            str(DRIVERS / "r_split_class_reference.R"),
            "paired-sdk",
        ],
    )
    octave_env = {
        **os.environ,
        "OCTAVE_PATH": os.pathsep.join(map(str, [*args.octave_path, DRIVERS])),
    }
    octave_results = run_jobs(
        args.out,
        "octave",
        octave,
        [
            args.octave,
            "--quiet",
            "--norc",
            "--no-history",
            "--eval",
            'octave_reference("paired-sdk", getenv("N4M_TIMING_REQUEST"), getenv("N4M_TIMING_RESPONSE"))',
        ],
        octave_env,
    )
    for jobs, results in ((r, r_results), (octave, octave_results)):
        cases, failures = collect(jobs, results)
        previous["cases"].extend(cases)
        for failure in failures:
            print(failure)
        print(f"Qualified {len(cases)} of {len(jobs)} rerun pairs")
    if args.python_mixture:
        mixtures = list(rerun_mixtures(items, args.manifest))
        previous["cases"].extend(mixtures)
        print(f"Qualified {len(mixtures)} Python mixture pairs")
    (args.out / "reference-sdk-timings.json.gz").write_bytes(
        gzip.compress(json_bytes(previous) + b"\n", mtime=0)
    )


if __name__ == "__main__":
    main()
