# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Publish fixture-bound comparisons without raw arrays or local paths."""

import argparse
import hashlib
import json
import math
from pathlib import Path

VERSION = "nirs4all-methods.anchored-campaign.v1"
R_REFERENCE_REQUIRED = (
    "The reference callable needs a direct R command and a pipeline in the R SDK."
)


def separate_aom_control(case):
    if not case["method"].startswith("aom_pop."):
        return
    controls = set()
    for observations in case["runs"].values():
        for run in observations:
            if run["role"] == "reference" and run["implementation"].startswith(
                "numpy."
            ):
                run["role"] = "control"
                controls.add(run["id"])
    case["comparisons"] = [
        edge
        for edge in case["comparisons"]
        if controls.isdisjoint((edge["left"], edge["right"]))
    ]


def separate_r_proxy(case):
    """Keep Python binding observations and withhold Python-hosted R references."""
    proxies = {
        run["id"]
        for observations in case["runs"].values()
        for run in observations
        if run["role"] == "reference"
        and run["language"].lower() == "python"
        and run["implementation"].startswith(("r_reference.", "kernlab_pls_reference."))
    }
    if not proxies:
        return any(gap["reason"] == R_REFERENCE_REQUIRED for gap in case["gaps"])
    case["runs"] = {
        mode: [run for run in runs if run["id"] not in proxies]
        for mode, runs in case["runs"].items()
    }
    case["comparisons"] = [
        edge
        for edge in case["comparisons"]
        if proxies.isdisjoint((edge["left"], edge["right"]))
    ]
    case["gaps"].append({"reason": R_REFERENCE_REQUIRED})
    return True


def merge_r_prediction_bindings(case, python):
    """Compare the Python held-out predictions with the R cohort's portable C++ outputs."""
    import numpy as np

    from benchmarks.parity_timing._comparator import reference_parity

    for mode, runs in case["runs"].items():
        [anchor] = [run for run in runs if run["role"] == "native"]
        for run in python["runs"].get(mode, ()):
            if run["role"] != "binding" or run["language"].lower() != "python":
                continue
            native, binding = anchor["output"], run["output"]
            if binding["sample_ids"] != native["sample_ids"]:
                raise ValueError(
                    f"{case['scenario']}: the Python and R cohorts predicted on different rows"
                )
            check = reference_parity(
                np.asarray(binding["values"]), np.asarray(native["values"]), 1e-10
            )
            runs.append(run)
            case["comparisons"].append(
                {
                    "mode": mode,
                    "left": run["id"],
                    "right": anchor["id"],
                    "metric": "Relative RMSE",
                    "status": "pass" if check.ok else "fail",
                    "delta": check.rmse_rel,
                    "atol": 1e-10,
                }
            )


def merge_octave_predictions(cases, root):
    import numpy as np

    from benchmarks.parity_timing._comparator import reference_parity

    def load(name):
        return json.loads((root / name).read_bytes())

    for job, cli, sdk in zip(
        load("request.json"), load("cli.json"), load("sdk.json"), strict=True
    ):
        case = cases[(job["method"], job["scenario"], job["fixture_sha256"])]
        if any(
            record.get("matrix_sha256") != job["input_sha256"] for record in (cli, sdk)
        ):
            raise ValueError(
                f"{job['scenario']}: the Octave command and SDK must receive the same operands"
            )
        for mode, record in (("cli", cli), ("sdk", sdk)):
            observations = case["runs"][mode]
            [anchor] = [run for run in observations if run["role"] == "native"]
            old = {run["id"] for run in observations if run["role"] == "reference"}
            if old:
                observations[:] = [run for run in observations if run["id"] not in old]
                case["comparisons"] = [
                    edge
                    for edge in case["comparisons"]
                    if old.isdisjoint((edge["left"], edge["right"]))
                ]
            baseline = anchor["output"]
            if baseline["sample_ids"] != job["query_ids"]:
                raise ValueError(
                    f"{job['scenario']}: the Octave and C++ results contain different held-out samples"
                )
            for arm, role, implementation in (
                ("reference", "reference", "libPLS::ecr (centred calibration)"),
                ("methods", "binding", "n4m · Octave"),
            ):
                result = record[arm]
                identifier = f"{mode}-octave-{arm}"
                values = np.asarray(result["values"]).reshape(len(job["query_ids"]), -1)
                run = {
                    "id": identifier,
                    "mode": mode,
                    "implementation": implementation,
                    "language": "GNU Octave",
                    "role": role,
                    "elapsed_ms": result["elapsed_ms"],
                    "version": f"Octave {record['octave']}",
                    "timing_scope": "Declared calibration folds, full refit and prediction",
                    "output": {
                        "values": values.tolist(),
                        "sample_ids": job["query_ids"],
                        "folds": result["folds"],
                    },
                }
                if role == "binding":
                    run["binding_route"] = "octave"
                if mode == "sdk":
                    sha = hashlib.sha256(
                        Path(job["recipes"][arm]).read_bytes()
                    ).hexdigest()
                    if sha != result["recipe_sha256"]:
                        raise ValueError(
                            f"{job['scenario']}: Octave ran a different pipeline"
                        )
                    run["sdk_execution"] = {
                        "entry_point": "nirs4all.runHostPipeline",
                        "recipe_format": "json",
                        "recipe_sha256": sha,
                    }
                observations.append(run)
                external = role == "reference"
                tolerance = job["tolerance"] if external else 1e-10
                left, right = (anchor, run) if external else (run, anchor)
                check = reference_parity(
                    np.asarray(left["output"]["values"]),
                    np.asarray(right["output"]["values"]),
                    tolerance,
                )
                case["comparisons"].append(
                    {
                        "mode": mode,
                        "left": left["id"],
                        "right": right["id"],
                        "metric": "Relative RMSE",
                        "status": "pass" if check.ok else "fail",
                        "delta": check.rmse_rel,
                        "atol": tolerance,
                        "timing_paired": mode == "sdk",
                    }
                )


def merge_r_libraries(cases, root):
    import numpy as np

    from benchmarks.parity_timing._comparator import reference_parity

    alternative_scope = {
        "models.multiblock.mb_pls": "The stock multiblock covariance fit uses a different block weighting definition.",
        "models.specialized.recursive": "The stock PLS fit uses the full calibration partition instead of the recursive update schedule.",
    }
    raw = {
        mode: json.loads((root / f"{mode}.json").read_bytes())
        for mode in ("cli", "sdk")
    }
    for job in json.loads((root / "request.json").read_bytes()):
        key = job["method"], job["scenario"], job["fixture_sha256"]
        case = cases[key]
        recipe = hashlib.sha256(
            Path(job["recipes"]["reference"]).read_bytes()
        ).hexdigest()
        for mode, observations in case["runs"].items():
            [anchor] = [run for run in observations if run["role"] == "native"]
            row = raw[mode][job["id"]]
            if (
                row["fixture_sha256"] != case["fixture_sha256"]
                or row["query_ids"] != anchor["output"]["sample_ids"]
            ):
                raise ValueError(
                    f"{key}: the R library run used another fixture or sample order"
                )
            actual = row["arms"]["reference"]
            runtime = row["runtime"]
            identifier = f"{mode}-r-library-{job['id']}"
            implementation = runtime["reference_callable"].replace(
                "r_reference.CovarianceMBPLS", "multiblock::mbpls (covariance)"
            )
            run = {
                "id": identifier,
                "mode": mode,
                "implementation": implementation,
                "role": "third_party",
                "language": "R",
                "elapsed_ms": actual["elapsed_ms"],
                "version": runtime["reference_version"],
                "timing_scope": "Declared calibration folds, full refit and prediction",
                "output": {
                    "values": actual["values"],
                    "sample_ids": row["query_ids"],
                    "folds": actual["folds"],
                },
            }
            if mode == "sdk":
                if actual["recipe_sha256"] != recipe:
                    raise ValueError(
                        f"{key}: the R SDK executed different recipe bytes"
                    )
                run["sdk_execution"] = {
                    "entry_point": "nirs4all_r_pipeline_from_recipe / nirs4all_fit / nirs4all_predict",
                    "recipe_format": "json",
                    "recipe_sha256": recipe,
                }
            observations.append(run)
            reason = alternative_scope.get(case["method"])
            tolerance = job["tolerance"]
            check = reference_parity(
                np.asarray(actual["values"]),
                np.asarray(anchor["output"]["values"]),
                tolerance,
            )
            case["comparisons"].append(
                {
                    "mode": mode,
                    "left": identifier,
                    "right": anchor["id"],
                    "metric": "Relative RMSE",
                    "delta": check.rmse_rel,
                    "atol": None if reason else tolerance,
                    "status": "measured" if reason else "pass" if check.ok else "fail",
                    "reason": reason,
                    "timing_paired": mode == "sdk",
                }
            )


def merge_retention_hosts(cases, root):
    from benchmarks.cross_binding.anchored_spectral_hosts import HOSTS
    from benchmarks.cross_binding.pipeline_qualification import compare_retention

    summary = json.loads((root / "summary.json").read_bytes())
    for row in summary["observations"]:
        case = cases[(row["method"], row["scenario"], row["fixture_sha256"])]
        if "runs" not in row:
            case["gaps"].append(
                {"profile": row["variant"], "reason": str(row["reason"])}
            )
            continue
        for run in row["runs"]:
            mode = run["mode"]
            observations = case["runs"][mode]
            [anchor] = [item for item in observations if item["role"] == "native"]
            run["language"] = HOSTS[run["binding_route"].replace("_", "-")]
            outcome = compare_retention(run["output"], anchor["output"])
            observations.append(run)
            case["comparisons"].append(
                {
                    "mode": mode,
                    "left": run["id"],
                    "right": anchor["id"],
                    "metric": "membership differences",
                    "delta": outcome["membership_differences"],
                    "atol": 0,
                    "status": "pass" if outcome["passed"] else "fail",
                }
            )


def merge_fold_hosts(cases, cli, sdk):
    from zipfile import ZipFile

    from benchmarks.cross_binding.anchored_spectral_hosts import HOSTS
    from benchmarks.cross_binding.pipeline_qualification import compare_fold_outputs

    def apply(case, run):
        observations = case["runs"][run["mode"]]
        [anchor] = [item for item in observations if item["role"] == "native"]
        observations.append(run)
        try:
            result = compare_fold_outputs(run["output"], anchor["output"])
        except ValueError as error:
            case["comparisons"].append(
                {
                    "mode": run["mode"],
                    "left": run["id"],
                    "right": anchor["id"],
                    "metric": "Fold output contract",
                    "delta": None,
                    "atol": None,
                    "status": "fail",
                    "reason": str(error),
                    "timing_paired": False,
                }
            )
            return
        for field in ("membership_differences", "order_differences"):
            delta = result[field]
            case["comparisons"].append(
                {
                    "mode": run["mode"],
                    "left": run["id"],
                    "right": anchor["id"],
                    "metric": field.replace("_", " "),
                    "delta": delta,
                    "atol": 0,
                    "status": "pass" if not delta else "fail",
                    "timing_paired": run["mode"] == "cli",
                }
            )

    if cli:
        for row in json.loads((cli / "summary.json").read_bytes())["observations"]:
            case = cases[(row["method"], row["scenario"], row["fixture_sha256"])]
            route = row["binding_route"]
            family = route.replace("_", "-")
            mode = row.get("mode", "cli")
            build = row.get("build", "dev-release")
            if row["status"] != "ok":
                case["gaps"].append(
                    {
                        "profile": f"{family} {mode} {build}",
                        "reason": str(row["reason"]),
                    }
                )
                continue
            apply(
                case,
                {
                    "id": f"{mode}-fold-{family}-{build}",
                    "mode": mode,
                    "implementation": f"n4m · {family}",
                    "language": HOSTS[family],
                    "binding_route": route,
                    "build": build,
                    "role": "binding",
                    "elapsed_ms": row["elapsed_ms"],
                    "timing_scope": row.get(
                        "timing_scope", "Direct binding fold generation"
                    ),
                    "output": row["output"],
                    **(
                        {"sdk_execution": row["sdk_execution"]} if mode == "sdk" else {}
                    ),
                },
            )
    if sdk:
        for index in sorted(sdk.glob("*/comparison-index.json")):
            group = json.loads(index.read_bytes())
            for scope in group["cases"]:
                [row] = [run for run in scope["runs"] if run["mode"] == "in-n4a"]
                with ZipFile(index.parent / row["archive"]) as package:
                    fixture = hashlib.sha256(package.read("dataset.json")).hexdigest()
                    outputs = json.loads(package.read("result.json"))["outputs"]
                runtime = row["runtime"]
                if (
                    fixture != runtime["fixture_dataset_sha256"]
                    or not runtime["leakage_audit"]["passed"]
                ):
                    raise ValueError(
                        f"{scope['id']}: WASM fold receipt failed input or leakage checks"
                    )
                case = cases[(group["method_id"], scope["id"], fixture)]
                apply(
                    case,
                    {
                        "id": "sdk-fold-wasm",
                        "mode": "sdk",
                        "implementation": "n4m · js-wasm",
                        "language": "JavaScript",
                        "binding_route": "js_wasm",
                        "role": "binding",
                        "elapsed_ms": runtime["elapsed_ms"],
                        "timing_scope": runtime["timing_scope"],
                        "sdk_execution": runtime["sdk_execution"],
                        "output": outputs,
                    },
                )


def merge_r_selectors(cases, root):
    from benchmarks.cross_binding.pipeline_qualification import compare_selection

    def load(name):
        return json.loads((root / "recipes" / f"r-reference-{name}.json").read_bytes())

    for job, cli, sdk in zip(load("request"), load("cli"), load("sdk"), strict=True):
        method = job["options"]["method"]
        case = cases[(method, job["scenario"], job["fixture_sha256"])]
        if any("error" in row for row in (cli, sdk)):
            case["gaps"].append(
                {
                    "profile": job["variant"],
                    "reason": str([row.get("error") for row in (cli, sdk)]),
                }
            )
            continue
        recipe = hashlib.sha256(Path(job["recipe"]).read_bytes()).hexdigest()
        if sdk["recipe_sha256"] != recipe:
            raise ValueError(
                f"{job['scenario']}: the R SDK executed different recipe bytes"
            )
        package = job["options"]["package"]
        for mode, record in (("cli", cli), ("sdk", sdk)):
            observations = case["runs"][mode]
            [anchor] = [run for run in observations if run["role"] == "native"]
            result = {**record["values"], "sample_ids": record["sample_ids"]}
            index = len(observations)
            identifier = f"{mode}-r-selector-{index}"
            run = {
                "id": identifier,
                "mode": mode,
                "implementation": f"{package} · {method.removeprefix('selection.')}",
                "role": "third_party",
                "language": "R",
                "elapsed_ms": record["elapsed_ms"],
                "version": record["runtime"]["packages"].get(package),
                "output": result,
                "timing_scope": "Stock variable selection and held-out projection",
            }
            if mode == "sdk":
                run["sdk_execution"] = {
                    "entry_point": "nirs4all_r_pipeline_from_recipe / nirs4all_fit / nirs4all_predict",
                    "recipe_format": "json",
                    "recipe_sha256": recipe,
                }
            observations.append(run)
            delta = compare_selection(result, anchor["output"])[
                "membership_differences"
            ]
            case["comparisons"].append(
                {
                    "mode": mode,
                    "left": identifier,
                    "right": anchor["id"],
                    "metric": "Selected column differences",
                    "delta": delta,
                    "atol": None,
                    "status": "measured",
                    "reason": "The stock package uses its own variable-selection policy.",
                }
            )


def merge_classifier_hosts(cases, root):
    from benchmarks.cross_binding.anchored_spectral_hosts import HOSTS
    from benchmarks.cross_binding.pipeline_qualification import compare_classification

    for row in json.loads((root / "summary.json").read_bytes())["observations"]:
        case = cases[(row["method"], row["scenario"], row["fixture_sha256"])]
        mode, route, build = (row[key] for key in ("mode", "binding_route", "build"))
        family = route.replace("_", "-")
        if row["status"] != "ok":
            case["gaps"].append(
                {"profile": f"{mode} {family} {build}", "reason": row["reason"]}
            )
            continue
        [anchor] = [run for run in case["runs"][mode] if run["role"] == "native"]
        identifier = f"{mode}-classifier-{family}-{build}"
        case["runs"][mode].append(
            {
                **row,
                "id": identifier,
                "role": "binding",
                "implementation": f"n4m · {family}",
                "language": HOSTS[family],
            }
        )
        tolerance = 1e-12
        for field in compare_classification(row["output"], anchor["output"], tolerance):
            labels = "different_labels" in field
            case["comparisons"].append(
                {
                    "mode": mode,
                    "left": identifier,
                    "right": anchor["id"],
                    "metric": "Different class labels"
                    if labels
                    else f"{field['field']} absolute error",
                    "delta": field["different_labels"]
                    if labels
                    else field["maximum_absolute_difference"],
                    "atol": 0 if labels else tolerance,
                    "timing_paired": False,
                    "status": "pass" if field["passed"] else "fail",
                }
            )


def merge_public_regression(cases, inventory, inputs, lanes):
    import numpy as np
    from sklearn.model_selection import KFold

    from benchmarks.cross_binding.anchored_spectral_hosts import HOSTS
    from benchmarks.cross_binding.qualification_fixture_inventory import read_record
    from benchmarks.parity_timing._comparator import reference_parity

    entry_points = {
        "r": "nirs4all::nirs4all_n4a_produce / nirs4all_n4a_predict",
        "octave": "nirs4all.n4aProduce / n4aPredict",
        "js-wasm": "nirs4all.produceN4aNative / predictN4aNative",
        "rust-linked": "nirs4all::produce_n4a_native / predict_n4a_native",
        "rust-dynamic": "nirs4all::produce_n4a_native / predict_n4a_native",
    }
    index = {
        f"{scope['method']}/{scope['scenario']}": next(
            route for route in scope["routes"] if route["route"] == "methods"
        )
        for scope in json.loads((inventory / "manifest.json").read_bytes())["scenarios"]
    }
    for number, row in enumerate(json.loads((inputs / "cases.json").read_bytes())):
        label = row["id"]
        method, scenario = label.split("/", 1)
        route = index[label]
        case = cases[(method, scenario, route["dataset"]["sha256"])]
        dataset = read_record(inventory, route["dataset"])
        recipe = read_record(inventory, route["recipe"])
        prefix = f"{number:03d}"
        source = (inputs / f"{prefix}-recipe.json").read_bytes()
        [step] = json.loads(source)["steps"]
        params = dict(step["params"])
        params.pop("unsafe_flags", None)
        fit_inputs = params.pop("fit_inputs_v1", {})
        if (
            step["method_id"] != method
            or params | fit_inputs != recipe["pipeline"][-1]["params"]
        ):
            raise ValueError(
                f"{label}: native SDK recipe parameters differ from the declared estimator"
            )
        for partition, kind in (("fit", "train"), ("evaluate", "test")):
            prepared = json.loads((inputs / f"{prefix}-{kind}.json").read_bytes())
            part = dataset[partition]
            record = prepared["dataset"]
            if record["sample_ids"] != part["sample_ids"] or not np.array_equal(
                np.asarray(part["x"], dtype=np.float32),
                record["sources"][0]["array"]["values"],
            ):
                raise ValueError(
                    f"{label}: regression SDK {partition} spectra differ from the declared fixture"
                )
            if partition == "fit":
                y = np.asarray(part["y"], dtype=np.float32).reshape(len(part["x"]), -1)
                if not np.array_equal(y, record["y"]["values"]):
                    raise ValueError(
                        f"{label}: regression SDK calibration targets differ"
                    )
                expected = [None] * len(y)
                for fold, (_, validation) in enumerate(
                    KFold(**recipe["pipeline"][0]["params"]).split(y)
                ):
                    for i in validation:
                        expected[i] = f"fold:{fold}"
                if prepared["fold_ids"] != expected:
                    raise ValueError(
                        f"{label}: regression SDK calibration folds differ"
                    )
        for family, mode, build, directory in lanes:
            path = Path(directory) / f"{prefix}-result.json"
            record = json.loads(path.read_bytes())
            if record["id"] != label or record["method"] != method:
                raise ValueError(f"{path}: the result belongs to another fixture")
            if record["status"] != "executed":
                case["gaps"].append(
                    {"profile": f"{mode} {family} {build}", "reason": record["reason"]}
                )
                continue
            [anchor] = [run for run in case["runs"][mode] if run["role"] == "native"]
            ids = anchor["output"]["sample_ids"]
            values = dict(zip(record["sample_ids"], record["values"], strict=True))
            if len(values) != len(record["sample_ids"]) or set(values) != set(ids):
                raise ValueError(
                    f"{label}: regression SDK and C++ predicted on different samples"
                )
            expected = np.asarray(anchor["output"]["values"])
            names = record["target_names"]
            if isinstance(names, str):
                names = [names]
            if names != [f"response:{i}" for i in range(expected.shape[1])]:
                raise ValueError(
                    f"{label}: regression SDK output target identities differ"
                )
            actual = np.asarray(
                [
                    [value[name] for name in names]
                    if isinstance(value, dict)
                    else value
                    for value in (values[sample] for sample in ids)
                ],
                dtype=np.float64,
            ).reshape(expected.shape)
            identifier = f"{mode}-regression-{family}-{build}"
            run = {
                "id": identifier,
                "mode": mode,
                "implementation": f"n4m · {family}",
                "role": "binding",
                "binding_route": family.replace("-", "_"),
                "language": HOSTS[family],
                "build": build,
                "elapsed_ms": record["elapsed_ms"],
                "output": {"sample_ids": ids, "values": actual.tolist()},
                "timing_scope": "Calibration fit and held-out prediction"
                if mode == "cli"
                else "SDK calibration folds, n4a refit and prediction",
            }
            if mode == "sdk":
                archive = path.with_name(f"{prefix}-model.n4a")
                with archive.open("rb") as stream:
                    if (
                        hashlib.file_digest(stream, "sha256").hexdigest()
                        != record["archive_sha256"]
                    ):
                        raise ValueError(
                            f"{label}: the SDK archive differs from the execution record"
                        )
                run["sdk_execution"] = {
                    "entry_point": entry_points[family],
                    "recipe_format": "json",
                    "recipe_sha256": hashlib.sha256(source).hexdigest(),
                }
            case["runs"][mode].append(run)
            tolerance = 1e-10
            parity = reference_parity(actual, expected, tolerance)
            case["comparisons"].append(
                {
                    "mode": mode,
                    "left": identifier,
                    "right": anchor["id"],
                    "metric": "Relative RMSE",
                    "delta": parity.rmse_rel,
                    "atol": tolerance,
                    "timing_paired": mode == "cli",
                    "status": "pass" if parity.ok else "fail",
                }
            )


def project_scope(case):
    scope = {
        key: case[key]
        for key in ("method", "scenario", "fixture_sha256", "revision", "host", "gaps")
    }
    runs = {}
    for mode, observations in case["runs"].items():
        for observation in observations:
            identifier = observation["id"]
            elapsed = observation["elapsed_ms"]
            if (
                identifier in runs
                or mode != observation["mode"]
                or elapsed < 0
                or not math.isfinite(elapsed)
            ):
                raise ValueError(f"Invalid executed run {identifier}")
            run = {
                key: observation[key]
                for key in (
                    "id",
                    "role",
                    "mode",
                    "implementation",
                    "language",
                    "elapsed_ms",
                    "timing_scope",
                )
            }
            for key in ("version", "build", "binding_route"):
                if key in observation:
                    run[key] = observation[key]
            if mode == "sdk":
                receipt = observation["sdk_execution"]
                if (
                    receipt["recipe_format"] not in {"json", "yaml"}
                    or not receipt["entry_point"]
                ):
                    raise ValueError(
                        f"{identifier} has no SDK recipe execution receipt"
                    )
                run["entry_point"] = receipt["entry_point"]
                run["recipe_sha256"] = receipt["recipe_sha256"]
            run["output_sha256"] = hashlib.sha256(
                json.dumps(observation["output"], sort_keys=True).encode()
            ).hexdigest()
            runs[identifier] = run
    native = {
        mode: [
            run["id"]
            for run in runs.values()
            if run["role"] == "native" and run["mode"] == mode
        ]
        for mode in ("cli", "sdk")
    }
    references = {
        mode: [
            (run["language"], run["implementation"])
            for run in runs.values()
            if run["role"] == "reference" and run["mode"] == mode
        ]
        for mode in native
    }
    if any(len(values) > 1 for values in native.values()) or any(
        len(values) > 1 for values in references.values()
    ):
        raise ValueError(f"{scope['method']}/{scope['scenario']} has multiple anchors")
    if references["cli"] != references["sdk"]:
        raise ValueError(
            f"{scope['method']}/{scope['scenario']} used different reference callables"
        )
    scope["comparisons"] = []
    for edge in case["comparisons"]:
        mode = edge["mode"]
        left, right = (runs[edge[key]] for key in ("left", "right"))
        if (
            left["mode"] != mode
            or right["mode"] != mode
            or (left["role"] == "native" and right["role"] != "reference")
            or (
                right["role"] == "native"
                and left["role"] not in {"binding", "variant", "third_party"}
            )
            or (left["id"] not in native[mode] and right["id"] not in native[mode])
        ):
            raise ValueError(
                f"Invalid operands for native parity: {left['id']} versus {right['id']}"
            )
        delta = edge.get("delta", edge.get("max_abs_error"))
        if delta is not None and (not math.isfinite(delta) or delta < 0):
            raise ValueError("Invalid measured delta")
        scope["comparisons"].append(
            {
                "mode": mode,
                "left": left["id"],
                "right": right["id"],
                "metric": edge.get("metric", "Maximum absolute error"),
                "delta": delta,
                "atol": edge.get("atol"),
                "status": edge["status"],
                "reason": edge.get("reason"),
                "timing_paired": edge.get("timing_paired", True),
            }
        )
    scope["runs"] = list(runs.values())
    return scope


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cli-spectra", type=Path)
    parser.add_argument(
        "--sdk-spectra",
        action="append",
        nargs=2,
        default=[],
        metavar=("BINDING", "DIRECTORY"),
    )
    parser.add_argument("--octave-spectra", type=Path)
    parser.add_argument("--octave-prediction", type=Path)
    parser.add_argument("--r-libraries", type=Path)
    parser.add_argument("--r-selectors", type=Path)
    parser.add_argument("--retention-hosts", action="append", type=Path, default=[])
    parser.add_argument("--fold-hosts", action="append", type=Path, default=[])
    parser.add_argument("--classifier-hosts", action="append", type=Path, default=[])
    parser.add_argument(
        "--prediction-fixtures", nargs=2, type=Path, metavar=("INVENTORY", "INPUTS")
    )
    parser.add_argument(
        "--prediction-host",
        nargs=4,
        action="append",
        default=[],
        metavar=("FAMILY", "MODE", "BUILD", "DIRECTORY"),
    )
    parser.add_argument("--wasm-sdk-folds", type=Path)
    parser.add_argument(
        "--spectral-variant",
        action="append",
        nargs=5,
        default=[],
        metavar=(
            "BINDING",
            "BUILD",
            "LIBRARY_SHA256",
            "CLI_DIRECTORY",
            "SDK_DIRECTORY",
        ),
    )
    parser.add_argument("campaign", nargs="+", type=Path)
    args = parser.parse_args()
    cases = {}
    python_r_proxies = {}
    for campaign in args.campaign:
        for path in sorted(campaign.glob("[0-9][0-9][0-9][0-9].json")):
            case = json.loads(path.read_bytes())
            key = case["method"], case["scenario"], case["fixture_sha256"]
            separate_aom_control(case)
            if separate_r_proxy(case):
                python_r_proxies[key] = case
                continue
            if key in cases:
                previous = cases[key]
                if previous["comparisons"] and case["comparisons"]:
                    raise ValueError(f"Duplicate measured fixture {key}")
                if previous["comparisons"]:
                    continue
            cases[key] = case
    for key, python in python_r_proxies.items():
        case = cases.get(key)
        if not case or not case["comparisons"]:
            cases[key] = python
        elif any(
            run["role"] == "reference" and run["language"] == "R"
            for run in case["runs"]["cli"]
        ):
            merge_r_prediction_bindings(case, python)
        else:
            raise ValueError(f"Duplicate measured fixture {key}")
    if not cases:
        parser.error("The campaign contains no fixtures")
    if args.octave_prediction:
        merge_octave_predictions(cases, args.octave_prediction)
    if args.r_libraries:
        merge_r_libraries(cases, args.r_libraries)
    if args.r_selectors:
        merge_r_selectors(cases, args.r_selectors)
    for directory in args.retention_hosts:
        merge_retention_hosts(cases, directory)
    for directory in args.fold_hosts:
        merge_fold_hosts(cases, directory, None)
    if args.wasm_sdk_folds:
        merge_fold_hosts(cases, None, args.wasm_sdk_folds)
    for directory in args.classifier_hosts:
        merge_classifier_hosts(cases, directory)
    if args.prediction_host:
        if not args.prediction_fixtures:
            parser.error("--prediction-host requires --prediction-fixtures")
        merge_public_regression(cases, *args.prediction_fixtures, args.prediction_host)
    if (
        args.cli_spectra
        or args.sdk_spectra
        or args.octave_spectra
        or args.spectral_variant
    ):
        from benchmarks.cross_binding.anchored_spectral_hosts import merge_hosts

        merge_hosts(
            cases.values(),
            args.cli_spectra,
            [(name, Path(path)) for name, path in args.sdk_spectra],
            args.octave_spectra,
            [
                (family, build, sha, Path(cli), Path(sdk))
                for family, build, sha, cli, sdk in args.spectral_variant
            ],
        )
    args.out.write_text(
        json.dumps(
            {
                "schema": VERSION,
                "scopes": [project_scope(case) for case in cases.values()],
            },
            separators=(",", ":"),
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
