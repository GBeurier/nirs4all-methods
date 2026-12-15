# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Publish fixture-bound comparisons without raw arrays or local paths."""

import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

from benchmarks.cross_binding import fixture_domain, reference_model
from benchmarks.cross_binding.qualification_validation import (
    POLICY,
    qualified_edge,
    reference_pair_edge,
)
from benchmarks.cross_binding.sdk_diagnostic_supplements import SIGNAL

VERSION = "nirs4all-methods.anchored-campaign.v2"
# v1 records name secondary references "third_party" and carry no relations or
# reference-versus-reference rows. Readers upgrade them with reference_model.upgrade_scope.
LEGACY_VERSIONS = frozenset({"nirs4all-methods.anchored-campaign.v1"})
R_REFERENCE_REQUIRED = (
    "The reference callable needs a direct R command and a pipeline in the R SDK."
)
UNVERIFIED_CPP_TIMINGS = {
    "Calibration fit and held-out projection",
    "C++ operation and ordered output capture",
    "C++ splitter invocation and fold observation",
    "Declared calibration folds, full refit and prediction",
}
UNPAIRED_TIMING_BOUNDARIES = (
    "including C++ subprocess startup",
    "matched timing boundary not attested",
    "reads precomputed ",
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


def identify_r_selector_reference(case):
    """Label R reference runs and identify the typed selector driver's library."""
    from benchmarks.cross_binding.selector_library_evidence import CANONICAL_CALLABLES

    cli, sdk = (
        next((run for run in case["runs"].get(mode, ()) if run["role"] == "reference"), None)
        for mode in ("cli", "sdk")
    )
    if sdk is None:
        return
    symbol = sdk["implementation"]
    entry_point = sdk.get("sdk_execution", {}).get("entry_point", "")
    r_sdk = entry_point.removeprefix("nirs4all::").startswith(
        ("nirs4all_r_pipeline_from_recipe", "nirs4all_n4a_produce")
    )
    r_splitter = symbol.lower().startswith(("prospectr", "twinning"))
    if not (r_splitter or (r_sdk and ("::" in symbol or symbol in CANONICAL_CALLABLES))):
        return
    matching = (cli, sdk) if cli is not None and cli["implementation"] == symbol else (sdk,)
    for run in matching:
        run["language"] = "R"
        if r_sdk and symbol in CANONICAL_CALLABLES:
            run["implementation"] = f"{CANONICAL_CALLABLES[symbol]} ({symbol})"


def canonical_scopes(cases):
    """Keep supervised interval selection under its dedicated registry identifier."""
    for (method, scenario, fixture), case in cases.items():
        if method == "selection.interval":
            selector = cases.get(("selection.interval_select", scenario, fixture))
            if selector is not None:
                # The earlier catalog also used selection.interval for this
                # supervised selector. Both receipts must match before it is dropped.
                outputs = [
                    {
                        (mode, run["role"]): run["output"]
                        for mode, observations in item["runs"].items()
                        for run in observations
                        if run["role"] in {"native", "reference"}
                    }
                    for item in (case, selector)
                ]
                if len(outputs[0]) != 4 or outputs[0] != outputs[1]:
                    raise ValueError(f"{scenario}: conflicting interval selector receipts")
                continue
        yield case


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
                "role": "reference",
                "reference_role": "secondary",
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
                "role": "reference",
                "reference_role": "secondary",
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


def merge_selector_hosts(cases, directory):
    import numpy as np

    from benchmarks.cross_binding.anchored_spectral_hosts import HOSTS
    from benchmarks.cross_binding.pipeline_qualification import compare_selection

    for row in json.loads((directory / "summary.json").read_bytes())["observations"]:
        case = cases[(row["method"], row["scenario"], row["fixture_sha256"])]
        mode, family, build = (
            row["mode"],
            row["binding_route"].replace("_", "-"),
            row["build"],
        )
        if row["status"] != "ok":
            case["gaps"].append(
                {"profile": f"{mode} {family} {build}", "reason": row["reason"]}
            )
            continue
        [anchor] = [run for run in case["runs"][mode] if run["role"] == "native"]
        # Selector host summaries still name a secondary reference with the earlier role.
        alternative = row.get("role") in {"third_party", "secondary"}
        identifier = f"{mode}-selector-{row['implementation']}" if alternative else f"{mode}-selector-{family}-{build}"
        case["runs"][mode].append(
            {
                **row,
                "id": identifier,
                "role": "reference" if alternative else "binding",
                **({"reference_role": "secondary"} if alternative else {}),
                "implementation": row["implementation"] if alternative else f"n4m · {family}",
                "language": HOSTS[family],
            }
        )
        actual, expected = row["output"], anchor["output"]
        result = compare_selection(actual, expected)
        checks = [
            (
                "Selected column differences",
                result["membership_differences"],
                result["passed"],
            )
        ]
        a, b = np.asarray(actual["values"]), np.asarray(expected["values"])
        if result["passed"] and a.shape == b.shape:
            checks.append(
                (
                    "Selected values absolute error",
                    float(np.max(np.abs(a - b), initial=0)),
                    np.array_equal(a, b),
                )
            )
        for metric, delta, passed in checks:
            case["comparisons"].append(
                {
                    "mode": mode,
                    "left": identifier,
                    "right": anchor["id"],
                    "metric": metric,
                    "delta": delta,
                    "atol": None if alternative else 0,
                    "timing_paired": False,
                    "status": "measured" if alternative else "pass" if passed else "fail",
                    "reason": row["difference"] if alternative else None,
                }
            )


def merge_augmentation_hosts(cases, directory):
    import numpy as np

    from benchmarks.cross_binding.anchored_spectral_hosts import HOSTS
    from benchmarks.cross_binding.pipeline_qualification import MIXED_CALIBRATION
    from benchmarks.cross_binding.run_augmentation_qualification import (
        compare_augmentation,
    )
    from benchmarks.cross_binding.run_sdk_mixture_reference import mixture_edge

    for row in json.loads((directory / "summary.json").read_bytes())["observations"]:
        case = cases[(row["method"], row["scenario"], row["fixture_sha256"])]
        mode, family, build = (
            row["mode"],
            row["binding_route"].replace("_", "-"),
            row["build"],
        )
        if row["status"] != "ok":
            case["gaps"].append(
                {"profile": f"{mode} {family} {build}", "reason": row["reason"]}
            )
            continue
        [anchor] = [run for run in case["runs"][mode] if run["role"] == "native"]
        identifier = f"{mode}-augmentation-{family}-{build}"
        case["runs"][mode].append(
            {
                **row,
                "id": identifier,
                "role": "binding",
                "implementation": f"n4m · {family}",
                "language": HOSTS[family],
            }
        )
        if row["output"]["partition"] == MIXED_CALIBRATION:
            pair = {}
            rounded = (
                anchor["output"]["dtype"] == "float32"
                and row["output"]["dtype"] == "float64"
            )
            for name, run in ((identifier, row), (anchor["id"], anchor)):
                values = run["output"]
                # The two SDKs can assign different IDs to the same generated row.
                # Compare exact ordered parent identities and retain each host's IDs.
                normalized = {
                    **values,
                    "sample_ids": [p[0] for p in values["parent_ids"]],
                }
                if rounded and name == identifier:
                    normalized["values"] = np.asarray(
                        values["values"], dtype=np.float32
                    ).tolist()
                pair[name] = {"outputs": [normalized]}
            try:
                difference = mixture_edge(
                    pair, identifier, anchor["id"], "portable_cpp", 1e-12
                )
            except ValueError as error:
                case["comparisons"].append(
                    {
                        "mode": mode,
                        "left": identifier,
                        "right": anchor["id"],
                        "metric": "Mixture identity",
                        "delta": None,
                        "atol": 0,
                        "status": "fail",
                        "reason": str(error),
                        "timing_paired": False,
                    }
                )
            else:
                for field, metric in (
                    ("max_abs_error", "Maximum absolute error"),
                    ("max_target_error", "Mixed target absolute error"),
                    ("max_weight_error", "Parent weight absolute error"),
                ):
                    case["comparisons"].append(
                        {
                            "mode": mode,
                            "left": identifier,
                            "right": anchor["id"],
                            "metric": metric,
                            "delta": difference[field],
                            "atol": difference["atol"],
                            "status": "pass"
                            if difference[field] <= difference["atol"]
                            else "fail",
                            "timing_paired": False,
                            "reason": "Compared at the portable SDK's recorded binary32 storage precision."
                            if rounded and field == "max_abs_error"
                            else None,
                        }
                    )
            continue
        candidate, baseline = (
            {**run["output"], "sample_ids": run["output"]["origin_ids"]}
            for run in (row, anchor)
        )
        edge = compare_augmentation(
            candidate, baseline, identifier, 1e-12, record_failure=True
        )
        case["comparisons"].append(
            {
                "mode": mode,
                "left": identifier,
                "right": anchor["id"],
                "metric": "Maximum absolute error",
                "delta": edge["max_abs_error"],
                "atol": edge["atol"],
                "status": edge["status"],
                "timing_paired": mode == "cli",
            }
        )


def merge_beads_library(cases, root):
    from zipfile import ZipFile

    import numpy as np

    index = json.loads((root / "comparison-index.json").read_bytes())
    method = index["method_id"]
    for source in index["cases"]:
        [cli] = [run for run in source["runs"] if run["id"] == "out-n4a-reference"]
        [sdk] = [run for run in source["runs"] if run["id"] == "in-n4a-reference"]
        archive = root / sdk["archive"]
        with ZipFile(archive) as package:
            dataset = hashlib.sha256(package.read("dataset.json")).hexdigest()
            [sdk_output] = json.loads(package.read("result.json"))["outputs"]
        case = cases[(method, source["id"], dataset)]
        [cli_output] = cli["outputs"]
        if (
            cli["runtime"]["effective_input_raw_f64le_sha256"]
            != sdk["runtime"]["effective_input_raw_f64le_sha256"]
        ):
            raise ValueError(
                f"{source['id']}: pybaselines ran on different CLI and SDK inputs"
            )
        for mode, record, output in (
            ("cli", cli, cli_output),
            ("sdk", sdk, sdk_output),
        ):
            [anchor] = [run for run in case["runs"][mode] if run["role"] == "native"]
            baseline = anchor["output"]
            fields = ("sample_ids", "axis", "axis_unit", "shape")
            if any(output[field] != baseline[field] for field in fields):
                raise ValueError(
                    f"{source['id']}: pybaselines and C++ outputs have different coordinates"
                )
            identifier = f"{mode}-beads-pybaselines"
            runtime = record["runtime"]
            run = {
                "id": identifier,
                "mode": mode,
                "implementation": "pybaselines.Baseline.beads",
                "role": "reference",
                "reference_role": "secondary",
                "language": "Python",
                "version": runtime["pybaselines"],
                "elapsed_ms": runtime["elapsed_ms"],
                "timing_scope": runtime["timing_scope"],
                "output": output,
            }
            if mode == "sdk":
                run["sdk_execution"] = runtime["sdk_execution"]
            case["runs"][mode].append(run)
            actual, expected = (
                np.asarray(value["values"], dtype=np.float64)
                for value in (output, baseline)
            )
            atol = 1e-6
            passed = bool(np.allclose(actual, expected, atol=atol, rtol=1e-7))
            known = source["id"] == "authors-toolbox-uniform"
            case["comparisons"].append(
                {
                    "mode": mode,
                    "left": identifier,
                    "right": anchor["id"],
                    "metric": "Maximum absolute error",
                    "delta": float(np.max(np.abs(actual - expected))),
                    "atol": atol,
                    "status": "pass" if passed else "warning" if known else "fail",
                    "reason": "SciPy's sparse solve amplifies rounding on the uniform fixture. See the BEADS solver study."
                    if known and not passed
                    else None,
                }
            )


def add_diagnostic_comparison(case, run, anchor):
    from benchmarks.cross_binding.pipeline_qualification import (
        compare_diagnostic_outputs,
    )
    from benchmarks.cross_binding.run_r_diagnostic_cohort import same_seed_edges

    actual, expected = run["output"], anchor["output"]
    case["runs"][run["mode"]].append(run)
    try:
        edges = (
            same_seed_edges(actual, expected)
            if "attribution_standard_error" in actual["fields"]
            else compare_diagnostic_outputs(actual, expected)
        )
    except ValueError as error:
        edges = [
            {
                "status": "fail",
                "field": "Diagnostic output contract",
                "metric": "field validation",
                "reason": str(error),
            }
        ]
    for edge in edges:
        case["comparisons"].append(
            {
                "mode": run["mode"],
                "left": run["id"],
                "right": anchor["id"],
                "metric": f"{edge['field']} · {edge['metric']}",
                "status": "pass" if edge["status"] == "pass" else "fail",
                "delta": edge.get(
                    "measured_difference", edge.get("max_absolute_error")
                ),
                "atol": edge.get("atol"),
                "reason": edge.get("reason"),
                "timing_paired": False,
            }
        )


def merge_diagnostic_hosts(cases, directory):
    import numpy as np

    from benchmarks.cross_binding.anchored_spectral_hosts import HOSTS
    from benchmarks.cross_binding.run_anchored_spectral_fixtures import match_mode

    for row in json.loads((directory / "summary.json").read_bytes())["observations"]:
        case = cases[(row["method"], row["scenario"], row["fixture_sha256"])]
        family = row["binding_route"].replace("_", "-")
        mode, build = row["mode"], row["build"]
        if row["status"] != "ok":
            case["gaps"].append(
                {"profile": f"{mode} {family} {build}", "reason": row["reason"]}
            )
            continue
        [anchor] = [run for run in case["runs"][mode] if run["role"] == "native"]
        run = {
            **row,
            "id": f"{mode}-{family}-diagnostic-{build}",
            "role": "binding",
            "implementation": f"n4m · {family}",
            "language": HOSTS[family],
        }
        if "fields" in anchor["output"]:
            add_diagnostic_comparison(case, run, anchor)
        elif "axis" in anchor["output"]:
            output = run["output"]
            output["values"] = np.asarray(output["values"], dtype=anchor["output"]["dtype"]).tolist()
            case["runs"][mode].append(run)
            case["comparisons"].append(match_mode(case, mode, anchor, run, False))
        else:
            output, expected = run["output"], anchor["output"]
            if output["sample_ids"] != expected["sample_ids"] or np.shape(output["values"]) != np.shape(expected["values"]):
                raise ValueError(f"{case['scenario']}: the binding changed the prediction identities or shape")
            delta = float(np.max(np.abs(np.asarray(output["values"]) - np.asarray(expected["values"]))))
            case["runs"][mode].append(run)
            case["comparisons"].append({
                "mode": mode, "left": run["id"], "right": anchor["id"],
                "metric": "Maximum absolute error", "delta": delta, "atol": 1e-10,
                "timing_paired": False, "status": "pass" if delta <= 1e-10 else "fail",
            })


def merge_r_diagnostics(cases, build, directory, *, library=False):
    import numpy as np

    from benchmarks.cross_binding.run_reference_r_diagnostics import packed_fields

    root = Path(directory)
    inputs = {
        mode: {
            run["id"]: run
            for run in json.loads((root / f"{mode}.json").read_bytes())["runs"]
        }
        for mode in ("cli", "sdk")
    }
    for row in json.loads((root / "summary.json").read_bytes())["observations"]:
        method, scenario, digest = (
            row[key] for key in ("method", "scenario", "fixture_sha256")
        )
        case = cases[(method, scenario, digest)]
        key = f"{method}-{scenario}"
        source = (root / "recipes" / f"{key}.json").read_bytes()
        [node] = json.loads(source)["pipeline"]
        step = node["model"]["params"]
        cli, sdk = (inputs[mode][key] for mode in ("cli", "sdk"))
        if sdk.get("refused") is not None:
            case["gaps"].append(
                {"profile": f"R SDK diagnostics {build}", "reason": sdk["refused"]}
            )
            continue
        cli_ids = cli["fit_ids"]
        sdk_ids = sdk["observations"]["fit_ids"]
        if ([cli_ids] if isinstance(cli_ids, str) else cli_ids) != (
            [sdk_ids] if isinstance(sdk_ids, str) else sdk_ids
        ):
            raise ValueError(
                f"{key}: the R modes used different calibration identities"
            )
        runtime = sdk["runtime"]
        recipe = hashlib.sha256(source).hexdigest()
        if runtime["sdk_execution"]["recipe_sha256"] != recipe:
            raise ValueError(f"{key}: the R SDK executed different recipe bytes")
        for mode, record in (("cli", cli), ("sdk", sdk)):
            [anchor] = [run for run in case["runs"][mode] if run["role"] == "native"]
            baseline = anchor["output"]
            result = packed_fields(record, baseline, step)
            if result.keys() != baseline["fields"].keys():
                case["gaps"].append(
                    {
                        "profile": f"R {mode} diagnostics {build}",
                        "reason": "The binding did not return every declared result field.",
                    }
                )
                continue
            fields = {}
            for name, value in result.items():
                expected = baseline["fields"][name]
                dtype = np.dtype(expected["dtype"])
                values = np.asarray(value["values"])
                if dtype.kind in "biu" and not np.array_equal(
                    values, values.astype(dtype)
                ):
                    raise ValueError(f"{key}: {name} has invalid typed values")
                fields[name] = {
                    "dtype": expected["dtype"],
                    "shape": value["shape"],
                    "values": values.astype(dtype).reshape(-1).tolist()
                    if dtype.kind in "biu"
                    else value["values"],
                }
            output = {**baseline, "fields": fields}
            identifier = f"{mode}-r-diagnostic-{build}" + (
                "-library" if library else ""
            )
            run = {
                "id": identifier,
                "mode": mode,
                "implementation": row["variant"] if library else "n4m · r",
                "language": "R",
                "role": "reference" if library else "binding",
                **({"reference_role": "secondary"} if library else {}),
                "binding_route": "r",
                "build": build,
                "output": output,
                "elapsed_ms": cli["elapsed_ms"]
                if mode == "cli"
                else runtime["elapsed_ms"],
                "timing_scope": "Direct R binding and typed field capture"
                if mode == "cli"
                else "R SDK pipeline and typed field capture",
            }
            if mode == "sdk":
                run["sdk_execution"] = {
                    **runtime["sdk_execution"],
                    "entry_point": "nirs4all::nirs4all_r_pipeline_from_recipe / nirs4all_fit",
                }
            add_diagnostic_comparison(case, run, anchor)


def merge_named_predictions(cases, directory):
    import numpy as np

    from benchmarks.cross_binding.anchored_spectral_hosts import HOSTS
    from benchmarks.parity_timing._comparator import reference_parity

    summary = json.loads((directory / "summary.json").read_bytes())
    for row in summary["observations"]:
        case = cases[(row["method"], row["scenario"], row["fixture_sha256"])]
        mode, family, build = (row[key] for key in ("mode", "binding_route", "build"))
        if row["status"] != "ok":
            case["gaps"].append({"profile": f"{mode} {family} {build}", "reason": row["reason"]})
            continue
        [anchor] = [run for run in case["runs"][mode] if run["role"] == "native"]
        if row["output"]["sample_ids"] != anchor["output"]["sample_ids"]:
            raise ValueError(f"{row['scenario']}: the binding predicted on different samples")
        identifier = f"{mode}-named-prediction-{family}-{build}"
        case["runs"][mode].append({
            **row, "id": identifier, "implementation": f"n4m · {family}",
            "role": "binding", "language": HOSTS[family.replace("_", "-")],
        })
        tolerance = 1e-10
        delta = reference_parity(
            np.asarray(row["output"]["values"]),
            np.asarray(anchor["output"]["values"]),
            tolerance,
        )
        case["comparisons"].append({
            "mode": mode, "left": identifier, "right": anchor["id"],
            "metric": "Relative RMSE", "delta": delta.rmse_rel, "atol": tolerance,
            "status": "pass" if delta.ok else "fail", "timing_paired": mode == "cli",
        })


def merge_public_regression(cases, inventory, inputs, lanes):
    import numpy as np
    from sklearn.model_selection import KFold

    from benchmarks.cross_binding.anchored_spectral_hosts import HOSTS
    from benchmarks.cross_binding.qualification_fixture_inventory import read_record
    from benchmarks.parity_timing._comparator import reference_parity

    entry_points = {
        "python": "nirs4all.run / export / predict",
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


def merge_composed_workflows(cases, receipt):
    """Compare complete composed outputs to the portable anchor in each mode."""
    import numpy as np

    for row in json.loads(receipt.read_bytes()):
        key = row["method"], row["scenario"], row["fixture_sha256"]
        case = cases[key]
        for mode, observations in row["runs"].items():
            if not observations:
                continue
            [anchor] = [run for run in observations if run["role"] == "native"]
            arms = case["runs"][mode]
            baseline_fields = {field["name"]: field for field in anchor["output"]}
            for run in [*arms, *observations]:
                if run["id"] == anchor["id"] or run["role"] == "control":
                    continue
                fields = {field["name"]: field for field in run["output"]}
                if fields.keys() != baseline_fields.keys():
                    raise ValueError(f"{key}: the workflow output fields differ")
                for name, actual in fields.items():
                    expected = baseline_fields[name]
                    coordinates = ("sample_ids", "response_ids", "input_partition")
                    if any(
                        actual.get(field) != expected.get(field)
                        for field in coordinates
                    ):
                        raise ValueError(
                            f"{key}/{name}: the workflow output identities differ"
                        )
                    values, reference = (
                        np.asarray(field["values"], dtype=np.float64)
                        for field in (actual, expected)
                    )
                    if values.shape != reference.shape or not (
                        np.isfinite(values).all() and np.isfinite(reference).all()
                    ):
                        raise ValueError(
                            f"{key}/{name}: invalid workflow output values"
                        )
                    delta = float(np.max(np.abs(values - reference)))
                    compared_pair = (
                        (anchor["id"], run["id"])
                        if run["role"] == "reference"
                        else (run["id"], anchor["id"])
                    )
                    case["comparisons"].append(
                        {
                            "mode": mode,
                            "left": compared_pair[0],
                            "right": compared_pair[1],
                            "metric": f"Maximum absolute error · {name}",
                            "delta": delta,
                            "atol": row["tolerance"],
                            "status": "pass" if delta <= row["tolerance"] else "fail",
                            "timing_paired": run["timing_scope"]
                            == anchor["timing_scope"],
                        }
                    )
            arms.extend(observations)
        case["gaps"] = row["gaps"]


def reference_pairs(scope, runs, observations, declared):
    """Compare every pair of references of one mode on the metrics both share with portable C++."""
    rows = []
    for mode in ("cli", "sdk"):
        references = sorted(
            (run for run in runs.values() if run["role"] == "reference" and run["mode"] == mode),
            key=lambda run: (run["reference_role"] != reference_model.PRIMARY, run["id"]),
        )
        metrics = {
            run["id"]: {
                row["metric"]
                for row in scope["comparisons"]
                if row["mode"] == mode and run["id"] in (row["left"], row["right"])
            }
            for run in references
        }
        for index, left in enumerate(references):
            for right in references[index + 1:]:
                for metric in sorted(metrics[left["id"]] & metrics[right["id"]]):
                    edge = reference_pair_edge(
                        observations[left["id"]], observations[right["id"]], metric
                    )
                    rows.append(
                        reference_model.annotate_comparison(
                            {"mode": mode, "left": left["id"], "right": right["id"],
                             "timing_paired": False, **edge},
                            left, right, declared,
                        )
                    )
    return rows


def project_scope(case, *, validate_outputs=False, preserve_retired_controls=False):
    identify_r_selector_reference(case)
    for observations in case["runs"].values():
        reference_model.assign_reference_roles(case["method"], observations)
    scope = {
        key: case[key]
        for key in ("method", "scenario", "fixture_sha256", "revision", "host", "gaps")
    }
    # Declared by the case builder (fixture_domain.classify); absent means not realistic NIRS.
    if "fixture_domain" in case:
        if case["fixture_domain"] not in {fixture_domain.NIRS, fixture_domain.OTHER}:
            raise ValueError(f"{case['method']}/{case['scenario']}: invalid fixture_domain")
        scope["fixture_domain"] = case["fixture_domain"]
    runs = {}
    for mode, observations in case["runs"].items():
        for observation in observations:
            identifier = observation["id"]
            elapsed = observation["elapsed_ms"]
            if (
                identifier in runs
                or mode != observation["mode"]
                or (elapsed is not None and (elapsed < 0 or not math.isfinite(elapsed)))
            ):
                raise ValueError(f"{case['method']}/{case['scenario']}: invalid executed run {identifier}")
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
            if (
                mode == "cli"
                and run["role"] in {"native", "variant"}
                and run["timing_scope"] in UNVERIFIED_CPP_TIMINGS
            ):
                run["timing_scope"] += ", matched timing boundary not attested"
            if case["method"] == SIGNAL and run["role"] == "reference":
                run["timing_scope"] += ", reads precomputed signal type and confidence values"
            if case["method"] == "diagnostics.factor_association_exact" and run["role"] == "reference" and run["implementation"].startswith("Closed-form enumeration"):
                run["timing_scope"] += ", reads precomputed expected factor-association values"
            for key in ("version", "build", "binding_route", "reference_role", "reference_id", "recorded_reference_id", "recorded_reference_role", "input_proof"):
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
                if "calibration_recipe_sha256s" in receipt:
                    run["calibration_recipe_sha256s"] = receipt["calibration_recipe_sha256s"]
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
    primaries = {
        mode: [
            (run["language"], run["implementation"])
            for run in runs.values()
            if run.get("reference_role") == reference_model.PRIMARY and run["mode"] == mode
        ]
        for mode in native
    }
    if any(len(values) > 1 for values in native.values()) or any(
        len(values) > 1 for values in primaries.values()
    ):
        raise ValueError(f"{scope['method']}/{scope['scenario']} has multiple anchors")
    # A mode withheld as pending has no runs; both executed modes must use one primary callable.
    executed = all(any(run["mode"] == mode for run in runs.values()) for mode in primaries)
    if executed and primaries["cli"] and primaries["sdk"] and primaries["cli"] != primaries["sdk"]:
        raise ValueError(
            f"{scope['method']}/{scope['scenario']} used different reference callables"
        )
    scope["references"] = reference_model.scope_references(scope["method"], runs.values())
    declared = {item["id"]: item for item in scope["references"]}
    scope["comparisons"] = []
    observations = {
        run["id"]: run for group in case["runs"].values() for run in group
    } if validate_outputs else {}
    for edge in case["comparisons"]:
        mode = edge["mode"]
        left, right = (runs[edge[key]] for key in ("left", "right"))
        try:
            kind = reference_model.relation(left, right)
        except ValueError:
            kind = None
        if (
            kind in {None, reference_model.PAIR}
            or left["mode"] != mode
            or right["mode"] != mode
            or (left["id"] not in native[mode] and right["id"] not in native[mode])
        ):
            raise ValueError(
                f"Invalid operands for native parity: {left['id']} versus {right['id']}"
            )
        if kind == reference_model.PRIMARY and left["role"] != "native":
            raise ValueError(
                f"Invalid operands for native parity: {left['id']} versus {right['id']}"
            )
        if kind in {reference_model.SECONDARY, reference_model.UNQUALIFIED} and left["role"] == "native":
            # A secondary reference is listed first, the portable C++ anchor second.
            edge = {**edge, "left": right["id"], "right": left["id"]}
            left, right = right, left
        delta = edge.get("delta", edge.get("max_abs_error"))
        if delta is not None and (not math.isfinite(delta) or delta < 0):
            raise ValueError("Invalid measured delta")
        if validate_outputs:
            edge = qualified_edge(
                edge, observations[edge["left"]], observations[edge["right"]],
                method=case["method"], profile=case["scenario"],
            )
        row = {
            "mode": mode,
            "left": left["id"],
            "right": right["id"],
            "metric": edge.get("metric", "Maximum absolute error"),
            "delta": delta,
            "atol": edge.get("atol"),
            "status": edge["status"],
            "reason": edge.get("reason"),
            # Clocks pair only at one declared boundary that no marker qualifies.
            "timing_paired": left.get("elapsed_ms") is not None
            and right.get("elapsed_ms") is not None
            and edge.get("timing_paired", True)
            and left["timing_scope"] == right["timing_scope"]
            and not any(
                marker in left["timing_scope"] for marker in UNPAIRED_TIMING_BOUNDARIES
            ),
            **({"validation": edge["validation"]} if validate_outputs else {}),
        }
        scope["comparisons"].append(
            reference_model.annotate_comparison(row, left, right, declared)
        )
    if validate_outputs:
        scope["comparisons"].extend(reference_pairs(scope, runs, observations, declared))
    scope["runs"] = list(runs.values())
    return reference_model.qualify_scope_identities(
        scope, preserve_retired_controls=preserve_retired_controls
    )


MODE_WORDS = {"cli": {"cli"}, "sdk": {"sdk", "n4a"}}


def withhold_modes(case, pending):
    """Drop every run, comparison and gap of a pending mode: it is published without evidence."""
    for mode in pending:
        case["runs"][mode] = []
    case["comparisons"] = [edge for edge in case["comparisons"] if edge["mode"] not in pending]
    words = {word for mode in pending for word in MODE_WORDS[mode]}
    case["gaps"] = [
        gap for gap in case["gaps"]
        if words.isdisjoint(str(gap.get("profile", "")).lower().split())
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cli-spectra", type=Path, action="append", default=[])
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
    parser.add_argument("--selector-hosts", action="append", type=Path, default=[])
    parser.add_argument("--augmentation-hosts", action="append", type=Path, default=[])
    parser.add_argument("--beads-library", type=Path)
    parser.add_argument(
        "--r-diagnostics",
        nargs=2,
        action="append",
        default=[],
        metavar=("BUILD", "DIRECTORY"),
    )
    parser.add_argument("--r-diagnostic-libraries", type=Path)
    parser.add_argument("--diagnostic-hosts", action="append", type=Path, default=[])
    parser.add_argument("--composed-workflows", type=Path)
    parser.add_argument("--named-prediction-hosts", action="append", type=Path, default=[])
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
    parser.add_argument(
        "--prediction-batch-host",
        nargs=5,
        action="append",
        default=[],
        metavar=("INPUTS", "FAMILY", "MODE", "BUILD", "DIRECTORY"),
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
    parser.add_argument(
        "--pending-mode",
        nargs=2,
        action="append",
        default=[],
        metavar=("MODE", "REASON"),
        help="Withhold every run of MODE (cli or sdk) and publish it as pending with REASON",
    )
    parser.add_argument("campaign", nargs="+", type=Path)
    args = parser.parse_args()
    pending = dict(args.pending_mode)
    if not set(pending) <= {"cli", "sdk"} or not all(pending.values()):
        parser.error("--pending-mode takes cli or sdk and a non-empty reason")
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
    for directory in args.selector_hosts:
        merge_selector_hosts(cases, directory)
    for directory in args.augmentation_hosts:
        merge_augmentation_hosts(cases, directory)
    if args.beads_library:
        merge_beads_library(cases, args.beads_library)
    for build, directory in args.r_diagnostics:
        merge_r_diagnostics(cases, build, directory)
    if args.r_diagnostic_libraries:
        merge_r_diagnostics(
            cases, "dev-release", args.r_diagnostic_libraries, library=True
        )
    for directory in args.diagnostic_hosts:
        merge_diagnostic_hosts(cases, directory)
    for directory in args.named_prediction_hosts:
        merge_named_predictions(cases, directory)
    if args.composed_workflows:
        merge_composed_workflows(cases, args.composed_workflows)
    if args.prediction_host or args.prediction_batch_host:
        if not args.prediction_fixtures:
            parser.error("Prediction hosts require --prediction-fixtures")
        inventory, inputs = args.prediction_fixtures
        batches = defaultdict(list, {inputs: args.prediction_host})
        for batch, *lane in args.prediction_batch_host:
            batches[Path(batch)].append(lane)
        for batch, lanes in batches.items():
            if lanes:
                merge_public_regression(cases, inventory, batch, lanes)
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
    for case in cases.values():
        withhold_modes(case, pending)
    args.out.write_text(
        json.dumps(
            {
                "schema": VERSION,
                "validation_policy": POLICY,
                "reference_model": reference_model.SCHEMA,
                "equivalence_budget": dict(
                    zip(("atol", "rtol"), reference_model.equivalence_budget(), strict=True)
                ),
                "pending_modes": pending,
                "scopes": [
                    project_scope(case, validate_outputs=True)
                    for case in canonical_scopes(cases)
                ],
            },
            separators=(",", ":"),
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
