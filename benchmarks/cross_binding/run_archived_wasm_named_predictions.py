# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Replay archived Python SDK regressions with named Methods fit inputs through the Core WASM SDK.

``run_archived_wasm_predictions`` replays the archived regressions that the Core role pipelines
can carry from X and y alone and reports the others as ``core_role_limitation``. This driver
takes exactly those cases and fits them through the public ``N4mRolePipeline.fit`` route with
``dataset.fitInputs``. It never runs a case of the existing route and changes nothing of it.

Every fit operand is read from the archive and never inferred:

* ``blocks`` and ``feature_groups`` move from the archived learner params to the fit inputs only
  where the executing Methods manifest declares them as a consumed fit input and not as a param.
* ``sample_weight`` is what the archived final estimator received, as recovered by the harness'
  verified Python SDK refit replay (``archived_refit_sample_weight``): the clean pinned SDK and
  library rerun the case and must reproduce its archived effective inputs and predictions. The
  weights are not recomputed from sample identities.
* ``X_target`` is the archived ``target_domain`` calibration sidecar.
* JSON null spectra become NaN only under the archived ``na_policy: ignore``.

Any other archived operand, param or policy is reported as ``named_input_capability_gap`` with the
reason, and is not run. Per case the summary records the pipeline (one Methods step, archived
params), the inputs (archived effective fingerprints, named fit-input fingerprints, ordered
held-out IDs), the results-only sealed archive (dataset/recipe/run/result members, no fitted
state) and a fresh-process replay at tolerance 0 that rebuilds the operands from the sealed recipe
and dataset alone.

``--import-from RUN`` does not execute: it takes the sealed archives of an earlier run of this
profile, rederives every operand from the preview, verifies the receipts and the fresh replay
with the pinned runtime, and copies the archive bytes unchanged into the new evidence root.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import zipfile
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from benchmarks.cross_binding import run_archived_wasm_predictions as baseline
from benchmarks.cross_binding.execution_host import execution_host
from benchmarks.cross_binding.matched_route_evidence import (
    verify_host_receipt,
    verify_replay_receipt,
)
from benchmarks.cross_binding.pipeline_qualification import (
    collect,
    prediction_runtime_identity,
    read_archives,
    write_json,
)
from benchmarks.cross_binding.qualify_predict import (
    BINDING_TOLERANCE,
    digest,
    encode_array,
)
from benchmarks.cross_binding.run_archived_wasm_transforms import (
    HOST,
    environment,
    methods_manifest,
    role_methods,
    sha,
)

HERE = Path(__file__).resolve().parent
DRIVER = HERE / "run_named_fit_inputs.mjs"
REPLAY = HERE / "replay_named_fit_inputs.mjs"
OPERATIONS = HERE / "named_fit_inputs.mjs"
SOURCE = baseline.SOURCE
PROFILE = "archived-python-sdk-named-fit-input-predictions-core-wasm-v1"
# The scratch run that qualified the same route over the whole matched cohort used this name.
IMPORTABLE_PROFILES = {
    PROFILE,
    "archived-python-sdk-predictions-core-wasm-named-inputs-v1",
}
NAMED_PROFILE = "archived-python-sdk-named-fit-inputs-v1"
ROUTE = "named_fit_inputs"
# Archived learner params that are Methods fit inputs, with the manifest input that consumes them.
PARAM_FIT_INPUTS = {"blocks": "blocks", "feature_groups": "feature_groups"}
WEIGHT_POLICY = {
    "mode": "equal_sample_influence",
    "strict_weight_support": True,
    "allowed_fallbacks": [],
}
RECIPE_KEYS = {
    "language",
    "engine",
    "compute_dtype",
    "pipeline",
    "fit_influence",
    "na_policy",
    "target_domain",
}
RESULTS_ONLY_MEMBERS = {
    "manifest.json",
    "dataset.json",
    "recipe.json",
    "run.json",
    "result.json",
}
GAPS = {
    **baseline.GAPS,
    "named_input_capability_gap": "The archive needs a fit operand that is not archived or that the "
    "executing Methods manifest does not consume; the reason names it. No value is inferred.",
}
# What an attestation of the archived weights must agree on across harness revisions.
ATTESTED = (
    "library_revision",
    "native_library_sha256",
    "sdk_git_commit",
    "sdk_version",
    "sdk_source_dirty",
    "python",
    "numpy",
    "archive_sha256",
    "sample_weight_sha256",
)


def consumed(entry: dict, name: str) -> bool:
    return entry["inputs"].get(name) in ("required", "optional")


def named_plan(
    method: str, source: dict, data: dict, manifest: dict, roles: dict, revision: str
):
    """Return a gap name, or None, with the named-input recipe and operands of one archived case."""
    run, recipe = source["run"], source["recipe"]
    runtime = prediction_runtime_identity(run["runtime"])
    steps = recipe["pipeline"]
    if (
        (
            run["method"],
            run["mode"],
            run["role"],
            recipe["language"],
            recipe.get("engine"),
        )
        != (method, "in-n4a", "binding", "Python", "legacy")
        or len(steps) != 2
        or steps[0].get("operator") != baseline.FINAL_FIT
        or roles.get(steps[1].get("operator")) != method
        or set(recipe) - RECIPE_KEYS
    ):
        raise ValueError(
            "Expected the archived final fit of one Methods role after fold selection"
        )
    if runtime.get("library_revision") != revision:
        return "other_revision", {"library_revision": runtime.get("library_revision")}
    entry = manifest[method]
    if "regressor" not in entry["roles"] or "predict" not in entry["capabilities"]:
        return "named_input_capability_gap", {
            "reason": f"{method} is not a predicting regressor"
        }
    declared = {param["name"] for param in entry["params"]}
    params = dict(steps[1].get("params") or {})
    named, attestation = {}, None
    for name, input_name in PARAM_FIT_INPUTS.items():
        if name in params and name not in declared:
            if not consumed(entry, input_name):
                return "named_input_capability_gap", {
                    "reason": f"the archived param {name} is neither a {method} param nor a consumed fit input"
                }
            named[name] = params.pop(name)
    if unknown := sorted(set(params) - declared):
        return "named_input_capability_gap", {
            "reason": f"archived params {unknown} are not in the manifest"
        }
    if (influence := recipe.get("fit_influence")) is not None:
        if influence != WEIGHT_POLICY or not consumed(entry, "sample_weight"):
            return "named_input_capability_gap", {
                "reason": f"unsupported fit influence {influence}"
            }
        from benchmarks.cross_binding.run_prediction_qualification import (
            archived_refit_sample_weight,
        )

        weights, attestation = archived_refit_sample_weight(source, data)
        named["sample_weight"] = [float(weight) for weight in weights]
    if (domain := recipe.get("target_domain")) is not None:
        if (
            domain != "calibration_sidecar"
            or "target_domain" not in data
            or not consumed(entry, "target_domain")
        ):
            return "named_input_capability_gap", {
                "reason": f"no archived {domain} target-domain sidecar"
            }
        named["X_target"] = "target_domain"
    elif "target_domain" in data:
        raise ValueError(
            "The dataset carries a target domain that the recipe does not use"
        )
    if (policy := recipe.get("na_policy")) not in (None, "ignore"):
        return "named_input_capability_gap", {
            "reason": f"unsupported missing-value policy {policy}"
        }
    supplied = {"target_domain" if name == "X_target" else name for name in named}
    if missing := sorted(
        name
        for name, level in entry["inputs"].items()
        if name != "y" and level == "required" and name not in supplied
    ):
        return "named_input_capability_gap", {
            "reason": f"{method} requires the unarchived {', '.join(missing)} fit input"
        }
    fit, evaluate = data["fit"], data["evaluate"]
    arrays = {
        # JSON null becomes NaN; the archived recipe decides whether it may occur.
        "x_train": np.asarray(fit["x"], dtype="<f8"),
        # The Python SDK holds numeric targets in binary32.
        "y_train": np.asarray(fit["y"], dtype="<f4").astype("<f8"),
        "x_eval": np.asarray(evaluate["x"], dtype="<f8"),
    }
    effective = {key: digest(encode_array(values)) for key, values in arrays.items()}
    if arrays["y_train"].ndim != 2 or effective != runtime.get(
        "effective_input_sha256"
    ):
        raise ValueError("The archive did not record the same estimator inputs")
    spectra = np.concatenate([arrays["x_train"].ravel(), arrays["x_eval"].ravel()])
    if (
        np.isinf(spectra).any()
        or not np.isfinite(arrays["y_train"]).all()
        or bool(np.isnan(spectra).any()) != (policy == "ignore")
    ):
        raise ValueError(
            "Missing values must occur exactly when the archive declares na_policy ignore"
        )
    fit_hashes = {
        name: sha(np.asarray(values, dtype="<f8").tobytes())
        for name, values in named.items()
        if name != "X_target"
    }
    if "X_target" in named:
        target = np.asarray(data["target_domain"]["x"], dtype="<f8")
        if (
            target.ndim != 2
            or target.shape[1] != arrays["x_train"].shape[1]
            or not np.isfinite(target).all()
            or not np.array_equal(target.astype("<f4").astype("<f8"), target)
        ):
            raise ValueError(
                "The target-domain sidecar is not finite binary32 rows of the fit width"
            )
        fit_hashes["X_target"] = sha(target.tobytes())
    host_recipe = {
        "language": "JavaScript",
        "inputProfile": NAMED_PROFILE,
        "pipeline": [{"class": f"n4m:{method}", "params": params}],
        "fit_inputs": named,
        **({"na_policy": "ignore"} if policy == "ignore" else {}),
    }
    return None, {
        "recipe": host_recipe,
        "arrays": arrays,
        "effective": effective,
        "fit_hashes": fit_hashes,
        "attestation": attestation,
        "learner": steps[1],
    }


def run_named(args, method: str, dataset_path: Path, detail: dict, work: Path) -> dict:
    """Execute one planned case through ``N4mRolePipeline.fit`` and check what the build observed."""
    plan = work / "wasm-job.json"
    write_json(
        plan, [{"id": "wasm-core-sdk", "role": "binding", "recipe": detail["recipe"]}]
    )
    response = subprocess.run(
        [
            args.node,
            str(DRIVER),
            "--harness",
            str(HERE),
            "--core-sdk",
            str(args.core_sdk),
            "--methods-sdk",
            str(args.methods_sdk),
            "--plan",
            str(plan),
            "--dataset",
            str(dataset_path),
            "--method",
            method,
            "--scenario",
            f"{args.scenario}-matched-routes",
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=600,
    )
    if response.returncode:
        raise ValueError(
            f"Core WASM named-input run failed: {response.stderr.strip()[-2000:]}"
        )
    ((run,),) = (case["runs"] for case in json.loads(response.stdout)["cases"])
    runtime = run["runtime"]
    raw = {
        key: sha(values.astype("<f8", copy=False).tobytes())
        for key, values in detail["arrays"].items()
    }
    if (
        runtime["methods_revision"] != args.revision
        or runtime["effective_input_raw_f64le_sha256"] != raw
        or runtime["fit_input_raw_f64le_sha256"] != detail["fit_hashes"]
        or run["recipe"] != detail["recipe"]
    ):
        raise ValueError(
            "Core WASM did not execute the candidate build on the archived operands"
        )
    if detail["attestation"] is not None:
        runtime["weight_refit_replay"] = detail["attestation"]
    return run


def plan_case(method, case, archive, source, reference, manifest, roles, args):
    """Return the dataset bytes, a status and the plan of one archived case.

    The status is None when the named route can run the case, ``existing_route`` when the Core
    role pipelines already carry it, or the gap that keeps it out.
    """
    with zipfile.ZipFile(archive) as package:
        raw = package.read("dataset.json")
    ref = reference["run"]
    if (
        sha(raw) != source["datasetSha256"]
        or reference["datasetSha256"] != source["datasetSha256"]
        or (ref["method"], ref["scenario"], ref["role"])
        != (method, source["run"]["scenario"], "reference")
    ):
        raise ValueError(
            "The dataset bytes or the reference differ from the source archive"
        )
    data = json.loads(raw)
    gap, detail = baseline.plan(method, source, data, manifest, roles, args.revision)
    if gap is None:
        return raw, "existing_route", {}
    if gap == "core_role_limitation":
        gap, detail = named_plan(method, source, data, manifest, roles, args.revision)
    return raw, gap, detail


def replay_named(archive: Path, args) -> dict:
    """Refit a sealed recipe from its recipe and dataset members alone in a fresh Core process."""
    response = subprocess.run(
        [
            args.node,
            str(REPLAY),
            "--harness",
            str(HERE),
            "--core-sdk",
            str(args.core_sdk),
            "--methods-sdk",
            str(args.methods_sdk),
            "--archive",
            str(archive),
            "--tolerance",
            "0",
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=600,
    )
    if response.returncode not in (0, 1):
        raise RuntimeError(
            f"{archive}: named-input replay failed: {response.stderr[-2000:]}"
        )
    return json.loads(response.stdout)


def verify_named(
    directory: Path, indexed: dict, record: dict, source: dict, detail: dict, args
) -> tuple[dict, dict]:
    """Verify the pipeline, inputs and results-only archive of one sealed named-input run; replay it."""
    archive = directory / indexed["runs"][0]["archive"]
    with zipfile.ZipFile(archive) as package:
        members = set(package.namelist())
        sealed_dataset = package.read("dataset.json")
    learner_params = dict(detail["learner"].get("params") or {})
    recipe = record["recipe"]
    moved = {
        name: value
        for name, value in recipe["fit_inputs"].items()
        if name in PARAM_FIT_INPUTS
    }
    runtime = record["run"]["runtime"]
    (output,) = record["result"]["outputs"]
    replayed = replay_named(archive, args)
    receipt = verify_replay_receipt(replayed, {"records": {HOST: record}})
    (check,) = replayed["comparisons"]
    attested = detail["attestation"]
    sealed_weights = runtime.get("weight_refit_replay")
    checks = {
        "pipeline": recipe["pipeline"]
        == [
            {
                "class": f"n4m:{record['run']['method']}",
                "params": {k: v for k, v in learner_params.items() if k not in moved},
            }
        ]
        and all(learner_params.get(name) == value for name, value in moved.items()),
        # The sealed recipe is exactly the one that the archive alone yields.
        "recipe": recipe == detail["recipe"],
        "inputs": runtime["effective_input_sha256"]
        == source["run"]["runtime"]["effective_input_sha256"]
        and runtime["fit_input_raw_f64le_sha256"] == detail["fit_hashes"]
        and output["sample_ids"] == source["result"]["outputs"][0]["sample_ids"],
        "weights": (sealed_weights is None)
        if attested is None
        else sealed_weights is not None
        and all(sealed_weights.get(key) == attested[key] for key in ATTESTED),
        "results_only": members == RESULTS_ONLY_MEMBERS
        and sha(sealed_dataset) == source["datasetSha256"]
        and [item["name"] for item in record["result"]["outputs"]] == ["prediction"],
        "replay": check["passed"]
        and check["maxAbsoluteDifference"] == 0
        and replayed["replayedInputs"]["sameAsSealed"] is True,
    }
    row = {
        "archive": str(archive.relative_to(args.output)),
        "archive_sha256": replayed["sourceArchiveSha256"],
        "dataset_sha256": replayed["datasetSha256"],
        "methods_revision": replayed["runtime"]["methods_revision"],
        "max_abs_error": check["maxAbsoluteDifference"],
        "status": "pass" if all(checks.values()) and receipt is not None else "fail",
    }
    verification = {
        "fit_inputs": sorted(recipe["fit_inputs"])
        + (["missing_values"] if recipe.get("na_policy") else []),
        "fit_input_raw_f64le_sha256": runtime["fit_input_raw_f64le_sha256"],
        "missing_values": runtime.get("missing_values"),
        "weight_refit_replay": sealed_weights,
        # The attestation names the harness that ran the refit; an imported run keeps its own.
        "weight_attestation_runner": None
        if attested is None
        else {
            "sealed": (sealed_weights or {}).get("runner_sha256"),
            "rederived": attested["runner_sha256"],
        },
        "checks": checks,
    }
    return row, verification


def sealed_cases(roots: list[Path], args) -> dict:
    """Index the named-input runs that earlier clean runs of this profile sealed, by method and scenario."""
    pinned = {
        "core_sdk_module_sha256": sha(args.core_sdk.read_bytes()),
        "core_revision": args.core_revision,
        "methods_wasm_module_sha256": sha(args.methods_sdk.read_bytes()),
        "methods_wasm_sha256": sha(args.methods_sdk.with_name("n4m.wasm").read_bytes()),
        "named_driver_sha256": sha(DRIVER.read_bytes()),
        "named_replay_sha256": sha(REPLAY.read_bytes()),
        "named_operations_sha256": sha(OPERATIONS.read_bytes()),
    }
    sealed = {}
    for root in roots:
        root = root.resolve(strict=True)
        raw = (root / "summary.json").read_bytes()
        summary = json.loads(raw)
        if (
            summary["profile"] not in IMPORTABLE_PROFILES
            or summary["revision"] != args.revision
            or summary["failures"]
            or summary["execution_errors"]
            or any(
                summary["environment"].get(key) != value
                for key, value in pinned.items()
            )
        ):
            raise ValueError(
                f"{root}: not a clean run of this profile on the pinned runtime and candidate build"
            )
        verified = {
            (row["method"], row["case"])
            for row in summary["named_input_verifications"]
            if all(row["checks"].values())
        }
        for row in summary["replays"]:
            key = (row["method"], row["case"])
            if row["route"] != ROUTE:
                continue
            if row["status"] != "pass" or key not in verified or key in sealed:
                raise ValueError(
                    f"{root}: {key} is not a single passing named-input run"
                )
            index = json.loads(
                (
                    root / "evidence" / row["method"] / "comparison-index.json"
                ).read_bytes()
            )
            (indexed,) = [
                item
                for item in index["cases"]
                if item["id"] == f"{row['case']}-core-wasm"
            ]
            sealed[key] = {
                "root": root,
                "summary_sha256": sha(raw),
                "method": row["method"],
                "method_id": index["method_id"],
                "indexed": indexed,
            }
    return sealed


def stage_imported(directory: Path, imported: list[dict]) -> list[dict]:
    """Copy earlier sealed archives unchanged into a new evidence directory and index only them."""
    directory.mkdir(parents=True)
    provenance = []
    for item in imported:
        indexed = item["indexed"]
        source = item["root"] / "evidence" / item["method"] / indexed["id"]
        shutil.copytree(source, directory / indexed["id"])
        files = sorted(path.name for path in source.iterdir())
        if any(
            sha((source / name).read_bytes())
            != sha((directory / indexed["id"] / name).read_bytes())
            for name in files
        ):
            raise ValueError(
                f"{indexed['id']}: the imported bytes differ from their source"
            )
        provenance.append(
            {
                "method": item["method"],
                "case": indexed["id"].removesuffix("-core-wasm"),
                "source_run": str(item["root"]),
                "source_summary_sha256": item["summary_sha256"],
                "files": {name: sha((source / name).read_bytes()) for name in files},
            }
        )
    write_json(
        directory / "comparison-index.json",
        {
            "method_id": imported[0]["method_id"],
            "cases": [item["indexed"] for item in imported],
        },
    )
    return provenance


def seal(method: str, entries: list[dict], args) -> dict:
    """Seal (or import) the runs of one method, verify their host receipts, and replay them exactly."""
    directory = args.output / "evidence" / method
    provenance = []
    if args.import_from:
        provenance = stage_imported(directory, [entry["imported"] for entry in entries])
    else:
        collect(
            {"method_id": method, "cases": [entry["hosted"] for entry in entries]},
            "learner",
            directory,
            args.core_sdk,
            args.node,
            language_nodes={"JavaScript": "0"},
        )
    index = json.loads((directory / "comparison-index.json").read_bytes())
    out = {
        "checks": [],
        "controls": [],
        "replays": [],
        "verifications": [],
        "attached": 0,
        "imports": provenance,
    }
    for entry, indexed in zip(entries, index["cases"], strict=True):
        source = entry["source"]
        primary = {
            "dataset_sha256": source["datasetSha256"],
            "records": {SOURCE: source},
            "outputs": {SOURCE: {"outputs": source["result"]["outputs"]}},
        }
        verified = verify_host_receipt(
            directory, method, indexed, primary, args.core_sdk, args.node
        )
        out["attached"] += len(verified["comparisons"])
        record = verified["records"][HOST]
        row, verification = verify_named(
            directory, indexed, record, source, entry["detail"], args
        )
        if row["methods_revision"] != args.revision:
            row["status"] = "fail"
        scenario = source["run"]["scenario"]
        out["checks"].extend(
            {"method": method, "case": scenario, "route": ROUTE, **comparison}
            for comparison in verified["comparisons"]
        )
        # The controls come from the sealed outputs, so an imported run is judged like a fresh one.
        matched = json.loads(
            (args.preview / entry["case"]["matchedReceipt"]).read_bytes()
        )
        sealed_run = {"outputs": record["result"]["outputs"]}
        out["controls"].extend(
            {"method": method, "case": entry["case"]["id"], "route": ROUTE, **control}
            for control in baseline.controls(
                sealed_run, entry["case"], matched, source, entry["reference"], args
            )
        )
        out["replays"].append(
            {"method": method, "case": scenario, "route": ROUTE, **row}
        )
        out["verifications"].append(
            {"method": method, "case": scenario, **verification}
        )
    return out


def campaign(args) -> int:
    roles = role_methods(args.revision)
    manifest = methods_manifest(args)
    selected = baseline.source_cases(args)
    sealed = sealed_cases(args.import_from, args) if args.import_from else {}
    by_method: dict[str, list] = {}
    for method, case, archive in selected:
        by_method.setdefault(method, []).append((case, archive))
    gaps, errors, existing = [], [], Counter()
    results = {
        "checks": [],
        "controls": [],
        "replays": [],
        "verifications": [],
        "attached": 0,
        "imports": [],
    }
    measured, used = {}, set()
    with TemporaryDirectory(
        prefix="named-input-predictions-", dir=args.output.parent
    ) as temp:
        (args.output / "evidence").mkdir()
        for method, items in by_method.items():
            records = read_archives(
                [archive for _, archive in items]
                + [args.preview / case["reference"] for case, _ in items],
                args.core_sdk,
                args.node,
            )
            sources, references = records[: len(items)], records[len(items) :]
            entries = []
            for (case, archive), source, reference in zip(
                items, sources, references, strict=True
            ):
                work = Path(temp) / method / case["id"]
                try:
                    raw, status, detail = plan_case(
                        method, case, archive, source, reference, manifest, roles, args
                    )
                    if status == "existing_route":
                        existing[method] += 1
                        continue
                    if status is not None:
                        gaps.append(
                            {
                                "method": method,
                                "case": case["id"],
                                "status": status,
                                "route": ROUTE,
                                "source_archive_sha256": source["sha256"],
                                **detail,
                            }
                        )
                        continue
                    entry = {
                        "case": case,
                        "source": source,
                        "reference": reference,
                        "detail": detail,
                    }
                    if args.import_from:
                        key = (method, source["run"]["scenario"])
                        if key not in sealed:
                            raise ValueError(
                                "no earlier sealed named-input run of this case"
                            )
                        used.add(key)
                        entry["imported"] = sealed[key]
                    else:
                        work.mkdir(parents=True)
                        (work / "dataset.json").write_bytes(raw)
                        scoped = SimpleNamespace(
                            **{
                                **vars(args),
                                "out": work,
                                "scenario": source["run"]["scenario"],
                            }
                        )
                        run = run_named(
                            scoped, method, work / "dataset.json", detail, work
                        )
                        entry["hosted"] = baseline.host_case(
                            source,
                            json.loads(raw),
                            run,
                            detail["effective"],
                            args.revision,
                        )
                except (KeyError, ValueError) as error:
                    errors.append(
                        {
                            "method": method,
                            "case": case["id"],
                            "error": f"{type(error).__name__}: {error}",
                        }
                    )
                    continue
                entries.append(entry)
            if not entries:
                continue
            try:
                sealed_method = seal(method, entries, args)
            except (KeyError, ValueError, RuntimeError) as error:
                errors.append(
                    {
                        "method": method,
                        "case": "<seal>",
                        "error": f"{type(error).__name__}: {error}",
                    }
                )
                continue
            measured[method] = [
                row["case"] + "-core-wasm" for row in sealed_method["replays"]
            ]
            for key, value in sealed_method.items():
                results[key] += value
    if args.import_from and not (args.method or args.case):
        errors.extend(
            {
                "method": method,
                "case": scenario,
                "error": "imported run matches no selected case",
            }
            for method, scenario in sorted(set(sealed) - used)
        )
    return summarize(args, selected, existing, measured, gaps, errors, results)


def summarize(args, selected, existing, measured, gaps, errors, results) -> int:
    checks, controls_rows, replays, verifications = (
        results[key] for key in ("checks", "controls", "replays", "verifications")
    )
    failures = [row for row in checks + controls_rows if row["status"] != "pass"]
    summary = {
        "schema_version": 1,
        "profile": PROFILE,
        "mode": "import" if args.import_from else "execute",
        "revision": args.revision,
        "host": execution_host(),
        "source_preview": str(args.preview),
        "source_index_sha256": sha((args.preview / "index.json").read_bytes()),
        "environment": {
            **environment(args, Path(__file__)),
            "core_revision": args.core_revision,
            "named_driver_sha256": sha(DRIVER.read_bytes()),
            "named_replay_sha256": sha(REPLAY.read_bytes()),
            "named_operations_sha256": sha(OPERATIONS.read_bytes()),
        },
        "comparison_rule": "Sealed: the WASM predictions equal the archived Python SDK dev-release predictions "
        f"within rmse_rel {BINDING_TOLERANCE:g} on the same ordered held-out sample IDs. Recomputed from archived "
        "outputs and not sealed: the live reference, within the tolerance of the matched pipeline-vs-reference "
        "comparison, and the standalone C++ operand. Replays refit each sealed recipe in a fresh Core process "
        "and must reproduce its predictions exactly.",
        "counts": {
            "source_cases": len(selected),
            "source_methods": len({method for method, _, _ in selected}),
            "left_to_existing_route": sum(existing.values()),
            "measured_cases": sum(len(ids) for ids in measured.values()),
            "measured_methods": len(measured),
            "sealed_comparisons": dict(
                Counter(f"{row['route']}/{row['status']}" for row in checks)
            ),
            "recomputed_comparisons": dict(
                Counter(
                    f"{row['route']}/{row['comparison_kind']}/{row['status']}"
                    for row in controls_rows
                )
            ),
            "attached_host_comparisons": results["attached"],
            "replays": dict(
                Counter(f"{row['route']}/{row['status']}" for row in replays)
            ),
            "named_input_verifications": dict(
                Counter(
                    "pass" if all(row["checks"].values()) else "fail"
                    for row in verifications
                )
            ),
            "not_run": dict(Counter(row["status"] for row in gaps)),
            "execution_errors": len(errors),
        },
        "max_abs_error": max(
            (row["max_absolute_difference"] for row in checks), default=None
        ),
        "measured": measured,
        "failures": failures,
        "execution_errors": errors,
        "gap_reasons": GAPS,
        "not_run": gaps,
        "comparisons": controls_rows,
        "replays": replays,
        "named_input_verifications": verifications,
        "imports": results["imports"],
    }
    write_json(args.output / "summary.json", summary)
    print(
        json.dumps(
            {"counts": summary["counts"], "max_abs_error": summary["max_abs_error"]},
            indent=2,
        )
    )
    refused = [row for row in gaps if row["status"] == "named_input_capability_gap"]
    return (
        1
        if (
            errors
            or failures
            or refused
            or any(row["status"] != "pass" for row in replays)
            or any(not all(row["checks"].values()) for row in verifications)
        )
        else 0
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--preview", type=Path, required=True, help="Staged matched SDK preview root"
    )
    parser.add_argument(
        "--revision", required=True, help="Methods revision of the source archives"
    )
    parser.add_argument(
        "--core-sdk",
        type=Path,
        required=True,
        help="Core JS SDK entry module (executes and seals)",
    )
    parser.add_argument(
        "--core-revision", required=True, help="Git revision of the Core sources"
    )
    parser.add_argument(
        "--methods-sdk", type=Path, required=True, help="Methods WASM index.js"
    )
    parser.add_argument("--node", default="node")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--method", action="append", help="Restrict to these catalog IDs"
    )
    parser.add_argument(
        "--case",
        action="append",
        metavar="METHOD/SCENARIO",
        help="Restrict to these cases",
    )
    parser.add_argument(
        "--import-from",
        action="append",
        type=Path,
        default=[],
        metavar="RUN",
        help="Verify and copy the sealed archives of an earlier run instead of executing",
    )
    args = parser.parse_args()
    args.core_sdk, args.methods_sdk = (
        args.core_sdk.resolve(),
        args.methods_sdk.resolve(),
    )
    args.preview = args.preview.resolve(strict=True)
    args.output.mkdir(parents=True)
    return campaign(args)


if __name__ == "__main__":
    raise SystemExit(main())
