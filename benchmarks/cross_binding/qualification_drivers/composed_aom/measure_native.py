# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Measure standalone staged AOM against matched fixture outputs."""

import json
import os
import subprocess
import sys
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
from n4m._impl import native
from sklearn.model_selection import KFold

from benchmarks.cross_binding.collect_portable_aom import observed_linkage
from benchmarks.cross_binding.qualification_fixture_inventory import read_record

base, executable, library, dag_library = map(Path, sys.argv[1:])
root = base / "complete-fixtures"
scenarios = json.loads((root / "manifest.json").read_bytes())["scenarios"]
out = base / f"native-composed-aom-v2-{os.getenv('N4M_CAMPAIGN_BUILD', 'dev-release')}"
out.mkdir(exist_ok=True)
methods = {"aom_pop.aom_chain_screen_refit", "aom_pop.aom_staged_chain_campaign"}


def write(path, value):
    path.write_text(json.dumps(value, separators=(",", ":"), allow_nan=False))
    return str(path)


def compile_request(method, dataset, options):
    calibration_ids = dataset["fit"]["sample_ids"]
    cv = options["cv"]
    fold_ids = options.get("fold_ids") or [
        index * cv // len(calibration_ids) for index in range(len(calibration_ids))
    ]
    fold_set = {
        "id": "fold:qualification-calibration",
        "sample_ids": calibration_ids,
        "sample_groups": {sample: sample for sample in calibration_ids},
        "folds": [
            {
                "fold_id": f"fold:{fold}",
                "train_sample_ids": [
                    sample
                    for sample, value in zip(calibration_ids, fold_ids, strict=True)
                    if value != fold
                ],
                "validation_sample_ids": [
                    sample
                    for sample, value in zip(calibration_ids, fold_ids, strict=True)
                    if value == fold
                ],
            }
            for fold in sorted(set(fold_ids))
        ],
    }
    default = {
        "families": None,
        "templates": None,
        "max_chains": None,
        "heads": ("ridge", "pls"),
        "ridge_lambdas": (0.01, 0.1, 1.0, 10.0),
        "pls_components": (1, 2, 4),
        "top_k": 50,
        "pls_score_mode": "cv",
        "moment_policy": "auto",
        "chain_ordering": "input",
        "split_head_scoring": "off",
        **options,
    }
    if method.endswith("staged_chain_campaign"):
        stages = native._normalize_staged_chain_stages(
            options.get("stages"),
            plan=options.get("plan", "compact_wide_lab"),
            defaults=default,
        )
    else:
        stages = [
            {"name": "screen", "profile": options.get("profile", "lab"), **default}
        ]
    bank = {}
    observed = []
    for stage in stages:
        chains = (
            [native._canonicalize_aom_chain(chain) for chain in options["chains"]]
            if "chains" in options
            else native.build_aom_strict_chain_grid(
                stage["profile"],
                families=stage["families"],
                templates=stage["templates"],
                max_chains=stage["max_chains"],
            )
        )
        chain_ids = []
        for chain in chains:
            descriptor = tuple(
                (native._AOM_STRICT_OPERATOR_KINDS[k], tuple(v)) for k, v in chain
            )
            if descriptor not in bank:
                bank[descriptor] = f"chain-{len(bank):04d}"
            chain_ids.append(bank[descriptor])
        observed.append(
            {
                "id": stage["name"],
                "chain_ids": chain_ids,
                "ridge_lambdas": stage["ridge_lambdas"]
                if "ridge" in stage["heads"]
                else [],
                "pls_components": stage["pls_components"]
                if "pls" in stage["heads"]
                else [],
                "batch_size": options["chain_chunk_size"],
                "top_k": stage["top_k"],
                "per_head_top_k": options.get("refit_per_head_top_k"),
                "pls_score_mode": stage["pls_score_mode"],
                "moment_policy": stage["moment_policy"],
            }
        )
    return {
        "schema_version": 1,
        "method_id": method,
        "fold_set": fold_set,
        "chains": {name: key for key, name in bank.items()},
        "stages": observed,
        "fit": {
            key: options.get(key, value)
            for key, value in {
                "center_x": True,
                "center_y": True,
                "scale_x": False,
                "scale_y": False,
                "moment_policy": "auto",
            }.items()
        },
        "refit_top_k": options["refit_top_k"],
        "refit_per_head_top_k": options.get("refit_per_head_top_k"),
        "exact_batch_size": options["chain_chunk_size"],
    }


for scope in scenarios:
    method, scenario = scope["method"], scope["scenario"]
    if method not in methods:
        continue
    route = scope["routes"][0]
    dataset, recipe = (read_record(root, route[key]) for key in ("dataset", "recipe"))
    fit, query = dataset["fit"], dataset["evaluate"]
    split, learner = recipe["pipeline"]
    work = out / f"{method}-{scenario}"
    work.mkdir(exist_ok=True)
    env = dict(
        os.environ,
        LD_DEBUG="libs",
        LD_LIBRARY_PATH=f"{library.parent}:{dag_library.parent}",
    )
    elapsed_ms = 0.0
    all_kfolds = []
    for idx, (training, validation) in enumerate(
        KFold(**split["params"]).split(fit["sample_ids"])
    ):
        fold_fit = {
            name: [fit[name][index] for index in training]
            for name in ("sample_ids", "x", "y")
        }
        fold_query = [fit["x"][index] for index in validation]
        all_kfolds.append((fold_fit, fold_query, f"validation-{idx}"))
    all_kfolds.append((fit, query["x"], "heldout"))
    for training_data, validation_data, fold in all_kfolds:
        partition = work / fold
        partition.mkdir(exist_ok=True)
        request = compile_request(method, {"fit": training_data}, learner["params"])
        env["AOM_CALIBRATION"] = write(
            partition / "fit.json",
            {
                "calibration_ids": training_data["sample_ids"],
                "x": training_data["x"],
                "y": np.reshape(training_data["y"], -1).tolist(),
            },
        )
        env["AOM_HOLDOUT"] = write(partition / "holdout.json", validation_data)
        env["AOM_PREDICTIONS"] = str(partition / "predictions.json")
        request_path = write(partition / "request.json", request)
        result_path = partition / "outcome.json"
        log = partition / "loader.log"
        with log.open("w") as stderr:
            started = perf_counter()
            subprocess.run(
                [executable, "--request", request_path, "--output", result_path],
                env=env,
                stderr=stderr,
                check=True,
            )
            elapsed_ms += (perf_counter() - started) * 1000
        observed_linkage(
            log, {"libn4m.so.2": library, "libdag_ml_capi.so": dag_library}
        )
    assert fold == "heldout"
    work = partition
    observed = np.asarray(json.loads((work / "predictions.json").read_bytes())).reshape(
        -1, 1
    )
    raw = json.loads(
        (
            base / f"anchored-sdk-composition-{method}" / f"{method}-{scenario}.json"
        ).read_bytes()
    )
    deltas = {}
    for key, entry in raw.items():
        if isinstance(entry, dict) and "outputs" in entry:
            [prediction] = entry["outputs"]
            assert prediction["sample_ids"] == query["sample_ids"]
            expected = np.asarray(prediction["values"]).reshape(-1, 1)
            deltas[key] = float(np.max(np.abs(observed - expected)))
    print(method, scenario, deltas, flush=True)
    write(
        work / "measurement.json",
        {
            "method": method,
            "scenario": scenario,
            "elapsed_ms": elapsed_ms,
            "fixture_sha256": route["dataset"]["sha256"],
            "request_sha256": sha256(Path(request_path).read_bytes()).hexdigest(),
            "native_library_sha256": sha256(library.read_bytes()).hexdigest(),
            "dag_library_sha256": sha256(dag_library.read_bytes()).hexdigest(),
            "deltas": deltas,
            "prediction": observed.tolist(),
        },
    )
