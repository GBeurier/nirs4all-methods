# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Matched Python-reference classifier fit and prediction on the declared folds."""

import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from sklearn.model_selection import StratifiedKFold

from benchmarks.cross_binding import run_classification_qualification as classification
from benchmarks.cross_binding.augmentation_timing import worker
from benchmarks.cross_binding.paired_operator_timing import (
    ORDER,
    WARMUPS,
    paired_trials,
)
from benchmarks.cross_binding.remeasure_cli_pairs import timing_pair
from benchmarks.cross_binding.run_reference_typed_fixtures import class_output
from benchmarks.cross_binding.run_standalone_originals import mat, matrix_of


def classifier_trials(args, scope, inputs, recipes):
    method = scope["method"]
    (split, binding), (reference_split, reference) = (
        recipes[arm]["pipeline"] for arm in ("binding", "reference")
    )
    if split != reference_split or binding["observation"] != reference["observation"]:
        raise ValueError(
            "Classifiers must use the same calibration folds and observed prediction field"
        )
    fit, evaluate = (inputs[role] for role in ("fit", "evaluate"))
    x, query = (
        np.asarray(block["x"], dtype=np.float32).astype(np.float64)
        for block in (fit, evaluate)
    )
    y = np.asarray(fit["y"], dtype=np.int64)
    width = len(inputs["classes"])
    codes = np.arange(width)
    targets = np.eye(width)[y]
    folds = list(StratifiedKFold(**split["params"]).split(x, y))
    cohorts = [(x[train], y[train], targets[train], x[test]) for train, test in folds]
    cohorts.append((x, y, targets, query))
    field = binding["observation"]
    role = classification.FIELD_TO_ROLE[field]
    labels_only = role == "predict_labels"
    executable = args.probe.with_name("n4m_standalone_role_runner").resolve(strict=True)
    requests = [
        json.dumps(
            {
                "id": scope["scenario"],
                "op": "fit",
                "method_id": method,
                "params": binding["params"],
                "operator_clock": True,
                "inputs": {"X": mat(train), "labels": labels.tolist()},
                "eval": {"X": mat(test)},
                "roles": ["classes", role],
            },
            allow_nan=False,
        )
        for train, labels, _, test in cohorts
    ]
    with worker([str(executable), "--single-thread"]) as (identity, request_native):
        if (
            identity["git_revision"],
            identity["version"],
            Path(identity["library_path"]).resolve(),
        ) != (
            args.revision,
            args.version,
            args.library.resolve(),
        ):
            raise ValueError("The classifier runner uses another native build")

        def native():
            elapsed = 0
            for request in requests:
                observed = request_native(request)
                if (
                    observed["status"] != "ok"
                    or observed["id"] != scope["scenario"]
                    or observed["operator_calls"] != 2
                ):
                    raise ValueError(
                        "Expected one native classifier fit and one prediction"
                    )
                elapsed += observed["operator_ms"]
                outputs = observed["outputs"]
                if not np.array_equal(outputs["classes"], codes):
                    raise ValueError("The classifier returned another class-code order")
            values = None if labels_only else matrix_of(outputs[role])
            labels = outputs[role] if labels_only else np.argmax(values, axis=1)
            return class_output(inputs, field, values, labels), elapsed

        def independent():
            duration = 0
            for train, labels, encoding, query in cohorts:
                model = classification.REFERENCES[method](
                    n_classes=width, **reference["params"]
                )
                started = perf_counter_ns()
                model.fit(train, encoding, y_labels=labels)
                values = model.predict(query)
                if labels_only:
                    labels = np.argmax(values, axis=1)
                duration += perf_counter_ns() - started
            if not labels_only:
                labels = np.argmax(values, axis=1)
            return class_output(inputs, field, values, labels), duration / 1e6

        trials = paired_trials(
            {"native": native, "reference": independent}, args.samples
        )
    pair = timing_pair(
        scope,
        trials,
        operation=f"Fit and compute {field} for each declared calibration fold and the full-calibration refit",
        warmups=WARMUPS,
    )
    return (
        pair,
        trials,
        executable,
        {
            "method": method,
            "order": ORDER,
            "calls_per_sample": 1,
            "fold_fit_predict_calls_per_sample": len(cohorts),
            "native_call": f"n4m_estimator_fit + n4m_estimator_{role}",
            "reference_call": reference["operator"],
        },
    )
