"""Measure four classifiers through explicit Python SDK execution and archive their outputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections.abc import Iterator
from importlib.metadata import version
from pathlib import Path

import numpy as np
from n4m.roles import PLSLDA, PLSQDA, PLSLogistic, SparsePLSDA
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.utils.metaestimators import available_if

from benchmarks.cross_binding import python_sdk
from benchmarks.cross_binding.pipeline_qualification import (
    IN_N4A_SDK_ENGINES,
    SDK_ENGINE,
    collect,
    compare_classification,
    read_archive,
)
from benchmarks.cross_binding.qualify_registry_predictions import (
    classification_cases,
    transfer_and_specialized_cases,
)
from benchmarks.cross_binding.run_standalone_originals import mat, run_role_request
from benchmarks.cross_binding.run_transform_qualification import runtime_versions
from benchmarks.parity_timing.registry import (
    R_PACKAGE_VERSIONS,
    PlsLdaMassReference,
    PlsLogisticScipyReference,
    PlsQdaMassReference,
    SparsePlsDaPythonReference,
)

PROFILE = "python-sdk-classification-v1"
CLASSES = ["cedar", "fir", "spruce"]
ROLE_TO_FIELD = {
    "decision_function": "decision_scores",
    "predict_proba": "prediction_probabilities",
    "predict_labels": "prediction_labels",
}
FIELD_TO_ROLE = {field: role for role, field in ROLE_TO_FIELD.items()}
# Per-class binding fields, in output order after the predicted labels.
CLASS_FIELDS = ("decision_scores", "prediction_probabilities")
CLASSIFIERS = {
    cls._method_id: cls for cls in (PLSLDA, PLSLogistic, PLSQDA, SparsePLSDA)
}
REFERENCES = {
    PLSLDA._method_id: PlsLdaMassReference,
    PLSLogistic._method_id: PlsLogisticScipyReference,
    PLSQDA._method_id: PlsQdaMassReference,
    SparsePLSDA._method_id: SparsePlsDaPythonReference,
}


class CppRoleClassifier:
    """Fit and query a manifest classifier through the standalone C ABI role runner.

    The runner holds no state between requests, so every query is one native
    ``n4m_estimator_create`` + ``n4m_estimator_fit`` on the stored binary64 rows
    and integer class codes, followed by the requested roles on that fitted
    state. Each response must report the class order fixed at fit time and one
    row per queried sample; per-class fields need one column per class.
    """

    def __init__(self, method: str, params: dict, runner: dict, roles: tuple[str, ...]):
        self.method = method
        self.params = params
        self.runner = runner
        self.roles = ("classes", "predict_labels", *roles)

    def _request(self, roles, X=None) -> dict:
        request = {
            "id": self.method, "op": "fit", "method_id": self.method, "params": self.params,
            "inputs": {"X": mat(self.x_), "labels": self.labels_.tolist()}, "roles": list(roles),
        }
        if X is not None:
            request["eval"] = {"X": mat(X)}
        outputs = run_role_request(self.runner, request)
        classes = np.asarray(outputs["classes"], dtype=np.int64)
        if hasattr(self, "classes_") and not np.array_equal(classes, self.classes_):
            raise ValueError(f"{self.method}: native class order changed between fits")
        return {**outputs, "classes": classes}

    def fit(self, X: np.ndarray, labels: np.ndarray):
        self.x_ = np.asarray(X, dtype=np.float64)
        self.labels_ = np.asarray(labels, dtype=np.int64)
        self.queries_ = {}
        self.classes_ = self._request(("classes",))["classes"]
        return self

    def _query(self, X: np.ndarray) -> dict:
        x = np.ascontiguousarray(X, dtype=np.float64)
        key = hashlib.sha256(x.tobytes() + repr(x.shape).encode()).hexdigest()
        if key not in self.queries_:
            outputs = self._request(self.roles, x)
            rows, width = len(x), len(self.classes_)
            labels = np.asarray(outputs["predict_labels"], dtype=np.int64)
            if labels.shape != (rows,) or not np.isin(labels, self.classes_).all():
                raise ValueError(f"{self.method}: native labels do not match the queried rows and classes")
            values = {"predict_labels": labels}
            for role in self.roles[2:]:
                matrix = outputs[role]
                if (matrix["rows"], matrix["cols"]) != (rows, width):
                    raise ValueError(f"{self.method}: native {role} is not one row per sample and class")
                values[role] = np.asarray(matrix["data"], dtype=np.float64).reshape(rows, width)
            self.queries_[key] = values
        return self.queries_[key]

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self._query(X)["predict_labels"]

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        return self._query(X)["decision_function"]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self._query(X)["predict_proba"]


class QualifiedClassifier(ClassifierMixin, BaseEstimator):
    """Use a matched owner or reference classifier without changing its observation field."""

    fit_data: tuple[np.ndarray, np.ndarray] | None = None
    evaluation_ids: list | None = None
    captured_scores: np.ndarray | None = None
    observed_full_fit: bool = False
    # Fields observed on the held-out rows of the verified full refit.
    capture_fields: tuple[str, ...] = ()
    captured_fields: dict | None = None
    # Binary64 matrices the binding received in the full refit.
    effective_inputs: dict | None = None
    # Standalone C ABI role runner standing in for the binding, and the per-class roles it returns.
    native_runner: dict | None = None
    native_roles: tuple[str, ...] = ()
    # Builds the installed reference estimator for the legacy ``third_party`` operand.
    library_factory = None

    def __init__(self, method: str, params: dict, operand: str, observation: str):
        self.method = method
        self.params = params
        self.operand = operand
        self.observation = observation

    def fit(self, X: np.ndarray, y: np.ndarray):
        x = np.asarray(X, dtype=np.float64)
        targets = np.asarray(y).ravel()
        labels = targets.astype(np.int64)
        self.classes_ = np.arange(len(CLASSES), dtype=np.int64)
        if not np.array_equal(labels, targets) or not np.array_equal(
            np.unique(labels), self.classes_
        ):
            raise ValueError(f"{self.method}: expected all three recorded class codes")
        fit_x, fit_y = type(self).fit_data
        self.is_full_refit_ = np.array_equal(x, fit_x) and np.array_equal(labels, fit_y)
        type(self).observed_full_fit |= self.is_full_refit_
        if self.is_full_refit_:
            type(self).effective_inputs = {
                "x_train": x.copy(),
                "y_train": labels.astype(np.float64),
            }
        if self.operand == "binding":
            runner = type(self).native_runner
            params = self.params
            if self.method == SparsePLSDA._method_id:  # its reference takes the largest indicator
                params = {"classifier": "indicator", **params}
            self.estimator_ = (
                CLASSIFIERS[self.method](**params) if runner is None
                else CppRoleClassifier(self.method, params, runner, type(self).native_roles)
            ).fit(x, labels)
            if not np.array_equal(self.estimator_.classes_, self.classes_):
                raise ValueError(
                    f"{self.method}: native class order differs from the declared code order"
                )
        else:
            factory = (
                type(self).library_factory if self.operand == "third_party"
                else REFERENCES[self.method]
            )
            self.estimator_ = factory(n_classes=len(self.classes_), **self.params)
            self.estimator_.fit(x, np.eye(len(self.classes_))[labels], y_labels=labels)
        return self

    def predict(self, X: np.ndarray, sample_ids=None) -> np.ndarray:
        x = np.asarray(X, dtype=np.float64)
        ids, wanted = list(sample_ids), type(self).evaluation_ids
        observed = self.is_full_refit_ and sorted(ids) == sorted(wanted)
        rows = [ids.index(identifier) for identifier in wanted] if observed else None  # The SDK gives them in its order.
        if self.operand == "binding":
            labels = self.estimator_.predict(x)
            if observed:
                type(self).effective_inputs["x_eval"] = x[rows]
                if self.observation == "decision_scores":
                    type(self).captured_scores = self.estimator_.decision_function(x)[rows]
                for field in type(self).capture_fields:
                    type(self).captured_fields[field] = getattr(
                        self.estimator_, FIELD_TO_ROLE[field]
                    )(x)[rows]
            return labels
        values = self.estimator_.predict(x)
        if observed and self.observation == "decision_scores":
            type(self).captured_scores = values[rows]
        if observed and "prediction_probabilities" in type(self).capture_fields:
            type(self).captured_fields["prediction_probabilities"] = values[rows]
        # The reference's argmax rule supplies labels to the SDK; the
        # independent matrices remain in their declared score/probability field.
        return self.classes_[np.argmax(values, axis=1)]

    @available_if(lambda self: self.observation == "prediction_probabilities")
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        x = np.asarray(X, dtype=np.float64)
        if self.operand == "binding":
            return self.estimator_.predict_proba(x)
        return self.estimator_.predict(x)


def sdk_classify(
    scenario: str, inputs: dict, recipe: dict, fields: tuple[str, ...] | None = None,
    *, native_runner: dict | None = None, library_factory=None,
) -> tuple[list[dict], dict, float]:
    """Get full-refit SDK class predictions, indexed by original sample ID.

    ``fields`` lists the per-class binding outputs to return after the labels,
    in ``CLASS_FIELDS`` order. By default it is the recipe's declared
    observation. A field other than the declared one is read from the binding
    estimator during the same full-refit inference as the SDK labels.
    ``native_runner`` replaces the binding estimator by the standalone C ABI
    role runner at every fit and query of the same SDK graph. ``library_factory``
    builds the estimator for a legacy ``third_party`` operand: an installed
    package in its own language that returns the declared field.
    """
    data = python_sdk.dataset(scenario, inputs)
    data.declare({"task_type": "multiclass_classification", "forced": True})
    class_order = inputs["classes"]
    if class_order != CLASSES:
        raise ValueError("Unexpected class code order")
    folds, step = recipe["pipeline"]
    declared = step["observation"]
    if fields is None:
        fields = () if declared == "prediction_labels" else (declared,)
    extra = tuple(field for field in fields if field != declared)
    if (
        list(fields) != [field for field in CLASS_FIELDS if field in fields]
        or (extra and step["operand"] != "binding")
        or (declared != "prediction_labels" and declared not in fields)
    ):
        raise ValueError(f"{scenario}: unsupported classification output fields")
    classifier = QualifiedClassifier(
        step["method"], step["params"], step["operand"], declared
    )
    QualifiedClassifier.fit_data = (
        np.array(inputs["fit"]["x"]),
        np.array(inputs["fit"]["y"]),
    )
    QualifiedClassifier.evaluation_ids = inputs["evaluate"]["sample_ids"]
    QualifiedClassifier.captured_scores = None
    QualifiedClassifier.observed_full_fit = False
    # Capture the declared probability columns from the exact fitted estimator and query.
    QualifiedClassifier.capture_fields = (
        (*extra, declared) if declared == "prediction_probabilities" else extra
    )
    QualifiedClassifier.captured_fields = {}
    QualifiedClassifier.effective_inputs = None
    QualifiedClassifier.native_runner = native_runner
    QualifiedClassifier.native_roles = tuple(FIELD_TO_ROLE[field] for field in fields)
    QualifiedClassifier.library_factory = library_factory
    if native_runner is not None and step["operand"] != "binding":
        raise ValueError(f"{scenario}: the C++ role runner replaces only the binding operand")
    if (step["operand"] == "third_party") != (library_factory is not None):
        raise ValueError(f"{scenario}: the third_party operand and its estimator factory go together")
    result, receipt, elapsed = python_sdk.run(
        [StratifiedKFold(**folds["params"]), {"model": classifier}], data, engine=recipe["engine"], random_state=0
    )
    if not QualifiedClassifier.observed_full_fit:
        raise ValueError(
            f"{scenario}: expected the requested SDK route and one verified full-calibration refit"
        )
    record = python_sdk.final_row(result)
    expected_ids = inputs["evaluate"]["sample_ids"]
    observed = python_sdk.aligned([record], expected_ids, "y_true").reshape(-1)
    if not np.array_equal(observed, inputs["evaluate"]["y"]):
        raise ValueError(f"{scenario}: SDK evaluation target identities differ")
    labels = python_sdk.aligned([record], expected_ids).reshape(-1)
    codes = labels.astype(np.int64)
    if (
        not np.array_equal(labels, codes)
        or not np.isin(codes, np.arange(len(class_order))).all()
    ):
        raise ValueError(f"{scenario}: SDK did not return valid class codes")
    blocks = [
        {
            "name": "prediction_labels",
            "sample_ids": expected_ids,
            "classes": class_order,
            "values": [class_order[code] for code in codes],
        },
    ]
    for field in fields:
        if field == declared == "prediction_probabilities":
            values = np.asarray(QualifiedClassifier.captured_fields.get(field))
            if not np.array_equal(python_sdk.aligned([record], expected_ids, "y_proba"), values):
                raise ValueError(
                    f"{scenario}: SDK probabilities differ from full-refit inference"
                )
        elif field == declared:
            # The SDK store has no decision-score field. These are the
            # classifier's raw scores observed during full-refit inference.
            values = np.asarray(QualifiedClassifier.captured_scores)
        else:
            values = np.asarray(QualifiedClassifier.captured_fields.get(field))
        if (
            values.shape != (len(expected_ids), len(class_order))
            or not np.isfinite(values).all()
        ):
            raise ValueError(f"{scenario}: malformed {field}")
        if field == "prediction_probabilities" and (
            np.any(values < 0)
            or np.any(values > 1)
            or not np.allclose(values.sum(axis=1), 1.0, atol=1e-12, rtol=0)
        ):
            raise ValueError(
                f"{scenario}: prediction probabilities do not normalize row-wise"
            )
        blocks.append(
            {
                "name": field,
                "sample_ids": expected_ids,
                "classes": class_order,
                "values": values.tolist(),
            }
        )
    return blocks, receipt, elapsed


def scenarios(method: str) -> Iterator:
    source = (
        transfer_and_specialized_cases()
        if method == SparsePLSDA._method_id
        else classification_cases()
    )
    yield from (case for case in source if case.method == method)


def case_inputs(case) -> dict:
    """Return the stratified fit/evaluate partitions archived for a registry case."""
    fit, evaluate = train_test_split(
        np.arange(len(case.train)),
        test_size=0.25,
        stratify=case.labels,
        random_state=case.seed + 1,
    )
    inputs = {"classes": CLASSES}
    for role, order in (("fit", np.sort(fit)), ("evaluate", np.sort(evaluate))):
        inputs[role] = {
            "x": case.train[order].astype(np.float32).tolist(),
            "y": case.labels[order].tolist(),
            "sample_ids": [f"{case.seed}-specimen-{13 * i + 7}" for i in order],
        }
    return inputs


def reference_versions(case) -> dict:
    """Return the package versions of a case's live independent reference."""
    if case.package == "pls+MASS":
        return {
            "R": R_PACKAGE_VERSIONS["base"],
            "pls": R_PACKAGE_VERSIONS["pls"],
            "MASS": R_PACKAGE_VERSIONS["mass"],
        }
    packages = ("numpy", "scipy") if case.package == "scipy" else ("numpy",)
    return {key: version(key) for key in packages}


def case_recipe(method: str, case, operand: str, engine: str) -> dict:
    """Return the Python SDK recipe of the binding or reference operand."""
    operator = (
        f"n4m.roles.{CLASSIFIERS[method].__name__}"
        if operand == "binding"
        else case.reference_name
    )
    return {
        "language": "python",
        "profile": PROFILE,
        "engine": engine,
        "pipeline": [
            {
                "id": "folds",
                "kind": "cross_validation",
                "params": {"n_splits": 3, "shuffle": True, "random_state": 43},
            },
            {
                "id": "test",
                "kind": "classifier",
                "method": method,
                "operator": operator,
                "params": case.params,
                "operand": operand,
                "observation": ROLE_TO_FIELD[case.role],
            },
        ],
    }


def default_engine(method: str) -> str:
    """Return the strict SDK engine of fresh classifier campaigns."""
    return SDK_ENGINE


def experiment(method: str, library: Path, engine: str) -> dict:
    native_runtime, sdk_runtime = runtime_versions(library)
    sdk_runtime["engine"] = engine
    native_runtime["qualification_source_sha256"] = hashlib.sha256(
        Path(__file__).read_bytes()
    ).hexdigest()
    rows = []
    for case in scenarios(method):
        inputs = case_inputs(case)
        identifier = case.scenario.replace("/", "-")
        runs = []
        for operand, runtime in (
            ("binding", {**sdk_runtime, **native_runtime}),
            (
                "reference",
                {**sdk_runtime, "reference_versions": reference_versions(case)},
            ),
        ):
            recipe = case_recipe(method, case, operand, engine)
            outputs, receipt, elapsed = sdk_classify(identifier, inputs, recipe)
            runs.append(
                {
                    "role": operand,
                    "mode": "in-n4a",
                    "recipe": recipe,
                    "outputs": outputs,
                    "runtime": {
                        **runtime,
                        "engine_receipt": receipt,
                        "execution_engine": receipt["engine"],
                        **(
                            {"probability_source": "held-out inference on the SDK-fitted estimator"}
                            if engine == "dag-ml" and case.role == "predict_proba"
                            else {}
                        ),
                        "elapsed_ms": elapsed,
                        "timing_scope": "Full Python SDK stratified CV, refit and classification output capture",
                    },
                }
            )
        comparisons = compare_classification(
            *(run["outputs"] for run in runs), case.tolerance
        )
        rows.append(
            {
                "id": identifier,
                "inputs": inputs,
                "runs": runs,
                "comparisons": comparisons,
            }
        )
    return {"method_id": method, "cases": rows}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core-sdk", required=True, type=Path)
    parser.add_argument("--node", default="node")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--method", choices=sorted(CLASSIFIERS))
    parser.add_argument("--engine", choices=sorted(IN_N4A_SDK_ENGINES))
    parser.add_argument("--replay", type=Path, action="append")
    args = parser.parse_args()
    if args.replay:
        report = []
        for archive in args.replay:
            archived = read_archive(archive, args.core_sdk, args.node)
            recipe = archived["recipe"]
            if recipe.get("profile") != PROFILE:
                raise ValueError("Unsupported classification qualification recipe")
            fresh, _, _ = sdk_classify(
                archived["run"]["scenario"], archived["dataset"], recipe
            )
            report.append(
                {
                    "archive": str(archive),
                    "exact_replay": fresh == archived["result"]["outputs"],
                }
            )
        print(json.dumps(report, indent=2))
        return int(not all(item["exact_replay"] for item in report))
    if args.out is None or args.method is None:
        parser.error("--method and --out are required for new experiments")
    engine = args.engine or "dag-ml"
    results = experiment(args.method, Path(os.environ["N4M_LIB_PATH"]), engine)
    collect(results, "test", args.out, args.core_sdk, args.node)
    return int(
        any(
            not item["passed"]
            for case in results["cases"]
            for item in case["comparisons"]
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
