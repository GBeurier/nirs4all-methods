# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""The calls of the installed Python SDK that the qualification runners share.

A runner measures the rows that leave a step. The last step of its recipe is ``CaptureRows``, a model that keeps the
rows that the SDK gives to the final fit and to the prediction of the held-out rows. A run also needs one fold, which
holds out the first calibration row. The final model learns from all of them, and it is the measurement.
"""

from __future__ import annotations

import hashlib
import json
import sys
from contextlib import redirect_stdout
from time import perf_counter
from typing import TYPE_CHECKING

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.model_selection import PredefinedSplit

if TYPE_CHECKING:
    from nirs4all.data import SpectroDataset

ENGINE = "dag-ml"


class CaptureRows(RegressorMixin, BaseEstimator):
    """Keep the rows of the last fit and those of the last prediction."""

    fitted: dict | None = None
    predicted: dict | None = None

    def fit(self, X, y, sample_ids=None, metadata=None):
        type(self).fitted = {
            "ids": list(sample_ids), "x": X.copy(), "y": np.array(y),
            "origins": [row["row"] for row in metadata],
        }
        return self

    def predict(self, X, sample_ids=None):
        type(self).predicted = {"ids": list(sample_ids), "x": X.copy()}
        return np.zeros((len(X), *self.fitted["y"].shape[1:]))


class WholeCohort(TransformerMixin, BaseEstimator):
    """Fit ``transformer`` on all the ``rows`` of the calibration cohort. The model of the fold reads its rows unchanged."""

    def __init__(self, transformer, rows):
        self.transformer = transformer
        self.rows = rows

    def fit(self, X, y=None):
        self.active_ = len(X) == self.rows
        if self.active_:
            self.transformer.fit(X, y)
        return self

    def transform(self, X):
        return self.transformer.transform(X) if self.active_ else X


class Observation(RegressorMixin, BaseEstimator):
    """A last step that calls ``observe`` once with the whole calibration cohort.

    Args:
        config: What ``observe`` needs, with the ``fit_sample_ids`` and, for an observation of the held-out rows, their
            ``query_sample_ids``.
    """

    captured = None

    def __init__(self, config):
        self.config = config

    def observe(self, fit: dict, query: dict | None):
        """The observation. Both blocks hold ``x`` and ``metadata``, and ``fit`` holds ``y``."""
        raise NotImplementedError

    def fit(self, X, y, sample_ids=None, metadata=None):
        self.block_ = {"x": X, "y": y, "metadata": metadata} if list(sample_ids) == self.config["fit_sample_ids"] else None
        if self.block_ is not None and "query_sample_ids" not in self.config:
            type(self).captured = self.observe(self.block_, None)
        return self

    def predict(self, X, sample_ids=None, metadata=None):
        ids, wanted = list(sample_ids), self.config.get("query_sample_ids")
        if self.block_ is not None and wanted is not None and sorted(ids) == sorted(wanted):
            rows = [ids.index(identifier) for identifier in wanted]
            type(self).captured = self.observe(self.block_, {"x": X[rows], "metadata": [metadata[row] for row in rows]})
        return np.zeros(len(X))


def is_spectral_transformer(kind: type) -> bool:
    """A subclass has already loaded the SDK mixin when its class was defined."""
    mixin = sys.modules.get("nirs4all.operators.base.spectra_mixin")
    return mixin is not None and issubclass(kind, mixin.SpectraTransformerMixin)


def dataset(name: str, inputs: dict, targets=None) -> SpectroDataset:
    """The ``fit`` rows of a scenario as the train partition and its ``evaluate`` rows as the test partition.

    ``targets`` gives the target of the rows of each role, by default the one of ``inputs``. A run without a target still
    needs one, and those rows count up.
    """
    from nirs4all.data import SpectroDataset

    data = SpectroDataset(name)
    for role, partition in (("fit", "train"), ("evaluate", "test")):
        block = inputs[role]
        x = np.asarray(block["x"], dtype=block.get("x_dtype"))
        names = {"wavelengths": [str(v) for v in block["axis"]], "unit": block["axis_unit"]} if "axis" in block else {}
        data.add_samples(x, {"partition": partition}, **names)
        y = block.get("y") if targets is None else targets[role]
        data.add_targets(np.arange(len(x)) + 0.5 if y is None else np.asarray(y, dtype=np.float64))
        columns = {"sample_id": block["sample_ids"], "row": block["sample_ids"]}
        if "groups" in block:
            columns["cv_group"] = block["groups"]
        data.add_metadata(np.column_stack([np.asarray(v, dtype=object) for v in columns.values()]), list(columns))
    data.declare({"task_type": "regression", "forced": True})
    return data


def run(steps: list, data: SpectroDataset, *, engine: str = ENGINE, **options):
    """Run a recipe with ``nirs4all.run``.

    Returns:
        The result, a receipt with the engine that ran and the recipe as Core read it, and the time in milliseconds.
    """
    import nirs4all

    with redirect_stdout(sys.stderr):
        started = perf_counter()
        result = nirs4all.run(steps, data, **{"save_artifacts": False, "save_charts": False, **options})
        elapsed_ms = (perf_counter() - started) * 1000
    if result.execution_engine != engine:
        raise ValueError(f"nirs4all.run executed through {result.execution_engine!r}, not {engine!r}")
    recipe = json.dumps(result.pipeline.config["pipeline"]["dsl"], allow_nan=False)
    receipt = {
        "engine": engine,
        "execution_profile": "strict",
        "sdk_execution": {
            "entry_point": "nirs4all.run",
            "recipe_format": "json",
            "recipe": recipe,
            "recipe_sha256": hashlib.sha256(recipe.encode("utf-8")).hexdigest(),
        },
    }
    return result, receipt, elapsed_ms


def one_fold(data: SpectroDataset) -> PredefinedSplit:
    """The fold that holds out the first calibration row."""
    fold = np.full(len(data.x({"partition": "train"})), -1)
    fold[0] = 0
    return PredefinedSplit(fold)


def capture(steps: list, data: SpectroDataset, *, engine: str = ENGINE):
    """Run ``steps`` on all the calibration rows and read what they give.

    Returns:
        The result, the rows of the final fit, the held-out rows in the order of ``data``, the receipt and the time in
        milliseconds.
    """
    CaptureRows.fitted = CaptureRows.predicted = None
    result, receipt, elapsed_ms = run([*steps, one_fold(data), CaptureRows()], data, engine=engine, random_state=0)
    query = CaptureRows.predicted
    ids = data.metadata({"partition": "test"}, columns=["sample_id"])["sample_id"].to_list()
    held_out = {"ids": ids, "x": query["x"][[query["ids"].index(identifier) for identifier in ids]]}
    return result, CaptureRows.fitted, held_out, receipt, elapsed_ms


def observe(step: Observation, data: SpectroDataset, *, engine: str = ENGINE):
    """Run ``step`` alone; return its observation, the receipt and the time in milliseconds."""
    type(step).captured = None
    _, receipt, elapsed_ms = run([one_fold(data), step], data, engine=engine, random_state=0)
    if type(step).captured is None:
        raise ValueError("The SDK did not give the whole calibration cohort to the observation")
    return type(step).captured, receipt, elapsed_ms


def aligned(rows: list[dict], ids: list, field: str = "y_pred") -> np.ndarray:
    """The values of ``field`` in the prediction ``rows``, one line for each of ``ids`` in their order."""
    values = {}
    for row in rows:
        for identifier, value in zip(row["sample_ids"], np.asarray(row[field]).reshape(len(row["sample_ids"]), -1), strict=True):
            if identifier in values:
                raise ValueError(f"Repeated prediction for {identifier}")
            values[identifier] = value
    if set(values) != set(ids):
        raise ValueError("The SDK predicted other rows than the declared ones")
    return np.asarray([values[identifier] for identifier in ids])


def final_row(result) -> dict:
    """The prediction of the held-out rows by the model of all the calibration rows."""
    import nirs4all

    (row,) = nirs4all.results(result, "query", filters={"partition": "test", "fold_id": "final"})
    return row
