# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Importable estimator for the strict SDK full-training callback."""

import json

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin

from benchmarks.cross_binding.core_aom import execute_staged_selection_json
from benchmarks.cross_binding.pipeline_qualification import raw_f64le_sha256


def fit_campaign(ids, x, y, request):
    """Fit the public recipe with the IDs in buffer order, independent of fold order."""
    from adapters.methods_staged_selection import MethodsStagedSelection

    controller = MethodsStagedSelection(ids, x, y)
    outcome = json.loads(
        execute_staged_selection_json(json.dumps(request), controller.invoke)
    )
    fitted = controller.models[outcome.pop("model")["handle"]]
    return outcome, fitted


class StagedCampaign(RegressorMixin, BaseEstimator):
    """Keep the original inner FoldSet inside one SDK full-training model."""

    def __init__(self, request, sample_ids, x_digest, y_digest):
        self.request = request
        self.sample_ids = sample_ids
        self.x_digest = x_digest
        self.y_digest = y_digest

    fitted = None

    def fit(self, X, y):
        """Refuse any change of the calibration cohort before entering selection. The model of the fold does nothing."""
        self.model_ = None
        if len(X) < len(self.sample_ids):
            return self
        x = np.ascontiguousarray(X, dtype=np.float64)
        targets = np.asarray(y, dtype=np.float64).ravel()
        if (
            len(x) != len(self.sample_ids)
            or raw_f64le_sha256(x) != self.x_digest
            or raw_f64le_sha256(targets) != self.y_digest
        ):
            raise ValueError("The SDK reordered or changed calibration rows")
        self.outcome_, self.model_ = fit_campaign(
            self.sample_ids, x, targets, self.request
        )
        type(self).fitted = self
        return self

    def predict(self, X):
        """Predict through the model selected and refitted by the inner campaign."""
        if self.model_ is None:
            return np.zeros(len(X))
        return self.model_.predict(np.ascontiguousarray(X, dtype=np.float64)).ravel()
