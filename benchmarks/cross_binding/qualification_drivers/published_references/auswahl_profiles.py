# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Run auswahl 0.9.0 unchanged and record semantic RandomState results."""

import json
import sys
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

import numpy as np
from auswahl import CARS, SPA, VIP_SPA, VISSA, IntervalRandomFrog, RandomFrog
from auswahl import _cars as cars_module
from auswahl._base import SpectralSelector
from sklearn.cross_decomposition import PLSRegression

PINNED = {
    "auswahl": "0.9.0",
    "scikit-learn": "1.4.2",
    "numpy": "1.26.4",
    "scipy": "1.11.4",
}


class RecordedState(np.random.RandomState):
    """Preserve NumPy's returned values and each package-level random call."""

    def __init__(self, seed: int, records: list[np.ndarray]) -> None:
        super().__init__(seed)
        self.records = records
        self.in_choice = False

    def choice(self, a, size=None, replace=True, p=None):
        self.in_choice = True
        try:
            values = super().choice(a, size=size, replace=replace, p=p)
        finally:
            self.in_choice = False
        if np.isscalar(a):
            self.records.append(np.atleast_1d(values).copy())
        else:
            positions = {value: index for index, value in enumerate(a)}
            self.records.append(np.asarray([positions[value] for value in values]))
        return values

    def permutation(self, x):
        values = super().permutation(x)
        if not self.in_choice:
            # VISSA passes a list of booleans. Any within-value permutation
            # reconstructs its observed mask without inventing random choices.
            first_false = int(np.sum(x))
            ones, zeros = iter(range(first_false)), iter(range(first_false, len(x)))
            self.records.append(
                np.asarray([next(ones if value else zeros) for value in values])
            )
        return values

    def normal(self, loc=0.0, scale=1.0, size=None):
        value = super().normal(loc, scale, size)
        self.records.append(np.atleast_1d(value).copy())
        return value

    def random(self, size=None):
        value = super().random(size)
        self.records.append(np.atleast_1d(value).copy())
        return value

    def random_integers(self, low, high=None, size=None):
        values = super().random_integers(low, high, size)
        self.records.append(np.atleast_1d(values).copy())
        return values


def run(
    operation: str, x: np.ndarray, y: np.ndarray, params: dict
) -> tuple[dict, list[np.ndarray], dict]:
    records: list[np.ndarray] = []
    observed_scores: list[float] = []
    vissa_scores: list[float] = []
    original_evaluate = SpectralSelector.evaluate
    original_subset = VISSA._fit_model_on_subset

    def observe_evaluate(selector, X, y, model, do_cv=True, *args):
        result = original_evaluate(selector, X, y, model, do_cv, *args)
        if do_cv:
            observed_scores.append(-result[0])
        return result

    def observe_subset(selector, *args):
        score = original_subset(selector, *args)
        vissa_scores.append(score)
        return score

    def check_cars_state(seed):
        if isinstance(seed, (int, np.integer)):
            return RecordedState(int(seed), records)
        return cars_module_state(seed)

    cars_module_state = cars_module.check_random_state
    selector = {
        "spa": SPA,
        "vip_spa": VIP_SPA,
        "cars": CARS,
        "random_frog": RandomFrog,
        "irf": IntervalRandomFrog,
        "vissa": VISSA,
    }[operation]
    options = dict(params)
    n_components = options.pop("n_components")
    scale = options.pop("scale")
    seed = options.pop("seed", 0)
    if operation not in {"spa", "vip_spa"}:
        options["random_state"] = RecordedState(seed, records)
    model = selector(
        **options, pls=PLSRegression(n_components=n_components, scale=scale), n_jobs=1
    )
    with (
        patch.object(SpectralSelector, "evaluate", observe_evaluate),
        patch.object(cars_module, "check_random_state", check_cars_state),
        patch.object(VISSA, "_fit_model_on_subset", observe_subset),
    ):
        model.fit(x, y)

    outputs = {"selected_indices": model.get_support(indices=True)}
    derived = {}
    if operation in {"spa", "vip_spa"}:
        outputs["cv_mse_by_start"] = observed_scores
        outputs["cv_mse"] = min(observed_scores)
    if operation == "vip_spa":
        outputs["vip_scores"] = model.vip.vips_
        derived["vip_mask"] = (model.vip.vips_ > 0.3).ravel().tolist()
    if operation in {"random_frog", "irf"}:
        outputs["frequencies"] = model.frequencies_
    if operation == "cars":
        outputs.update(
            feature_importance=model.feature_importance_,
            cv_mse_by_run=observed_scores,
            cv_mse=min(observed_scores),
        )
    if operation == "vissa":
        models = model.n_submodels
        elite = np.clip(int(model.ratio_submodel_selection * models), 2, models)
        scores = np.asarray(vissa_scores).reshape(-1, models)
        outputs.update(
            frequencies=model.frequency_,
            n_iter=model.n_iter_,
        )
        derived["cv_mse_by_iteration"] = (
            -np.sort(scores, axis=1)[:, -elite:].mean(axis=1)
        ).tolist()
    return outputs, records, derived


def main() -> None:
    versions = {package: version(package) for package in PINNED}
    if versions != PINNED:
        raise RuntimeError(f"auswahl reference requires {PINNED}; found {versions}")
    operation, directory = sys.argv[1:]
    if operation in {"random_frog", "vissa", "irf"}:
        # Exercise the actual tie order in this interpreter before collecting draws.
        expected = [0, *range(23, 0, -1), 24, 25]
        if np.argsort(np.ones(26)).tolist() != expected:
            raise RuntimeError("The auswahl profile requires scalar NumPy 1.26 indirect quicksort")
    work = Path(directory)
    request = json.loads((work / "request.json").read_text())
    x, y = (
        np.fromfile(work / f"{name}.f64", dtype="<f8").reshape(request["inputs"][name])
        for name in ("X", "y")
    )
    outputs, records, derived = run(operation, x, y.ravel(), request["params"])
    if records:
        outputs["draw_lengths"] = [len(record) for record in records]
        outputs["draw_values"] = np.concatenate(records)
    shapes = {}
    for name, array in outputs.items():
        value = np.asarray(array, dtype="<f8").reshape(1, -1)
        value.tofile(work / f"{name}.f64")
        shapes[name] = value.shape
    (work / "response.json").write_text(
        json.dumps(
            {"outputs": shapes, "versions": versions, "notes": {"derived": derived}}
        )
    )


if __name__ == "__main__":
    main()
