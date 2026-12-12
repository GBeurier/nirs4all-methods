# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Record the RandomState calls made by sklearn's stratified splitter."""

import numpy as np


def kbins_stratified(y, n_bins: int, strategy: str, test_size: float, seed: int):
    from sklearn import __version__
    from sklearn.model_selection import StratifiedShuffleSplit
    from sklearn.preprocessing import KBinsDiscretizer

    records = []

    def positions(values, selected):
        lookup = {int(value): i for i, value in enumerate(values)}
        return [lookup[int(value)] for value in selected]

    class RecordingState(np.random.RandomState):
        _inside_choice = False

        def choice(self, a, size=None, replace=True, p=None):
            self._inside_choice = True
            try:
                selected = super().choice(a, size=size, replace=replace, p=p)
            finally:
                self._inside_choice = False
            records.append(positions(a, selected))
            return selected

        def permutation(self, x):
            selected = super().permutation(x)
            if not self._inside_choice:
                records.append(
                    selected.copy() if np.isscalar(x) else positions(x, selected)
                )
            return selected

    options = {"quantile_method": "linear"} if strategy == "quantile" else {}
    labels = KBinsDiscretizer(
        n_bins=n_bins, encode="ordinal", strategy=strategy, subsample=None, **options
    ).fit_transform(y)[:, 0]
    train, test = next(
        StratifiedShuffleSplit(
            n_splits=1, test_size=test_size, random_state=RecordingState(seed)
        ).split(y, labels)
    )
    return {
        "version": __version__,
        "records": records,
        "result": {"train": train, "test": test},
    }
