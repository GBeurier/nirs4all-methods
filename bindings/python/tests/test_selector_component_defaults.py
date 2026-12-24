# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""BiPLS and SwpaPLS try at most 10 components, as mdatools and plsVarSel do."""

import numpy as np
import pytest
from n4m import roles
from n4m.feature_selection.wrapper import BiPLS
from pls4all.sklearn import BiPLSSelector

ALL_FORMS = {
    "bipls": lambda k: roles.BiPLS(**k),
    "bipls mdatools": lambda k: roles.BiPLS(preset="mdatools", **k),
    "swpa": lambda k: roles.SwpaPLS(n_runs=20, **k),
    "swpa plsvarsel": lambda k: roles.SwpaPLS(n_runs=20, preset="plsvarsel", **k),
}


def spectra(rows, columns, rank=6):
    rng = np.random.default_rng(rows * 1000 + columns)
    scores = rng.normal(size=(rows, rank))
    x = scores @ rng.normal(size=(rank, columns)) + 0.05 * rng.normal(size=(rows, columns))
    return x, scores @ np.arange(1.0, rank + 1) + 0.05 * rng.normal(size=rows)


def components(model):
    result = model.fit_result_
    name = "components_path" if "components_path" in result else "n_components_by_run"
    return np.ravel(result[name])


@pytest.mark.parametrize("name", ALL_FORMS)
def test_the_default_is_a_bound_of_ten(name):
    x, y = spectra(60, 100)
    default = ALL_FORMS[name]({}).fit(x, y)
    assert default.get_params()["n_components"] == 10
    bounded = ALL_FORMS[name]({"n_components": 10}).fit(x, y)
    np.testing.assert_array_equal(default.selected_indices_, bounded.selected_indices_)
    assert 2 < components(default).max() <= 10


@pytest.mark.parametrize("name", ALL_FORMS)
@pytest.mark.parametrize(("rows", "columns"), [(20, 12), (20, 50), (8, 30), (6, 10)])
def test_the_default_works_on_small_data(name, rows, columns):
    x, y = spectra(rows, columns)
    model = ALL_FORMS[name]({}).fit(x, y)
    # Three contiguous folds for biPLS, 75 % calibration rows and leave-one-out for SwPA-PLS.
    calibration = rows - (rows // 3 + rows % 3) if "bipls" in name else rows * 3 // 4 - 1
    assert 1 <= components(model).min()
    assert components(model).max() <= min(calibration - 1, columns, 10)


def test_every_bipls_form_has_the_same_default():
    x, y = spectra(21, 12)
    expected = np.sort(roles.BiPLS().fit(x, y).selected_indices_)
    for model in (BiPLS(), BiPLSSelector()):
        np.testing.assert_array_equal(np.sort(model.fit(x, y).selected_indices_), expected)


def test_swpa_keeps_the_refusal_of_an_impossible_chosen_bound():
    x, y = spectra(20, 8)
    with pytest.raises(Exception, match="n_components <= p"):
        roles.SwpaPLS(n_components=9, preset="plsvarsel").fit(x, y)
