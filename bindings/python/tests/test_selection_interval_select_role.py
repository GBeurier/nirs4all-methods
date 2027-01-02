"""``selection.interval_select``: the selector role of the fixed-window iPLS scan.

The role calls ``n4m_feature_selection_interval_select`` through the generic
selector adapter. On the legacy ``Selector`` plan it returns the legacy kernel
result bit for bit, a caller's ``fold_ids`` replace that plan, and an
independent NumPy / scikit-learn scan of every window reproduces its scores.
The window generator ``selection.interval`` keeps its own parameters.
"""

from __future__ import annotations

import ctypes
import json
from importlib.metadata import version

import numpy as np
import pytest
from n4m import N4MError, roles
from n4m._impl import native
from n4m.feature_selection import SELECTOR_METHODS, Selector
from n4m.roles._base import NativeEstimator
from sklearn.cross_decomposition import PLSRegression


def design(seed, rows, columns, signal=(6, 7, 8)):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(rows, columns)) * np.linspace(0.5, 2.0, columns)
    y = x[:, list(signal)] @ np.array([2.0, -1.5, 1.0]) + 0.1 * rng.normal(size=rows)
    return x, y


def legacy_kernel(monkeypatch, x, y, *, n_components, interval_width, step, folds):
    """The legacy ``Selector``'s own native call, with every field the kernel published.

    ``Selector`` keeps only ``selected_indices`` of what ``_run_select`` reads from the
    result; reading the scores as well leaves the call itself untouched.
    """
    published = ("rmse", "metrics_matrix", "intervals")
    selector_fields = native._method_result_all

    def read_all(result):
        fields = selector_fields(result)
        for name in published:
            fields[name] = native._method_result_field(result, name)
        return fields

    with monkeypatch.context() as patch:
        patch.setattr(native, "_method_result_all", read_all)
        return native._run_select(
            "n4m_feature_selection_interval_select",
            x,
            y,
            ctypes.c_int32(interval_width),
            ctypes.c_int32(step),
            n_components=n_components,
            plan_folds=folds,
        )


@pytest.mark.parametrize(
    ("seed", "rows", "columns", "width", "step", "components"),
    [
        (11, 48, 16, 4, 2, 2),  # 16 rows per fold
        (12, 50, 20, 5, 1, 2),  # last fold absorbs the remainder (16, 16, 18)
        (13, 31, 24, 6, 5, 3),  # a short tail window is never scanned
    ],
)
def test_role_returns_the_legacy_kernel_result_on_the_legacy_plan(
    monkeypatch, seed, rows, columns, width, step, components
):
    x, y = design(seed, rows, columns, signal=(width, width + 1, width + 2))
    legacy = legacy_kernel(
        monkeypatch,
        x,
        y,
        n_components=components,
        interval_width=width,
        step=step,
        folds=3,
    )
    role = roles.IntervalSelect(
        n_components=components, interval_width=width, interval_step=step
    ).fit(x, y)
    fitted = role.fit_result_
    for name in ("rmse", "metrics_matrix", "intervals", "selected_indices"):
        np.testing.assert_array_equal(fitted[name], legacy[name], err_msg=name)
    assert float(fitted["best_start"]) == legacy["selected_indices"][0]
    assert float(fitted["best_rmse"]) == legacy["rmse"].min()
    wrapper = Selector(
        method="interval_select",
        n_components=components,
        method_params={"interval_width": width, "step": step},
    ).fit(x, y)
    np.testing.assert_array_equal(
        role.get_support(indices=True), wrapper.get_support(indices=True)
    )
    np.testing.assert_array_equal(role.transform(x), wrapper.transform(x))


def test_legacy_selector_keeps_its_method_vocabulary():
    assert "interval_select" in SELECTOR_METHODS
    with pytest.raises(ValueError, match="unsupported n4m selector parameter"):
        Selector(
            method="interval_select", method_params={"interval_step": 2}
        ).fit(*design(1, 24, 16))


def scan(x, y, *, components, width, step, fold_ids):
    """Independent iPLS: PLS on every window, pooled held-out RMSE, first minimum."""
    starts = range(0, x.shape[1] - width + 1, step)
    rmse = []
    for start in starts:
        window = x[:, start : start + width]
        pred = np.empty_like(y)
        for fold in np.unique(fold_ids):
            test = fold_ids == fold
            model = PLSRegression(n_components=components, scale=False)
            model.fit(window[~test], y[~test])
            pred[test] = model.predict(window[test]).ravel()
        rmse.append(float(np.sqrt(np.mean((y - pred) ** 2))))
    best = int(np.argmin(rmse))
    return list(starts)[best], np.array(rmse)


def contiguous(rows, folds):
    return np.minimum(np.arange(rows) // (rows // folds), folds - 1)


@pytest.mark.parametrize(
    ("seed", "rows", "columns", "components", "width", "step", "plan"),
    [
        (101, 40, 18, 2, 5, 1, "default"),
        (202, 33, 21, 3, 6, 3, "array_split"),
        (303, 25, 30, 1, 8, 4, "interleaved"),
    ],
    ids=("default-plan", "unequal-contiguous-folds", "interleaved-folds"),
)
def test_interval_select_role_matches_exhaustive_sklearn_window_scan(
    seed, rows, columns, components, width, step, plan, record_property
):
    x, y = design(seed, rows, columns, signal=(width, width + 1, width + 2))
    if plan == "default":
        folds, fold_ids = contiguous(rows, 3), None
    elif plan == "array_split":
        folds = np.concatenate(
            [np.full(len(part), k) for k, part in enumerate(np.array_split(np.arange(rows), 4))]
        )
        fold_ids = folds
    else:
        folds = np.arange(rows) % 5
        fold_ids = folds
    start, expected = scan(
        x, y, components=components, width=width, step=step, fold_ids=folds
    )
    role = roles.IntervalSelect(
        n_components=components, interval_width=width, interval_step=step
    ).fit(x, y, fold_ids=fold_ids)
    fitted = role.fit_result_
    np.testing.assert_array_equal(
        role.get_support(indices=True), np.arange(start, start + width)
    )
    assert int(fitted["best_start"]) == start
    actual = np.asarray(fitted["rmse"]).ravel()
    np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=1e-8)
    if plan != "default":
        # The caller's folds are the plan: the default plan scores differ.
        default = roles.IntervalSelect(
            n_components=components, interval_width=width, interval_step=step
        ).fit(x, y)
        assert not np.array_equal(default.fit_result_["rmse"], fitted["rmse"])
    record_property(
        "n4m_case",
        json.dumps(
            {
                "label": f"{plan} plan, width {width}, step {step}, {components} components",
                "seed": seed,
                "shape": [rows, columns],
                "reference": {
                    "name": "Exhaustive window scan with scikit-learn PLSRegression",
                    "language": "Python",
                    "version": ", ".join(
                        f"{dep} {version(dep)}" for dep in ("numpy", "scikit-learn")
                    ),
                },
                "metrics": [
                    {
                        "name": "max. absolute RMSE error",
                        "value": float(np.max(np.abs(actual - expected))),
                        "tolerance": 1e-8,
                    },
                    {"name": "index mismatches", "value": 0, "tolerance": 0},
                ],
            }
        ),
    )


def test_fold_ids_are_the_plan_and_cv_is_only_the_fallback():
    x, y = design(21, 36, 16)
    interleaved = np.arange(36) % 4
    by_ids = roles.IntervalSelect(interval_width=4, interval_step=2).fit(
        x, y, fold_ids=interleaved
    )
    # Not the plan of cv=2 or cv=3: given fold_ids, cv is not read.
    for cv in (2, 3):
        other = roles.IntervalSelect(interval_width=4, interval_step=2, cv=cv).fit(
            x, y, fold_ids=interleaved
        )
        np.testing.assert_array_equal(
            other.fit_result_["rmse"], by_ids.fit_result_["rmse"]
        )
    by_cv = roles.IntervalSelect(interval_width=4, interval_step=2, cv=5).fit(x, y)
    folds = roles.IntervalSelect(interval_width=4, interval_step=2).fit(
        x, y, fold_ids=contiguous(36, 5)
    )
    np.testing.assert_array_equal(
        by_cv.fit_result_["rmse"], folds.fit_result_["rmse"]
    )


def test_fitted_state_round_trips_with_its_scores_and_projection():
    x, y = design(31, 48, 16)
    role = roles.IntervalSelect(n_components=2, interval_width=4, interval_step=2).fit(
        x, y
    )
    back = NativeEstimator.from_n4me(role.to_n4me())
    np.testing.assert_array_equal(
        back.get_support(indices=True), role.get_support(indices=True)
    )
    np.testing.assert_array_equal(back.transform(x[:5]), role.transform(x[:5]))
    assert back.get_params() == role.get_params()


def test_the_role_refuses_what_the_kernel_refuses_and_drops_no_input():
    x, y = design(41, 36, 16)
    with pytest.raises(N4MError, match="interval_width must be in"):
        roles.IntervalSelect(interval_width=17).fit(x, y)
    with pytest.raises(N4MError, match=r"n_components must be in \[1, interval_width\]"):
        roles.IntervalSelect(n_components=5, interval_width=4).fit(x, y)
    with pytest.raises(N4MError, match="y"):
        roles.IntervalSelect(interval_width=4).fit(x)
    with pytest.raises(N4MError, match="every fold must have test rows"):
        roles.IntervalSelect(interval_width=4).fit(
            x, y, fold_ids=np.where(contiguous(36, 3) == 1, 2, contiguous(36, 3))
        )
    # An input the role does not declare is refused, never ignored.
    with pytest.raises(N4MError, match="groups"):
        roles.IntervalSelect(interval_width=4).fit(x, y, groups=np.arange(36))
    for bad in ({"interval_step": 0}, {"interval_width": 0}, {"cv": 1}):
        with pytest.raises(ValueError, match="invalid value"):
            roles.IntervalSelect(**bad).fit(x, y)


def test_the_window_generator_and_the_selector_keep_distinct_parameters():
    generator = roles.IntervalGenerator
    selector = roles.IntervalSelect
    assert generator._method_id == "selection.interval"
    assert selector._method_id == "selection.interval_select"
    assert set(generator().get_params()) == {"interval_size", "step"}
    assert set(selector().get_params()) == {
        "scale_x",
        "n_components",
        "interval_width",
        "interval_step",
        "cv",
        "search",
        "preset",
        "component_selection",
        "max_steps",
        "full_path",
        "scoring",
        "combination_method",
    }
    x, _ = design(51, 36, 16)
    # The generator reads no response: it concatenates every window, the last truncated.
    assert generator(interval_size=4, step=2).fit(x).transform(x).shape == (36, 30)
    assert selector().input_requirements()["y"] == "required"
    assert generator().input_requirements()["y"] != "required"
