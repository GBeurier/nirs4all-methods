# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Verify convergence evidence and retain the strict comparison for each field."""

import numpy as np
import pytest

from benchmarks.cross_binding.model_references.common import SkipCell
from benchmarks.cross_binding.model_references.diagnostics import (
    mixed_effects_data,
    native_mixed_effects,
    one_way_data,
)
from benchmarks.cross_binding.model_references.optimizer_compatibility import (
    lme4_single_intercept,
    optimum_evidence,
    statsmodels_fit,
)
from benchmarks.cross_binding.qualification_validation import (
    budget,
    warning_justification,
)
from parity.generate_mixed_effects_reference import design


def assert_optimum(method, profile, reference_id, native, reference, evidence, fields):
    observed_warning = False
    for field in fields:
        actual, expected = np.asarray(native[field]), np.asarray(reference[field])
        if actual.size == expected.size == 1:
            actual, expected = actual.item(), expected.item()
        strict = budget(actual, expected)
        if strict["within_budget"]:
            continue
        assert warning_justification(
            method, profile, field, strict, reference_id, convergence=evidence
        ), (profile, field, strict, evidence)
        observed_warning = True
    assert observed_warning


@pytest.mark.parametrize(
    ("scenario", "sizes", "seed"),
    [
        ("balanced-8x5", [5] * 8, 3),
        ("unbalanced-10", [2, 3, 5, 8, 1, 6, 4, 7, 9, 3], 4),
    ],
)
def test_variance_components_at_the_optimum(scenario, sizes, seed):
    from n4m import roles

    y, group = one_way_data(sizes, seed)
    x = np.ones((len(y), 1))
    groups = group[:, None]
    try:
        reference = lme4_single_intercept(x, y, groups, True)
    except SkipCell as error:
        pytest.skip(str(error))
    native = roles.VarianceComponents().run(y[:, None], groups=group)
    within, between = (np.asarray(native[name]).item() for name in ("within", "between"))
    v = within * np.eye(len(y)) + between * (groups == groups.T)
    inverse_x = np.linalg.solve(v, x)
    native["beta"] = np.linalg.solve(x.T @ inverse_x, inverse_x.T @ y)
    native["variances"] = [within, between]
    evidence = optimum_evidence(x, y, groups, True, native, reference)
    assert_optimum(
        "diagnostics.variance_components", scenario, "r-lme4-lmer",
        native, reference, evidence, ("between", "within", "icc"),
    )


@pytest.mark.parametrize("reml", [False, True])
@pytest.mark.parametrize("scenario", ["single-intercept", "crossed", "nested"])
def test_mixed_effects_at_the_optimum(scenario, reml):
    try:
        if scenario == "single-intercept":
            x, y, group = mixed_effects_data()
            groups = group[:, None]
            reference = lme4_single_intercept(x, y, groups, reml)
            reference_id = "r-lme4-lmer-single-intercept"
            options = {"tolerance": 1e-15, "max_evaluations": 100000}
        else:
            x, y, groups = design(scenario)
            reference = statsmodels_fit(x, y, groups, reml)
            assert reference["converged"]
            reference_id = "python-statsmodels-mixedlm-vcspec-and-numpy-gls"
            options = {"tolerance": 1e-10, "max_evaluations": 3000}
        native = native_mixed_effects(x, y, groups, reml=int(reml), **options)
    except SkipCell as error:
        pytest.skip(str(error))
    evidence = optimum_evidence(x, y, groups, reml, native, reference)
    assert_optimum(
        "model_selection.mixed_effects", f"{scenario}-{'reml' if reml else 'ml'}",
        reference_id, native, reference, evidence,
        ("beta", "variances", "covariance", "standard_errors", "log_likelihood"),
    )
