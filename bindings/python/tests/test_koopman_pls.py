# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Koopman PLS against scikit-learn, PyDMD and a system with known dynamics."""

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
from n4m.roles import KoopmanPLS, NativeEstimator, PLSRegression

PARITY = Path(__file__).parents[3] / "parity"
FIXTURE = json.loads(
    (PARITY / "fixtures/koopman_pls_v1.json").read_text(encoding="utf-8")
)
TOL = 1e-11


def check(model, expected, x_new):
    scores = model.transform(x_new)
    reference = np.asarray(expected["scores"])
    # A component and its negative are the same component.
    sign = np.sign(np.sum(scores * reference, axis=0))
    assert model.fit_result_["n_pairs"].item() == expected["n_pairs"]
    for actual, wanted in (
        (scores * sign, reference),
        (model.fit_result_["dynamics"] * np.outer(sign, sign), expected["dynamics"]),
        (model.predict(x_new).reshape(len(x_new), -1), expected["predictions"]),
    ):
        np.testing.assert_allclose(actual, wanted, rtol=0, atol=TOL)


@pytest.mark.parametrize("name", FIXTURE["cases"])
def test_reference(name):
    case = FIXTURE["cases"][name]
    x, y, x_new = (np.asarray(case[key]) for key in ("X", "y", "X_new"))
    model = KoopmanPLS(**case["params"])
    model.fit(x, y, groups=case["groups"], external_parameter=case["time"])
    check(model, case, x_new)

    restored = NativeEstimator.from_n4me(model.to_n4me())
    np.testing.assert_array_equal(
        np.ravel(restored.predict(x_new)), np.ravel(model.predict(x_new))
    )
    np.testing.assert_array_equal(restored.transform(x_new), model.transform(x_new))
    assert restored.to_n4me() == model.to_n4me()


def test_live_reference(monkeypatch):
    """The packages on other data than the stored cases, with rows in time order."""
    pytest.importorskip("pydmd")
    monkeypatch.syspath_prepend(PARITY)
    sys.modules.pop("koopman_pls_reference", None)
    import koopman_pls_reference as reference

    x, y, _, _ = reference.spectra(91, 80, 120)
    params = {"n_components": 3, "horizon": 5}
    expected = reference.fit_predict(x[:65], y[:65], x[65:], params)
    model = KoopmanPLS(**params).fit(x[:65], y[:65])
    check(model, expected, x[65:])
    if os.getenv("N4M_FAMILY_INPUTS"):
        from benchmarks.cross_binding.family_primaries import record

        record("models.specialized.koopman_pls", expected["predictions"])


def test_known_dynamics():
    """Without noise the matrix of the system and its future come back."""
    system = np.array([[0.94, -0.29, 0.0], [0.29, 0.94, 0.0], [0.0, 0.0, 0.9]])
    rng = np.random.default_rng(5)
    states = [rng.normal(size=3)]
    for _ in range(79):
        states.append(system @ states[-1])
    # Dynamic mode decomposition describes a motion around the mean of the rows:
    # each state is followed from two opposite starts.
    states = np.vstack((states, np.negative(states)))
    x, y = 2 + states @ rng.normal(size=(3, 20)), 5 + states @ rng.normal(size=3)
    past = np.arange(160) % 80 < 60
    groups, time = np.arange(160) // 80, np.arange(160) % 80.0
    for horizon in (0, 1, 5, 20):
        model = KoopmanPLS(n_components=3, horizon=horizon)
        model.fit(x[past], y[past], groups=groups[past], external_parameter=time[past])
        np.testing.assert_allclose(
            np.sort_complex(np.linalg.eigvals(model.fit_result_["dynamics"])),
            np.sort_complex(np.linalg.eigvals(system)),
            rtol=0,
            atol=TOL,
        )
        now = np.flatnonzero(time == 59)
        np.testing.assert_allclose(
            model.predict(x[now]), y[now + horizon], rtol=0, atol=TOL
        )


def test_rows_in_any_order_and_gaps():
    """Series and time define the pairs, not the place of the rows."""
    case = FIXTURE["cases"]["series_two_targets"]
    x, y, x_new = (np.asarray(case[key]) for key in ("X", "y", "X_new"))
    groups, time = np.asarray(case["groups"]), np.asarray(case["time"])
    shuffled = KoopmanPLS(n_components=3, horizon=1)
    shuffled.fit(x, y, groups=groups, external_parameter=time)
    order = np.lexsort((time, groups))
    ordered = KoopmanPLS(n_components=3, horizon=1)
    ordered.fit(
        x[order], y[order], groups=groups[order], external_parameter=time[order]
    )
    np.testing.assert_allclose(
        shuffled.predict(x_new), ordered.predict(x_new), rtol=0, atol=TOL
    )
    # Without the time the lost rows make false pairs.
    joined = KoopmanPLS(n_components=3).fit(x[order], y[order], groups=groups[order])
    assert joined.fit_result_["n_pairs"].item() == len(x) - 3
    assert ordered.fit_result_["n_pairs"].item() < len(x) - 3


def test_identity_map_is_pls():
    case = FIXTURE["cases"]["pls"]
    x, y, x_new = (np.asarray(case[key]) for key in ("X", "y", "X_new"))
    pls = PLSRegression(n_components=3).fit(x, y)
    model = KoopmanPLS(n_components=3).fit(x, y)
    np.testing.assert_allclose(
        np.ravel(model.predict(x_new)), np.ravel(pls.predict(x_new)), rtol=0, atol=TOL
    )


@pytest.mark.parametrize(
    ("params", "inputs", "message"),
    [
        ({"horizon": 1}, {"groups": np.arange(20)}, "needs more than 2 pairs"),
        ({}, {"external_parameter": np.zeros(20)}, "rows 0 and 1 have the same time"),
        ({"n_components": 9}, {}, "upper bound is 8"),
        (
            {"feature_map": "polynomial", "degree": 1, "include_original": False},
            {},
            "needs degree >= 2",
        ),
    ],
)
def test_refusals(params, inputs, message):
    x = np.random.default_rng(3).normal(size=(20, 8))
    with pytest.raises(Exception, match=message):
        KoopmanPLS(**params).fit(x, x[:, 0], **inputs)


def test_missing_response_is_refused_with_a_time():
    x = np.random.default_rng(3).normal(size=(20, 8))
    y = x[:, 0].copy()
    y[4] = np.nan
    with pytest.raises(Exception, match="y"):
        KoopmanPLS().fit(x, y, external_parameter=np.arange(20.0))
