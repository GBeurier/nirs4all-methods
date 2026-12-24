# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""CPPLS against R pls::cppls(lower = gamma, upper = gamma)."""

import base64
import json
from pathlib import Path

import numpy as np
import pytest
from n4m._impl import native
from n4m.roles import CPPLS, NativeEstimator

FIXTURE = json.loads(
    (Path(__file__).parents[3] / "parity/fixtures/cppls_gamma_v1.json").read_text(
        encoding="utf-8"
    )
)
# `small` design, first target, gamma=0.9, two components: written by release
# 1.10.0, which fitted gamma=0.5 whatever the value given.
STATE_1_10 = (
    "TjRNRQEAAAACAAAAHwAAAAAAAAAQAAAAbW9kZWxzLnBscy5jcHBscwIAAAAMAAAAbl9jb21wb25lbnRz"
    "AQAAAAEAAAAAAAAAAgAAAAAAAAAFAAAAZ2FtbWECAAAAAQAAAAAAAADNzMzMzMzsP4IBAAAAAAAABAAA"
    "AAAAAAABAAAAAAAAAAEAAABONE1NMAEAAAAAAABONE1NAQAAAAIAAAAfAAAAAAAAAAsAAAAAAAAAAAAA"
    "AAgAAAAAAAAABAAAAAAAAAABAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAACN7bWg98aw"
    "PgEAAAAEAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAABAAAAAAAAAAAAAAAAADw"
    "PwAAAAAAAPA/AAAAAAAA8D8AAAAAAADwPwEAAAAAAAAA2Pn+2WJX8z8BAAAAAAAAAAAAAAAAAPA/BAAA"
    "AAAAAABtAIpdyJDiP7iiieMQnd8/QjnyCA4dy7+AuQ+6L4fXPwAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAPL7tr3/OWNsKn2g79V2yOc="
)
PREDICTIONS_1_10 = [3.0832067601403947, 4.213364213614554]


def design(name, n_targets):
    data = FIXTURE["designs"][name]
    x, y, x_new = (np.array(data[key], dtype=float) for key in ("X", "Y", "X_new"))
    return x, y[:, :n_targets], x_new, data["n_components"]


@pytest.mark.parametrize(
    "case",
    FIXTURE["cases"],
    ids=lambda c: f"{c['design']}-{c['n_targets']}-{c['gamma']}-{c['responses']}",
)
def test_reference(case):
    """The default is R on centred responses, the preset R on the responses given."""
    x, y, x_new, k = design(case["design"], case["n_targets"])
    # At gamma=0.1 with several targets the canonical step is ill conditioned. On
    # the centred tall design R is 5.4e-7 from a 60-digit computation, n4m 1.9e-7.
    atol = 1e-6 if case["n_targets"] > 1 and case["gamma"] == 0.1 else 5e-12
    presets = ["pls_2_8_5"] if case["responses"] == "as_given" else ["none"]
    if case["n_targets"] == 1:
        presets.append("none")
    for preset in presets:
        model = CPPLS(n_components=k, gamma=case["gamma"], preset=preset).fit(x, y)
        predicted = np.reshape(model.predict(x_new), (len(x_new), -1))
        np.testing.assert_allclose(predicted, case["predictions"], rtol=0, atol=atol)
    if "none" not in presets:
        return
    direct = native.cppls(x, y, gamma=case["gamma"], n_components=k)
    np.testing.assert_allclose(
        np.reshape(direct["coefficients"], (x.shape[1], -1)),
        case["coefficients"],
        rtol=0,
        atol=atol,
    )


@pytest.mark.parametrize("gamma", [0.0, 0.3, 0.5, 0.8, 1.0])
@pytest.mark.parametrize("name", ["tall", "wide"])
def test_a_constant_added_to_a_response_does_not_change_the_fit(name, gamma):
    x, y, x_new, k = design(name, 3)
    shift = np.array([10.0, 0.0, -3.0])
    model = CPPLS(n_components=k, gamma=gamma)
    expected = model.fit(x, y).predict(x_new)
    shifted = model.fit(x, y + shift).predict(x_new)
    np.testing.assert_allclose(shifted - shift, expected, rtol=0, atol=1e-10)
    package = CPPLS(n_components=k, gamma=gamma, preset="pls_2_8_5").fit(x, y)
    moves = np.abs(package.predict(x_new) - expected).max() > 1e-3
    assert moves == (0 < gamma < 1)


@pytest.mark.parametrize("n_targets", [1, 3])
def test_no_jump_at_one_half(n_targets):
    x, y, x_new, k = design("tall", n_targets)
    half, near = (
        CPPLS(n_components=k, gamma=gamma).fit(x, y).predict(x_new)
        for gamma in (0.5, 0.5 + 1e-9)
    )
    np.testing.assert_allclose(near, half, rtol=0, atol=1e-6)


@pytest.mark.parametrize("gamma", [0.0, 0.2, 0.5, 0.8, 1.0])
@pytest.mark.parametrize("n_targets", [1, 3])
def test_constant_column_has_no_weight(gamma, n_targets):
    # The mean of 0.1 over 40 rows is not exactly 0.1: the residue of rounding
    # has a correlation with the targets and must not be selected.
    x, y, x_new, k = design("tall", n_targets)
    expected = CPPLS(n_components=k, gamma=gamma).fit(x, y).predict(x_new)
    wide, new = (np.insert(m, 3, 0.1, axis=1) for m in (x, x_new))
    model = CPPLS(n_components=k, gamma=gamma).fit(wide, y)
    np.testing.assert_allclose(model.predict(new), expected, rtol=0, atol=1e-9)


def test_the_state_writes_the_package_convention_only_with_the_preset():
    x, y, x_new, k = design("small", 2)
    default = CPPLS(n_components=k).fit(x, y).to_n4me()
    assert b"preset" not in default and b"canonical_responses" not in default
    model = CPPLS(n_components=k, preset="pls_2_8_5").fit(x, y)
    assert b"canonical_responses" in model.to_n4me()
    loaded = NativeEstimator.from_n4me(model.to_n4me())
    np.testing.assert_array_equal(loaded.predict(x_new), model.predict(x_new))


def test_state_of_release_1_10_keeps_its_predictions():
    x, y, x_new, _ = design("small", 1)
    model = NativeEstimator.from_n4me(base64.b64decode(STATE_1_10))
    assert model.get_params() == {"gamma": 0.9, "n_components": 2, "preset": "none"}
    np.testing.assert_array_equal(np.ravel(model.predict(x_new)), PREDICTIONS_1_10)
    refitted = CPPLS(**model.get_params()).fit(x, y).predict(x_new)
    assert np.abs(np.ravel(refitted) - PREDICTIONS_1_10).max() > 0.1
