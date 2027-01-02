# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Regression checks for the archived comparison profiles."""

import json
from pathlib import Path

import numpy as np
import pytest
from n4m import roles

from benchmarks.campaign import composed
from benchmarks.cross_binding import augmentation_spline_reference as splines
from benchmarks.cross_binding.augmentation_physical_references import physical_cases
from benchmarks.cross_binding.qualification_fixture_inventory import (
    matched_model_recipe,
    read_record,
    store,
)
from benchmarks.cross_binding.sdk_diagnostic_supplements import (
    linear_ridge_grid_reference,
)
from benchmarks.cross_binding.spectral_live_evidence import augmentation_cases


@pytest.mark.parametrize("channels", [50, 220])
def test_seeded_spectral_equations(channels: int) -> None:
    """Exercise both temperature kernels, odd widths, clipping and both draw scopes."""
    x = np.random.default_rng(42).normal(size=(17, channels))
    expected = {
        "stray_light",
        "moisture",
        "temperature",
        "rotate_translate",
        "dead_band",
        "emsc_distort",
        "band_mask",
        "band_perturb",
        "local_clip",
    }
    seen = set()
    for case in (*physical_cases(x), *augmentation_cases(x, include_mixtures=False)):
        name = case.method.rsplit(".", 1)[1]
        if name not in expected:
            continue
        model = roles.method_class(case.method)(**case.params)
        axis = case.axis if model.input_requirements()["axis"] != "none" else None
        actual = model.augment(case.x, axis=axis)
        np.testing.assert_allclose(
            actual,
            case.reference(),
            atol=1e-12,
            rtol=1e-10,
            err_msg=f"{name}/{case.variant}",
        )
        seen.add(name)
    assert seen == expected


def test_spline_retry_keeps_raw_evidence(monkeypatch: pytest.MonkeyPatch) -> None:
    x = np.arange(12.0).reshape(2, 6)
    curves = x + np.array([[0.01], [0.2]])
    monkeypatch.setattr(splines, "spline_smoothing", lambda _: curves.copy())
    actual, options = splines.bounded_spline_smoothing(x)
    np.testing.assert_array_equal(actual[0], curves[0])
    np.testing.assert_allclose(actual[1], x[1], atol=1e-13)
    [retry] = options["retried_rows"]
    assert retry["row"] == 1 and retry["rss"] > options["rss_limit"]
    np.testing.assert_array_equal(retry["curve"], curves[1])


@pytest.mark.parametrize(
    ("method", "control", "key", "implicit", "explicit"),
    [
        (
            "models.local.lw_pls",
            "sklearn_reference.WeightedLocalPLS",
            "lambda_in_similarity",
            0.0,
            1.0,
        ),
        (
            "models.sparse.sparse_pls_da",
            "NumPy Chun–Keles sparse SIMPLS and class argmax",
            "classifier",
            "indicator",
            "lda",
        ),
    ],
)
def test_archived_options(
    tmp_path: Path,
    method: str,
    control: str,
    key: str,
    implicit: str | float,
    explicit: str | float,
) -> None:
    (tmp_path / "recipes").mkdir()

    def route(arm: str, operator: str, params: dict) -> dict:
        data = json.dumps(
            {"pipeline": [{"operator": operator, "params": params}]}
        ).encode()
        return {"route": arm, "recipe": store(tmp_path, "recipes", data)}

    binding = route("methods", method, {})
    reference = route("reference", control, {})
    scope = {"method": method, "routes": [binding, reference]}
    assert matched_model_recipe(tmp_path, scope)["pipeline"][-1]["params"] == {
        key: implicit
    }
    assert read_record(tmp_path, binding["recipe"])["pipeline"][-1]["params"] == {}
    scope["routes"] = [binding, route("reference", "another control", {})]
    assert matched_model_recipe(tmp_path, scope)["pipeline"][-1]["params"] == {}
    scope["routes"] = [route("methods", method, {key: explicit}), reference]
    assert matched_model_recipe(tmp_path, scope)["pipeline"][-1]["params"] == {
        key: explicit
    }


def test_ridge_grid_distinguishes_flat_and_low_variance() -> None:
    flat = linear_ridge_grid_reference(np.full((7, 3), 0.1))
    np.testing.assert_array_equal(flat["alphas"][0], np.logspace(-6, 6, 50))
    small = linear_ridge_grid_reference(np.array([[-1e-9], [1e-9]]))
    assert small["scale"] == 1e-18


def test_trimmed_ridge_preserves_an_instrument_offset() -> None:
    pytest.importorskip(
        "nirs4all", reason="The transfer adapter imports the Python SDK"
    )
    x = np.zeros((36, 120))
    _, params, _, _, reference = composed.profile(
        "preprocessing.transfer.robust_direct_standardization", x, np.zeros(len(x)), 63
    )
    assert params["ridge"] > 0
    np.testing.assert_allclose(reference()["transform"], 0.02, atol=1e-14, rtol=0)
