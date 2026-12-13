"""Catalog presets through the generated Python roles.

A preset is a generated ``preset`` enum parameter whose values the native core
resolves (docs/abi/estimator_roles.md, Presets). The pilot
``preprocessing.signal_conversion.reflectance_from_references`` preset
``plantcv`` fixes ``clip="unit_interval"``.
"""

from __future__ import annotations

import numpy as np
from n4m import roles
from n4m.roles._base import manifest

WHITE = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
DARK = np.array([0.0, 0.5, 1.0, 1.5, 2.0])
# Reflectances on both sides of [0, 1].
X = np.array(
    [
        [-0.5, 1.0, 2.0, 3.0, 9.0],
        [0.5, 1.25, 2.0, 2.75, 3.5],
        [1.2, 2.9, 3.4, 4.5, 1.0],
    ]
)


def transform(**params: object) -> np.ndarray:
    est = roles.ReflectanceFromReferences(
        white_reference=WHITE.tolist(), dark_reference=DARK.tolist(), **params
    )
    return est.fit(X).transform(X)


def test_manifest_publishes_presets_for_every_method() -> None:
    for method in manifest()["methods"]:
        assert isinstance(method["presets"], list), method["method_id"]
        params = {p["name"]: p for p in method["params"]}
        if method["presets"]:
            assert params["preset"]["choices"] == [
                "none",
                *(preset["id"] for preset in method["presets"]),
            ]
            assert params["preset"]["default"] == "none"
        else:
            assert "preset" not in params


def test_preset_reproduces_the_explicit_option() -> None:
    clipped = transform(clip="unit_interval")
    assert clipped.min() == 0.0 and clipped.max() == 1.0
    assert np.array_equal(transform(preset="plantcv"), clipped)
    assert not np.array_equal(transform(), clipped)


def test_explicit_default_counts_as_unset_under_a_preset() -> None:
    assert np.array_equal(
        transform(preset="plantcv", clip="none"), transform(clip="unit_interval")
    )
