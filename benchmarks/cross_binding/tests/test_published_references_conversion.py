"""The native ToAbsorbance against astropy.units.Dex with the epsilon floor."""

import numpy as np
import pytest

from benchmarks.cross_binding.published_references import conversion, runtime

pytest.importorskip("n4m")
pytest.importorskip("astropy")


@pytest.mark.parametrize("is_percent", [False, True])
@pytest.mark.parametrize("epsilon", [1e-10, 1e-6, 1e-3, 0.15])
@pytest.mark.parametrize("clip_negative", [True, False])
def test_to_absorbance_matches_floored_astropy_dex(is_percent, epsilon, clip_negative):
    transmittance = np.random.default_rng(3).uniform(0.0, 1.2, size=(6, 40))
    transmittance[0, :3] = [0.0, -0.1, 1e-9]
    x = transmittance * (100.0 if is_percent else 1.0)
    if not clip_negative:
        with pytest.raises((ValueError, RuntimeError)):
            conversion.native_to_absorbance(
                x, is_percent=is_percent, epsilon=epsilon, clip_negative=False
            )
        x = np.maximum(x, 1e-14)
    native = conversion.native_to_absorbance(
        x, is_percent=is_percent, epsilon=epsilon, clip_negative=clip_negative
    )
    assert runtime.compare(
        native, conversion.absorbance_astropy(x, is_percent=is_percent, epsilon=epsilon if clip_negative else 0)
    ).within_budget
