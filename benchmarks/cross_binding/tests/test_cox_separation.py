"""Verify that a sorting alone cannot substitute for a separation certificate."""

import numpy as np
import pytest

from benchmarks.cross_binding.cox_separation import certificate_margin


def test_certificate_requires_ordering_inside_the_pls_score_space():
    times = np.arange(1.0, 17.0)
    train = -times[:, None]
    events = np.ones(times.size, dtype=np.int32)

    assert certificate_margin(train, times, events, 1, -times) > 0.1
    with pytest.raises(ValueError, match="strictly order"):
        certificate_margin(train, times, events, 1, times)
    with pytest.raises(ValueError, match="score subspace"):
        certificate_margin(train, times, events, 1, -(times**2))
