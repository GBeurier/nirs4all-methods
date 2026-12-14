"""Regression probe for the two different causes of a zero final lag."""

import numpy as np
import pytest

from benchmarks.cross_binding.published_references import alignment
from benchmarks.cross_binding.tests.test_published_references_alignment import (
    _icoshift_data,
    _requires_icoshift,
)


@_requires_icoshift[0]
@_requires_icoshift[1]
def test_random_walk_final_interval():
    """Compare direct signed products, stock complex ordering and an untouched tail."""
    pytest.importorskip("pyicoshift")
    target, x, width, bound = _icoshift_data("random-walk-96-interval-12-shift-4")
    interval = slice(-width, None)
    correlation = np.array(
        [
            np.correlate(row, target[interval], "full")[
                width - 1 - bound : width + bound
            ]
            for row in x[:, interval]
        ]
    )
    np.testing.assert_array_equal(correlation.argmax(axis=1) - bound, [-4, -4, 0])
    np.testing.assert_array_equal(abs(correlation).argmax(axis=1) - bound, [0, 0, 0])
    paper = alignment.native_alignment(
        "IcoshiftAlignment", target, x, interval_size=width, max_shift=bound
    )
    authors = alignment.icoshift_authors(target, x, interval=width, max_shift=bound)
    port = alignment.icoshift_python(target, x, interval=width, max_shift=bound)
    expected = x[:, interval].copy()
    expected[:2] = expected[:2, np.maximum(np.arange(width) - bound, 0)]
    np.testing.assert_array_equal(paper[:, interval], expected)
    for result in (authors.outputs["corrected"], port):
        np.testing.assert_array_equal(result[:, interval], x[:, interval])
        assert np.count_nonzero(result[:, interval] != expected) == 22
