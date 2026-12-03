"""Portable ensemble draw protocol pinned to C++ standard engine receipts."""

from hashlib import sha256

import pytest

from benchmarks.parity_timing.ensemble_draws import ensemble_draws


@pytest.mark.parametrize(("size", "width", "subspace", "expected"), [
    (200, 200, False, "e037bf8688f3fa211a2b0ffe18019e3f06bdc5512fa651e3dfb1ed3fc6e6da32"),
    (96, 20, True, "13362200feddd2ff55ccf8887f6045a672bacd755c82decb89846aaaae058b69"),
])
def test_match_cpp_draws_across_engine_refills(size, width, subspace, expected):
    draws = ensemble_draws(size, width, 10, 42, subspace=subspace)
    csv = "".join(",".join(str(index) for index in member) + "\n" for member in draws)
    assert sha256(csv.encode("ascii")).hexdigest() == expected
