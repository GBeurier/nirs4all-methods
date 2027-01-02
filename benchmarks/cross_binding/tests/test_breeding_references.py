"""Live, pinned comparisons on complete and incomplete labelled designs."""

import os
import shutil

import numpy as np
import pytest

from benchmarks.cross_binding import breeding_references as breeding
from benchmarks.cross_binding import reference_model

REFERENCES = {
    spec["id"]: (method, spec)
    for method, entry in reference_model.load()["methods"].items()
    for spec in (entry["primary"], *entry.get("additional_primaries", ()))
    if spec and spec["id"] in breeding.PROFILES
}


# Before the next import, use the existing mixed model package pins for
# the new designs. After import the register supplies their own records.
for profile in breeding.STRUCTURED - REFERENCES.keys():
    package = profile.split("-")[1] if profile.startswith("r-") else "numpy"
    source = "numpy-mixed-slopes" if package == "numpy" else f"r-{package}-mixed"
    method, spec = REFERENCES[source]
    REFERENCES[profile] = (method, dict(spec, id=profile))


@pytest.mark.parametrize("ref", sorted(breeding.PROFILES))
@pytest.mark.parametrize("seed", breeding.SEEDS)
def test_breeding_reference(ref: str, seed: int) -> None:
    from n4m.roles import method_class

    method, spec = REFERENCES[ref]
    if spec["language"] == "R" and not shutil.which(
        os.getenv("N4M_RSCRIPT", "Rscript")
    ):
        pytest.skip("requires the genomic R reference environment")
    params, inputs, query = breeding.design(ref, seed)
    request = breeding.encode({"p": params, "inputs": inputs, "query": query})
    expected = breeding.stock(spec, request)
    actual = breeding.native(method_class(method)(**params), ref, inputs, query)
    assert actual.keys() == expected.keys()
    for key, value in expected.items():
        a, b = np.ravel(actual[key]), np.ravel(value)
        assert a.shape == b.shape and np.isfinite(b).all()
        if spec["language"] == "R":
            # The original REML checks use 1e-5 scaled, 1e-7 per residual df.
            # The field-specific campaign warning cap is stricter for large values.
            limit = 1e-7 if key == "likelihood_per_df" else 1e-5
            np.testing.assert_allclose(a, b, atol=limit, rtol=0)
        elif b.dtype.kind in "biu":
            np.testing.assert_array_equal(a, b)
        else:
            np.testing.assert_allclose(a, b, atol=1e-12, rtol=1e-10)


def test_labelled_fixture_identity() -> None:
    params, inputs, query = breeding.design("numpy-mixed-slopes", 376)
    assert "X" not in inputs
    original = breeding.encode({"p": params, "inputs": inputs, "query": query})
    inputs["kernels"]["K"][0].reverse()
    assert breeding.encode({"p": params, "inputs": inputs, "query": query}) != original
