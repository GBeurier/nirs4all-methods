"""MSC and EMSC refuse a row without a slope on the reference, and name it."""

import numpy as np
import pytest
from n4m import N4MError, roles


@pytest.mark.parametrize("model", [roles.MSC(), roles.EMSC(degree=0)])
def test_a_constant_row_is_refused_by_its_number(model):
    reference = np.array([0.1, 0.2, 0.4])
    model.fit(np.vstack([reference, reference]))
    # Twice the reference plus 1 gives the reference back.
    np.testing.assert_allclose(model.transform(2 * reference[None] + 1), reference[None], atol=1e-14)
    with pytest.raises(N4MError, match="row 2: "):
        model.transform(np.vstack([reference, 2 * reference, np.full(3, 0.1)]))
