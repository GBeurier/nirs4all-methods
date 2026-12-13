# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later

import json

import numpy as np
import pytest
from n4m.roles._base import method_class

from benchmarks.cross_binding.qualify_draws_published import SkipCell, numeric_check
from benchmarks.cross_binding.stochastic_diagnostic_references import run_draw_reference


@pytest.mark.parametrize(("n", "permutations"), [(30, 199), (45, 999)])
def test_vegan_permdisp_draws(n, permutations):
    groups = np.arange(n) % 3
    x = np.random.default_rng(13).normal(size=(n, 5)) * (groups + 1)[:, None]
    try:
        reference = run_draw_reference(
            "permdisp.R",
            {
                "x": x.ravel().tolist(),
                "groups": groups.tolist(),
                "n_permutations": permutations,
                "seed": 17,
            },
        )
    except SkipCell as exc:
        pytest.skip(str(exc))
    assert reference["vegan"] == "2.7.3"
    role = method_class("diagnostics.permdisp")(n_permutations=permutations)
    result = role.run(x, groups=groups, draws=reference["records"])
    checks = {
        name: numeric_check(expected, result[name])
        for name, expected in reference["result"].items()
    }
    print(
        json.dumps(
            {"method": "permdisp", "vegan": reference["vegan"], "checks": checks}
        )
    )
    assert all(check["within_tolerance"] for check in checks.values()), checks
