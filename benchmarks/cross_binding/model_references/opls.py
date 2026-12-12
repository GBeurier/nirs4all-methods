# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Published orthogonal PLS reference."""

import numpy as np

from benchmarks.cross_binding.model_references.common import Case, native_model, run_r
from benchmarks.cross_binding.model_references.pls import data


def opls_case(scale: bool, components: int) -> Case:
    x, y, xt = data(815 + components, 56, 20, 5, 1)
    params = {
        "n_components": components,
        "center_x": True,
        "center_y": True,
        "scale_x": scale,
        "scale_y": scale,
    }

    def native():
        return {"predictions": np.ravel(native_model("OPLS", params, x, y).predict(xt))}

    return Case(
        "models.pls.opls",
        "r-r-ropls-opls-with-one-predictive-and-one-orthogonal-compon",
        "primary",
        "R ropls::opls with one predictive and one orthogonal component",
        f"{'standard' if scale else 'center'}-k{components}",
        lambda: run_r(
            "opls.R",
            {"X": x, "Y": y, "Xt": xt},
            {"n_components": components, "scale": scale},
        ),
        native,
        {"predictions": "predictions"},
        params,
        "One response and one predictive component. orthoI = n_components - 1. "
        "scaleC='center' or 'standard' for matched X and Y preprocessing.",
    )


def cases():
    for scale in (False, True):
        yield opls_case(scale, 2)
