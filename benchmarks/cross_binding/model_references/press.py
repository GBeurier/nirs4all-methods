# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Scalar-response exact LOO PRESS statistic check."""

from benchmarks.cross_binding.model_references.common import Case, run_r
from benchmarks.cross_binding.model_references.pls import data


def press_case(
    rows: int, columns: int, rank: int, components: int
) -> Case:
    x, y, _ = data(614 + rows, rows, columns, rank, 1)
    if columns > rows:
        x[:, -3:] = x[:, :3]  # exactly collinear channels
    params = {"max_components": components}

    def native():
        from n4m import roles

        result = roles.ApproximatePress(**params).run(x, y)
        return {"press_per_component": result["press_per_component"].ravel()}

    return Case(
        "diagnostics.approximate_press",
        "r-pls-simpls-loo",
        "secondary",
        "pls::plsr(validation='LOO', method='simpls')",
        f"n{rows}-p{columns}-r{rank}-q1-k{components}",
        lambda: run_r("press.R", {"X": x, "Y": y}, {"n_components": components}),
        native,
        {"press_per_component": "press_per_component"},
        params,
        "Unscaled SIMPLS with fold-local centering. Extract the single response PRESS.",
    )


def cases():
    for cell in (
        (14, 7, 3, 1),
        (23, 12, 4, 3),
        (18, 30, 4, 4),
        (45, 54, 6, 5),
    ):
        yield press_case(*cell)
