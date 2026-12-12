# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Published exact leave-one-out PRESS reference."""

from benchmarks.cross_binding.model_references.common import Case, run_r
from benchmarks.cross_binding.model_references.pls import data


def press_case(
    rows: int, columns: int, rank: int, responses: int, components: int
) -> Case:
    x, y, _ = data(614 + rows, rows, columns, rank, responses)
    if columns > rows:
        x[:, -3:] = x[:, :3]  # exactly collinear channels
    params = {"max_components": components}
    fields = ("press_per_component", "rmse_per_component", "selected_n_components")

    def native():
        from n4m import roles

        return roles.ApproximatePress(**params).run(x, y)

    return Case(
        "diagnostics.approximate_press",
        "r-pls-simpls-loo",
        "primary",
        "pls::plsr(validation='LOO', method='simpls')",
        f"n{rows}-p{columns}-r{rank}-q{responses}-k{components}",
        lambda: run_r("press.R", {"X": x, "Y": y}, {"n_components": components}),
        native,
        dict(zip(fields, fields, strict=True)),
        params,
        "Unscaled SIMPLS with fold-local centering. Sum the validation PRESS across response columns, "
        "use n_samples * n_responses for pooled RMSE, and choose the first minimum.",
    )


def cases():
    for cell in (
        (14, 7, 3, 1, 1),
        (23, 12, 4, 2, 3),
        (18, 30, 4, 3, 4),
        (45, 54, 6, 2, 5),
    ):
        yield press_case(*cell)
