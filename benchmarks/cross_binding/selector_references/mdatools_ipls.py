# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Replay the published mdatools iPLS searches on explicit CV folds and intervals."""

import numpy as np

from benchmarks.cross_binding import qualify_selector_published as lane
from benchmarks.cross_binding.model_references.common import Case, SkipCell
from benchmarks.cross_binding.selector_references import deterministic, itoolbox


def cases():
    for cell in itoolbox.cases(lane):
        if not cell.reference.startswith("mdatools::ipls"):
            continue
        yield from compatible_cases(cell)


def compatible_cases(cell):
    x, y = lane.band_data(cell.data_seed, *cell.shape)
    backward = cell.method == "selection.bipls"
    reference_id = "r-mdatools-bipls" if backward else "r-mdatools-ipls"
    for mode in ("original", "wold-early-stop") if cell.data_seed == 100 else ("original",):
        options = dict(cell.params, profile="mdatools")
        reference_params = dict(cell.reference_params)
        if mode == "wold-early-stop":
            reference_params.update(
                criterion="wold", full=False, iterations=reference_params["iterations"] if backward else 3,
            )
        options.update(
            max_steps=reference_params["iterations"],
            full_path=reference_params.get("full", True),
            component_selection="wold" if mode == "wold-early-stop" else "minimum",
        )

        def reference(p=reference_params):
            try:
                fit = deterministic.run_r(lane, cell.method.split(".")[-1], "mdatools", x, y, p, cell.data_seed)
            except lane.SkipCell as error:
                raise SkipCell(str(error)) from error
            result = fit["result"]
            result["selected"] = np.unique(result["selected"])
            result.update(fit["details"])
            return {"outputs": result, "versions": fit["versions"]}

        def native(p=options):
            _, result = lane.native_fit(cell.role, dict(p), x, y, None)
            return result

        keys = {
            "selected": "selected_indices",
            "intervals": "intervals",
            "rmse_path": "rmse_path",
            "path_components": "components_path",
        }
        if backward:
            keys.update(removed_intervals="removed_intervals", active_counts="active_counts")
        else:
            keys.update(rmse="rmse", window_components="window_components", added_intervals="added_intervals")
        yield Case(
            cell.method, reference_id, "secondary", cell.reference,
            f"seed{cell.data_seed}-{cell.shape[0]}x{cell.shape[1]}-"
            f"k{options['n_components']}-{mode}",
            reference, native, keys, options,
            "Matched explicit folds and interval bounds. Overlapping windows duplicate columns "
            "during candidate fits; compare unique selected channels.",
        )
