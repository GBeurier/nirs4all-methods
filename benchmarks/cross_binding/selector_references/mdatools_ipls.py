# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Replay the published mdatools iPLS searches on explicit CV folds and intervals."""

import numpy as np

from benchmarks.cross_binding import qualify_selector_published as lane
from benchmarks.cross_binding.model_references.common import Case, SkipCell
from benchmarks.cross_binding.selector_references import deterministic, itoolbox


def cases():
    for cell in itoolbox.cases(lane):
        if cell.reference.startswith("mdatools::ipls"):
            yield from compatible_cases(cell)


def campaign_cases(runtime):
    for cell in itoolbox.cases(runtime):
        if cell.reference.startswith("mdatools::ipls"):
            yield from compatible_cases(cell, runtime=runtime)


def compatible_cases(cell, *, runtime=None):
    runner = runtime or lane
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

        def package_fit(x, y, p, seed):
            fit = deterministic.run_r(runner, cell.method.split(".")[-1], "mdatools", x, y, p, seed)
            fit["result"]["selected"] = np.unique(fit["result"]["selected"])
            fit["result"].update(fit["details"])
            return fit

        def reference(p=reference_params):
            try:
                fit = package_fit(x, y, p, cell.data_seed)
            except lane.SkipCell as error:
                raise SkipCell(str(error)) from error
            return {"outputs": fit["result"], "versions": fit["versions"]}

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
            keys["removed_intervals"] = "removed_intervals"
        else:
            keys.update(rmse="rmse", window_components="window_components", added_intervals="added_intervals")
        implementation = f"mdatools::ipls({reference_params['direction']})"
        if runtime is not None:
            yield runtime.Case(
                cell.method, implementation, cell.role, options, reference_params,
                package_fit, [(ref, native) for ref, native in keys.items() if ref != "selected"],
                cell.data_seed, cell.shape, uses_draws=False, deterministic=True,
                reference_id=reference_id,
            )
            continue
        yield Case(
            cell.method, reference_id, "primary", implementation,
            f"seed{cell.data_seed}-{cell.shape[0]}x{cell.shape[1]}-"
            f"k{options['n_components']}-{mode}",
            reference, native, keys, options,
            "Matched explicit folds and interval bounds. Overlapping windows duplicate columns "
            "during candidate fits; compare unique selected channels.",
        )
