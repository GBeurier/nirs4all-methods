# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Measure the published auswahl VIP-SPA secondary on the same input rows."""

import numpy as np

from benchmarks.cross_binding import qualify_selector_published as lane
from benchmarks.cross_binding.model_references.common import Case, SkipCell
from benchmarks.cross_binding.selector_references.deterministic import run_auswahl


def auswahl_case(seed: int, n_features: int, components: int, selected: int) -> Case:
    x, y = lane.band_data(seed, 40, n_features)
    # Align the PLS component count and requested selection size while
    # retaining each implementation's VIP threshold and SPA criterion.
    params = {
        "n_components": components,
        "m_min": selected,
        "m_max": selected,
        "elimination": False,
    }
    options = {"ncomp": components, "top_k": selected, "cv": 3, "threshold": 0.3}

    def reference():
        try:
            run = run_auswahl(lane, x, y, options, seed)
        except lane.SkipCell as exc:
            raise SkipCell(str(exc)) from exc
        return {"outputs": run["result"], "versions": run["versions"]}

    def native():
        fit = lane.fit_selector("VIPSPA", params, x, y)
        fields = fit.fit_result_
        return {
            "selected": np.sort(fit.selected_indices_),
            "vip_scores": np.ravel(fields["vip_scores"]),
            "vip_mask": np.ravel(fields["vip_mask"]),
        }

    return Case(
        "selection.vip_spa",
        "python-auswahl-vip-spa",
        "secondary",
        "auswahl::VIP_SPA",
        f"seed{seed}-p{n_features}-k{components}-size{selected}",
        reference,
        native,
        {"selected": "selected", "vip_scores": "vip_scores", "vip_mask": "vip_mask"},
        params,
        "Both regressions are centered and unscaled; use a fixed selection size "
        "and disable Methods elimination. auswahl applies VIP > 0.3 and PLS CV, "
        "while Methods applies VIP > 1 and SPA chain selection by MLR PRESS.",
        domain_note="Published auswahl VIP_SPA uses a different threshold and SPA criterion.",
    )


def cases():
    yield auswahl_case(100, 30, 1, 2)
    yield auswahl_case(101, 24, 2, 3)
