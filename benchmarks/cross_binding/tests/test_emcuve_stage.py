# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later

import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from n4m.roles import EMCUVE as Emcuve

REFERENCE = Path(__file__).parent.parent / "selector_references" / "emcuve_stage.R"
ATOL, RTOL = 1e-12, 1e-10


def test_emcuve_loo_stage_matches_plsvarsel_on_aligned_policy(tmp_path):
    rscript = os.environ.get("N4M_RSCRIPT") or shutil.which("Rscript")
    if rscript is None:
        pytest.skip("Rscript unavailable")
    probe = subprocess.run(
        [
            rscript,
            "--vanilla",
            "-e",
            'quit(status=if (requireNamespace("plsVarSel", quietly=TRUE)) 0 else 1)',
        ],
        check=False,
    )
    if probe.returncode == 1:
        pytest.skip("R plsVarSel unavailable")
    probe.check_returncode()

    rng = np.random.default_rng(1849)
    n, p = 29, 8
    # Correlated predictors give enough strictly retained variables to bypass
    # the package's fallback. The archived permutations omit each row once.
    y = rng.normal(size=n)
    x = y[:, None] + 0.3 * rng.normal(size=(n, p))
    x[:, -2:] = rng.normal(size=(n, 2))
    noise = rng.random(size=(n, p))
    rows = np.arange(n)
    subsets = [np.delete(rows, i) for i in rows]
    request = tmp_path / "input.json"
    response = tmp_path / "result.json"
    request.write_text(
        json.dumps(
            {
                "x": x.ravel().tolist(),
                "y": y.tolist(),
                "noise": noise.ravel(order="F").tolist(),
                "permutations": [
                    (np.r_[subset, held] + 1).tolist()
                    for held, subset in enumerate(subsets)
                ],
            }
        )
    )
    subprocess.run(
        [rscript, "--vanilla", str(REFERENCE), str(request), str(response)], check=True
    )
    reference = json.loads(response.read_text())
    scores = np.abs(reference["reliability"][:p])
    selected = np.flatnonzero(scores > reference["threshold"])
    assert selected.size > 2
    assert np.all(scores != reference["threshold"])
    np.testing.assert_array_equal(reference["selected_indices"], selected)

    options = {"n_components": 1, "n_runs": n, "n_ensembles": 1, "sample_size": n - 1}
    draws = [*subsets, noise.ravel()]
    aligned = Emcuve(**options, noise_scale=1, threshold_mode="max_abs").fit(
        x, y, draws=draws
    )
    actual = aligned.fit_result_["mean_real_stability_scores"].ravel()
    threshold = aligned.fit_result_["noise_thresholds"].item()
    np.testing.assert_array_equal(np.sort(aligned.selected_indices_), selected)
    np.testing.assert_allclose(actual, scores, atol=ATOL, rtol=RTOL)
    np.testing.assert_allclose(threshold, reference["threshold"], atol=ATOL, rtol=RTOL)

    default = Emcuve(**options).fit(x, y, draws=draws)
    default_scores = default.fit_result_["mean_real_stability_scores"].ravel()
    default_threshold = default.fit_result_["noise_thresholds"].item()
    assert (
        abs(default_threshold - reference["threshold"])
        > ATOL + RTOL * reference["threshold"]
    )
    for mode, a, t, support in (
        ("aligned", actual, threshold, aligned.selected_indices_),
        ("default", default_scores, default_threshold, default.selected_indices_),
    ):
        error = np.abs(np.r_[a - scores, t - reference["threshold"]])
        print(
            json.dumps(
                {
                    "mode": mode,
                    "plsVarSel": reference["version"],
                    "max_abs": error.max(),
                    "max_rel": (
                        error / np.abs(np.r_[scores, reference["threshold"]])
                    ).max(),
                    "native_selected": sorted(support.tolist()),
                    "reference_selected": selected.tolist(),
                }
            )
        )
