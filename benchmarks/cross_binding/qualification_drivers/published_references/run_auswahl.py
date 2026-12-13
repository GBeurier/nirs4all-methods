# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Fit the published auswahl selectors in their pinned dependency environment."""

import json
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
from auswahl import SPA, VIP, VIP_SPA
from sklearn.cross_decomposition import PLSRegression

VERSIONS = {
    package: version(package)
    for package in ("auswahl", "scikit-learn", "numpy", "scipy")
}
PINNED = {"auswahl": "0.9.0", "scikit-learn": "1.4.2", "numpy": "1.26.4", "scipy": "1.11.4"}


def main() -> None:
    if VERSIONS != PINNED:
        raise RuntimeError(f"auswahl reference requires {PINNED}; found {VERSIONS}")
    operation, directory = sys.argv[1:]
    work = Path(directory)
    request = json.loads((work / "request.json").read_text())
    params = request["params"]
    x, y = (
        np.fromfile(work / f"{name}.f64", dtype="<f8").reshape(request["inputs"][name])
        for name in ("X", "y")
    )
    if y.size != x.shape[0]:
        raise ValueError("auswahl selection requires one response per calibration row")
    selector = {"spa": SPA, "vip": VIP, "vip_spa": VIP_SPA}[operation]
    model = selector(
        n_features_to_select=params["top_k"],
        n_cv_folds=params["cv"],
        pls=PLSRegression(
            n_components=params["ncomp"], scale=False, tol=1e-12, max_iter=500
        ),
    ).fit(x, y.ravel())
    outputs = {"selected": model.get_support(indices=True)}
    if operation == "vip":
        outputs["scores"] = model.vips_
    if operation == "vip_spa":
        vip = model.vip.vips_
        outputs.update(vip_scores=vip, vip_mask=vip > params["threshold"])
    shapes = {}
    for name, array in outputs.items():
        value = np.asarray(array, dtype="<f8").reshape(1, -1)
        value.tofile(work / f"{name}.f64")
        shapes[name] = value.shape
    (work / "response.json").write_text(json.dumps({"outputs": shapes, "versions": VERSIONS}))


if __name__ == "__main__":
    main()
