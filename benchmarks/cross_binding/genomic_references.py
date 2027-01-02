"""Diploid marker profiles and isolated stock R reference calls."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

SCRIPT = Path(__file__).resolve().parents[2] / "parity/genomic/marker_roles.R"
PROFILES = {
    "r-gaston-marker-qc": ("selection.genomic.marker_qc", (375, 376)),
    "r-gaston-ld-prune": ("selection.genomic.ld_prune", (375, 376)),
    "r-rrblup-gblup": ("models.genomic.gblup", (375, 376, 377)),
    "r-sommer-aghmatrix-dominance": ("models.genomic.gblup", (378,)),
    "r-rrblup-rkhs": ("models.genomic.rkhs", (375, 376)),
}
NAMES = {method.split(".")[-1] for method, _ in PROFILES.values()}


def operands(name: str) -> dict[str, np.ndarray]:
    return {"feature_groups": np.repeat([1, 2], 5)} if name == "ld_prune" else {}


def design(name: str, seed: int) -> tuple:
    rng = np.random.default_rng(seed)
    x = rng.binomial(2, 0.4, (24, 10)).astype(float)
    if name in ("marker_qc", "ld_prune"):
        if name == "marker_qc":
            x[:, 0] = np.arange(24) % 2 * 2
            x[:, 1] = 0
            x[1, 1] = 1
            params = {
                "min_maf": 0.1 if seed == 375 else 0.0,
                "max_missing": 0.0,
                "min_hwe": 0.01,
            }
        else:
            x[:, 3] = x[:, 0]
            x[:, 5] = x[:, 4]
            x[:, 6] = 2 - x[:, 5]
            params = {"window_size": 50 if seed == 375 else 2, "threshold": 0.8}
        return params, "selected_indices", x, None, None
    x = np.repeat(x, 2, axis=0)
    y = x[:, 0] - 1.5 * x[:, 2] + rng.normal(0, 0.6, len(x))
    if seed == 378:
        y += 2 * (x[:, 4] == 1) - 1.5 * (x[:, 6] == 1)
    query = rng.binomial(2, 0.4, (7, 10)).astype(float)
    if name == "rkhs":
        params = {"gamma": 1.0 if seed == 375 else 0.4, "reml": seed == 375}
    else:
        params = {
            "relationship": {376: "standardized", 378: "additive_dominance"}.get(
                seed, "additive"
            ),
            "reml": seed != 377,
        }
    return params, "predict", x, y[:, None], query


def stock(
    name: str,
    x: np.ndarray,
    y: np.ndarray | None,
    query: np.ndarray | None,
    params: dict,
    *,
    diagnostics: bool = False,
    **inputs: np.ndarray,
) -> np.ndarray:
    request = dict(
        name=name,
        diagnostics=diagnostics,
        x=x.tolist(),
        y=None if y is None else y.ravel().tolist(),
        query=None if query is None else query.tolist(),
        params=params,
        **{k: v.tolist() for k, v in inputs.items()},
    )
    with TemporaryDirectory() as work:
        source = Path(work) / "case.json"
        result = Path(work) / "values"
        source.write_text(json.dumps(request, allow_nan=False), encoding="utf-8")
        subprocess.run(
            ["Rscript", "--vanilla", SCRIPT, source, result],
            check=True,
            timeout=45,
            stdout=subprocess.DEVNULL,
        )
        return np.loadtxt(result, ndmin=1)
