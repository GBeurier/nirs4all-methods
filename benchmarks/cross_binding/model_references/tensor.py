# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""N-way PLS against the authors' N-way Toolbox (GNU Octave) and TensorLy.

The toolbox (Bro and Andersson, University of Copenhagen, GPL) is fetched from its
publisher on first use into a cache outside the repository and verified against a
pinned SHA-256; it is never stored in Git.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

from benchmarks.cross_binding.model_references.common import (
    HERE,
    OCTAVE,
    Case,
    SkipCell,
    py_version,
)

NWAY_URL = (
    "https://ucphchemometrics.com/wp-content/uploads/2023/09/Nway-Version-3.5.zip"
)
NWAY_SHA256 = "ea55dfe017c94eabcaccb82256dac60b085a28209ae977be5953a8885bace2a7"


def nway_toolbox() -> Path:
    """Directory of the verified N-way Toolbox 3.5 (downloaded once)."""
    cache = Path(
        os.environ.get("N4M_REFERENCE_CACHE", Path.home() / ".cache" / "n4m-references")
    )
    target = cache / f"nway-3.5-{NWAY_SHA256[:12]}"
    toolbox = target / "Nway Version 3.5"
    if (toolbox / "npls.m").exists():
        return toolbox
    if not Path(OCTAVE).exists():
        raise SkipCell("GNU Octave is not installed")
    target.mkdir(parents=True, exist_ok=True)
    archive = target / "Nway-Version-3.5.zip"
    try:
        with urllib.request.urlopen(NWAY_URL, timeout=120) as response:
            payload = response.read()
    except OSError as error:
        raise SkipCell(f"the N-way Toolbox cannot be fetched: {error}") from error
    if hashlib.sha256(payload).hexdigest() != NWAY_SHA256:
        raise SkipCell("the N-way Toolbox archive does not match its pinned SHA-256")
    archive.write_bytes(payload)
    with zipfile.ZipFile(archive) as bundle:
        bundle.extractall(target)
    return toolbox


def run_npls(X, y, Xt, ncomp) -> dict:
    """Fit npls on the calibration tensor and predict the held-out tensor with npred."""
    toolbox = nway_toolbox()
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        shapes = {}
        for name, value in (("X", X), ("y", y), ("Xt", Xt)):
            value = np.asarray(value, dtype="<f8")
            shapes[name] = list(value.shape)
            value.ravel(order="F").tofile(directory / f"{name}.f64")
        (directory / "in.json").write_text(
            json.dumps(
                {"shapes": shapes, "params": {"ncomp": ncomp, "toolbox": str(toolbox)}}
            )
        )
        completed = subprocess.run(
            [
                OCTAVE,
                "--no-gui",
                "--norc",
                "--quiet",
                "--eval",
                f"addpath('{HERE}'); npls_octave('{directory}')",
            ],
            capture_output=True,
            text=True,
            check=False,
            # A conda Octave finds its m-files through OCTAVE_HOME (its activation script).
            env=dict(
                os.environ,
                OCTAVE_HOME=str(Path(OCTAVE).resolve().parent.parent),
                OMP_NUM_THREADS="1",
                OPENBLAS_NUM_THREADS="1",
            ),
        )
        if completed.returncode != 0:
            raise RuntimeError(
                f"npls_octave failed:\n{(completed.stderr or completed.stdout)[-1500:]}"
            )
        meta = json.loads((directory / "out.json").read_text())
        predictions = np.fromfile(directory / "out_predictions.f64", dtype="<f8")
    return {"outputs": {"predictions": predictions}, "versions": meta["versions"]}


def tensor_data(seed: int, modes=(6, 5), rows: int = 40, test: int = 12):
    """Rank-structured three-way arrays (samples x J x K) with a response driven by them."""
    rng = np.random.default_rng(seed)
    J, K = modes
    scores = rng.normal(size=(rows + test, 3))
    wj = rng.normal(size=(J, 3))
    wk = rng.normal(size=(K, 3))
    tensor = np.einsum("ir,jr,kr->ijk", scores, wj, wk)
    tensor += 0.05 * rng.normal(size=tensor.shape) + 1.5
    y = scores @ rng.normal(size=3) + 0.05 * rng.normal(size=rows + test)
    return tensor[:rows], y[:rows], tensor[rows:]


def native_npls(X, y, Xt, ncomp):
    from n4m import roles

    rows, J, K = X.shape
    model = roles.NPLS(n_components=ncomp, mode_j=J, mode_k=K).fit(
        X.reshape(rows, J * K), y
    )
    return {
        "predictions": np.asarray(
            model.predict(Xt.reshape(len(Xt), J * K)), dtype=float
        ).ravel()
    }


def tensorly_parafac(X, y, Xt, ncomp):
    """PARAFAC of the calibration tensor (without the response) and OLS of y on its sample factors."""
    import tensorly
    from tensorly.decomposition import parafac

    mean = X.mean(axis=0)
    tensorly.set_backend("numpy")
    weights, factors = parafac(
        X - mean, rank=ncomp, init="svd", n_iter_max=2000, tol=1e-12, random_state=0
    )
    scores = factors[0] * weights
    design = np.column_stack([np.ones(len(y)), scores])
    coefficient = np.linalg.lstsq(design, y, rcond=None)[0]
    # held-out sample factors: least squares projection on the fitted mode loadings
    loading = np.einsum("jr,kr->jkr", factors[1], factors[2]).reshape(-1, ncomp)
    new = np.linalg.lstsq(loading, (Xt - mean).reshape(len(Xt), -1).T, rcond=None)[0].T
    prediction = np.column_stack([np.ones(len(Xt)), new * 1.0]) @ coefficient
    return {
        "outputs": {"predictions": prediction},
        "versions": {"tensorly": py_version("tensorly")},
    }


def tensorly_cp_plsr(X, y, Xt, ncomp):
    """Supervised multilinear PLS through TensorLy's published estimator."""
    version = py_version("tensorly")
    from tensorly.regression import CP_PLSR

    prediction = CP_PLSR(ncomp).fit(X, y).predict(Xt)
    return {"outputs": {"predictions": prediction.ravel()}, "versions": {"tensorly": version}}


def tensor_pls_cases():
    method = "models.specialized.tensor_pls"
    for seed in (141, 142):
        X, y, Xt = tensor_data(seed)
        for ncomp in (1, 2, 3):
            yield Case(
                method,
                "octave-n-way-toolbox",
                "primary",
                "GNU Octave N-way Toolbox 3.5 npls + npred",
                f"40x6x5-seed{seed}-k{ncomp}",
                lambda X=X, y=y, Xt=Xt, k=ncomp: run_npls(X, y, Xt, k),
                lambda X=X, y=y, Xt=Xt, k=ncomp: native_npls(X, y, Xt, k),
                {"predictions": "predictions"},
                {"n_components": ncomp, "mode_j": X.shape[1], "mode_k": X.shape[2]},
                "n_components=Fac; mode_j, mode_k are the tensor mode sizes of the flattened "
                "matrix (row-major flattening j * K + k); one response; calibration centring of "
                "X across samples and of y restored after npred",
            )
            yield Case(
                method,
                "python-tensorly",
                "secondary",
                "Python tensorly.decomposition.parafac + least squares on the sample factors",
                f"40x6x5-seed{seed}-k{ncomp}",
                lambda X=X, y=y, Xt=Xt, k=ncomp: tensorly_parafac(X, y, Xt, k),
                lambda X=X, y=y, Xt=Xt, k=ncomp: native_npls(X, y, Xt, k),
                {"predictions": "predictions"},
                {"n_components": ncomp, "mode_j": X.shape[1], "mode_k": X.shape[2]},
                "rank=n_components; PARAFAC of the centred calibration tensor without the "
                "response; the response is regressed on the sample factors and held-out rows are "
                "projected on the fitted mode loadings by least squares",
            )
            yield Case(
                method,
                "python-tensorly-cp-plsr",
                "secondary",
                "TensorLy CP_PLSR (supervised)",
                f"40x6x5-seed{seed}-k{ncomp}",
                lambda X=X, y=y, Xt=Xt, k=ncomp: tensorly_cp_plsr(X, y, Xt, k),
                lambda X=X, y=y, Xt=Xt, k=ncomp: native_npls(X, y, Xt, k),
                {"predictions": "predictions"},
                {"n_components": ncomp, "mode_j": X.shape[1], "mode_k": X.shape[2]},
                "Stock CP_PLSR score deflation and prediction for a single response.",
            )


def cases():
    yield from tensor_pls_cases()
