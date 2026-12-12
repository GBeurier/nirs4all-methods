# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Published calibration-transfer reference: pycaltransfer's direct standardization (PCR form) and piecewise DS (PLS form).

The native roles fit ``X_source -> X_target`` on paired rows and apply the map to held-out source rows. pycaltransfer
takes ``(X_primary = target, X_secondary = source)`` and applies ``X_secondary @ F + a``.

pycaltransfer 0.1.8 reads ``PLSRegression.coef_[:, 0]``, which is the coefficient vector only for scikit-learn < 1.3
(``coef_`` is ``(n_targets, n_features)`` afterwards); the adapter therefore runs it through ``N4M_PYCALTRANSFER_PYTHON``,
an interpreter of an environment with scikit-learn < 1.3, and does not rewrite the function.
"""

from __future__ import annotations

import os

import numpy as np

from benchmarks.cross_binding.published_references import runtime

DS_PCALTRANSFER = "Python pycaltransfer.caltransfer.ds_pc_transfer_fit"
PDS_PCALTRANSFER = "Python pycaltransfer.caltransfer.pds_pls_transfer_fit"

DS_MAPPING = {
    "fit_intercept=True": "column-centred fit with offset a = mean(target) - F' mean(source) (always fitted)",
    "ridge=0": "max_ncp = rank of the centred source (no component truncation), K for a full-rank design",
}
PDS_MAPPING = {
    "window_size w": "ww = (w - 1) / 2 (w odd), a window of w channels centred on the output channel and clipped at the edges",
    "fit_intercept=True": "windows are column-centred, offset a = mean(target) - F' mean(source)",
    "ridge=0": "max_ncp = window width (a full-rank PLS, equal to ordinary least squares on the window)",
}
DS_DOMAIN = (
    "paired standards; with n_pairs - 1 <= n_channels both return the minimum-norm solution. At 32 pairs and 32 or 33 "
    "channels pycaltransfer (eigenvalues of Xc'Xc) loses digits; the native agrees there with numpy.linalg.pinv"
)
PDS_DOMAIN = "odd window_size, windows of at most n_pairs - 1 channels"


def interpreter() -> str | None:
    """The Python of an environment with pycaltransfer and scikit-learn < 1.3.

    ``N4M_PYCALTRANSFER_PYTHON`` names it; the default is ``pycaltransfer/bin/python`` of the qualification directory
    (``runtime.qualification_root()``), created with::

        uv venv --python 3.11 ROOT/pycaltransfer
        uv pip install --python ROOT/pycaltransfer/bin/python "scikit-learn==1.2.2" "numpy<2" "scipy<1.14" pycaltransfer==0.1.8
    """
    explicit = os.environ.get("N4M_PYCALTRANSFER_PYTHON")
    return explicit or str(
        runtime.qualification_root() / "pycaltransfer" / "bin" / "python"
    )


def available() -> bool:
    python = interpreter()
    return python is not None and os.path.exists(python)


def native_transfer(
    role: str, source: np.ndarray, target: np.ndarray, evaluate: np.ndarray, **options
) -> np.ndarray:
    from n4m import roles

    return np.asarray(
        getattr(roles, role)(**options).fit(source, X_target=target).transform(evaluate)
    )


def ds_pycaltransfer(
    source: np.ndarray, target: np.ndarray, evaluate: np.ndarray
) -> runtime.Run:
    rank = int(np.linalg.matrix_rank(source - source.mean(axis=0)))
    return runtime.run_python(
        "run_pycaltransfer",
        "ds_pc",
        {"source": source, "target": target, "evaluate": evaluate},
        {"max_ncp": min(rank, source.shape[1])},
        interpreter=interpreter(),
    )


def pds_pycaltransfer(
    source: np.ndarray, target: np.ndarray, evaluate: np.ndarray, *, window_size: int
) -> runtime.Run:
    if window_size % 2 != 1:
        raise ValueError("pycaltransfer's window is centred; use an odd window_size")
    return runtime.run_python(
        "run_pycaltransfer",
        "pds_pls",
        {"source": source, "target": target, "evaluate": evaluate},
        {"max_ncp": window_size, "ww": (window_size - 1) // 2},
        interpreter=interpreter(),
    )
