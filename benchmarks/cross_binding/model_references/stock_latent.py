# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Direct published OnPLS, elastic component regression and DI-PLS observations."""

from __future__ import annotations

import hashlib
import importlib
import os
import sys
from pathlib import Path

import numpy as np

from benchmarks.cross_binding.model_references.common import (
    Case,
    SkipCell,
    py_version,
    spectra,
)

ONPLS_REVISION = "4ba52aa183eeadecd83edc4f56deb24a3d24d61e"
ONPLS_FILES = {
    "__init__.py": "5c270f1d824627307c796c34c3c3cb5bf2cb49dab88d27bab5674c905cc2f05b",
    "consts.py": "460acff813015b776eca7ba4e493604fae7cab6fffae47182a55f0ed6a62bc6b",
    "estimators.py": "13f3feac965bd4d151e8454f08e160f50f332ec12c588497daa638d1fa41355a",
    "resampling.py": "6d73c508b21f5b8b7ac4d150bb39219bcea7fc32c637dc8d82a226ba7f534abd",
    "utils.py": "aa272081c142e01365ee13496bbe7b68d70ce6c0303418c900c2372509b4fb92",
}


def upstream_onpls():
    """Load the pinned authors' files, independently of the bundled adapter copy."""
    location = os.environ.get("N4M_ONPLS_SOURCE")
    if not location or not (Path(location) / "OnPLS" / "__init__.py").is_file():
        raise SkipCell(
            f"Set N4M_ONPLS_SOURCE to the upstream checkout at {ONPLS_REVISION}"
        )
    root = Path(location).resolve()
    for name, digest in ONPLS_FILES.items():
        if hashlib.sha256((root / "OnPLS" / name).read_bytes()).hexdigest() != digest:
            raise RuntimeError(
                f"OnPLS source file {name} differs from {ONPLS_REVISION}"
            )
    sys.path.insert(0, str(root))
    try:
        module = importlib.import_module("OnPLS.estimators")
    finally:
        sys.path.pop(0)
    if Path(module.__file__).resolve().parent != root / "OnPLS":
        raise RuntimeError("The loaded OnPLS module is from a different checkout")
    digest = hashlib.sha256("".join(ONPLS_FILES.values()).encode()).hexdigest()
    return module, digest


def onpls_calibration(x: np.ndarray) -> tuple[np.ndarray, float]:
    """Use one calibration unit for upstream joint scores and reconstruction."""
    x = np.asarray(x, dtype=np.float64)
    centered = x - x.mean(axis=0)
    # Upstream nPLS uses an absolute objective change of 5e-8. One common
    # scale maps it to 1e-12 of the centered sum of squares and preserves
    # relative block weights. Both observables scale linearly with the input.
    norm = np.linalg.norm(centered)
    scale = float(np.sqrt(5e-8 / 1e-12) / norm) if norm else 1.0
    return centered * scale, scale


def onpls_cases():
    from benchmarks.parity_timing.registry import _OnPlsPythonReference

    for seed, n, p, k, unique in (
        (320, 40, 18, 1, (0, 0, 0)),
        (321, 50, 24, 2, (1, 1, 1)),
        (322, 36, 19, 1, (1, 0, 1)),
    ):
        X, _, _ = spectra(seed, n, p, k=4, noise=0.25)
        X -= X.mean(axis=0)
        sizes = [p // 3, p // 3, p - 2 * (p // 3)]
        params = {
            "n_joint": k,
            "n_unique_per_block": list(unique),
            "joint_basis": "first_block",
        }

        def reference(X=X, k=k, unique=unique):
            model = _OnPlsPythonReference(3, k, unique)
            model.fit(X, None)
            return {
                "outputs": {"reconstruction": model.predict(X)},
                "versions": {
                    "OnPLS": f"0.0.1+{ONPLS_REVISION}",
                    "numpy": np.__version__,
                },
            }

        def native(X=X, sizes=sizes, p=params):
            from n4m.roles import OnPLS

            model = OnPLS(**p).fit(X, blocks=sizes)
            return {"reconstruction": model.fit_result_["block_reconstruction_0"]}

        yield Case(
            "models.multiblock.on_pls",
            "python-onpls-estimators-onpls-stock",
            "primary",
            "OnPLS.estimators.OnPLS (upstream)",
            f"{n}x{p}-seed{seed}-joint{k}",
            reference,
            native,
            {"reconstruction": "reconstruction"},
            {**params, "blocks": sizes},
            "Upstream uses one common scale for all centered blocks (total sum of squares 50000). Predictions return to the input units. "
            "Off-diagonal pred_comp=n_joint, orth_comp=n_unique_per_block, eps=1e-14.",
        )


def ecr_cases():
    from benchmarks.parity_timing.registry import _EcrLibPlsReference, _resolve_octave

    for seed, n, p, k, alpha in (
        (331, 42, 8, 2, 0.0),
        (332, 48, 12, 3, 0.5),
        (333, 30, 18, 2, 1.0),
    ):
        X, y, _ = spectra(seed, n + 9, p, k=4, noise=0.25)
        X, Xt, y = X[:n], X[n:], y[:n]
        params = {"n_components": k, "alpha": alpha}

        def reference(X=X, y=y, Xt=Xt, p=params):
            if _resolve_octave()[0] is None:
                raise SkipCell("GNU Octave is not installed")
            model = _EcrLibPlsReference(**p)
            model.fit(X, y)
            return {
                "outputs": {"predictions": model.predict(Xt)},
                "versions": {"libPLS": "1.95"},
            }

        def native(X=X, y=y, Xt=Xt, p=params):
            from n4m.roles import ECR

            model = ECR(**p, preset="libpls_1_95").fit(X, y)
            return {"predictions": model.predict(Xt).reshape(-1, 1)}

        yield Case(
            "models.specialized.ecr",
            "gnu-octave-libpls-ecr-ecrpred",
            "primary",
            "libPLS::ecr + ecrpred",
            f"{n}x{p}-seed{seed}-k{k}-alpha{alpha:g}",
            reference,
            native,
            {"predictions": "predictions"},
            {**params, "preset": "libpls_1_95"},
            "A=n_components, alpha unchanged, pretreatment='center'. "
            "ecrpred receives placeholder test responses for its error output; compare ypred.",
        )


def dipls_reference(X, y, Xt, target, n_components, di_lambda):
    versions = {
        package: py_version(package)
        for package in ("diPLSlib", "scikit-learn", "numpy")
    }
    if versions["diPLSlib"] != "2.5.0" or versions["scikit-learn"] != "1.7.2":
        raise RuntimeError(
            "The reference requires diPLSlib 2.5.0 and scikit-learn 1.7.2"
        )
    from diPLSlib.models import DIPLS

    model = DIPLS(A=n_components, l=di_lambda, centering=True, rescale="Target")
    model.fit(X, y, xs=X, xt=target)
    result = {
        "outputs": {"predictions": model.predict(Xt).reshape(-1, 1)},
        "versions": versions,
    }

    # Inspect the array-target guard using the fitted package's scores and loadings.
    # These residuals classify the reference domain. Predictions come from stock predict.
    residual = model.xt_
    skipped = []
    for component in range(n_components):
        scores = model.Tt_[:, component : component + 1]
        loadings = model.Pt_[:, component : component + 1]
        if np.sum(residual) != 0:
            residual = residual - scores @ loadings.T
        elif di_lambda > 0 and component + 1 < n_components and np.any(scores):
            skipped.append(component + 1)
    if not np.array_equal(residual, model.Et_):
        raise RuntimeError("Target-deflation audit disagrees with the package residual")
    if skipped:
        result["domain_note"] = (
            f"diPLSlib 2.5.0 skipped nonzero target deflation at components {skipped} "
            "because the centered target residual summed to zero."
        )
    return result


def dipls_cases():
    from benchmarks.cross_binding.model_references.partial_outputs import reflectance

    for seed, n, p, k, penalty in (
        (341, 40, 8, 1, 0.1),
        (342, 40, 12, 3, 1.0),
        (343, 20, 32, 3, 2.0),
        (344, 20, 8, 3, 1.0),
        (21, 80, 120, 2, 1.0),
    ):
        if seed == 21:
            # Independent NIR cohorts with full joint predictor rank.
            X, y, Xt = reflectance(n, p, seed)
            target = reflectance(n, p, 42)[0]
        else:
            rng = np.random.default_rng(seed)
            X = rng.normal(size=(n, p))
            y = X[:, 0] + 0.5 * X[:, 1] + rng.normal(size=n)
            if seed == 344:
                half = rng.integers(-4, 5, size=(5, p)).astype(float)
                target = np.concatenate((half, -half))
            else:
                target = rng.normal(1.0, 1.4, size=(n // 2, p))
            Xt = rng.normal(1.0, 1.4, size=(9, p))
        params = {"n_components": k, "di_lambda": penalty}

        def reference(X=X, y=y, Xt=Xt, target=target, p=params):
            return dipls_reference(X, y, Xt, target, **p)

        def native(X=X, y=y, Xt=Xt, target=target, p=params):
            from n4m.roles import DIPLS

            model = DIPLS(**p, preset="diplslib_2_5").fit(X, y, X_target=target)
            result = model.predict(Xt)
            return {"predictions": result.reshape(-1, 1)}

        yield Case(
            "models.transfer.di_pls",
            "python-diplslib-dipls-stock",
            "primary",
            "diPLSlib.models.DIPLS",
            f"{n}x{p}-seed{seed}-k{k}-lambda{penalty:g}",
            reference,
            native,
            {"predictions": "predictions"},
            {**params, "preset": "diplslib_2_5"},
            "A=n_components, l=di_lambda, centering=True, rescale='Target'. "
            "X and xs are the source calibration and xt is the unlabeled target matrix.",
        )


def cases():
    yield from onpls_cases()
    yield from ecr_cases()
    yield from dipls_cases()
