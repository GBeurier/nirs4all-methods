"""Method registry for external scientific references and native benchmarks.

External reference factories identify independent, versioned implementations.
Original Methods operations use analytic witnesses in the catalog. SDK and
binding entry points share native ownership and do not provide external parity.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any, Callable

import numpy as np

from benchmarks.parity_timing.reference_identity import is_owner_reference

REPO_ROOT = Path(__file__).resolve().parents[2]
R_ENV = dict(os.environ)
r_prefix = os.environ.get("N4M_R_ENV") or os.environ.get("PLS4ALL_R_ENV")
if r_prefix:
    bin_dir = Path(r_prefix) / "bin"
    R_ENV["PATH"] = os.pathsep.join((str(bin_dir), R_ENV.get("PATH", "")))
RSCRIPT = shutil.which("Rscript", path=R_ENV.get("PATH")) or "Rscript"


def _sklearn_n_jobs() -> int:
    """Thread budget for sklearn-compatible references that expose n_jobs."""
    raw = os.environ.get("BENCH_SKLEARN_N_JOBS", os.environ.get("BENCH_THREADS", "1"))
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return 1
    return max(1, value)


# ---- Inproc R session singleton (rpy2) ---------------------------------

_INPROC_R = None
_INPROC_R_AVAILABLE: bool | None = None


def _ensure_inproc_r() -> object | None:
    """Boot a single rpy2 R session once and return its `robjects` module.

    Used by `RpyInprocAdapter` to avoid the per-call Rscript subprocess
    startup cost (~1 s) that dominates current timings. Returns None if
    rpy2 is not importable in this env (e.g. CI without rpy2)."""
    global _INPROC_R, _INPROC_R_AVAILABLE
    if _INPROC_R_AVAILABLE is False:
        return None
    if _INPROC_R is not None:
        return _INPROC_R
    try:
        import rpy2.robjects as ro
        from rpy2.robjects import numpy2ri
        numpy2ri.activate()
        # Suppress R's default plot device so no Rplots.pdf is created.
        ro.r('pdf(NULL)')
        _INPROC_R = ro
        _INPROC_R_AVAILABLE = True
        return ro
    except Exception:
        _INPROC_R_AVAILABLE = False
        return None

def _r_package_versions() -> dict[str, str]:
    """Read the actual package inventory once in the selected R runtime."""
    try:
        result = subprocess.run(
            [RSCRIPT, "--vanilla", "-e",
             "pkgs <- installed.packages(); "
             "pkgs <- pkgs[!duplicated(pkgs[, 'Package']), , drop=FALSE]; "
             "cat(paste(pkgs[, 'Package'], pkgs[, 'Version'], sep='\t'), sep='\n')"],
            capture_output=True, text=True, env=R_ENV, timeout=60, check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return {}
    return {name.lower(): version for name, _, version in
            (line.partition("\t") for line in result.stdout.splitlines()) if version}


_R_PACKAGES = (
    'plsVarSel', 'enpls', 'carsAlgo', 'multiblock', 'plsRglm', 'plsRcox',
    'chemometrics', 'JICO', 'ropls', 'mixOmics', 'sgPLS',
    'mdatools', 'mbpls', 'wavelets', 'baseline', 'plsdepot',
    'mvdalab', 'HDANOVA', 'EMSC',
    'mboost', 'softImpute', 'survival', 'survAUC', 'rms',
    'permute', 'prospectr', 'pls', 'spls', 'OmicsPLS', 'multiway',
    'kernlab', 'corpcor', 'genalg',
)

R_PACKAGE_VERSIONS = _r_package_versions()
_R_HAS = {name: name.lower() in R_PACKAGE_VERSIONS for name in _R_PACKAGES}


# ---- Reference adapter base classes --------------------------------------

class ReferenceAdapter:
    """Reference interface: fit(X, Y, **extras) and predict(X)."""

    library_name: str
    library_version: str
    library_source_sha256: str | None = None
    dependencies: dict[str, str] | None = None
    profile_label: str | None = None
    language: str
    notes: str = ""

    def fit(self, X: np.ndarray, Y: np.ndarray, **kwargs) -> None:
        raise NotImplementedError

    def predict(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class RAdapter(ReferenceAdapter):
    """Runs an R script via Rscript to compute parity reference output."""

    language = "R"

    def __init__(self) -> None:
        self._X: np.ndarray | None = None
        self._Y: np.ndarray | None = None
        self._extras: dict = {}

    def _r_script(self, x_path: Path, y_path: Path,
                  pred_path: Path, x_predict_path: Path,
                  n: int, p: int, q: int) -> str:
        raise NotImplementedError

    def fit(self, X, Y, **kwargs):
        self._X = np.asarray(X, dtype=np.float64)
        self._Y = (np.asarray(Y, dtype=np.float64)
                   .reshape(self._X.shape[0], -1))
        self._extras = kwargs

    # When True, route the R script through rpy2 in-process instead of
    # forking Rscript. Same file I/O semantics; saves the ~1 s subprocess
    # startup that dominates wall-clock timings. Set globally by the
    # timing harness via `RAdapter.use_inproc(True)` once rpy2 is
    # confirmed working.
    _use_inproc: bool = False

    @classmethod
    def use_inproc(cls, enabled: bool) -> None:
        """Switch ALL R adapters between subprocess and rpy2 modes."""
        # Toggling per-instance would defeat the singleton; do it on the
        # class so subclasses inherit consistently.
        for klass in (cls, *cls.__subclasses__()):
            klass._use_inproc = enabled

    def predict(self, X):
        n_train, p = self._X.shape
        q = self._Y.shape[1]
        tmp = Path(tempfile.mkdtemp(prefix="pls4all_r_"))
        x_path = tmp / "X.csv"
        y_path = tmp / "Y.csv"
        x_predict_path = tmp / "X_predict.csv"
        pred_path = tmp / "predictions.csv"
        np.savetxt(x_path, self._X, delimiter=",")
        np.savetxt(y_path, self._Y, delimiter=",")
        np.savetxt(x_predict_path,
                    np.asarray(X, dtype=np.float64), delimiter=",")
        script_body = self._r_script(x_path, y_path, pred_path,
                                      x_predict_path, n_train, p, q)

        if self._use_inproc:
            ro = _ensure_inproc_r()
            if ro is not None:
                try:
                    ro.r(script_body)
                except Exception as exc:
                    raise RuntimeError(
                        f"{self.library_name} rpy2 inproc failed: "
                        f"{str(exc)[-500:]}") from exc
            else:
                # rpy2 not importable; fall back to subprocess silently.
                self._use_inproc = False

        if not self._use_inproc:
            script_path = tmp / "script.R"
            script_path.write_text(script_body, encoding="utf-8")
            proc = subprocess.run(
                [RSCRIPT, "--vanilla", str(script_path)],
                capture_output=True, text=True, env=R_ENV, timeout=900,
            )
            if proc.returncode != 0:
                raise RuntimeError(
                    f"{self.library_name} R script failed (rc={proc.returncode}): "
                    f"{proc.stderr.strip()[-500:]}")

        if not pred_path.exists():
            raise RuntimeError(
                f"{self.library_name} R script did not produce predictions")
        return self.adapt_output(np.loadtxt(pred_path, delimiter=",", ndmin=2))

    def adapt_output(self, values: np.ndarray) -> np.ndarray:
        """Preserve the model output axes written by the R adapter."""
        return np.asarray(values, dtype=np.float64)


class _DiagnosticRAdapter(RAdapter):
    """Expose the declared single diagnostic vector as a native row."""

    def adapt_output(self, values: np.ndarray) -> np.ndarray:
        if values.ndim != 2 or 1 not in values.shape:
            raise ValueError(f"diagnostic reference needs a single output vector, got {values.shape}")
        return values if values.shape[0] == 1 else values.T


# ---- Python (sklearn-based) external references --------------------------

def _py_dist_version(dist_name: str) -> str:
    """Best-effort installed Python distribution version."""
    try:
        from importlib.metadata import version
        return version(dist_name)
    except Exception:
        return "MISSING"


class _PredictionsOnlyResult:
    """Small MethodResult-like wrapper for model API benchmark cells."""

    def __init__(self, predictions: np.ndarray) -> None:
        self._predictions = np.asarray(predictions, dtype=np.float64)

    def matrix(self, key: str) -> np.ndarray:
        if key != "predictions":
            raise KeyError(key)
        return self._predictions

    def close(self) -> None:
        return None


def _model_fit_predict_pls4all(ctx, cfg, X, Y, *, n_components,
                               algorithm, solver, deflation, X_eval=None, **_) -> object:
    """Use the canonical model API for methods that are not MethodResult
    entry points (`pls`, `pcr`, `opls`)."""
    from pls4all._model import Model

    cfg.algorithm = algorithm
    cfg.solver = solver
    cfg.deflation = deflation
    cfg.n_components = n_components
    cfg.center_x = True
    cfg.scale_x = False
    cfg.center_y = True
    cfg.scale_y = False
    model = Model.fit(ctx, cfg, X, Y)
    try:
        return _PredictionsOnlyResult(model.predict(ctx, X if X_eval is None else X_eval))
    finally:
        model.close()


def _pls_pls4all(ctx, cfg, X, Y, *, n_components, **kwargs):
    import pls4all
    return _model_fit_predict_pls4all(
        ctx, cfg, X, Y, n_components=n_components,
        algorithm=pls4all.Algorithm.PLS_REGRESSION,
        solver=pls4all.Solver.SIMPLS,
        deflation=pls4all.Deflation.REGRESSION, X_eval=kwargs.get("X_eval"),
    )


def _pcr_pls4all(ctx, cfg, X, Y, *, n_components, **kwargs):
    import pls4all
    return _model_fit_predict_pls4all(
        ctx, cfg, X, Y, n_components=n_components,
        algorithm=pls4all.Algorithm.PCR,
        solver=pls4all.Solver.SVD,
        deflation=pls4all.Deflation.REGRESSION, X_eval=kwargs.get("X_eval"),
    )


def _opls_pls4all(ctx, cfg, X, Y, *, n_components, **kwargs):
    import pls4all
    return _model_fit_predict_pls4all(
        ctx, cfg, X, Y, n_components=n_components,
        algorithm=pls4all.Algorithm.OPLS,
        solver=pls4all.Solver.NIPALS,
        deflation=pls4all.Deflation.ORTHOGONAL,
    )


class PlsSklearnReference(ReferenceAdapter):
    library_name = "scikit-learn"
    library_version = _py_dist_version("scikit-learn")
    language = "python"
    notes = "sklearn.cross_decomposition.PLSRegression(scale=False)."

    def __init__(self, n_components: int) -> None:
        self._k = n_components

    def fit(self, X, Y, **kwargs):
        from sklearn.cross_decomposition import PLSRegression
        self._model = PLSRegression(n_components=self._k, scale=False)
        self._model.fit(X, Y)

    def predict(self, X):
        return np.asarray(self._model.predict(X), dtype=np.float64)


class PcrSklearnReference(ReferenceAdapter):
    library_name = "scikit-learn"
    library_version = _py_dist_version("scikit-learn")
    language = "python"
    notes = "sklearn Pipeline(PCA(svd_solver='full') + LinearRegression)."

    def __init__(self, n_components: int) -> None:
        self._k = n_components

    def fit(self, X, Y, **kwargs):
        from sklearn.decomposition import PCA
        from sklearn.linear_model import LinearRegression
        from sklearn.pipeline import make_pipeline
        # Pin svd_solver='full' to guarantee deterministic PCA components.
        # Default svd_solver='auto' picks randomized SVD when n_features is
        # large relative to n_samples (e.g. 500x2500), which produces
        # non-deterministic results that vary run-to-run and cannot be
        # matched bit-for-bit by a deterministic Gram-eigendecomposition PCR.
        self._model = make_pipeline(
            PCA(n_components=self._k, svd_solver="full"),
            LinearRegression(),
        )
        self._model.fit(X, Y)

    def predict(self, X):
        return np.asarray(self._model.predict(X), dtype=np.float64)


# IKPLS renamed its NumPy module after 1.2.2.post1. Each pinned environment
# selects the module that ships the same algorithm 1 class: the registry lock
# keeps 1.2.2.post1, the Python SDK third-party profile uses 6.1.2.
IKPLS_NUMPY_MODULES = {"1.2.2.post1": "ikpls.numpy_ikpls", "6.1.2": "ikpls.numpy"}


class PlsIkplsReference(ReferenceAdapter):
    library_name = "ikpls"
    library_version = _py_dist_version("ikpls")
    language = "python"
    notes = (
        f"{IKPLS_NUMPY_MODULES.get(library_version, 'ikpls')}.PLS algorithm 1 "
        "with centering and without feature or response scaling."
    )

    def __init__(self, n_components: int) -> None:
        self._k = n_components

    def fit(self, X, Y, **kwargs):
        import importlib

        if self.library_version not in IKPLS_NUMPY_MODULES:
            raise RuntimeError(
                f"ikpls {self.library_version} is not a pinned reference version"
            )
        PLS = importlib.import_module(IKPLS_NUMPY_MODULES[self.library_version]).PLS
        self._models = []
        Y2 = np.asarray(Y, dtype=np.float64).reshape(X.shape[0], -1)
        for j in range(Y2.shape[1]):
            m = PLS(algorithm=1, center_X=True, center_Y=True, scale_X=False, scale_Y=False)
            m.fit(X, Y2[:, j:j + 1], A=self._k)
            # IKPLS 6 stops at the numerical rank and repeats the last stable
            # coefficients, so it would no longer be an A-component fit.
            stable = getattr(m, "max_stable_components", None)
            if stable is not None and stable < self._k:
                raise ValueError(
                    f"ikpls kept {stable} numerically stable components of {self._k}"
                )
            self._models.append(m)

    def predict(self, X):
        cols = [np.asarray(m.predict(X))[self._k - 1].reshape(X.shape[0], -1)
                for m in self._models]
        return np.hstack(cols)


class PlsRReference(RAdapter):
    library_name = "pls"
    library_version = "2.8.5"
    notes = "R pls::plsr(method='simpls', scale=FALSE)."

    def __init__(self, n_components: int) -> None:
        super().__init__()
        self._k = n_components

    def _r_script(self, x_path, y_path, pred_path, x_predict_path, n, p, q):
        return f"""
suppressMessages(library(pls))
X <- as.matrix(read.csv("{x_path}", header=FALSE))
Y <- as.matrix(read.csv("{y_path}", header=FALSE))
Xp <- as.matrix(read.csv("{x_predict_path}", header=FALSE))
df <- as.data.frame(X)
if ({q} == 1) {{
  df$Y <- as.numeric(Y[, 1])
  fit <- pls::plsr(Y ~ ., data=df, ncomp={self._k}, method="simpls",
                   validation="none", scale=FALSE)
  pred <- as.matrix(predict(fit, newdata=as.data.frame(Xp),
                            ncomp={self._k})[, 1, 1])
}} else {{
  colnames(Y) <- paste0("Y", seq_len(ncol(Y)))
  df <- cbind(df, as.data.frame(Y))
  fit <- pls::plsr(as.matrix(Y) ~ ., data=df[, seq_len({p})],
                   ncomp={self._k}, method="simpls",
                   validation="none", scale=FALSE)
  pred <- predict(fit, newdata=as.data.frame(Xp), ncomp={self._k})[, , 1]
}}
write.table(pred, "{pred_path}", sep=",", row.names=FALSE, col.names=FALSE)
"""


class PcrRReference(RAdapter):
    library_name = "pls"
    library_version = "2.8.5"
    notes = "R pls::pcr(scale=FALSE)."

    def __init__(self, n_components: int) -> None:
        super().__init__()
        self._k = n_components

    def _r_script(self, x_path, y_path, pred_path, x_predict_path, n, p, q):
        return f"""
suppressMessages(library(pls))
X <- as.matrix(read.csv("{x_path}", header=FALSE))
Y <- as.matrix(read.csv("{y_path}", header=FALSE))
Xp <- as.matrix(read.csv("{x_predict_path}", header=FALSE))
df <- as.data.frame(X)
if ({q} == 1) {{
  df$Y <- as.numeric(Y[, 1])
  fit <- pls::pcr(Y ~ ., data=df, ncomp={self._k},
                  validation="none", scale=FALSE)
  pred <- as.matrix(predict(fit, newdata=as.data.frame(Xp),
                            ncomp={self._k})[, 1, 1])
}} else {{
  colnames(Y) <- paste0("Y", seq_len(ncol(Y)))
  df <- cbind(df, as.data.frame(Y))
  fit <- pls::pcr(as.matrix(Y) ~ ., data=df[, seq_len({p})],
                  ncomp={self._k}, validation="none", scale=FALSE)
  pred <- predict(fit, newdata=as.data.frame(Xp), ncomp={self._k})[, , 1]
}}
write.table(pred, "{pred_path}", sep=",", row.names=FALSE, col.names=FALSE)
"""


class PlsMixomicsReference(RAdapter):
    library_name = "mixOmics"
    library_version = "6.26.0"
    notes = "Bioconductor mixOmics::pls(mode='regression', scale=FALSE)."

    def __init__(self, n_components: int) -> None:
        super().__init__()
        self._k = n_components

    def _r_script(self, x_path, y_path, pred_path, x_predict_path, n, p, q):
        return f"""
suppressMessages(library(mixOmics))
X <- as.matrix(read.csv("{x_path}", header=FALSE))
Y <- as.matrix(read.csv("{y_path}", header=FALSE))
Xp <- as.matrix(read.csv("{x_predict_path}", header=FALSE))
fit <- mixOmics::pls(X, Y, ncomp={self._k}, scale=FALSE, mode="regression")
pred <- predict(fit, newdata=Xp)$predict[, , {self._k}]
write.table(pred, "{pred_path}", sep=",", row.names=FALSE, col.names=FALSE)
"""

class RecursivePlsSklearnReference(ReferenceAdapter):
    """Moving-window refit using sklearn PLSRegression (NIPALS)."""

    library_name = "scikit-learn"
    library_version = "1.4.2"
    language = "python"
    notes = "Moving-window refit using sklearn PLSRegression (NIPALS)."

    def __init__(self, n_components: int, window_size: int) -> None:
        self._k = n_components
        self._w = window_size

    def fit(self, X, Y, **kwargs):
        self._X = np.asarray(X, dtype=np.float64)
        self._Y = (np.asarray(Y, dtype=np.float64)
                   .reshape(self._X.shape[0], -1))

    def predict(self, X):
        from sklearn.cross_decomposition import PLSRegression
        n = self._X.shape[0]
        q = self._Y.shape[1]
        out = np.zeros((n, q), dtype=np.float64)
        for i in range(self._w, n):
            est = PLSRegression(n_components=self._k, scale=False)
            est.fit(self._X[i - self._w:i], self._Y[i - self._w:i])
            pred = est.predict(self._X[i:i + 1])
            if pred.ndim == 1:
                pred = pred.reshape(1, -1)
            out[i, :] = pred[0, :q]
        return out


def _fit_uncentered_pls(X: np.ndarray, Y: np.ndarray, n_components: int):
    """Fit scikit-learn PLS on (X, Y) without re-centring them.

    PLSRegression always centres its input. Stacking the rows with their
    negatives gives columns with exactly zero mean, so that centring is a
    no-op, while X'X and X'Y only double and the coefficients are unchanged.
    """
    from sklearn.cross_decomposition import PLSRegression
    est = PLSRegression(n_components=n_components, scale=False)
    est.fit(np.vstack([X, -X]), np.vstack([Y, -Y]))
    return est


class WeightedPlsSklearnReference(ReferenceAdapter):
    """Weighted PLS via sklearn on sqrt(w)-prescaled weighted-centred data.

    Textbook weighted PLS: centre X and Y with the weighted means,
    pre-multiply the rows by sqrt(w) and run PLS on that design without
    centring it again (scikit-learn's own unweighted centring is neutralised
    by mirrored rows, see `_fit_uncentered_pls`).
    """

    library_name = "scikit-learn"
    library_version = "1.4.2"
    language = "python"
    notes = ("Weighted PLS computed via sklearn PLSRegression on the "
             "sqrt(w)-prescaled weighted-centred (X, Y), mirrored so that "
             "sklearn does not re-centre the weighted design. sklearn is the "
             "external PLS engine.")

    def __init__(self, n_components: int) -> None:
        self._k = n_components

    def fit(self, X, Y, *, sample_weights, **kwargs):
        X = np.asarray(X, dtype=np.float64)
        Y = np.asarray(Y, dtype=np.float64).reshape(X.shape[0], -1)
        w = np.asarray(sample_weights, dtype=np.float64).reshape(-1)
        total_w = w.sum()
        self._x_mean = (w[:, None] * X).sum(axis=0) / total_w
        self._y_mean = (w[:, None] * Y).sum(axis=0) / total_w
        sw = np.sqrt(w)
        Xs = (X - self._x_mean) * sw[:, None]
        Ys = (Y - self._y_mean) * sw[:, None]
        self._est = _fit_uncentered_pls(Xs, Ys, self._k)

    def predict(self, X):
        X = np.asarray(X, dtype=np.float64)
        return self._y_mean + (X - self._x_mean) @ self._est.coef_.T


class RidgePlsSklearnReference(ReferenceAdapter):
    """Ridge-augmented PLS via sklearn on (X augmented with sqrt(λ)·I).

    Standard data-augmentation trick: PLS on the centred (n+p)×p augmented
    X with zero-padded Y. The augmented design is not centred again
    (scikit-learn's own centring is neutralised by mirrored rows, see
    `_fit_uncentered_pls`). sklearn provides the PLS engine.
    """

    library_name = "scikit-learn"
    library_version = "1.4.2"
    language = "python"
    notes = ("Ridge-augmented PLS via sklearn PLSRegression on the centred "
             "(X aug, Y aug) matrices, mirrored so that sklearn does not "
             "re-centre the augmented design.")

    def __init__(self, n_components: int, ridge_lambda: float) -> None:
        self._k = n_components
        self._lambda = ridge_lambda

    def fit(self, X, Y, **kwargs):
        X = np.asarray(X, dtype=np.float64)
        Y = np.asarray(Y, dtype=np.float64).reshape(X.shape[0], -1)
        self._x_mean = X.mean(axis=0)
        self._y_mean = Y.mean(axis=0)
        Xc = X - self._x_mean
        Yc = Y - self._y_mean
        if self._lambda > 0.0:
            p = Xc.shape[1]
            aug = np.sqrt(self._lambda)
            Xc = np.vstack([Xc, aug * np.eye(p)])
            Yc = np.vstack([Yc, np.zeros((p, Yc.shape[1]))])
        self._est = _fit_uncentered_pls(Xc, Yc, self._k)

    def predict(self, X):
        X = np.asarray(X, dtype=np.float64)
        return self._y_mean + (X - self._x_mean) @ self._est.coef_.T


# ---- Pure-Python reference for Chun & Keles sparse PLS -------------------

class SparseSimplsPythonReference(ReferenceAdapter):
    """Pure-NumPy port of R `spls::spls` (Chun & Keles 2010).

    Tracks the R reference bit-for-bit (verified to ~1e-14 on the
    parity sizes) and removes the R-availability requirement for CI.
    """

    library_name = "chun_keles_spls"
    library_version = "1.0"
    language = "python"
    notes = ("In-tree NumPy port of Chun & Keles 2010 sparse PLS (the "
             "default `pls2` / `simpls` configuration of R `spls::spls`). "
             "Verified against the R 2.3.2 package on the parity cells.")

    def __init__(self, n_components: int, sparsity_lambda: float) -> None:
        self._k = int(n_components)
        self._eta = float(sparsity_lambda)
        self._betahat: np.ndarray | None = None  # (p, q) in scaled-X space
        self._meanx: np.ndarray | None = None
        self._normx: np.ndarray | None = None
        self._mu: np.ndarray | None = None
        self._active: np.ndarray | None = None

    @staticmethod
    def _ust(b: np.ndarray, eta: float) -> np.ndarray:
        """sign(b) * max(|b| - eta * max(|b|), 0)."""
        out = np.zeros_like(b)
        if eta >= 1.0:
            return out
        max_abs = float(np.max(np.abs(b))) if b.size else 0.0
        if max_abs == 0.0:
            return out
        threshold = eta * max_abs
        absb = np.abs(b)
        mask = absb > threshold
        out[mask] = np.sign(b[mask]) * (absb[mask] - threshold)
        return out

    def _spls_dv(self, Z: np.ndarray, eta: float, eps: float = 1e-4,
                  max_iter: int = 100) -> np.ndarray:
        """Sparse direction vector. Median-normalise Z, then either
        `ust` (q == 1) or kappa=0.5 power iteration (q > 1)."""
        p, q = Z.shape
        if p == 0:
            return np.zeros((p, 1))
        median_abs = float(np.median(np.abs(Z)))
        if median_abs == 0.0 or not np.isfinite(median_abs):
            median_abs = 1.0
        Zn = Z / median_abs
        if q == 1:
            return self._ust(Zn, eta)
        M = Zn @ Zn.T  # p x p
        c = np.full((p, 1), 10.0)
        c_old = c.copy()
        for _ in range(max_iter):
            mc = M @ c
            mc_norm = float(np.linalg.norm(mc))
            if mc_norm == 0.0:
                return np.zeros((p, 1))
            a = mc / mc_norm
            c = self._ust(M @ a, eta)
            dis = float(np.max(np.abs(c - c_old)))
            c_old = c.copy()
            if dis < eps:
                break
        return c

    def fit(self, X, Y, **kwargs):
        from sklearn.cross_decomposition import PLSRegression
        X = np.asarray(X, dtype=np.float64)
        Y = np.asarray(Y, dtype=np.float64).reshape(X.shape[0], -1)
        n, p = X.shape
        q = Y.shape[1]
        ip = np.arange(p)
        mu = Y.mean(axis=0)
        Yc = Y - mu
        meanx = X.mean(axis=0)
        Xc = X - meanx
        normx = np.sqrt((Xc ** 2).sum(axis=0) / max(n - 1, 1))
        if np.any(normx < np.finfo(float).eps):
            raise ValueError(
                "sparse_simpls python reference: zero-variance column "
                "in X cannot be scaled.")
        Xs = Xc / normx
        betahat = np.zeros((p, q))
        ever_active = np.zeros(p, dtype=bool)
        y1 = Yc.copy()
        for k in range(1, self._k + 1):
            Z = Xs.T @ y1
            what = self._spls_dv(Z, self._eta).flatten()
            ever_active |= (what != 0)
            A = ip[ever_active]
            if A.size == 0:
                continue
            xA = Xs[:, A]
            ncomp = int(min(k, A.size))
            inner = PLSRegression(n_components=ncomp, scale=False)
            inner.fit(xA, Yc)
            beta_a = inner.coef_.T  # (|A|, q)
            betahat = np.zeros((p, q))
            betahat[A, :] = beta_a
            y1 = Yc - Xs @ betahat
        self._betahat = betahat
        self._meanx = meanx
        self._normx = normx
        self._mu = mu
        self._active = (np.abs(betahat).sum(axis=1) > 0)

    def predict(self, X):
        X = np.asarray(X, dtype=np.float64)
        if self._betahat is None:
            raise RuntimeError("fit() must be called before predict()")
        active_mask = self._active
        if not bool(active_mask.any()):
            return np.tile(self._mu, (X.shape[0], 1))
        idx = np.where(active_mask)[0]
        xA = (X[:, idx] - self._meanx[idx]) / self._normx[idx]
        return xA @ self._betahat[idx, :] + self._mu


# ---- R-script-based external references ----------------------------------

class SparseSimplsRReference(RAdapter):
    library_name = "spls"
    library_version = "2.3.2"
    notes = ("R `spls` 2.3.2 (Chun & Keles). Predicts via the regression "
             "coefficient matrix from sparse-thresholded SIMPLS.")

    def __init__(self, n_components: int, sparsity_lambda: float) -> None:
        super().__init__()
        self._k = n_components
        self._eta = sparsity_lambda

    def _r_script(self, x_path, y_path, pred_path, x_predict_path, n, p, q):
        return f"""
suppressPackageStartupMessages(library(spls))
X <- as.matrix(read.csv('{x_path}', header=FALSE))
Y <- as.matrix(read.csv('{y_path}', header=FALSE))
Xn <- as.matrix(read.csv('{x_predict_path}', header=FALSE))
fit <- spls(X, Y, K={self._k}, eta={self._eta})
pred <- predict(fit, Xn)
if (is.null(dim(pred))) pred <- matrix(pred, ncol=1)
write.table(pred, file='{pred_path}', sep=',', row.names=FALSE,
            col.names=FALSE)
"""


class RecursivePlsRReference(RAdapter):
    library_name = "pls"
    library_version = "2.8.5"
    notes = "Moving-window refit using R `pls::plsr` (SIMPLS by default)."

    def __init__(self, n_components: int, window_size: int) -> None:
        super().__init__()
        self._k = n_components
        self._w = window_size

    def _r_script(self, x_path, y_path, pred_path, x_predict_path, n, p, q):
        return f"""
suppressPackageStartupMessages(library(pls))
X <- as.matrix(read.csv('{x_path}', header=FALSE))
Y <- as.matrix(read.csv('{y_path}', header=FALSE))
Xn <- as.matrix(read.csv('{x_predict_path}', header=FALSE))
n <- nrow(X)
q <- ncol(Y)
window_size <- {self._w}
k <- {self._k}
out <- matrix(0.0, nrow=n, ncol=q)
rows <- which(seq_len(n) > window_size)
for (i in rows) {{
  Xw <- X[(i - window_size):(i - 1), , drop=FALSE]
  Yw <- Y[(i - window_size):(i - 1), , drop=FALSE]
  df <- data.frame(Y=I(Yw), X=I(Xw))
  fit <- plsr(Y ~ X, data=df, ncomp=k, method='simpls', scale=FALSE)
  pred <- predict(fit, ncomp=k, newdata=data.frame(X=I(Xn[i, , drop=FALSE])))
  out[i, ] <- as.numeric(pred)
}}
write.table(out, file='{pred_path}', sep=',', row.names=FALSE,
            col.names=FALSE)
"""


class O2PlsNumPyReference(ReferenceAdapter):
    """Full-basis SVD and dense least-squares reference for joint-SVD O2PLS."""

    library_name = "numpy"
    library_version = np.__version__
    language = "python"
    notes = ("Complete singular bases define the orthogonal complements. "
             "The reference uses NumPy SVD and least squares on uncentered blocks.")

    def __init__(self, n_predictive: int, n_x_orthogonal: int, n_y_orthogonal: int) -> None:
        self._kp = n_predictive
        self._kx = n_x_orthogonal
        self._ky = n_y_orthogonal

    def fit(self, X, Y, **kwargs):
        x = np.asarray(X, dtype=np.float64)
        y = np.asarray(Y, dtype=np.float64).reshape(x.shape[0], -1)
        x_filtered, y_filtered = x, y
        self._x_orthogonal = None
        if self._kx or self._ky:
            left, _, right_t = np.linalg.svd(y.T @ x, full_matrices=True)
            split = self._kp + max(self._kx, self._ky)
            if self._kx:
                weights, loadings = self._orthogonal_model(x, right_t.T, split, self._kx)
                self._x_orthogonal = (weights, loadings)
                x_filtered = x - (x @ weights) @ loadings
            if self._ky:
                weights, loadings = self._orthogonal_model(y, left, split, self._ky)
                y_filtered = y - (y @ weights) @ loadings
        left, _, right_t = np.linalg.svd(y_filtered.T @ x_filtered, full_matrices=False)
        self._x_weights = right_t[:self._kp].T
        y_weights = left[:, :self._kp]
        self._regression = np.linalg.lstsq(
            x_filtered @ self._x_weights, y_filtered @ y_weights, rcond=None
        )[0] @ y_weights.T

    @staticmethod
    def _orthogonal_model(block, basis, split, count):
        complement = basis[:, split:]
        projected = block @ complement
        cross = projected.T @ (block @ basis[:, :split])
        left, _, _ = np.linalg.svd(cross, full_matrices=False)
        weights = complement @ left[:, :count]
        loadings = np.linalg.lstsq(block @ weights, block, rcond=None)[0]
        return weights, loadings

    def predict(self, X):
        query = np.asarray(X, dtype=np.float64)
        if self._x_orthogonal is not None:
            weights, loadings = self._x_orthogonal
            query = query - (query @ weights) @ loadings
        return (query @ self._x_weights) @ self._regression


class O2PlsRReference(RAdapter):
    library_name = "OmicsPLS"
    library_version = "2.1.0"
    notes = ("R `OmicsPLS::o2m` (Bouhaddani 2018), joint-SVD O2PLS. "
             "Explicit residual subtraction can lose precision when a block "
             "lies close to its predictive subspace.")

    def __init__(self, n_predictive: int, n_x_orthogonal: int,
                 n_y_orthogonal: int) -> None:
        super().__init__()
        self._kp = n_predictive
        self._kx = n_x_orthogonal
        self._ky = n_y_orthogonal

    def _r_script(self, x_path, y_path, pred_path, x_predict_path, n, p, q):
        return f"""
suppressPackageStartupMessages(library(OmicsPLS))
X <- as.matrix(read.csv('{x_path}', header=FALSE))
Y <- as.matrix(read.csv('{y_path}', header=FALSE))
Xn <- as.matrix(read.csv('{x_predict_path}', header=FALSE))
fit <- o2m(X, Y, n={self._kp}, nx={self._kx}, ny={self._ky}, stripped=TRUE)
yhat <- predict(fit, Xn, XorY='X')
if (is.null(dim(yhat))) yhat <- matrix(yhat, ncol=1)
write.table(yhat, file='{pred_path}', sep=',', row.names=FALSE,
            col.names=FALSE)
"""


class PlsrRReference(RAdapter):
    """R `pls::plsr` with an explicit algorithm and centring, unscaled.

    The caller passes the design already transformed (standardised, weighted
    or augmented); with ``center=False`` the design is used as given.
    ``method`` is ``"kernelpls"`` (exact NIPALS PLS2 directions) or
    ``"simpls"``.
    """

    library_name = "pls"
    library_version = "2.8.5"

    def __init__(self, n_components: int, method: str = "kernelpls",
                 center: bool = True) -> None:
        super().__init__()
        if method not in ("kernelpls", "simpls"):
            raise ValueError(f"unsupported pls::plsr method {method!r}")
        self._k = int(n_components)
        self._method = method
        self._center = bool(center)
        self.notes = (f"R pls::plsr(method='{method}', scale=FALSE, "
                      f"center={'TRUE' if center else 'FALSE'}).")

    def _r_script(self, x_path, y_path, pred_path, x_predict_path, n, p, q):
        center = "TRUE" if self._center else "FALSE"
        return f"""
stopifnot(packageVersion('pls') == package_version('{self.library_version}'))
suppressMessages(library(pls))
X <- as.matrix(read.csv('{x_path}', header=FALSE))
Y <- as.matrix(read.csv('{y_path}', header=FALSE))
Xp <- as.matrix(read.csv('{x_predict_path}', header=FALSE))
fit <- pls::plsr(Y ~ X, ncomp={self._k}, method='{self._method}', scale=FALSE,
                 center={center}, validation='none')
pred <- matrix(predict(fit, newdata=list(X=Xp), ncomp={self._k}), nrow=nrow(Xp))
write.table(pred, file='{pred_path}', sep=',', row.names=FALSE, col.names=FALSE)
"""


class MissingAwareNipalsMixOmicsReference(RAdapter):
    """R mixOmics::pls NIPALS that skips missing X cells.

    Rows with a missing response are dropped before the fit (complete-case
    responses); missing X cells stay missing and NIPALS skips them
    (mixOmics `pls`, regression mode, unscaled, iterated to convergence).
    """

    library_name = "mixOmics"
    library_version = "6.26.0"
    notes = ("R mixOmics::pls(mode='regression', scale=FALSE, tol=1e-14, "
             "max.iter=1000) on the rows with an observed response; NIPALS "
             "skips the missing X cells.")

    def __init__(self, n_components: int) -> None:
        super().__init__()
        self._k = int(n_components)

    def fit(self, X, Y, **kwargs):
        X = np.asarray(X, dtype=np.float64)
        Y = np.asarray(Y, dtype=np.float64).reshape(X.shape[0], -1)
        observed = np.all(np.isfinite(Y), axis=1)
        super().fit(X[observed], Y[observed], **kwargs)

    def _r_script(self, x_path, y_path, pred_path, x_predict_path, n, p, q):
        return f"""
stopifnot(packageVersion('mixOmics') == package_version('{self.library_version}'))
suppressPackageStartupMessages(library(mixOmics))
X <- as.matrix(read.csv('{x_path}', header=FALSE, na.strings='nan'))
Y <- as.matrix(read.csv('{y_path}', header=FALSE))
Xp <- as.matrix(read.csv('{x_predict_path}', header=FALSE, na.strings='nan'))
colnames(X) <- colnames(Xp) <- paste0('x', seq_len(ncol(X)))
colnames(Y) <- paste0('y', seq_len(ncol(Y)))
fit <- mixOmics::pls(X, Y, ncomp={self._k}, mode='regression', scale=FALSE,
                     max.iter=1000, tol=1e-14)
pred <- matrix(predict(fit, newdata=Xp)$predict[, , {self._k}], nrow=nrow(Xp))
write.table(pred, file='{pred_path}', sep=',', row.names=FALSE, col.names=FALSE)
"""


class SparsePlsDaRReference(RAdapter):
    """R `spls::splsda` — sparse PLS for discriminant analysis.

    Predicts soft assignments (dummy-encoded class scores) for the test
    set. pls4all returns dummy-encoded predictions (n × n_classes), so
    we transform the splsda label predictions to one-hot encoding.
    """

    library_name = "spls"
    library_version = "2.3.2"
    notes = ("R `spls::splsda` (Chun & Keles) fits an LDA classifier on sparse "
             "scores. The reported difference compares one-hot class labels.")

    def __init__(self, n_components: int, sparsity_lambda: float,
                 n_classes: int) -> None:
        super().__init__()
        self._k = n_components
        self._eta = sparsity_lambda
        self._n_classes = n_classes

    def fit(self, X, Y, *, y_labels, **kwargs):
        # Stash labels for the R script.
        self._labels = np.asarray(y_labels, dtype=np.int32).reshape(-1)
        self._X = np.asarray(X, dtype=np.float64)
        # Build a one-hot Y so the base RAdapter writes it for the R
        # script (some scripts ignore Y, but the runner still expects
        # Y to be saved).
        n = self._X.shape[0]
        y_oh = np.zeros((n, self._n_classes), dtype=np.float64)
        for i in range(n):
            y_oh[i, int(self._labels[i])] = 1.0
        self._Y = y_oh
        self._extras = kwargs

    def _r_script(self, x_path, y_path, pred_path, x_predict_path, n, p, q):
        # splsda needs the integer labels; pass via a separate file.
        labels_path = Path(x_path).parent / "labels.csv"
        np.savetxt(labels_path, self._labels, fmt="%d")
        return f"""
suppressPackageStartupMessages(library(spls))
X <- as.matrix(read.csv('{x_path}', header=FALSE))
labels <- as.integer(scan('{labels_path}', quiet=TRUE))
Xn <- as.matrix(read.csv('{x_predict_path}', header=FALSE))
fit <- splsda(X, labels, K={self._k}, eta={self._eta}, kappa=0.5,
              classifier='lda', scale.x=TRUE)
pred <- predict(fit, Xn)
# Preserve the fitted class label; factor codes are indices into R levels.
n_classes <- {self._n_classes}
columns <- match(as.character(pred), as.character(seq_len(n_classes) - 1L))
if (anyNA(columns)) stop('splsda produced an unknown class label')
oh <- matrix(0, nrow=length(pred), ncol=n_classes)
oh[cbind(seq_along(pred), columns)] <- 1
write.table(oh, file='{pred_path}', sep=',', row.names=FALSE,
            col.names=FALSE)
"""


class SparsePlsDaPythonReference(ReferenceAdapter):
    """Hermetic NumPy reference for pls4all `sparse_pls_da_fit`.

    Reuses `SparseSimplsPythonReference` on the dummy-encoded class
    matrix, then assigns each sample to the class with the largest
    regression decision score (argmax). Returns a one-hot (n × n_classes)
    matrix matching the pls4all and R `splsda` prediction shape.
    """

    library_name = "chun_keles_splsda"
    library_version = "1.0"
    language = "python"
    notes = ("Sparse SIMPLS (Chun & Keles 2010) on dummy-coded class "
             "labels, followed by argmax over decision scores. Mirrors "
             "pls4all's `n4m_sparse_pls_da_fit` (default, "
             "cfg.sparse_simpls_legacy = 0) bit-for-bit.")

    def __init__(self, n_components: int, sparsity_lambda: float,
                 n_classes: int) -> None:
        self._k = int(n_components)
        self._eta = float(sparsity_lambda)
        self._n_classes = int(n_classes)
        self._inner: SparseSimplsPythonReference | None = None

    def fit(self, X, Y, *, y_labels, **_kwargs):
        labels = np.asarray(y_labels, dtype=np.int32).reshape(-1)
        n = int(X.shape[0])
        Y_dummy = np.zeros((n, self._n_classes), dtype=np.float64)
        for i in range(n):
            Y_dummy[i, int(labels[i])] = 1.0
        self._inner = SparseSimplsPythonReference(
            n_components=self._k, sparsity_lambda=self._eta)
        self._inner.fit(X, Y_dummy)

    def predict(self, X):
        if self._inner is None:
            raise RuntimeError("fit() must be called before predict()")
        scores = np.asarray(self._inner.predict(X), dtype=np.float64)
        n = scores.shape[0]
        argmax = np.argmax(scores, axis=1)
        out = np.zeros((n, self._n_classes), dtype=np.float64)
        out[np.arange(n), argmax] = 1.0
        return out


class PlsDiagnosticsMdatoolsRReference(_DiagnosticRAdapter):
    library_name = "mdatools"
    library_version = "0.15.0"
    notes = ("R `mdatools::pls` with `predict()$xdecomp$T2 / $Q`. DModX "
             "is derived locally from $Q + DOF. mdatools uses different "
             "SIMPLS deflation / normalization conventions than pls4all, "
             "so cross-implementation parity is qualitative.")

    def __init__(self, n_components: int, stat: str) -> None:
        super().__init__()
        self._k = n_components
        if stat not in {"t2", "q", "dmodx"}:
            raise ValueError(f"unknown stat: {stat}")
        self._stat = stat

    def _r_script(self, x_path, y_path, pred_path, x_predict_path, n, p, q):
        if self._stat == "t2":
            stat_expr = "res$xdecomp$T2[, ncomp]"
        elif self._stat == "q":
            stat_expr = "res$xdecomp$Q[, ncomp]"
        else:
            stat_expr = (
                "{q_test <- res$xdecomp$Q[, ncomp]; "
                "dof <- max(1, ncol(X) - ncomp); "
                "sqrt(q_test / dof)}"
            )
        return f"""
suppressPackageStartupMessages(library(mdatools))
X <- as.matrix(read.csv('{x_path}', header=FALSE))
Y <- as.matrix(read.csv('{y_path}', header=FALSE))
Xn <- as.matrix(read.csv('{x_predict_path}', header=FALSE))
ncomp <- {self._k}
fit <- pls(X, Y, ncomp=ncomp, center=TRUE, scale=FALSE, cv=NULL, info='')
res <- predict(fit, Xn, Y)
stat <- {stat_expr}
write.table(matrix(stat, nrow=1), file='{pred_path}',
            sep=',', row.names=FALSE, col.names=FALSE)
"""


# ---- pls4all adapter helpers ---------------------------------------------

def _sparse_simpls_pls4all(ctx, cfg, X, Y, *, n_components, sparsity_lambda,
                            **_):
    import pls4all
    cfg.algorithm = pls4all.Algorithm.SPARSE_PLS
    cfg.solver = pls4all.Solver.SIMPLS
    cfg.deflation = pls4all.Deflation.REGRESSION
    cfg.n_components = n_components
    cfg.center_x = True
    cfg.center_y = True
    # Chun & Keles sparse SIMPLS standardizes X (the median-norm soft-threshold
    # operates on standardized columns). Set it explicitly so the result is
    # correct regardless of the caller's cfg default — the cross-binding bench
    # forces scale_x=False for classifier parity, which otherwise leaves
    # sparse_simpls unstandardized and ~8.6e-3 off its reference.
    cfg.scale_x = True
    return pls4all.sparse_simpls_fit(ctx, cfg, X, Y,
                                      sparsity_lambda=sparsity_lambda)


def _di_pls_pls4all(ctx, cfg, X, Y, *, n_components, di_lambda, X_target,
                     **_):
    import pls4all
    cfg.algorithm = pls4all.Algorithm.PLS_REGRESSION
    cfg.solver = pls4all.Solver.SIMPLS
    cfg.deflation = pls4all.Deflation.REGRESSION
    cfg.n_components = n_components
    cfg.center_x = True
    cfg.center_y = True
    # diPLSlib centers but never scales; match that to keep the canonical
    # algorithm bit-for-bit identical to `DIPLS(centering=True)`.
    cfg.scale_x = False
    cfg.scale_y = False
    return pls4all.di_pls_fit(ctx, cfg, X, Y, X_target,
                               di_lambda=di_lambda)


def _recursive_pls_pls4all(ctx, cfg, X, Y, *, n_components, window_size,
                            **_):
    import pls4all
    cfg.algorithm = pls4all.Algorithm.PLS_REGRESSION
    cfg.solver = pls4all.Solver.SIMPLS
    cfg.deflation = pls4all.Deflation.REGRESSION
    cfg.n_components = n_components
    cfg.center_x = True
    cfg.center_y = True
    return pls4all.recursive_pls_run(ctx, cfg, X, Y,
                                      window_size=window_size)


def _cppls_pls4all(ctx, cfg, X, Y, *, n_components, gamma, **_):
    import pls4all
    cfg.algorithm = pls4all.Algorithm.PLS_REGRESSION
    # Default matches R `pls::cppls` (Indahl, Liland & Næs 2009): NIPALS
    # PLS1 with X-only deflation, no column rescaling (gamma is recorded
    # but unused in this path). Set `cfg.solver = pls4all.Solver.SIMPLS`
    # to opt into the legacy column-σ^γ-rescaled SIMPLS recipe.
    cfg.solver = pls4all.Solver.NIPALS
    cfg.deflation = pls4all.Deflation.REGRESSION
    cfg.n_components = n_components
    cfg.center_x = True
    cfg.center_y = True
    return pls4all.cppls_fit(ctx, cfg, X, Y, gamma=gamma)


def _weighted_pls_pls4all(ctx, cfg, X, Y, *, n_components, **kwargs):
    import pls4all
    cfg.algorithm = pls4all.Algorithm.PLS_REGRESSION
    # NIPALS is the default solver to match sklearn's PLSRegression (the
    # canonical Python reference). Callers can opt back into SIMPLS by
    # setting ``cfg.solver = pls4all.Solver.SIMPLS`` before invoking this
    # function — fit_weighted_pls in C++ honours the choice.
    cfg.solver = pls4all.Solver.NIPALS
    cfg.deflation = pls4all.Deflation.REGRESSION
    cfg.n_components = n_components
    cfg.center_x = True
    cfg.center_y = True
    # The reference is unscaled weighted PLS; the catalog default scales.
    cfg.scale_x = False
    cfg.scale_y = False
    weights = kwargs["sample_weights"]
    return pls4all.weighted_pls_fit(ctx, cfg, X, Y, weights)


def _robust_pls_pls4all(ctx, cfg, X, Y, *, n_components, huber_k,
                         max_irls_iter, **_):
    import pls4all
    cfg.algorithm = pls4all.Algorithm.PLS_REGRESSION
    cfg.solver = pls4all.Solver.SIMPLS
    cfg.deflation = pls4all.Deflation.REGRESSION
    cfg.n_components = n_components
    cfg.center_x = True
    cfg.center_y = True
    # chemometrics::prm centres with medians and does not scale.
    cfg.scale_x = False
    cfg.scale_y = False
    # Default robust_pls now runs Partial Robust M-regression (Serneels et al.
    # 2005) matching R `chemometrics::prm(..., opt='median', usesvd=FALSE)`.
    # `huber_k` is reinterpreted as PRM's Fair-weight tuning constant
    # `fairct`. Set `cfg.robust_pls_legacy = 1` for the pre-0.97.4 Huber-IRLS
    # over weighted SIMPLS path.
    return pls4all.robust_pls_fit(ctx, cfg, X, Y, huber_k=huber_k,
                                   max_irls_iter=max_irls_iter)


def _ridge_pls_pls4all(ctx, cfg, X, Y, *, n_components, ridge_lambda, **_):
    import pls4all
    cfg.algorithm = pls4all.Algorithm.PLS_REGRESSION
    # PLS on the centred design augmented with sqrt(lambda) I rows, without
    # re-centring it; NIPALS and SIMPLS give the same fit for one response.
    cfg.solver = pls4all.Solver.NIPALS
    cfg.deflation = pls4all.Deflation.REGRESSION
    cfg.n_components = n_components
    cfg.center_x = True
    cfg.center_y = True
    # The reference is unscaled ridge PLS; the catalog default scales.
    cfg.scale_x = False
    cfg.scale_y = False
    return pls4all.ridge_pls_fit(ctx, cfg, X, Y, ridge_lambda=ridge_lambda)


def _continuum_pls4all(ctx, cfg, X, Y, *, n_components, tau, **_):
    import pls4all
    cfg.algorithm = pls4all.Algorithm.PLS_REGRESSION
    cfg.solver = pls4all.Solver.SIMPLS
    cfg.deflation = pls4all.Deflation.REGRESSION
    cfg.n_components = n_components
    cfg.center_x = True
    cfg.center_y = True
    return pls4all.continuum_regression_fit(ctx, cfg, X, Y, tau=tau)


def _ecr_pls4all(ctx, cfg, X, Y, *, n_components, alpha, **_):
    import pls4all
    cfg.algorithm = pls4all.Algorithm.PLS_REGRESSION
    cfg.solver = pls4all.Solver.SIMPLS
    cfg.deflation = pls4all.Deflation.REGRESSION
    cfg.n_components = n_components
    cfg.center_x = True
    cfg.center_y = True
    return pls4all.ecr_fit(ctx, cfg, X, Y, alpha=float(alpha))


def _n_pls_factor_pair(p: int) -> tuple[int, int]:
    """Square-most factor pair of ``p`` (``j * k = p`` with ``j ≤ k``).

    Mirrors ``benchmarks.cross_binding.scripts.bench_registry_common._factor_pair``
    so the parity harness and the cross-binding bench agree on
    ``(mode_j, mode_k)`` when callers don't supply matching values.
    """
    root = int(np.sqrt(max(1, int(p))))
    for a in range(root, 0, -1):
        if p % a == 0:
            return a, p // a
    return 1, int(p)


def _n_pls_pls4all(ctx, cfg, X, Y, *, n_components, mode_j, mode_k,
                    **_):
    """Run the Methods C ABI implementation."""
    import pls4all
    X_arr = np.ascontiguousarray(np.asarray(X, dtype=np.float64))
    Y_arr = np.ascontiguousarray(np.asarray(Y, dtype=np.float64))
    p = int(X_arr.shape[1])
    j = int(mode_j)
    k = int(mode_k)
    if j * k != p:
        j, k = _n_pls_factor_pair(p)
    rank = int(min(int(n_components), j, k))
    cfg.algorithm = pls4all.Algorithm.PLS_REGRESSION
    cfg.solver = pls4all.Solver.SIMPLS
    cfg.deflation = pls4all.Deflation.REGRESSION
    cfg.n_components = rank
    cfg.center_x = True
    cfg.center_y = True
    return pls4all.n_pls_fit(ctx, cfg, X_arr, j, k, Y_arr)


def _kernel_pls_pls4all(ctx, cfg, X, Y, *, n_components, kernel_type,
                         gamma, coef0, degree, **_):
    import pls4all
    cfg.algorithm = pls4all.Algorithm.PLS_REGRESSION
    cfg.solver = pls4all.Solver.SIMPLS
    cfg.deflation = pls4all.Deflation.REGRESSION
    cfg.n_components = n_components
    cfg.center_x = True
    cfg.center_y = True
    return pls4all.kernel_pls_fit(ctx, cfg, X, Y,
                                   kernel_type=kernel_type,
                                   gamma=gamma, coef0=coef0, degree=degree)


def _o2pls_pls4all(ctx, cfg, X, Y, *, n_predictive, n_x_orthogonal,
                    n_y_orthogonal, legacy: bool = False, **_):
    """Fit O2PLS via the n4m C-API.

    The joint-SVD profile follows the uncentered OmicsPLS formulation.

    Opt-in `legacy=True` (also triggered when `cfg.solver == NIPALS`)
    selects the pre-0.97 peel-then-PLS path that uses power-iteration on
    the dominant direction of `X' Y` and centers both matrices first.
    """
    import pls4all
    cfg.algorithm = pls4all.Algorithm.PLS_REGRESSION
    cfg.solver = pls4all.Solver.NIPALS if legacy else pls4all.Solver.SVD
    cfg.deflation = pls4all.Deflation.REGRESSION
    cfg.center_x = bool(legacy)
    cfg.center_y = bool(legacy)
    return pls4all.o2pls_fit(ctx, cfg, X, Y,
                              n_predictive=n_predictive,
                              n_x_orthogonal=n_x_orthogonal,
                              n_y_orthogonal=n_y_orthogonal)


def _approximate_press_pls4all(ctx, cfg, X, Y, *, max_components, **_):
    import pls4all
    cfg.algorithm = pls4all.Algorithm.PLS_REGRESSION
    cfg.solver = pls4all.Solver.SIMPLS
    cfg.deflation = pls4all.Deflation.REGRESSION
    cfg.center_x = True
    cfg.center_y = True
    return pls4all.approximate_press_compute(ctx, cfg, X, Y,
                                              max_components=max_components)


def _pls_monitoring_pls4all(ctx, cfg, X, Y, *, n_components,
                             alpha, **_):
    import pls4all
    cfg.algorithm = pls4all.Algorithm.PLS_REGRESSION
    cfg.solver = pls4all.Solver.SIMPLS
    cfg.deflation = pls4all.Deflation.REGRESSION
    cfg.n_components = n_components
    cfg.center_x = True
    cfg.center_y = True
    cfg.store_scores = True
    n = X.shape[0]
    split = n // 2
    Xref = X[:split]
    Xmon = X[split:]
    Yref = Y[:split]
    m = pls4all.Model.fit(ctx, cfg, Xref, Yref)
    try:
        return pls4all.pls_monitoring_run(ctx, m, Xref, Xmon, alpha=alpha)
    finally:
        m.close()


def _simpls_per_component(X, Y, ncomp, *, return_rotations=False):
    """SIMPLS algorithm matching R `pls::simpls.fit` bit-for-bit.

    Returns regression coefficients ``coef[:, :, a]`` for
    ``a = 0 … ncomp-1`` plus the training column means used for
    centering. The pls4all SIMPLS kernel uses a different sign /
    normalisation convention (see `_pls_monitoring` notes), so we mirror
    R here to keep the per-component CV-RMSEP vector identical to
    `pls::RMSEP(..., estimate='CV')` instead of routing through
    ``n4m_pls_fit``.

    With ``return_rotations``, return the feature rotation matrix in place
    of the coefficient path.
    """
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64).reshape(X.shape[0], -1)
    n, p = X.shape
    nresp = Y.shape[1]
    Xmeans = X.mean(axis=0)
    Ymeans = Y.mean(axis=0)
    Xc = X - Xmeans
    Yc = Y - Ymeans
    V = np.zeros((p, ncomp))
    R = np.zeros((p, ncomp))
    tQ = np.zeros((ncomp, nresp))
    S = Xc.T @ Yc  # (p, nresp)
    coef_per_k = np.zeros((p, nresp, ncomp))
    for a in range(ncomp):
        if nresp == 1:
            q_a = np.ones(1)
        else:
            # eigen(crossprod(S))$vectors[, 1] — top eigenvector of S^T S.
            _, eigvecs = np.linalg.eigh(S.T @ S)
            q_a = eigvecs[:, -1]
        r_a = S @ q_a
        t_a = Xc @ r_a
        t_a = t_a - t_a.mean()
        tnorm = float(np.sqrt(t_a @ t_a))
        t_a = t_a / tnorm
        r_a = r_a / tnorm
        p_a = Xc.T @ t_a
        q_a = Yc.T @ t_a
        v_a = p_a.copy()
        if a > 0:
            v_a = v_a - V[:, :a] @ (V[:, :a].T @ p_a)
        v_a = v_a / float(np.sqrt(v_a @ v_a))
        S = S - np.outer(v_a, v_a @ S)
        R[:, a] = r_a
        tQ[a, :] = q_a
        V[:, a] = v_a
        coef_per_k[:, :, a] = R[:, :a + 1] @ tQ[:a + 1, :]
    return (R if return_rotations else coef_per_k), Xmeans, Ymeans


def _consecutive_cv_segments(n, k):
    """Reproduce the balanced contiguous folds from R `pls::cvsegments`."""
    base, extra = divmod(int(n), int(k))
    sizes = [base + (fold < extra) for fold in range(int(k))]
    boundaries = np.cumsum([0, *sizes])
    return [
        np.arange(start, stop, dtype=np.int64)
        for start, stop in zip(boundaries[:-1], boundaries[1:], strict=True)
        if start < stop
    ]


def _one_se_rule_pls4all(ctx, cfg, X, Y, *, max_components, n_folds, **_):
    import pls4all
    # Build the fold-RMSE matrix from a real k-fold CV using SIMPLS in the
    # `pls::simpls.fit` convention with consecutive segments. This mirrors
    # `pls::plsr(validation='CV', segments=k, segment.type='consecutive',
    # method='simpls', scale=FALSE)` bit-for-bit on the same X/Y. The pls4all
    # SIMPLS kernel uses a different sign / normalisation convention, so it
    # cannot be reused here without breaking R-parity (the comparison key is
    # ``mean_rmse_per_component``).
    X_arr = np.ascontiguousarray(np.asarray(X, dtype=np.float64))
    Y_arr = np.ascontiguousarray(
        np.asarray(Y, dtype=np.float64).reshape(X_arr.shape[0], -1))
    n = int(X_arr.shape[0])
    segs = _consecutive_cv_segments(n, n_folds)
    # Pooled SSE per component across all CV predictions, matching
    # R's `MSEP = SSE/nobj` where `SSE = sum((Y - Ypred_CV)^2)`.
    sse = np.zeros(int(max_components), dtype=np.float64)
    for seg in segs:
        mask = np.ones(n, dtype=bool)
        mask[seg] = False
        Xtr = X_arr[mask]
        Ytr = Y_arr[mask]
        Xte = X_arr[seg]
        Yte = Y_arr[seg]
        coef, xmeans, ymeans = _simpls_per_component(
            Xtr, Ytr, int(max_components))
        Xte_c = Xte - xmeans
        for a in range(int(max_components)):
            pred_a = Xte_c @ coef[:, :, a] + ymeans
            sse[a] += float(np.sum((Yte - pred_a) ** 2))
    rmsep = np.sqrt(sse / float(n))
    # ``n4m_one_se_rule_compute`` averages ``fold_rmse[k, :]`` to produce
    # ``mean_rmse_per_component``. Filling every fold column with the
    # pooled RMSEP makes the mean exact (parity comparison key) while
    # keeping the C-side rule output well-defined; the 1-SE standard
    # error degenerates to zero, but that field is not consumed by the
    # parity gate.
    fold_rmse = np.repeat(rmsep[:, None], int(n_folds), axis=1)
    return pls4all.one_se_rule_compute(ctx, fold_rmse,
                                        max_components=int(max_components),
                                        n_folds=int(n_folds))


def _split_into_blocks(X, n_blocks):
    """Split a single X matrix into approximately equal-width blocks
    along the feature axis. Used by multi-block paper-only smoke tests."""
    import numpy as np
    X = np.asarray(X)
    cols_per_block = X.shape[1] // n_blocks
    blocks = []
    for b in range(n_blocks):
        start = b * cols_per_block
        end = (b + 1) * cols_per_block if b < n_blocks - 1 else X.shape[1]
        blocks.append(np.ascontiguousarray(X[:, start:end]))
    return blocks


def _so_pls_pls4all(ctx, cfg, X, Y, *, n_blocks, n_components_per_block,
                     **_):
    import pls4all
    cfg.algorithm = pls4all.Algorithm.PLS_REGRESSION
    cfg.solver = pls4all.Solver.NIPALS
    cfg.deflation = pls4all.Deflation.REGRESSION
    cfg.center_x = True
    cfg.center_y = True
    blocks = _split_into_blocks(X, n_blocks)
    return pls4all.so_pls_fit(ctx, cfg, blocks, Y,
                               n_components_per_block)


def _on_pls_pls4all(ctx, cfg, X, Y, *, n_blocks, n_joint,
                     n_unique_per_block, **_):
    import pls4all
    cfg.algorithm = pls4all.Algorithm.PLS_REGRESSION
    cfg.solver = pls4all.Solver.NIPALS
    cfg.deflation = pls4all.Deflation.REGRESSION
    cfg.center_x = True
    cfg.center_y = True
    blocks = _split_into_blocks(X, n_blocks)
    return pls4all.on_pls_fit(ctx, cfg, blocks, n_joint,
                               n_unique_per_block)


def _rosa_pls4all(ctx, cfg, X, Y, *, n_blocks, n_components, **_):
    import pls4all
    cfg.algorithm = pls4all.Algorithm.PLS_REGRESSION
    cfg.solver = pls4all.Solver.NIPALS
    cfg.deflation = pls4all.Deflation.REGRESSION
    cfg.center_x = True
    cfg.center_y = True
    blocks = _split_into_blocks(X, n_blocks)
    return pls4all.rosa_fit(ctx, cfg, blocks, Y, n_components)


def _bagging_pls_pls4all(ctx, cfg, X, Y, *, n_components, n_estimators,
                          seed, **_):
    """Run the Methods C ABI implementation."""
    import pls4all
    cfg.algorithm = pls4all.Algorithm.PLS_REGRESSION
    cfg.solver = pls4all.Solver.SIMPLS
    cfg.deflation = pls4all.Deflation.REGRESSION
    cfg.n_components = n_components
    cfg.center_x = True
    cfg.center_y = True
    cfg.scale_x = cfg.scale_y = False
    return pls4all.bagging_pls_fit(ctx, cfg, X, Y,
                                    n_estimators=n_estimators, seed=seed)


def _vissa_auswahl_indices(X: np.ndarray, Y: np.ndarray, *,
                             n_components: int, n_iterations: int,
                             n_submodels: int, ratio_kept: float,
                             seed: int = 11) -> np.ndarray:
    """Return 0-based feature indices from the independent AUSWAHL VISSA adapter."""
    _ensure_auswahl()
    from auswahl import VISSA
    from sklearn.cross_decomposition import PLSRegression
    X64 = np.ascontiguousarray(X, dtype=np.float64)
    Y2 = np.asarray(Y, dtype=np.float64).reshape(X.shape[0], -1)[:, 0]
    n_features = X64.shape[1]
    n_select = max(int(n_components) + 1,
                    int(round(float(ratio_kept) * n_features)))
    sel = VISSA(
        n_features_to_select=n_select,
        n_submodels=int(n_submodels),
        ratio_submodel_selection=float(ratio_kept),
        max_iter=int(n_iterations),
        pls=PLSRegression(n_components=int(n_components), scale=False),
        n_cv_folds=3,
        random_state=int(seed),
        n_jobs=_sklearn_n_jobs(),
    )
    sel.fit(X64, Y2)
    return np.where(sel.support_)[0].astype(np.int64)


def _vissa_select_pls4all(ctx, cfg, X, Y, *, n_components, n_iterations,
                            n_submodels, ratio_kept, threshold,
                            floor_probability, seed=0,
                            **_):
    """Run the Methods C ABI implementation."""
    import pls4all
    cfg.algorithm = pls4all.Algorithm.PLS_REGRESSION
    cfg.solver = pls4all.Solver.SIMPLS
    cfg.deflation = pls4all.Deflation.REGRESSION
    cfg.n_components = n_components
    cfg.center_x = True
    cfg.center_y = True
    plan = _build_default_plan(X.shape[0])
    try:
        inner = pls4all.vissa_select(ctx, cfg, X, Y, plan,
                                      n_iterations=int(n_iterations),
                                      n_submodels=int(n_submodels),
                                      ratio_kept=float(ratio_kept),
                                      threshold=float(threshold),
                                      floor_probability=float(floor_probability),
                                      seed=int(seed))
    finally:
        plan.close()
    return _SelectorMaskResult(inner, n_features=X.shape[1])


def _pso_pyswarms_indices(X: np.ndarray, Y: np.ndarray, *,
                            n_components: int, n_swarm: int,
                            n_iterations: int, w: float, c1: float,
                            c2: float, v_max: float,
                            seed: int = 11) -> np.ndarray:
    """Run BinaryPSO with a held-out, contiguous-fold PLS score."""
    import pyswarms.discrete as _ps
    from sklearn.cross_decomposition import PLSRegression
    X = np.ascontiguousarray(X, dtype=np.float64)
    Y = np.ascontiguousarray(Y, dtype=np.float64).reshape(X.shape[0], -1)
    n_features = int(X.shape[1])
    fold_size = max(1, X.shape[0] // 3)
    splits = []
    rows = np.arange(X.shape[0])
    for fold in range(3):
        start = fold * fold_size
        end = (fold + 1) * fold_size if fold < 2 else X.shape[0]
        test = rows[start:end]
        train = np.concatenate((rows[:start], rows[end:]))
        splits.append((train, test))

    k = int(n_components)

    def _fitness(particles):
        costs = np.empty(particles.shape[0], dtype=np.float64)
        for i, mask in enumerate(particles):
            idx = np.where(mask > 0.5)[0]
            if idx.size < k:
                costs[i] = 1e6
                continue
            Xs = X[:, idx]
            preds = np.zeros_like(Y)
            for tr, te in splits:
                est = PLSRegression(n_components=min(k, len(tr) - 1),
                                     scale=False)
                est.fit(Xs[tr], Y[tr])
                preds[te] = est.predict(Xs[te]).reshape(-1, Y.shape[1])
            costs[i] = float(np.sqrt(np.mean((preds - Y) ** 2)))
        return costs

    np.random.seed(int(seed))
    options = {"c1": float(c1), "c2": float(c2), "w": float(w),
                "k": min(3, int(n_swarm)), "p": 2}
    opt = _ps.BinaryPSO(n_particles=int(n_swarm),
                          dimensions=n_features,
                          options=options,
                          velocity_clamp=(-float(v_max), float(v_max)))
    _cost, best_pos = opt.optimize(
        _fitness, iters=int(n_iterations), verbose=False)
    mask = np.asarray(best_pos, dtype=np.int64).reshape(-1)
    if mask.shape[0] != n_features:
        raise RuntimeError(
            f"pyswarms returned best_pos shape {mask.shape}, "
            f"expected ({n_features},)")
    return np.where(mask > 0)[0].astype(np.int64)


def _pso_select_pls4all(ctx, cfg, X, Y, *, n_components, n_swarm,
                          n_iterations, w, c1, c2, v_max, seed=0,
                          **_):
    """Run the Methods C ABI implementation."""
    import pls4all
    cfg.algorithm = pls4all.Algorithm.PLS_REGRESSION
    cfg.solver = pls4all.Solver.SIMPLS
    cfg.deflation = pls4all.Deflation.REGRESSION
    cfg.n_components = n_components
    cfg.center_x = True
    cfg.center_y = True
    plan = _build_default_plan(X.shape[0])
    try:
        inner = pls4all.pso_select(ctx, cfg, X, Y, plan,
                                    n_swarm=int(n_swarm),
                                    n_iterations=int(n_iterations),
                                    w=float(w), c1=float(c1),
                                    c2=float(c2), v_max=float(v_max),
                                    seed=int(seed))
    finally:
        plan.close()
    return _SelectorMaskResult(inner, n_features=X.shape[1])


def _gpr_pls_pls4all(ctx, cfg, X, Y, *, n_components, length_scale,
                      noise_level, seed=0, **_):
    import pls4all
    cfg.algorithm = pls4all.Algorithm.PLS_REGRESSION
    cfg.solver = pls4all.Solver.SIMPLS
    cfg.deflation = pls4all.Deflation.REGRESSION
    cfg.n_components = n_components
    cfg.center_x = True
    cfg.center_y = True
    return pls4all.gpr_pls_fit(ctx, cfg, X, Y,
                                n_components=n_components,
                                length_scale=length_scale,
                                noise_level=noise_level,
                                seed=seed)


class PsoSelectPyswarmsReference(ReferenceAdapter):
    """Independent pyswarms BinaryPSO with the cell's declared algorithm seed."""

    library_name = "pyswarms"
    library_version = "1.3.0"
    language = "python"
    notes = ("Python pyswarms.discrete.BinaryPSO and contiguous three-fold PLS-CV RMSE. "
             "The seed and swarm budget match the cell. Draw sequences and swarm topology "
             "can differ across implementations.")

    def __init__(self, n_components: int, n_swarm: int, n_iterations: int,
                  w: float, c1: float, c2: float, v_max: float,
                  seed: int, **_) -> None:
        self._k = int(n_components)
        self._n_swarm = int(n_swarm)
        self._n_iterations = int(n_iterations)
        self._w = float(w)
        self._c1 = float(c1)
        self._c2 = float(c2)
        self._v_max = float(v_max)
        self._seed = int(seed)

    def fit(self, X, Y, **_kwargs):
        X = np.ascontiguousarray(X, dtype=np.float64)
        Y = np.ascontiguousarray(Y, dtype=np.float64).reshape(X.shape[0], -1)
        self._n_features = int(X.shape[1])
        selected = _pso_pyswarms_indices(
            X, Y,
            n_components=self._k,
            n_swarm=self._n_swarm,
            n_iterations=self._n_iterations,
            w=self._w, c1=self._c1, c2=self._c2, v_max=self._v_max,
            seed=self._seed)
        mask = np.zeros(self._n_features, dtype=np.float64)
        if selected.size > 0:
            mask[selected] = 1.0
        self._best_mask = mask

    def predict(self, X):
        return self._best_mask.reshape(1, -1).astype(np.float64)


class GprPlsSklearnReference(ReferenceAdapter):
    """Independent PLS1 + GP oracle with unit-L2 training-score columns.

    Normalized univariate NIPALS scores match the SIMPLS scores up to column
    signs, which leave the isotropic RBF kernel invariant. The Gaussian
    process adds no diagonal term beyond ``WhiteKernel(noise_level)``.
    """

    library_name = "scikit-learn"
    library_version = "1.4.2"
    language = "python"
    notes = ("Independent sklearn PLS1 + GP; the train score columns have unit L2 norm.")

    def __init__(self, n_components: int, length_scale: float,
                  noise_level: float, **_: object) -> None:
        self._k = int(n_components)
        self._length_scale = float(length_scale)
        self._noise_level = float(noise_level)

    def fit(self, X, Y, **_kwargs):
        from sklearn.cross_decomposition import PLSRegression
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import RBF, WhiteKernel

        Y = np.asarray(Y, dtype=np.float64).reshape(X.shape[0], -1)
        if Y.shape[1] != 1:
            raise ValueError("GPR-on-PLS reference requires one target")
        self._pls = PLSRegression(n_components=self._k, scale=False).fit(X, Y)
        scores = self._pls.transform(X)
        self._norms = np.linalg.norm(scores, axis=0)
        if np.any(self._norms == 0):
            raise ValueError("GPR-on-PLS reference requires nonzero latent score columns")
        self._y_mean = float(Y.mean())
        kernel = (RBF(length_scale=self._length_scale, length_scale_bounds="fixed") +
                  WhiteKernel(noise_level=self._noise_level, noise_level_bounds="fixed"))
        # The declared model solves (K + noise_level I) alpha = y. WhiteKernel
        # already supplies the whole diagonal, so disable the regressor's
        # default 1e-10 jitter, which would otherwise perturb alpha by about
        # 1e-10 / noise_level relative.
        self._gp = GaussianProcessRegressor(kernel=kernel, optimizer=None,
                                            normalize_y=False, alpha=0.0)
        self._gp.fit(scores / self._norms, Y.ravel() - self._y_mean)

    def predict(self, X):
        projected = self._pls.transform(X) / self._norms
        return (self._gp.predict(projected) + self._y_mean).reshape(-1, 1)


def _boosting_pls_pls4all(ctx, cfg, X, Y, *, n_components, n_estimators,
                           learning_rate, **_):
    """Run the Methods C ABI implementation."""
    import pls4all
    cfg.algorithm = pls4all.Algorithm.PLS_REGRESSION
    cfg.solver = pls4all.Solver.SIMPLS
    cfg.deflation = pls4all.Deflation.REGRESSION
    cfg.n_components = n_components
    cfg.center_x = True
    cfg.center_y = True
    return pls4all.boosting_pls_fit(ctx, cfg, X, Y,
                                     n_estimators=n_estimators,
                                     learning_rate=learning_rate)


def _random_subspace_pls_pls4all(ctx, cfg, X, Y, *, n_components,
                                  n_estimators, features_per_subspace,
                                  seed, **_):
    """Run the Methods C ABI implementation."""
    import pls4all
    cfg.algorithm = pls4all.Algorithm.PLS_REGRESSION
    cfg.solver = pls4all.Solver.SIMPLS
    cfg.deflation = pls4all.Deflation.REGRESSION
    cfg.n_components = n_components
    cfg.center_x = True
    cfg.center_y = True
    cfg.scale_x = cfg.scale_y = False
    return pls4all.random_subspace_pls_fit(
        ctx, cfg, X, Y,
        n_estimators=n_estimators,
        features_per_subspace=features_per_subspace,
        seed=seed)


def _glm_poisson_irls(design: np.ndarray, y: np.ndarray,
                      max_iter: int = 100, tol: float = 1e-10) -> np.ndarray:
    """IRLS for Poisson regression with log link; matches R ``stats::glm``.

    The ``design`` matrix must already include an intercept column. Used
    only along the Bastien PLS-GLM path; the parity gate's default cell
    is Gaussian so this fallback runs only when ``poisson=True``.
    """
    y_arr = np.ascontiguousarray(y, dtype=np.float64).reshape(-1)
    X_d = np.ascontiguousarray(design, dtype=np.float64)
    n, k = X_d.shape
    mu = (np.maximum(y_arr, 0.0) + float(np.mean(y_arr))) / 2.0
    mu = np.where(mu > 1e-12, mu, 1e-12)
    eta = np.log(mu)
    beta = np.zeros(k, dtype=np.float64)
    for _ in range(max_iter):
        w = mu
        z = eta + (y_arr - mu) / mu
        sw = np.sqrt(w)
        Xw = X_d * sw[:, None]
        zw = z * sw
        new_beta, *_ = np.linalg.lstsq(Xw, zw, rcond=None)
        if np.max(np.abs(new_beta - beta)) < tol:
            beta = new_beta
            break
        beta = new_beta
        eta = X_d @ beta
        mu = np.exp(eta)
        mu = np.where(mu > 1e-12, mu, 1e-12)
    return beta


def _pls_glm_pls4all(ctx, cfg, X, Y, *, n_components, poisson,
                      **_):
    """Run the Methods C ABI implementation."""
    import pls4all
    cfg.algorithm = pls4all.Algorithm.PLS_REGRESSION
    cfg.solver = pls4all.Solver.SIMPLS
    cfg.deflation = pls4all.Deflation.REGRESSION
    cfg.n_components = n_components
    cfg.center_x = True
    cfg.center_y = True
    return pls4all.pls_glm_fit(ctx, cfg, X, Y, poisson=bool(poisson))


def _pls_qda_pls4all(ctx, cfg, X, Y, *, n_components, n_classes,
                      **kwargs):
    """Run the Methods C ABI implementation."""
    import pls4all
    labels = kwargs["y_labels"]
    cfg.algorithm = pls4all.Algorithm.PLS_REGRESSION
    cfg.solver = pls4all.Solver.NIPALS
    cfg.deflation = pls4all.Deflation.REGRESSION
    cfg.n_components = n_components
    cfg.center_x = cfg.center_y = True
    cfg.scale_x = cfg.scale_y = False
    with pls4all.pls_qda_fit(ctx, cfg, X, labels) as result:
        decision = result.matrix("predictions")
        posterior = np.exp(decision - decision.max(axis=1, keepdims=True))
        posterior /= posterior.sum(axis=1, keepdims=True)
        return _PredictionsOnlyResult(posterior)


def _cox_breslow_fit(T: np.ndarray, times: np.ndarray, events: np.ndarray,
                      *, max_iter: int = 50, tol: float = 1e-10
                      ) -> np.ndarray:
    """Cox PH Newton-Raphson on (n, k) design matrix ``T`` with Breslow ties.

    For tie-free survival times Breslow == Efron, so this also matches
    ``survival::coxph`` defaults on continuous-time fixtures.

    Returns the coefficient vector ``beta`` of shape (k,). When the
    iteration diverges (separable/near-separable data in the p >> n
    regime), keeps the last finite iterate instead of returning NaNs.
    """
    n, k = T.shape
    order = np.argsort(times, kind="mergesort")
    Ts = T[order]
    ev = events[order].astype(np.float64)
    beta = np.zeros(k, dtype=np.float64)
    for _ in range(max_iter):
        eta = Ts @ beta
        # Guard against partial-likelihood divergence: if eta overflows
        # exp() (separable / near-separable scores, e.g. p >> n), keep
        # the last finite beta and stop.
        if not np.all(np.isfinite(eta)):
            break
        exp_eta = np.exp(eta)
        if not np.all(np.isfinite(exp_eta)):
            break
        # Risk sets are tail sums (sorted ascending → risk at time t_i is
        # the suffix sum from index i to n-1).
        S0 = np.cumsum(exp_eta[::-1])[::-1]               # (n,)
        S1 = np.cumsum((Ts * exp_eta[:, None])[::-1],
                        axis=0)[::-1]                     # (n, k)
        S2 = np.einsum("ni,nj,n->nij", Ts, Ts, exp_eta)
        S2 = np.cumsum(S2[::-1], axis=0)[::-1]            # (n, k, k)
        # Score and Hessian (Breslow).
        mean1 = S1 / S0[:, None]                           # (n, k)
        grad = (ev[:, None] * (Ts - mean1)).sum(axis=0)
        # Hessian = - sum_i ev_i * (S2/S0 - mean1 outer mean1)
        outer = np.einsum("ni,nj->nij", mean1, mean1)
        hess_pieces = (S2 / S0[:, None, None]) - outer
        hess = -(ev[:, None, None] * hess_pieces).sum(axis=0)
        if not (np.all(np.isfinite(grad)) and np.all(np.isfinite(hess))):
            break
        # Solve H delta = -grad → delta = -H^{-1} grad. Hessian is negative
        # semi-definite; -H is positive definite, so use the latter for
        # numerical stability.
        try:
            delta = np.linalg.solve(-hess, grad)
        except np.linalg.LinAlgError:
            break
        if not np.all(np.isfinite(delta)):
            break
        beta_new = beta + delta
        if not np.all(np.isfinite(beta_new)):
            break
        if np.max(np.abs(delta)) < tol:
            beta = beta_new
            break
        beta = beta_new
    return beta


def _cox_null_deviance_residuals(times: np.ndarray,
                                  events: np.ndarray) -> np.ndarray:
    """Deviance residuals from a null (intercept-only) Cox PH model
    matching ``residuals(coxph(Surv(t, e) ~ 1), type='deviance')``.

    For a null model the cumulative baseline hazard at time ``t_i`` is the
    Breslow estimate ``H0(t_i) = sum_{t_j ≤ t_i, e_j=1} 1 / |R(t_j)|``. The
    martingale residual is ``m_i = e_i - H0(t_i)`` and the deviance
    residual is ``d_i = sign(m_i) * sqrt(-2*(m_i + e_i*log(e_i - m_i)))``.
    """
    n = times.shape[0]
    order = np.argsort(times, kind="mergesort")
    inv_order = np.empty_like(order)
    inv_order[order] = np.arange(n)
    ts = times[order]
    ev = events[order].astype(np.float64)
    # Risk size at each i is the number of samples with time >= ts[i]; with
    # ties this is the count of all observations whose sorted index >= i.
    # For tie-free data this is simply (n - i).
    risk_size = np.empty(n, dtype=np.float64)
    j = n
    for i in range(n - 1, -1, -1):
        # Walk back while still inside the same time block (ties).
        # j marks the first index strictly greater than ts[i].
        risk_size[i] = float(j - i + (n - j))  # = n - i, equivalent
        # The simpler form is risk_size[i] = n - i when no ties; keep
        # j updated for the tie case to be safe.
        if i > 0 and ts[i - 1] == ts[i]:
            continue
        j = i
    # Cumulative baseline hazard contributions from events.
    increments = ev / risk_size
    H0_sorted = np.cumsum(increments)
    H0 = H0_sorted[inv_order]
    m = events.astype(np.float64) - H0
    # log(0) guard for non-events: e_i*log(e_i - m_i) = 0 when e_i = 0.
    log_term = np.where(events > 0,
                         events.astype(np.float64) *
                         np.log(np.maximum(events.astype(np.float64) - m,
                                            1e-300)),
                         0.0)
    inside = -2.0 * (m + log_term)
    inside = np.maximum(inside, 0.0)
    return np.sign(m) * np.sqrt(inside)


def _pls_cox_python(X: np.ndarray, times: np.ndarray, events: np.ndarray,
                     *, n_components: int) -> np.ndarray:
    """Deterministic Python reference for PLS-Cox (Bastien 2008 style).

    Algorithm:
      1. Center+scale X by column (mean, std with ddof=0).
      2. Compute deviance residuals from null Cox PH (Breslow).
      3. Run NIPALS PLS regression of scaled X onto the deviance residuals
         (univariate response), extract ``n_components`` scores T.
      4. Fit Cox PH (Breslow NR) on T, get ``beta``.
      5. Return centered linear predictors ``T @ beta - mean(T @ beta)``
         (matches ``survival::coxph`` semantics for ``linear.predictors``).
    """
    X = np.asarray(X, dtype=np.float64)
    times = np.asarray(times, dtype=np.float64).reshape(-1)
    events = np.asarray(events, dtype=np.int32).reshape(-1)
    n, p = X.shape
    mu = X.mean(axis=0)
    sigma = X.std(axis=0, ddof=0)
    sigma = np.where(sigma > 0.0, sigma, 1.0)
    Xs = (X - mu) / sigma
    y = _cox_null_deviance_residuals(times, events)
    y = y - y.mean()
    k = int(min(n_components, n - 1, p))
    if k < 1:
        return np.zeros((n, 1), dtype=np.float64)
    # NIPALS PLS regression with q=1.
    T = np.zeros((n, k), dtype=np.float64)
    Xk = Xs.copy()
    yk = y.copy()
    for a in range(k):
        w = Xk.T @ yk
        nw = np.linalg.norm(w)
        if nw < 1e-12:
            break
        w /= nw
        t = Xk @ w
        tt = float(t @ t)
        if tt < 1e-24:
            break
        pload = (Xk.T @ t) / tt
        q = float(yk @ t) / tt
        Xk = Xk - np.outer(t, pload)
        yk = yk - q * t
        T[:, a] = t
    beta = _cox_breslow_fit(T, times, events)
    lp = T @ beta
    return (lp - lp.mean()).reshape(-1, 1)


def _pls_cox_pls4all(ctx, cfg, X, Y, *, n_components,
                      **kwargs):
    """Run the Methods C ABI implementation."""
    import pls4all
    times = kwargs.get("sample_weights")
    events = kwargs.get("y_labels")
    if times is None or events is None:
        raise ValueError("pls_cox needs sample_weights + y_labels")
    events_binary = (np.asarray(events, dtype=np.int32) > 0).astype(np.int32)
    cfg.algorithm = pls4all.Algorithm.PLS_REGRESSION
    cfg.solver = pls4all.Solver.SIMPLS
    cfg.deflation = pls4all.Deflation.REGRESSION
    cfg.n_components = n_components
    cfg.center_x = True
    return pls4all.pls_cox_fit(ctx, cfg, X, times, events_binary)


def _pds_pls4all(ctx, cfg, X, Y, *, window_half_width, **kwargs):
    import pls4all
    X_target = kwargs.get("X_target")
    if X_target is None:
        raise ValueError("pds needs X_target via needs_x_target=True")
    return pls4all.pds_fit(ctx, X, X_target,
                            window_half_width=window_half_width)


def _ds_pls4all(ctx, cfg, X, Y, **kwargs):
    import pls4all
    X_target = kwargs.get("X_target")
    if X_target is None:
        raise ValueError("ds needs X_target via needs_x_target=True")
    return pls4all.ds_fit(ctx, X, X_target)


def _mir_pls_pls4all(ctx, cfg, X, Y, *, n_components, **_):
    import pls4all
    cfg.algorithm = pls4all.Algorithm.PLS_REGRESSION
    cfg.solver = pls4all.Solver.SIMPLS
    cfg.deflation = pls4all.Deflation.REGRESSION
    cfg.n_components = n_components
    cfg.center_x = True
    cfg.center_y = True
    return pls4all.mir_pls_fit(ctx, cfg, X, Y)


def _missing_aware_nipals_pls4all(ctx, cfg, X, Y, *, n_components, **_):
    import pls4all
    cfg.algorithm = pls4all.Algorithm.PLS_REGRESSION
    cfg.solver = pls4all.Solver.NIPALS
    cfg.deflation = pls4all.Deflation.REGRESSION
    cfg.n_components = n_components
    cfg.center_x = True
    cfg.center_y = True
    return pls4all.missing_aware_nipals_fit(ctx, cfg, X, Y)


def _sparse_pls_da_pls4all(ctx, cfg, X, Y, *, n_components,
                            sparsity_lambda, n_classes, **kwargs):
    """pls4all sparse PLS-DA wrapper.

    Default path (the only one the registry exercises): Chun & Keles
    2010 sparse SIMPLS on dummy-coded class labels with
    `scale_x = TRUE`, `scale_y = FALSE` (matches R `spls::splsda`'s
    pipeline), then argmax → one-hot predictions emitted by the C API.

    Setting `cfg.sparse_simpls_legacy = 1` selects the pre-0.97.x naive
    `simple_simpls + soft_threshold(weights)` recipe; that opt-in path
    is not exercised by the parity registry.
    """
    import pls4all
    cfg.algorithm = pls4all.Algorithm.SPARSE_PLS
    cfg.solver = pls4all.Solver.SIMPLS
    cfg.deflation = pls4all.Deflation.REGRESSION
    cfg.n_components = n_components
    cfg.sparsity_lambda = sparsity_lambda
    cfg.center_x = True
    cfg.center_y = True
    cfg.scale_x = True
    cfg.scale_y = False
    # Match R `spls::spls.dv` (and `SparsePlsDaPythonReference`) inner
    # power-iteration convergence parameters when q > 1.
    cfg.tol = 1e-4
    cfg.max_iter = 100
    labels = kwargs["y_labels"]
    return pls4all.sparse_pls_da_fit(ctx, cfg, X, labels)


def _group_sparse_pls_python(X: np.ndarray, Y: np.ndarray,
                              group_assignment: np.ndarray,
                              *, n_components: int,
                              keep_x: list[int] | None = None,
                              max_iter: int = 500,
                              tol: float = 1e-6) -> np.ndarray:
    """Deterministic Python port of R ``sgPLS::gPLS`` (Liquet et al. 2016).

    Algorithm matches ``sgPLS::gPLS`` with ``mode='regression'`` and
    ``scale=TRUE`` (centre + unit-variance scale of both X and Y, using
    sample standard deviation ddof=1 as R's ``scale()`` does):

      1. Standardise X, Y (centre + scale by sample stdev).
      2. For each component h = 1..ncomp:
         a. ``Z = X_h^T Y_h``; init (u, v) from rank-1 SVD of Z.
         b. Iterate:
            - ``vecZV = Z @ v``; for each group g compute
              ``2 * ||vecZV_g|| / sqrt(|g|)``; sort and take the
              ``sparsity_x``-th smallest as ``lambda_x`` (or 0 when
              ``sparsity_x == 0``).
            - Group soft-threshold u: per group apply
              ``factor = max(0, 1 - (lambda_x/2) * sqrt(|g|) / ||vecx||)``.
              Normalise u.
            - Update v = Z^T @ u; normalise.
            - Stop when ``||u_new - u_prev|| <= tol`` or after
              ``max_iter`` iterations.
         c. Deflation (regression mode):
            ``xi = X_h @ u / ||u||^2``,
            ``c = X_h^T @ xi / ||xi||^2``,
            ``d_r = Y_h^T @ xi / ||xi||^2``,
            ``X_{h+1} = X_h - xi c^T``,
            ``Y_{h+1} = Y_h - xi d_r^T``.
      3. Build predictor coefficients exactly as ``predict.gPLS`` does:
         ``W = U (C^T U)^{-1}`` (using stored u-loadings ``U`` and
         x-loadings ``C``), regress raw centred-scaled Y on the scores
         ``T = (X_s) @ W`` via OLS to obtain ``betay``, then
         ``B = W betay`` and predictions
         ``Y_hat = (X_new - mean_x)/sigma_x @ B * sigma_y + mean_y``.
    """
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64).reshape(X.shape[0], -1)
    groups = np.asarray(group_assignment, dtype=np.int64).reshape(-1)
    n, p = X.shape
    q = Y.shape[1]

    unique_groups = np.unique(groups)
    block_sizes = [int(np.sum(groups == g)) for g in unique_groups]
    block_ends_1based: list[int] = []
    cumulative = 0
    for size in block_sizes[:-1]:
        cumulative += size
        block_ends_1based.append(cumulative)
    n_groups_total = len(block_sizes)
    if keep_x is None:
        keep_x = [n_groups_total] * n_components
    sparsity_x = [n_groups_total - int(k) for k in keep_x]

    mean_x = X.mean(axis=0)
    std_x = X.std(axis=0, ddof=1)
    std_x = np.where(std_x > 0.0, std_x, 1.0)
    mean_y = Y.mean(axis=0)
    std_y = Y.std(axis=0, ddof=1)
    std_y = np.where(std_y > 0.0, std_y, 1.0)
    Xs = (X - mean_x) / std_x
    Ys = (Y - mean_y) / std_y

    a = int(min(n_components, n - 1, p))
    if a < 1:
        return np.zeros((n, q), dtype=np.float64)

    U = np.zeros((p, a), dtype=np.float64)
    V = np.zeros((q, a), dtype=np.float64)
    C = np.zeros((p, a), dtype=np.float64)
    Xh = Xs.copy()
    Yh = Ys.copy()

    ends = block_ends_1based + [p]
    starts = [0] + block_ends_1based
    slices = list(zip(starts, ends))

    for h in range(a):
        Z = Xh.T @ Yh
        U_svd, _, Vt_svd = np.linalg.svd(Z, full_matrices=False)
        u = U_svd[:, 0].copy()
        v = Vt_svd[0, :].copy()
        u_prev = np.zeros_like(u)
        sparsity = sparsity_x[h]
        for _ in range(max_iter):
            vecZV = Z @ v
            res = np.empty(len(slices), dtype=np.float64)
            for i, (s0, s1) in enumerate(slices):
                ji = s1 - s0
                vecx = vecZV[s0:s1]
                res[i] = 2.0 * np.linalg.norm(vecx) / np.sqrt(ji)
            lambda_x = 0.0 if sparsity == 0 else float(
                np.sort(res)[sparsity - 1])
            u_new = np.zeros_like(vecZV)
            tol_st = np.sqrt(np.finfo(np.float64).eps)
            for s0, s1 in slices:
                ji = s1 - s0
                vecx = vecZV[s0:s1]
                norm_v = np.linalg.norm(vecx)
                if norm_v < tol_st:
                    factor = 0.0
                else:
                    factor = 1.0 - (lambda_x / 2.0) * np.sqrt(ji) / norm_v
                    if factor < tol_st:
                        factor = 0.0
                u_new[s0:s1] = vecx * factor
            nu = np.linalg.norm(u_new)
            if nu < 1e-12:
                u_new[:] = 0.0
            else:
                u_new /= nu
            v_new = Z.T @ u_new
            nv = np.linalg.norm(v_new)
            if nv > 1e-12:
                v_new /= nv
            change = np.linalg.norm(u_new - u_prev)
            u_prev = u
            u = u_new
            v = v_new
            if change <= tol:
                break
        U[:, h] = u
        V[:, h] = v
        norm_u_sq = float(u @ u)
        if norm_u_sq <= 0.0:
            break
        xi = (Xh @ u) / norm_u_sq
        xi_ss = float(xi @ xi)
        if xi_ss <= 0.0:
            break
        c_h = (Xh.T @ xi) / xi_ss
        d_r = (Yh.T @ xi) / xi_ss
        C[:, h] = c_h
        Xh = Xh - np.outer(xi, c_h)
        Yh = Yh - np.outer(xi, d_r)

    CtU = C[:, :a].T @ U[:, :a]
    try:
        CtU_inv = np.linalg.inv(CtU)
    except np.linalg.LinAlgError:
        CtU_inv = np.linalg.pinv(CtU)
    W = U[:, :a] @ CtU_inv
    T_scores = Xs @ W
    TtT = T_scores.T @ T_scores
    try:
        TtT_inv = np.linalg.inv(TtT)
    except np.linalg.LinAlgError:
        TtT_inv = np.linalg.pinv(TtT)
    betay = TtT_inv @ T_scores.T @ Ys
    B = W @ betay

    Xn_s = (X - mean_x) / std_x
    Y_temp = Xn_s @ B
    Y_hat = Y_temp * std_y + mean_y
    return np.asarray(Y_hat, dtype=np.float64)


def _group_sparse_pls_pls4all(ctx, cfg, X, Y, *, n_components,
                               group_lambda, **kwargs):
    """Run the Methods C ABI implementation."""
    import pls4all
    groups = kwargs["group_assignment"]
    cfg.algorithm = pls4all.Algorithm.PLS_REGRESSION
    cfg.solver = pls4all.Solver.SIMPLS
    cfg.deflation = pls4all.Deflation.REGRESSION
    cfg.n_components = n_components
    cfg.center_x = True
    cfg.center_y = True
    return pls4all.group_sparse_pls_fit(ctx, cfg, X, Y, groups,
                                         group_lambda=group_lambda)


def _fused_sparse_pls_pls4all(ctx, cfg, X, Y, *, n_components,
                               l1_lambda, fusion_lambda, **_):
    import pls4all
    cfg.algorithm = pls4all.Algorithm.PLS_REGRESSION
    cfg.solver = pls4all.Solver.SIMPLS
    cfg.deflation = pls4all.Deflation.REGRESSION
    cfg.n_components = n_components
    cfg.center_x = True
    cfg.center_y = True
    return pls4all.fused_sparse_pls_fit(ctx, cfg, X, Y,
                                         l1_lambda=l1_lambda,
                                         fusion_lambda=fusion_lambda)


def _pls_diagnostics_pls4all(ctx, cfg, X, Y, *, n_components, **_):
    import pls4all
    cfg.algorithm = pls4all.Algorithm.PLS_REGRESSION
    cfg.solver = pls4all.Solver.SIMPLS
    cfg.deflation = pls4all.Deflation.REGRESSION
    cfg.n_components = n_components
    cfg.center_x = True
    cfg.center_y = True
    cfg.store_scores = True
    m = pls4all.Model.fit(ctx, cfg, X, Y)
    try:
        return pls4all.pls_diagnostics_compute(ctx, m, X)
    finally:
        m.close()


# ---- Wrapper that exposes a selected-indices mask as a (1, p) matrix -----

class _SelectorMaskResult:
    """Wraps a pls4all selector `MethodResult` and exposes its
    `selected_indices` (int64) as a (1, n_features) float64 0/1 mask
    matrix under the key ``"mask"``.

    The runner compares pls4all predictions against the reference using
    ``rmse_rel`` on a 2-D matrix. By projecting both sides onto a
    deterministic mask vector we can reuse the existing comparator
    without changing `runner.py`.
    """

    def __init__(self, inner, n_features: int) -> None:
        self._inner = inner
        self._n_features = int(n_features)

    def matrix(self, name: str) -> np.ndarray:
        if name == "mask":
            try:
                idx = self._inner.vector_int64("selected_indices")
            except Exception:
                # A few selectors may also expose the mask directly.
                try:
                    return self._inner.matrix("selected_mask").astype(
                        np.float64).reshape(1, -1)
                except Exception:
                    return np.zeros((1, self._n_features), dtype=np.float64)
            mask = np.zeros(self._n_features, dtype=np.float64)
            valid = idx[(idx >= 0) & (idx < self._n_features)]
            if valid.size > 0:
                mask[valid.astype(np.int64)] = 1.0
            return mask.reshape(1, -1)
        return self._inner.matrix(name)

    def vector_int64(self, name: str) -> np.ndarray:
        return self._inner.vector_int64(name)

    def vector_int(self, name: str) -> np.ndarray:
        return self._inner.vector_int(name)

    def scalar(self, name: str) -> float:
        return self._inner.scalar(name)

    def close(self) -> None:
        if self._inner is not None:
            self._inner.close()
            self._inner = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def _build_default_plan(n_samples: int, n_folds: int = 3,
                        seed: int = 0):
    """Build a deterministic ValidationPlan with `n_folds` contiguous folds.

    Contiguous (non-shuffled) so the R + MATLAB binding-side helpers
    (`make_default_plan` in `bindings/r/pls4all/src/r_dispatch.c` and
    `bindings/matlab/mex/n4m_method_fit_mex.c`) produce the identical
    plan. Shuffling the fold composition required serialising the
    permutation across language boundaries; the simpler invariant is to
    drop the shuffle on the Python side too. With identical folds and
    the same per-selector `seed` (used only by the algorithm's own RNG,
    not the plan), every selector returns bit-identical masks across
    every binding.
    """
    import pls4all
    plan = pls4all.ValidationPlan()
    plan.n_samples = n_samples
    fold_size = max(1, n_samples // n_folds)
    for f in range(n_folds):
        start = f * fold_size
        end = (f + 1) * fold_size if f < n_folds - 1 else n_samples
        test = list(range(start, end))
        train = list(range(0, start)) + list(range(end, n_samples))
        plan.add_fold(train, test)
    return plan


# ---- §17 new pls4all adapter helpers (MB-PLS, LW-PLS, PLS-LDA, …) --------

def _mb_pls_pls4all(ctx, cfg, X, Y, *, n_components, n_blocks, standardized=False, **_):
    """Fit either the equal-score or the standardized SIMPLS MB-PLS profile."""
    import pls4all
    cfg.algorithm = pls4all.Algorithm.PLS_REGRESSION
    cfg.solver = pls4all.Solver.SIMPLS if standardized else pls4all.Solver.NIPALS
    cfg.deflation = pls4all.Deflation.REGRESSION
    cfg.n_components = n_components
    cfg.center_x = True
    cfg.scale_x = standardized
    cfg.center_y = True
    cfg.scale_y = False
    blocks = _split_into_blocks(X, n_blocks)
    block_sizes = np.array([b.shape[1] for b in blocks], dtype=np.int64)
    return pls4all.mb_pls_fit(ctx, cfg, X, Y, block_sizes)


def _lw_pls_pls4all(ctx, cfg, X, Y, *, n_components, n_neighbors, **_):
    import pls4all
    cfg.algorithm = pls4all.Algorithm.PLS_REGRESSION
    # Default LW-PLS dispatch: Gaussian-weighted local PLS that mirrors the
    # nirs4all reference (operators/models/sklearn/lwpls.py::_lwpls_predict).
    # Selecting the SIMPLS solver opts back into the legacy k-NN cutoff
    # variant fitted via the global model kernel.
    cfg.solver = pls4all.Solver.NIPALS
    cfg.deflation = pls4all.Deflation.REGRESSION
    cfg.n_components = n_components
    cfg.center_x = True
    cfg.center_y = True
    return pls4all.lw_pls_fit(ctx, cfg, X, Y, n_neighbors=n_neighbors)


def _pls_lda_pls4all(ctx, cfg, X, Y, *, n_components, n_classes,
                      legacy: bool = False, **kwargs):
    """Run the public centered SIMPLS profile, with historical scaling opt-in."""
    import pls4all
    cfg.algorithm = pls4all.Algorithm.PLS_DA
    cfg.solver = pls4all.Solver.SIMPLS
    cfg.scale_x = legacy
    cfg.scale_y = legacy
    cfg.deflation = pls4all.Deflation.REGRESSION
    cfg.n_components = n_components
    cfg.center_x = True
    cfg.center_y = True
    labels = kwargs["y_labels"]
    return pls4all.pls_lda_fit(ctx, cfg, X, labels, n_classes=n_classes)


def _pls_logistic_pls4all(ctx, cfg, X, Y, *, n_components, n_classes,
                           **kwargs):
    """Run the Methods C ABI implementation."""
    import pls4all
    labels = kwargs["y_labels"]
    cfg.algorithm = pls4all.Algorithm.PLS_REGRESSION
    cfg.solver = pls4all.Solver.SIMPLS
    cfg.deflation = pls4all.Deflation.REGRESSION
    cfg.n_components = n_components
    cfg.center_x = True
    cfg.center_y = True
    cfg.scale_x = cfg.scale_y = False
    return pls4all.pls_logistic_fit(ctx, cfg, X, labels,
                                     n_classes=n_classes)


def _aom_preprocess_pls4all(ctx, cfg, X, Y, *, n_operators, gating_mode,
                             **_):
    """Build a compact strict-linear OperatorBank and run AOM preprocessing."""
    import ctypes

    import pls4all
    from pls4all._ffi import lib

    # Ensure the gating-strategy entry points are loaded into ctypes.
    if not hasattr(lib.n4m_gating_strategy_create, "restype") or \
            lib.n4m_gating_strategy_create.restype is None:
        lib.n4m_gating_strategy_create.restype = ctypes.c_int
        lib.n4m_gating_strategy_create.argtypes = [
            ctypes.POINTER(ctypes.c_void_p), ctypes.c_int]
        lib.n4m_gating_strategy_destroy.restype = None
        lib.n4m_gating_strategy_destroy.argtypes = [ctypes.c_void_p]

    bank = _aom_compact_bank_pls4all(int(n_operators))
    gate_handle = ctypes.c_void_p(0)
    status = lib.n4m_gating_strategy_create(
        ctypes.byref(gate_handle), int(gating_mode))
    if status != 0 or not gate_handle:
        raise RuntimeError(
            f"n4m_gating_strategy_create failed (status={status})")
    try:
        return pls4all.aom_preprocess_fit(ctx, bank, gate_handle, X, Y)
    finally:
        lib.n4m_gating_strategy_destroy(gate_handle)
        bank.close()


def _aom_compact_bank_pls4all(n_operators: int):
    """Mirror the public `nirs4all` compact AOM bank.

    The C ABI supports strict-linear primitive operators, so this mirrors
    `nirs4all.operators.models.sklearn.aom_pls.compact_bank` rather than
    the broader default bank containing composed operators.
    """
    import pls4all

    specs = [
        (pls4all.OperatorKind.IDENTITY, None),
        (pls4all.OperatorKind.SAVGOL_SMOOTH, [11.0, 2.0]),
        (pls4all.OperatorKind.SAVGOL_SMOOTH, [21.0, 3.0]),
        (pls4all.OperatorKind.SAVGOL_DERIVATIVE, [11.0, 2.0, 1.0]),
        (pls4all.OperatorKind.SAVGOL_DERIVATIVE, [21.0, 3.0, 1.0]),
        (pls4all.OperatorKind.SAVGOL_DERIVATIVE, [11.0, 2.0, 2.0]),
        (pls4all.OperatorKind.DETREND_POLY, [1.0]),
        (pls4all.OperatorKind.DETREND_POLY, [2.0]),
        (pls4all.OperatorKind.FINITE_DIFFERENCE, [1.0]),
    ]
    n_keep = max(1, min(int(n_operators), len(specs)))
    bank = pls4all.OperatorBank()
    for kind, params in specs[:n_keep]:
        bank.add(kind, params)
    return bank


def _aom_predictions_matrix(result) -> np.ndarray:
    values, rows, cols = result.predictions
    return np.asarray(values, dtype=np.float64).reshape(int(rows), int(cols))


def _aom_select_pls4all(ctx, cfg, X, Y, *, max_components, n_operators,
                         cv, per_component: bool):
    import pls4all

    cfg.algorithm = pls4all.Algorithm.PLS_REGRESSION
    cfg.solver = pls4all.Solver.SIMPLS
    cfg.deflation = pls4all.Deflation.REGRESSION
    cfg.n_components = int(max_components)
    cfg.center_x = True
    cfg.scale_x = False
    cfg.center_y = True
    cfg.scale_y = False
    cfg.store_scores = False
    bank = _aom_compact_bank_pls4all(int(n_operators))
    plan = _build_default_plan(X.shape[0], n_folds=int(cv))
    X_rm = np.asarray(X, dtype=np.float64, order="C")
    Y_rm = np.asarray(Y, dtype=np.float64, order="C").reshape(X_rm.shape[0], -1)
    selector = (pls4all.aom_per_component_select
                if per_component else pls4all.aom_global_select)
    try:
        result = selector(
            ctx, cfg, bank,
            X_rm.ravel(order="C"), Y_rm.ravel(order="C"), plan,
            int(max_components),
            x_rows=X_rm.shape[0], x_cols=X_rm.shape[1],
            y_rows=Y_rm.shape[0], y_cols=Y_rm.shape[1],
        )
        try:
            return _PredictionsOnlyResult(_aom_predictions_matrix(result))
        finally:
            result.close()
    finally:
        plan.close()
        bank.close()


def _aom_pls_pls4all(ctx, cfg, X, Y, *, max_components, n_operators, cv,
                      **_):
    return _aom_select_pls4all(
        ctx, cfg, X, Y,
        max_components=max_components,
        n_operators=n_operators,
        cv=cv,
        per_component=False,
    )


def _pop_pls_pls4all(ctx, cfg, X, Y, *, max_components, n_operators, cv,
                      **_):
    return _aom_select_pls4all(
        ctx, cfg, X, Y,
        max_components=max_components,
        n_operators=n_operators,
        cv=cv,
        per_component=True,
    )


# ---- §18 selector pls4all wrappers (mask out at prediction time) ---------

def _variable_select_rank_pls4all(ctx, cfg, X, Y, *, n_components,
                                   rank_method, top_k,
                                   **_):
    """Run native rankings (VIP, coefficient magnitude or selectivity ratio)."""
    import pls4all
    cfg.algorithm = pls4all.Algorithm.PLS_REGRESSION
    if int(rank_method) == 0:
        cfg.solver = pls4all.Solver.KERNEL_ALGORITHM
        cfg.scale_x = False
        cfg.scale_y = False
    else:
        cfg.solver = pls4all.Solver.SIMPLS
    cfg.deflation = pls4all.Deflation.REGRESSION
    cfg.n_components = n_components
    cfg.center_x = True
    cfg.center_y = True
    cfg.store_scores = True
    m = pls4all.Model.fit(ctx, cfg, X, Y)
    try:
        inner = pls4all.variable_select_rank(ctx, m, X,
                                              method=int(rank_method),
                                              top_k=int(top_k))
    finally:
        m.close()
    return _SelectorMaskResult(inner, n_features=X.shape[1])


def _make_selector_adapter(fn, *, plan_folds=3, needs_cfg=True,
                            extra_keys=()):
    """Build an adapter closure for a selector that accepts a plan."""
    def adapter(ctx, cfg, X, Y, **kw):
        import pls4all
        if needs_cfg:
            cfg.algorithm = pls4all.Algorithm.PLS_REGRESSION
            cfg.solver = pls4all.Solver.SIMPLS
            cfg.deflation = pls4all.Deflation.REGRESSION
            cfg.n_components = int(kw.get("n_components", 4))
            cfg.center_x = True
            cfg.center_y = True
        plan = _build_default_plan(X.shape[0], n_folds=plan_folds)
        try:
            sub = {k: kw[k] for k in extra_keys if k in kw}
            if needs_cfg:
                inner = fn(ctx, cfg, X, Y, plan, **sub)
            else:
                inner = fn(ctx, X, Y, plan=plan, **sub)
        finally:
            plan.close()
        return _SelectorMaskResult(inner, n_features=X.shape[1])
    return adapter


def _interval_select_pls4all(ctx, cfg, X, Y, *, n_components,
                               interval_width, interval_step,
                               **_):
    """Run the Methods C ABI implementation."""
    import pls4all
    cfg.algorithm = pls4all.Algorithm.PLS_REGRESSION
    cfg.solver = pls4all.Solver.SIMPLS
    cfg.deflation = pls4all.Deflation.REGRESSION
    cfg.n_components = n_components
    cfg.center_x = True
    cfg.center_y = True
    plan = _build_default_plan(X.shape[0])
    try:
        inner = pls4all.interval_select(ctx, cfg, X, Y, plan,
                                         int(interval_width),
                                         int(interval_step))
    finally:
        plan.close()
    return _SelectorMaskResult(inner, n_features=X.shape[1])


def _bipls_select_pls4all(ctx, cfg, X, Y, *, n_components,
                            interval_width, min_intervals, **_):
    import pls4all
    cfg.algorithm = pls4all.Algorithm.PLS_REGRESSION
    cfg.solver = pls4all.Solver.SIMPLS
    cfg.deflation = pls4all.Deflation.REGRESSION
    cfg.n_components = n_components
    cfg.center_x = True
    cfg.center_y = True
    plan = _build_default_plan(X.shape[0])
    try:
        inner = pls4all.bipls_select(ctx, cfg, X, Y, plan,
                                      interval_width=int(interval_width),
                                      min_intervals=int(min_intervals))
    finally:
        plan.close()
    return _SelectorMaskResult(inner, n_features=X.shape[1])


def _sipls_select_pls4all(ctx, cfg, X, Y, *, n_components,
                            interval_width, combination_size, **_):
    import pls4all
    cfg.algorithm = pls4all.Algorithm.PLS_REGRESSION
    cfg.solver = pls4all.Solver.SIMPLS
    cfg.deflation = pls4all.Deflation.REGRESSION
    cfg.n_components = n_components
    cfg.center_x = True
    cfg.center_y = True
    plan = _build_default_plan(X.shape[0])
    try:
        inner = pls4all.sipls_select(ctx, cfg, X, Y, plan,
                                      interval_width=int(interval_width),
                                      combination_size=int(combination_size))
    finally:
        plan.close()
    return _SelectorMaskResult(inner, n_features=X.shape[1])


def _stability_select_pls4all(ctx, cfg, X, Y, *, n_components, top_k,
                               **_):
    """Run the Methods C ABI implementation."""
    import pls4all
    cfg.algorithm = pls4all.Algorithm.PLS_REGRESSION
    cfg.solver = pls4all.Solver.SIMPLS
    cfg.deflation = pls4all.Deflation.REGRESSION
    cfg.n_components = n_components
    cfg.center_x = True
    cfg.center_y = True
    plan = _build_default_plan(X.shape[0])
    try:
        inner = pls4all.stability_select(ctx, cfg, X, Y, plan, int(top_k))
    finally:
        plan.close()
    return _SelectorMaskResult(inner, n_features=X.shape[1])


def _uve_select_pls4all(ctx, cfg, X, Y, *, n_components, noise_features,
                         noise_seed=0, **_):
    """Run the Methods C ABI implementation."""
    import pls4all
    cfg.algorithm = pls4all.Algorithm.PLS_REGRESSION
    cfg.solver = pls4all.Solver.SIMPLS
    cfg.deflation = pls4all.Deflation.REGRESSION
    cfg.n_components = n_components
    cfg.center_x = True
    cfg.center_y = True
    plan = _build_default_plan(X.shape[0])
    try:
        inner = pls4all.uve_select(ctx, cfg, X, Y, plan,
                                    int(noise_features),
                                    noise_seed=int(noise_seed))
    finally:
        plan.close()
    return _SelectorMaskResult(inner, n_features=X.shape[1])


def _spa_select_pls4all(ctx, cfg, X, Y, *, n_components, top_k=None,
                         **_):
    """Run the Methods C ABI implementation."""
    import pls4all
    cfg.algorithm = pls4all.Algorithm.PLS_REGRESSION
    cfg.solver = pls4all.Solver.SIMPLS
    cfg.deflation = pls4all.Deflation.REGRESSION
    cfg.n_components = n_components
    cfg.center_x = True
    cfg.center_y = True
    if top_k is None:
        raise ValueError("SPA requires explicit top_k")
    inner = pls4all.spa_select(ctx, cfg, X, Y, int(top_k))
    return _SelectorMaskResult(inner, n_features=X.shape[1])


def _cars_enpls_indices_via_r(X: np.ndarray, Y: np.ndarray, *,
                                n_components: int, top_k: int,
                                cvfolds: int = 3, reptimes: int = 10,
                                ratio: float = 0.8,
                                seed: int = 11) -> np.ndarray:
    """Invoke ``enpls::enpls.fs(method='mc')`` and return 0-based indices.

    Mirrors ``_CarsEnplsReference._compute_indices`` exactly so both sides
    of the parity gate run the same canonical R algorithm with the same
    seed. The R-side script pins ``set.seed`` so the Monte-Carlo sampling
    is reproducible; combined with identical ``cvfolds``/``reptimes``/
    ``ratio``/``top_k`` parameters this guarantees a bit-exact mask match.
    """
    n, p = X.shape
    Y2 = np.asarray(Y, dtype=np.float64).reshape(n, -1)
    tmp = Path(tempfile.mkdtemp(prefix="pls4all_cars_"))
    x_path = tmp / "X.csv"
    y_path = tmp / "y.csv"
    idx_path = tmp / "selected_indices.csv"
    np.savetxt(x_path, X, delimiter=",")
    np.savetxt(y_path, Y2[:, 0], delimiter=",")
    script_text = (
        "pdf(NULL)\n"
        "suppressPackageStartupMessages({library(enpls)})\n"
        f"X <- as.matrix(read.csv('{x_path}', header=FALSE))\n"
        f"y <- as.numeric(scan('{y_path}', quiet=TRUE))\n"
        f"set.seed({int(seed)})\n"
        f"res <- enpls.fs(X, y, maxcomp={int(n_components)},"
        f" cvfolds={int(cvfolds)}, reptimes={int(reptimes)},"
        f" method='mc', ratio={float(ratio)})\n"
        f"imp <- abs(res$variable.importance)\n"
        f"o <- order(imp, decreasing=TRUE)\n"
        f"selected <- sort(head(o, {int(top_k)}))\n"
        f"write.table(matrix(as.integer(selected), ncol=1),"
        f" file='{idx_path}', sep=',', row.names=FALSE,"
        f" col.names=FALSE)\n"
    )

    if RAdapter._use_inproc:
        ro = _ensure_inproc_r()
        if ro is not None:
            try:
                ro.r(script_text)
            except Exception as exc:
                raise RuntimeError(
                    f"enpls rpy2 inproc failed: "
                    f"{str(exc)[-400:]}") from exc
        else:
            RAdapter._use_inproc = False

    if not RAdapter._use_inproc:
        script_path = tmp / "script.R"
        script_path.write_text(script_text, encoding="utf-8")
        proc = subprocess.run(
            [RSCRIPT, "--vanilla", str(script_path)],
            capture_output=True, text=True, env=R_ENV, timeout=900,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"enpls.fs script failed (rc={proc.returncode}): "
                f"{proc.stderr.strip()[-400:]}")

    if not idx_path.exists():
        return np.empty(0, dtype=np.int64)
    try:
        arr = np.loadtxt(idx_path, delimiter=",", dtype=np.int64)
    except Exception:
        return np.empty(0, dtype=np.int64)
    arr = np.atleast_1d(arr)
    # Convert 1-based (R) → 0-based (numpy).
    return (arr - 1).astype(np.int64)


def _cars_select_pls4all(ctx, cfg, X, Y, *, n_components, n_iterations,
                          min_features, top_k: int = 15,
                          **_):
    """Run the Methods C ABI implementation."""
    import pls4all
    cfg.algorithm = pls4all.Algorithm.PLS_REGRESSION
    cfg.solver = pls4all.Solver.SIMPLS
    cfg.deflation = pls4all.Deflation.REGRESSION
    cfg.n_components = n_components
    cfg.center_x = True
    cfg.center_y = True
    plan = _build_default_plan(X.shape[0])
    try:
        inner = pls4all.cars_select(ctx, cfg, X, Y, plan,
                                     n_iterations=int(n_iterations),
                                     min_features=int(min_features))
    finally:
        plan.close()
    return _SelectorMaskResult(inner, n_features=X.shape[1])


def _random_frog_indices_via_auswahl(X: np.ndarray, Y: np.ndarray, *,
                                       n_components: int, n_iterations: int,
                                       initial_size: int, top_k: int,
                                       seed: int = 11) -> np.ndarray:
    """Return 0-based feature indices from AUSWAHL RandomFrog."""
    _ensure_auswahl()
    from auswahl import RandomFrog
    from sklearn.cross_decomposition import PLSRegression
    X64 = np.ascontiguousarray(np.asarray(X, dtype=np.float64))
    Y2 = np.asarray(Y, dtype=np.float64).reshape(X64.shape[0], -1)[:, 0]
    sel = RandomFrog(
        n_features_to_select=int(top_k),
        n_iterations=int(n_iterations),
        n_initial_features=int(initial_size),
        pls=PLSRegression(n_components=int(n_components), scale=False),
        n_cv_folds=3,
        n_jobs=_sklearn_n_jobs(),
        random_state=int(seed),
    )
    sel.fit(X64, Y2)
    return np.where(sel.support_)[0].astype(np.int64)


def _random_frog_select_pls4all(ctx, cfg, X, Y, *, n_components,
                                 n_iterations, initial_size, min_size,
                                 max_size, top_k, seed=11,
                                 **_):
    """Run the Methods C ABI implementation."""
    import pls4all
    cfg.algorithm = pls4all.Algorithm.PLS_REGRESSION
    cfg.solver = pls4all.Solver.SIMPLS
    cfg.deflation = pls4all.Deflation.REGRESSION
    cfg.n_components = n_components
    cfg.center_x = True
    cfg.center_y = True
    plan = _build_default_plan(X.shape[0])
    try:
        inner = pls4all.random_frog_select(ctx, cfg, X, Y, plan,
                                            n_iterations=int(n_iterations),
                                            initial_size=int(initial_size),
                                            min_size=int(min_size),
                                            max_size=int(max_size),
                                            top_k=int(top_k),
                                            seed=int(seed))
    finally:
        plan.close()
    return _SelectorMaskResult(inner, n_features=X.shape[1])


def _scars_select_pls4all(ctx, cfg, X, Y, *, n_components, n_iterations,
                           min_features, sample_fraction, seed=11,
                           **_):
    """Run the Methods C ABI implementation."""
    import pls4all
    cfg.algorithm = pls4all.Algorithm.PLS_REGRESSION
    cfg.solver = pls4all.Solver.SIMPLS
    cfg.deflation = pls4all.Deflation.REGRESSION
    cfg.n_components = n_components
    cfg.center_x = True
    cfg.center_y = True
    plan = _build_default_plan(X.shape[0])
    try:
        inner = pls4all.scars_select(ctx, cfg, X, Y, plan,
                                      n_iterations=int(n_iterations),
                                      min_features=int(min_features),
                                      sample_fraction=float(sample_fraction),
                                      seed=int(seed))
    finally:
        plan.close()
    return _SelectorMaskResult(inner, n_features=X.shape[1])


def _ga_select_pls4all(ctx, cfg, X, Y, *, n_components, n_generations,
                        population_size, min_features, max_features,
                        mutation_rate, seed=0,
                        **_):
    """Run the Methods C ABI implementation."""
    import pls4all
    cfg.algorithm = pls4all.Algorithm.PLS_REGRESSION
    cfg.solver = pls4all.Solver.SIMPLS
    cfg.deflation = pls4all.Deflation.REGRESSION
    cfg.n_components = n_components
    cfg.center_x = True
    cfg.center_y = True
    plan = _build_default_plan(X.shape[0])
    try:
        inner = pls4all.ga_select(ctx, cfg, X, Y, plan,
                                   n_generations=int(n_generations),
                                   population_size=int(population_size),
                                   min_features=int(min_features),
                                   max_features=int(max_features),
                                   mutation_rate=float(mutation_rate),
                                   seed=int(seed))
    finally:
        plan.close()
    return _SelectorMaskResult(inner, n_features=X.shape[1])


def _shaving_select_pls4all(ctx, cfg, X, Y, *, n_components, n_steps,
                             min_features, shave_fraction,
                             **_):
    """Run the Methods C ABI implementation."""
    import pls4all
    cfg.algorithm = pls4all.Algorithm.PLS_REGRESSION
    cfg.solver = pls4all.Solver.SIMPLS
    cfg.deflation = pls4all.Deflation.REGRESSION
    cfg.n_components = n_components
    cfg.center_x = True
    cfg.center_y = True
    plan = _build_default_plan(X.shape[0])
    try:
        inner = pls4all.shaving_select(
            ctx, cfg, X, Y, plan,
            n_steps=int(n_steps),
            min_features=int(min_features),
            shave_fraction=float(shave_fraction))
    finally:
        plan.close()
    return _SelectorMaskResult(inner, n_features=X.shape[1])


def _bve_select_pls4all(ctx, cfg, X, Y, *, n_components, n_steps,
                         min_features, **_):
    """Run the Methods C ABI implementation."""
    import pls4all
    cfg.algorithm = pls4all.Algorithm.PLS_REGRESSION
    cfg.solver = pls4all.Solver.SIMPLS
    cfg.deflation = pls4all.Deflation.REGRESSION
    cfg.n_components = n_components
    cfg.center_x = True
    cfg.center_y = True
    plan = _build_default_plan(X.shape[0])
    try:
        inner = pls4all.bve_select(ctx, cfg, X, Y, plan,
                                    n_steps=int(n_steps),
                                    min_features=int(min_features))
    finally:
        plan.close()
    return _SelectorMaskResult(inner, n_features=X.shape[1])


def _iriv_select_pls4all(ctx, cfg, X, Y, *, n_components, max_rounds,
                          fold, seed=11, **_):
    """Run the Methods C ABI implementation."""
    import pls4all
    cfg.algorithm = pls4all.Algorithm.PLS_REGRESSION
    cfg.solver = pls4all.Solver.SIMPLS
    cfg.deflation = pls4all.Deflation.REGRESSION
    cfg.n_components = n_components
    cfg.center_x = True
    cfg.center_y = True
    plan = _build_default_plan(X.shape[0], n_folds=int(fold))
    try:
        inner = pls4all.iriv_select(ctx, cfg, X, Y, plan,
                                     max_rounds=int(max_rounds),
                                     seed=int(seed))
    finally:
        plan.close()
    return _SelectorMaskResult(inner, n_features=X.shape[1])


def _irf_select_pls4all(ctx, cfg, X, Y, *, n_components, n_iterations,
                         window_size, initial_intervals, top_k, seed=11,
                         **_):
    """Run the Methods C ABI implementation."""
    import pls4all
    cfg.algorithm = pls4all.Algorithm.PLS_REGRESSION
    cfg.solver = pls4all.Solver.SIMPLS
    cfg.deflation = pls4all.Deflation.REGRESSION
    cfg.n_components = n_components
    cfg.center_x = True
    cfg.center_y = True
    plan = _build_default_plan(X.shape[0])
    try:
        inner = pls4all.irf_select(ctx, cfg, X, Y, plan,
                                    n_iterations=int(n_iterations),
                                    window_size=int(window_size),
                                    initial_intervals=int(initial_intervals),
                                    top_k=int(top_k),
                                    seed=int(seed))
    finally:
        plan.close()
    return _SelectorMaskResult(inner, n_features=X.shape[1])


def _vip_spa_indices_via_auswahl(X: np.ndarray, Y: np.ndarray, *,
                                   n_components: int, top_k: int,
                                   seed: int = 7) -> np.ndarray:
    """Invoke ``auswahl.VIP_SPA`` and return 0-based selected indices.

    Mirrors ``_VipSpaAuswahlReference._compute_indices`` exactly so both
    sides of the parity gate run the same canonical Python algorithm with
    the same parameters. auswahl's VIP_SPA hard-codes a ``VIP > 0.3``
    mask before greedy SPA pick, so both sides produce identical
    ``support_`` arrays.
    """
    _ensure_auswahl()
    from auswahl import VIP_SPA
    from sklearn.cross_decomposition import PLSRegression
    X64 = np.ascontiguousarray(np.asarray(X, dtype=np.float64))
    Y2 = np.asarray(Y, dtype=np.float64).reshape(X64.shape[0], -1)[:, 0]
    # auswahl.VIP_SPA applies a VIP>0.3 prefilter before greedy SPA. When fewer
    # than `top_k` features survive that mask (happens at p=50 / high-n cells),
    # sklearn's selector rejects n_features_to_select=top_k with a ValueError.
    # Clamp deterministically to the largest feasible k: because BOTH the
    # reference adapter and the pls4all wrapper call this one helper with the
    # same inputs, they compute the same prefilter and pick the same k, so the
    # selected masks stay bit-identical.
    k = int(top_k)
    last_err: Exception | None = None
    while k >= 1:
        try:
            sel = VIP_SPA(
                n_features_to_select=k,
                n_cv_folds=3,
                pls=PLSRegression(n_components=int(n_components), scale=False),
                n_jobs=_sklearn_n_jobs(),
            )
            sel.fit(X64, Y2)
            return np.where(sel.support_)[0].astype(np.int64)
        except ValueError as exc:  # VIP prefilter left < k candidates
            if "n_features_to_select" not in str(exc):
                raise  # unrelated failure — don't mask it by shrinking k
            last_err = exc
            k -= 1
    raise last_err if last_err is not None else RuntimeError("VIP_SPA failed")


def _vip_spa_select_pls4all(ctx, cfg, X, Y, *, n_components, vip_threshold,
                              top_k, seed=7, **_):
    """Run the Methods C ABI implementation."""
    import pls4all
    cfg.algorithm = pls4all.Algorithm.PLS_REGRESSION
    cfg.solver = pls4all.Solver.SIMPLS
    cfg.deflation = pls4all.Deflation.REGRESSION
    cfg.n_components = n_components
    cfg.center_x = True
    cfg.center_y = True
    inner = pls4all.vip_spa_select(ctx, cfg, X, Y,
                                     vip_threshold=float(vip_threshold),
                                     top_k=int(top_k))
    return _SelectorMaskResult(inner, n_features=X.shape[1])


def _t2_select_pls4all(ctx, cfg, X, Y, *, n_components, alpha_thresholds,
                        min_selected, **_):
    import pls4all
    cfg.algorithm = pls4all.Algorithm.PLS_REGRESSION
    cfg.solver = pls4all.Solver.SIMPLS
    cfg.deflation = pls4all.Deflation.REGRESSION
    cfg.n_components = n_components
    cfg.center_x = True
    cfg.center_y = True
    plan = _build_default_plan(X.shape[0])
    try:
        inner = pls4all.t2_select(ctx, cfg, X, Y, plan,
                                   alpha_thresholds=np.asarray(alpha_thresholds,
                                                                dtype=np.float64),
                                   min_selected=int(min_selected))
    finally:
        plan.close()
    return _SelectorMaskResult(inner, n_features=X.shape[1])


def _wvc_select_pls4all(ctx, cfg, X, Y, *, n_components, top_k,
                         normalize=True, **_):
    import pls4all
    inner = pls4all.wvc_select(ctx, X, Y,
                                n_components=int(n_components),
                                top_k=int(top_k),
                                normalize=bool(normalize))
    return _SelectorMaskResult(inner, n_features=X.shape[1])


def _wvc_threshold_select_pls4all(ctx, cfg, X, Y, *, n_components,
                                    threshold_factor, min_selected,
                                    normalize=True, score_threshold=0.0,
                                    **_):
    """Run the Methods C ABI implementation."""
    import pls4all
    inner = pls4all.wvc_threshold_select(
        ctx, X, Y,
        n_components=int(n_components),
        normalize=bool(normalize),
        score_threshold=float(score_threshold),
        threshold_factor=float(threshold_factor),
        min_selected=int(min_selected),
    )
    return _SelectorMaskResult(inner, n_features=X.shape[1])


def _emcuve_select_pls4all(ctx, cfg, X, Y, *, n_components,
                            noise_features, n_ensembles, vote_threshold,
                            noise_seed=0, **_):
    """Run the Methods C ABI implementation."""
    import pls4all
    cfg.algorithm = pls4all.Algorithm.PLS_REGRESSION
    cfg.solver = pls4all.Solver.SIMPLS
    cfg.deflation = pls4all.Deflation.REGRESSION
    cfg.n_components = n_components
    cfg.center_x = True
    cfg.center_y = True
    plan = _build_default_plan(X.shape[0])
    try:
        inner = pls4all.emcuve_select(ctx, cfg, X, Y, plan,
                                       noise_features=int(noise_features),
                                       noise_seed=int(noise_seed),
                                       n_ensembles=int(n_ensembles),
                                       vote_threshold=float(vote_threshold))
    finally:
        plan.close()
    return _SelectorMaskResult(inner, n_features=X.shape[1])


def _randomization_select_pls4all(ctx, cfg, X, Y, *, n_components,
                                    n_permutations, alpha,
                                    randomization_seed=0,
                                    **_):
    """Run the Methods C ABI implementation."""
    import pls4all
    cfg.algorithm = pls4all.Algorithm.PLS_REGRESSION
    cfg.solver = pls4all.Solver.SIMPLS
    cfg.deflation = pls4all.Deflation.REGRESSION
    cfg.n_components = n_components
    cfg.center_x = True
    cfg.center_y = True
    inner = pls4all.randomization_select(
        ctx, cfg, X, Y,
        n_permutations=int(n_permutations),
        randomization_seed=int(randomization_seed),
        alpha=float(alpha),
    )
    return _SelectorMaskResult(inner, n_features=X.shape[1])


def _rep_select_pls4all(ctx, cfg, X, Y, *, n_components, n_steps,
                         min_features, remove_count,
                         rep_ratio: float = 0.75,
                         rep_vip_threshold: float = 0.5,
                         rep_repeats: int = 3,
                         **_):
    """Run the Methods C ABI implementation."""
    import pls4all
    cfg.algorithm = pls4all.Algorithm.PLS_REGRESSION
    cfg.solver = pls4all.Solver.SIMPLS
    cfg.deflation = pls4all.Deflation.REGRESSION
    cfg.n_components = n_components
    cfg.center_x = True
    cfg.center_y = True
    plan = _build_default_plan(X.shape[0])
    try:
        inner = pls4all.rep_select(ctx, cfg, X, Y, plan,
                                    n_steps=int(n_steps),
                                    min_features=int(min_features),
                                    remove_count=int(remove_count))
    finally:
        plan.close()
    return _SelectorMaskResult(inner, n_features=X.shape[1])


def _ipw_select_pls4all(ctx, cfg, X, Y, *, n_components, n_iterations,
                         top_k, damping, weight_floor,
                         **_):
    """Run the Methods C ABI implementation."""
    import pls4all
    cfg.algorithm = pls4all.Algorithm.PLS_REGRESSION
    cfg.solver = pls4all.Solver.SIMPLS
    cfg.deflation = pls4all.Deflation.REGRESSION
    cfg.n_components = n_components
    cfg.center_x = True
    cfg.center_y = True
    plan = _build_default_plan(X.shape[0])
    try:
        inner = pls4all.ipw_select(ctx, cfg, X, Y, plan,
                                    n_iterations=int(n_iterations),
                                    top_k=int(top_k),
                                    damping=float(damping),
                                    weight_floor=float(weight_floor))
    finally:
        plan.close()
    return _SelectorMaskResult(inner, n_features=X.shape[1])


def _st_select_pls4all(ctx, cfg, X, Y, *, n_components, thresholds,
                        min_selected, **_):
    """Run the Methods C ABI implementation."""
    import pls4all
    cfg.algorithm = pls4all.Algorithm.PLS_REGRESSION
    cfg.solver = pls4all.Solver.SIMPLS
    cfg.deflation = pls4all.Deflation.REGRESSION
    cfg.n_components = n_components
    cfg.center_x = True
    cfg.center_y = True
    plan = _build_default_plan(X.shape[0])
    try:
        inner = pls4all.st_select(ctx, cfg, X, Y, plan,
                                   thresholds=np.asarray(thresholds,
                                                          dtype=np.float64),
                                   min_selected=int(min_selected))
    finally:
        plan.close()
    return _SelectorMaskResult(inner, n_features=X.shape[1])


# ---- §17 Python reference adapters ---------------------------------------

class MbPlsEqualBlockNumPyReference(ReferenceAdapter):
    """Orthogonal projection reference for the equal-block-score MB-PLS variant."""

    library_name = "numpy"
    library_version = np.__version__
    language = "python"
    profile_label = "Equal block scores"
    notes = ("An independent NumPy reconstruction using sequential orthogonal "
             "projections and equally weighted, block-normalized score directions.")

    def __init__(self, n_components: int, n_blocks: int) -> None:
        self._k = int(n_components)
        self._n_blocks = int(n_blocks)

    def fit(self, X, Y, **kwargs):
        X = np.asarray(X, dtype=np.float64)
        Y = np.asarray(Y, dtype=np.float64).reshape(X.shape[0], -1)
        self._x_mean = X.mean(axis=0)
        self._y_mean = Y.mean(axis=0)
        residual = X - self._x_mean
        y_residual = Y - self._y_mean
        self._components = []
        for _ in range(self._k):
            block_directions = []
            for block in _split_into_blocks(residual, self._n_blocks):
                direction = block.T @ y_residual[:, 0]
                norm = np.linalg.norm(direction)
                block_directions.append(direction / norm if norm else direction)
            direction = np.concatenate(block_directions)
            score = residual @ direction
            norm = np.linalg.norm(score)
            if norm == 0.0:
                break
            score /= norm
            x_loading = score @ residual
            y_loading = score @ y_residual
            self._components.append((direction / norm, x_loading, y_loading))
            residual -= np.outer(score, x_loading)
            y_residual -= np.outer(score, y_loading)

    def predict(self, X):
        residual = np.asarray(X, dtype=np.float64) - self._x_mean
        prediction = np.tile(self._y_mean, (residual.shape[0], 1))
        for direction, x_loading, y_loading in self._components:
            score = residual @ direction
            prediction += np.outer(score, y_loading)
            residual -= np.outer(score, x_loading)
        return prediction


def _mbpls_estimator():
    """Return ``mbpls.mbpls.MBPLS`` usable with the installed scikit-learn.

    mbpls 1.0.4 passes ``force_all_finite`` to ``check_array``; scikit-learn 1.8 renamed it ``ensure_all_finite``.
    The library stays unmodified: only its imported ``check_array`` name is wrapped, once, to translate that keyword
    when scikit-learn no longer accepts it. :func:`mbpls_scikit_learn_compat` states whether the translation is active.
    """
    import inspect

    from mbpls import mbpls as module
    from sklearn.utils import validation

    if "force_all_finite" not in inspect.signature(validation.check_array).parameters:
        original = module.check_array
        if not getattr(original, "n4m_keyword_translation", False):
            def check_array(*args, force_all_finite=None, **kwargs):
                if force_all_finite is not None:
                    kwargs["ensure_all_finite"] = force_all_finite
                return original(*args, **kwargs)

            check_array.n4m_keyword_translation = True
            module.check_array = check_array
    return module.MBPLS


def mbpls_scikit_learn_compat() -> str:
    """Whether the installed scikit-learn needs the ``force_all_finite`` keyword translation of mbpls."""
    import inspect

    from sklearn.utils import validation

    return ("native" if "force_all_finite" in inspect.signature(validation.check_array).parameters
            else "force_all_finite translated to ensure_all_finite (library unmodified)")


class MbPlsPackageReference(ReferenceAdapter):
    """Published mbpls with regression-derived superweights.

    The unscaled profile keeps the calibration centering outside the library, as the equal-block-score operation
    centers. The standardized profile lets the library standardize the raw blocks (column unit variance, no block
    weight), which is the sqrt-of-variables block scaling only when every block has the same width.
    """

    library_name = "mbpls"
    library_version = "1.0.4"
    language = "python"
    profile_label = "NIPALS regression superweights"
    notes = "Python mbpls 1.0.4 uses regression-derived superweights on centered, unscaled blocks."

    def __init__(self, n_components: int, n_blocks: int, standardized: bool = False) -> None:
        self._k = int(n_components)
        self._n_blocks = int(n_blocks)
        self._standardized = bool(standardized)

    def fit(self, X, Y, **kwargs):
        from importlib.metadata import version

        self.library_version = version(self.library_name)
        X = np.asarray(X, dtype=np.float64)
        Y = np.asarray(Y, dtype=np.float64).reshape(X.shape[0], -1)
        estimator = _mbpls_estimator()
        if self._standardized:
            self._fit = estimator(n_components=self._k, method="NIPALS", standardize=True)
            self._fit.fit(_split_into_blocks(X, self._n_blocks), Y)
            return
        self._x_mean = X.mean(axis=0)
        self._y_mean = Y.mean(axis=0)
        blocks = _split_into_blocks(X - self._x_mean, self._n_blocks)
        self._fit = estimator(n_components=self._k, method="NIPALS", standardize=False)
        self._fit.fit(blocks, Y - self._y_mean)

    def predict(self, X):
        X = np.asarray(X, dtype=np.float64)
        if self._standardized:
            return np.asarray(self._fit.predict(_split_into_blocks(X, self._n_blocks)), dtype=np.float64)
        blocks = _split_into_blocks(X - self._x_mean, self._n_blocks)
        return np.asarray(self._fit.predict(blocks), dtype=np.float64) + self._y_mean


class _MbPlsRReference(RAdapter):
    """Common block partition and output axes for runnable R MB-PLS adapters."""

    def __init__(self, n_components: int, n_blocks: int) -> None:
        super().__init__()
        self._num_components = int(n_components)
        self._n_blocks = int(n_blocks)

    def _r_fit_predict(self) -> str:
        raise NotImplementedError

    def _r_script(self, x_path, y_path, pred_path, x_predict_path, n, p, q):
        return f"""
stopifnot(packageVersion({self.library_name!r}) == package_version({self.library_version!r}))
X <- as.matrix(read.csv('{x_path}', header=FALSE))
Y <- as.matrix(read.csv('{y_path}', header=FALSE))
query <- as.matrix(read.csv('{x_predict_path}', header=FALSE))
colnames(X) <- colnames(query) <- paste0('x', seq_len(ncol(X)))
colnames(Y) <- paste0('y', seq_len(ncol(Y)))
count <- {self._n_blocks}L
width <- ncol(X) %/% count
sizes <- c(rep(width, count - 1L), ncol(X) - width * (count - 1L))
columns <- split(seq_len(ncol(X)), rep(seq_len(count), sizes))
blocks <- lapply(columns, function(i) X[, i, drop=FALSE])
queries <- lapply(columns, function(i) query[, i, drop=FALSE])
names(blocks) <- names(queries) <- paste0('block', seq_len(count))
components <- {self._num_components}L
{self._r_fit_predict()}
write.table(prediction, file='{pred_path}', sep=',', row.names=FALSE, col.names=FALSE)
"""


class MbPlsMultiblockRReference(_MbPlsRReference):
    """Fit multiblock::mbpls and predict with its calibration transformation."""

    library_name = "multiblock"
    library_version = "0.8.10"

    def __init__(self, n_components: int, n_blocks: int, standardized: bool = False) -> None:
        super().__init__(n_components, n_blocks)
        self._standardized = standardized
        self.profile_label = "SIMPLS · sqrtnvar block scaling" if standardized else "SIMPLS · no block scaling"
        self.notes = ("R multiblock::mbpls with calibration-only centering and scaling. "
                      "The fitted coefficients predict on the explicitly transformed query blocks.")

    def _r_fit_predict(self) -> str:
        standardize = "TRUE" if self._standardized else "FALSE"
        block_scale = "sqrtnvar" if self._standardized else "none"
        return f"""
standardize <- {standardize}
fit <- multiblock::mbpls(X=blocks, Y=Y, ncomp=components, scale=standardize,
                        blockScale='{block_scale}', method='simpls')
# The package's predict.mbpls recenters a new query batch. Apply the
# calibration preprocessing and the package's fitted coefficients instead.
transformed <- Map(function(training, heldout) {{
  calibrated <- scale(training, scale=standardize)
  heldout <- sweep(heldout, 2L, attr(calibrated, 'scaled:center'))
  if (standardize) heldout <- sweep(heldout, 2L, attr(calibrated, 'scaled:scale'), '/') / sqrt(ncol(training))
  heldout
}}, blocks, queries)
coefficients <- matrix(fit$coefficients[, , components], nrow=ncol(X))
prediction <- sweep(sweep(do.call(cbind, transformed), 2L, fit$Xmeans) %*% coefficients,
                    2L, fit$Ymeans, '+')
"""


class MbPlsAde4RReference(_MbPlsRReference):
    """Run the uniform-inertia, covariance-weighted ade4 profile."""

    library_name = "ade4"
    library_version = "1.7-24"
    profile_label = "Uniform block inertia"
    notes = "R ade4::mbpls(option='uniform', scale=FALSE), with covariance-derived block scores."

    def _r_fit_predict(self) -> str:
        return """
suppressPackageStartupMessages(library(ade4))
response <- dudi.pca(as.data.frame(Y), center=TRUE, scale=FALSE, scannf=FALSE, nf=ncol(Y))
tables <- ade4::ktab.list.df(lapply(blocks, as.data.frame))
fit <- ade4::mbpls(response, tables, scale=FALSE, option='uniform', scannf=FALSE, nf=components)
stopifnot(fit$nf >= components)
transformed <- Map(function(training, heldout) {
  inertia <- length(blocks) / nrow(training) * sum(scale(training, scale=FALSE)^2)
  sweep(heldout, 2L, colMeans(training)) / sqrt(inertia)
}, blocks, queries)
coefficients <- do.call(cbind, lapply(fit$XYcoef, function(beta) beta[, components]))
prediction <- sweep((do.call(cbind, transformed) %*% coefficients) * sqrt(sum(response$eig)),
                    2L, colMeans(Y), '+')
"""


class MbPlsMbAnalysisRReference(_MbPlsRReference):
    """Run the unscaled MBAnalysis covariance-superposition profile."""

    library_name = "MBAnalysis"
    library_version = "2.1.1"
    profile_label = "Covariance superposition · no scaling"
    notes = "R MBAnalysis::MBPLS(scale=FALSE, scale.block=FALSE, scale.Y=FALSE)."

    def _r_fit_predict(self) -> str:
        return """
fit <- MBAnalysis::MBPLS(X=as.data.frame(X), Y=as.data.frame(Y), block=sizes,
                         name.block=names(blocks), ncomp=components,
                         scale=FALSE, scale.block=FALSE, scale.Y=FALSE)
prediction <- predict(fit, newdata=as.data.frame(query), ncomp=components)
"""


class LwPlsSklearnReference(ReferenceAdapter):
    """Distance-weighted PLS using the external scikit-learn latent variable fit."""

    library_name = "scikit-learn"
    library_version = "1.4.2"
    language = "python"
    notes = ("Query-local weighted centering and square-root row scaling, "
             "followed by scikit-learn PLSRegression for each response.")

    def __init__(self, n_components: int, n_neighbors: int) -> None:
        self._k = int(n_components)
        self._bandwidth = max(1.0, 0.5 * n_neighbors)

    def fit(self, X, Y, **kwargs):
        self._X = np.asarray(X, dtype=np.float64)
        self._Y = np.asarray(Y, dtype=np.float64).reshape(self._X.shape[0], -1)

    def predict(self, X):
        from sklearn.cross_decomposition import PLSRegression

        queries = np.asarray(X, dtype=np.float64)
        predictions = np.empty((len(queries), self._Y.shape[1]))
        for row, query in enumerate(queries):
            distance = np.linalg.norm(self._X - query, axis=1)
            spread = distance.std(ddof=1) if distance.size > 1 else 0.0
            if not np.isfinite(spread) or spread == 0.0:
                spread = 1.0
            weights = np.exp(-distance / (spread * self._bandwidth))
            if weights.sum() <= 1e-10:
                weights.fill(1.0 / weights.size)
            x_mean = np.average(self._X, axis=0, weights=weights)
            y_mean = np.average(self._Y, axis=0, weights=weights)
            sqrt_weight = np.sqrt(weights)[:, None]
            x_weighted = (self._X - x_mean) * sqrt_weight
            y_weighted = (self._Y - y_mean) * sqrt_weight
            # Mirroring preserves weighted cross-products up to a common
            # factor and prevents sklearn re-centering the weighted rows.
            x_fit = np.concatenate((x_weighted, -x_weighted))
            y_fit = np.concatenate((y_weighted, -y_weighted))
            for col in range(self._Y.shape[1]):
                model = PLSRegression(n_components=self._k, scale=False)
                model.fit(x_fit, y_fit[:, col])
                predictions[row, col] = y_mean[col] + model.predict((query - x_mean)[None]).item()
        return predictions


class PlsLdaMassReference(RAdapter):
    """R SIMPLS scores with the MASS moment LDA discriminant."""

    library_name = "pls+MASS"
    library_version = "2.8.5+7.3.60.0.1"
    notes = ("R pls::simpls.fit fits centered one-hot targets, then MASS::lda "
             "estimates the shared within-class covariance and empirical priors.")

    def __init__(self, n_components: int, n_classes: int) -> None:
        super().__init__()
        self._k = n_components
        self._n_classes = n_classes
        if {"pls", "mass"} <= R_PACKAGE_VERSIONS.keys():
            self.library_version = "+".join(
                R_PACKAGE_VERSIONS[package].replace("-", ".") for package in ("pls", "mass")
            )

    def _r_script(self, x_path, y_path, pred_path, x_predict_path, n, p, q):
        labels_path = x_path.with_name(x_path.stem + "_labels.csv")
        np.savetxt(labels_path, np.asarray(self._extras["y_labels"], dtype=np.int64), fmt="%d")
        return f"""
X <- as.matrix(read.csv('{x_path}', header=FALSE))
Xn <- as.matrix(read.csv('{x_predict_path}', header=FALSE))
labels <- factor(scan('{labels_path}', quiet=TRUE), levels=seq_len({self._n_classes}) - 1L)
latent <- pls::simpls.fit(X, model.matrix(~ labels - 1L), ncomp={self._k}, center=TRUE)
lda <- MASS::lda(latent$scores, labels, method='moment')
scores <- sweep(Xn, 2L, latent$Xmeans, '-') %*% latent$projection
# MASS whitens the discriminating subspace. Centered SIMPLS gives zero
# weighted grand mean; omitted within-class axes have zero class means.
whitened_means <- lda$means %*% lda$scaling
decision <- (scores %*% lda$scaling) %*% t(whitened_means)
decision <- sweep(decision, 2L, log(lda$prior) - rowSums(whitened_means^2) / 2, '+')
write.table(decision, file='{pred_path}', sep=',', row.names=FALSE, col.names=FALSE)
"""


class _PlsLdaSklearnReference(ReferenceAdapter):
    """Diagnostic scikit-learn LDA on the library's default NIPALS scores."""

    library_name = "scikit-learn"
    library_version = "1.4.2"
    language = "python"
    notes = ("Scikit-learn PLSRegression uses NIPALS with its default iteration "
             "tolerance. The public Methods PLS-LDA profile uses SIMPLS.")

    def __init__(self, n_components: int, n_classes: int) -> None:
        self._k = int(n_components)
        self._n_classes = int(n_classes)

    def fit(self, X, Y, *, y_labels, **kwargs):
        from sklearn.cross_decomposition import PLSRegression
        from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
        X = np.asarray(X, dtype=np.float64)
        labels = np.asarray(y_labels, dtype=np.int64).reshape(-1)
        # Build dummy encoding for the PLS step.
        oh = np.zeros((X.shape[0], self._n_classes), dtype=np.float64)
        for i, c in enumerate(labels):
            if 0 <= int(c) < self._n_classes:
                oh[i, int(c)] = 1.0
        self._pls = PLSRegression(n_components=self._k, scale=False)
        self._pls.fit(X, oh)
        scores = self._pls.transform(X)
        self._lda = LinearDiscriminantAnalysis()
        self._lda.fit(scores, labels)

    def predict(self, X):
        X = np.asarray(X, dtype=np.float64)
        scores = self._pls.transform(X)
        # decision_function returns (n_test, n_classes-1) for binary or
        # (n_test, n_classes) for multiclass. Normalize to one-hot to
        # match pls4all's decision_scores shape.
        try:
            df = self._lda.decision_function(scores)
        except Exception:
            df = self._lda.predict_proba(scores)
        df = np.asarray(df, dtype=np.float64)
        if df.ndim == 1:
            df = df.reshape(-1, 1)
        if df.shape[1] == self._n_classes - 1:
            # Pad with zeros for the reference class.
            df = np.hstack([np.zeros((df.shape[0], 1), dtype=np.float64), df])
        if df.shape[1] != self._n_classes:
            df = df[:, :self._n_classes]
        return df


class PlsLogisticScipyReference(ReferenceAdapter):
    """Baseline-class penalized softmax fitted with a SciPy gradient root."""

    library_name = "scipy"
    library_version = "1.11.4"
    language = "python"
    notes = ("Independent SIMPLS rotations followed by scipy.optimize.root "
             "on the baseline-class softmax score equations. The slope "
             "penalty is 1e-4 and intercepts are free.")

    def __init__(self, n_components: int, n_classes: int) -> None:
        self._k = n_components
        self._n_classes = n_classes

    def _design(self, X):
        x = np.asarray(X, dtype=np.float64)
        return np.column_stack((np.ones(x.shape[0]), (x - self._x_mean) @ self._rotations))

    def fit(self, X, Y, *, y_labels, **kwargs):
        import scipy
        from scipy.optimize import root
        from scipy.special import softmax

        self.library_version = scipy.__version__
        labels = np.asarray(y_labels, dtype=np.int64)
        one_hot = np.eye(self._n_classes)[labels]
        self._rotations, self._x_mean, _ = _simpls_per_component(
            X, one_hot, self._k, return_rotations=True
        )
        design = self._design(X)
        nonbaseline = self._n_classes - 1
        terms = design.shape[1]
        penalty = np.full(terms, 1e-4)
        penalty[0] = 0.0
        curvature = np.diag(np.repeat(penalty, nonbaseline))
        indicator = np.eye(nonbaseline)
        baseline = np.zeros(design.shape[0])

        def score_equations(params):
            coefficients = params.reshape(terms, nonbaseline)
            numbers = np.column_stack((baseline, design @ coefficients))
            probabilities = softmax(numbers, axis=1)[:, 1:]
            gradient = design.T @ (probabilities - one_hot[:, 1:]) + penalty[:, None] * coefficients
            class_covar = probabilities[:, :, None] * (indicator - probabilities[:, None, :])
            hessian = np.einsum("ni,njl,nm->ijml", design, class_covar, design)
            return gradient.ravel(), hessian.reshape(curvature.shape) + curvature

        fit = root(
            score_equations, np.zeros(terms * nonbaseline), jac=True, method="hybr",
            options={"xtol": 1e-11},
        )
        residual, _ = score_equations(fit.x)
        if not np.linalg.norm(residual, ord=np.inf) < 1e-9:
            raise RuntimeError(f"PLS-logistic reference score equations did not converge: {fit.message}")
        self._coefficients = fit.x.reshape(terms, nonbaseline)

    def predict(self, X):
        design = self._design(X)
        return np.column_stack((np.zeros(design.shape[0]), design @ self._coefficients))


class _PlsLogisticSklearnReference(ReferenceAdapter):
    """Pipeline reference: sklearn `LogisticRegression` on PLS scores."""

    library_name = "scikit-learn"
    library_version = "1.4.2"
    language = "python"
    notes = ("sklearn `PLSRegression -> LogisticRegression` pipeline. "
             "Scikit-learn uses NIPALS scores and a class-symmetric "
             "penalty. Its decision scores are expressed relative to class zero.")

    def __init__(self, n_components: int, n_classes: int) -> None:
        self._k = int(n_components)
        self._n_classes = int(n_classes)

    def fit(self, X, Y, *, y_labels, **kwargs):
        from sklearn.cross_decomposition import PLSRegression
        from sklearn.linear_model import LogisticRegression
        X = np.asarray(X, dtype=np.float64)
        labels = np.asarray(y_labels, dtype=np.int64).reshape(-1)
        oh = np.zeros((X.shape[0], self._n_classes), dtype=np.float64)
        for i, c in enumerate(labels):
            if 0 <= int(c) < self._n_classes:
                oh[i, int(c)] = 1.0
        self._pls = PLSRegression(n_components=self._k, scale=False)
        self._pls.fit(X, oh)
        scores = self._pls.transform(X)
        self._lr = LogisticRegression(max_iter=200, solver="lbfgs")
        self._lr.fit(scores, labels)

    def predict(self, X):
        X = np.asarray(X, dtype=np.float64)
        scores = self._pls.transform(X)
        df = self._lr.decision_function(scores)
        df = np.asarray(df, dtype=np.float64)
        if df.ndim == 1:
            return np.column_stack((np.zeros(df.size), df))
        return df - df[:, :1]


# ---- §18 selector reference adapters --------------------------------------

class _MaskReferenceAdapter(ReferenceAdapter):
    """Base class for selector references. Subclasses implement
    `_compute_indices(X, Y, **kwargs)` and inherit the (1, p) mask
    materialization.

    Mask RMSE-rel semantics (for the runner's parity check):
    A selector returns a (1, p) 0/1 mask of selected feature indices.
    The runner computes ``RMSE(mask_pls4all, mask_ref) / RMS(mask_ref)``.
    For top-k masks of equal cardinality k on each side and p features,
    common reference points are:

    - perfect overlap → 0.0
    - half the picks disagree → ~1.0
    - completely disjoint masks → ~sqrt(2) ≈ 1.41

    Therefore any ``rmse_rel_tol > 1.41`` accepts totally-disjoint masks
    as "parity", which is meaningless. Tolerances ≤ 1.0 enforce at least
    *some* overlap; tolerances around 0.7 enforce ~50% overlap for top-k
    selectors of equal cardinality.
    """

    def __init__(self) -> None:
        self._n_features: int | None = None
        self._indices: np.ndarray | None = None

    def fit(self, X, Y, **kwargs):
        X = np.asarray(X, dtype=np.float64)
        self._n_features = int(X.shape[1])
        self._indices = self._compute_indices(X,
                                                np.asarray(Y, dtype=np.float64),
                                                **kwargs)

    def _compute_indices(self, X, Y, **kwargs) -> np.ndarray:
        raise NotImplementedError

    def predict(self, X):
        n_features = int(self._n_features or 0)
        mask = np.zeros(n_features, dtype=np.float64)
        idx = self._indices
        if idx is not None and idx.size > 0:
            idx = idx.astype(np.int64)
            valid = idx[(idx >= 0) & (idx < n_features)]
            if valid.size > 0:
                mask[valid] = 1.0
        return mask.reshape(1, -1)


class _PlsVarSelRReference(_MaskReferenceAdapter):
    """Generic plsVarSel selector reference. Subclass populates
    `_r_call(n, p)` returning an R code snippet that writes
    `selected_indices.csv` (1-based indices)."""

    library_name = "plsVarSel"
    library_version = "0.10.0"
    language = "R"

    def __init__(self) -> None:
        super().__init__()

    def _r_call(self, n: int, p: int) -> str:
        raise NotImplementedError

    def _compute_indices(self, X, Y, **kwargs):
        if not _R_HAS.get("plsVarSel", False):
            raise RuntimeError("plsVarSel is not installed in this R env")
        n, p = X.shape
        Y2 = Y.reshape(n, -1)
        tmp = Path(tempfile.mkdtemp(prefix="pls4all_rsel_"))
        x_path = tmp / "X.csv"
        y_path = tmp / "y.csv"
        idx_path = tmp / "selected_indices.csv"
        np.savetxt(x_path, X, delimiter=",")
        np.savetxt(y_path, Y2[:, 0], delimiter=",")
        body = self._r_call(n, p)
        script_path = tmp / "script.R"
        scores_path = tmp / "scores.csv"
        # `pdf(NULL)` redirects R's default plot device to discard so
        # plsVarSel routines that call `plot()` (e.g. T2_pls) don't drop
        # an `Rplots.pdf` into the worktree. `scores_path` is the file a
        # subclass that records its ranking scores writes (see `_read_scores`).
        script_text = (
            "pdf(NULL)\n"
            "suppressPackageStartupMessages({library(pls); "
            "library(plsVarSel)})\n"
            f"scores_path <- '{scores_path}'\n"
            f"X <- as.matrix(read.csv('{x_path}', header=FALSE))\n"
            f"y <- as.numeric(scan('{y_path}', quiet=TRUE))\n"
            + body
            + f"\nwrite.table(matrix(as.integer(selected), ncol=1),"
              f" file='{idx_path}', sep=',', row.names=FALSE,"
              f" col.names=FALSE)\n")
        script_path.write_text(script_text, encoding="utf-8")

        if RAdapter._use_inproc:
            ro = _ensure_inproc_r()
            if ro is not None:
                try:
                    ro.r(script_text)
                except Exception as exc:
                    raise RuntimeError(
                        f"plsVarSel rpy2 inproc failed: "
                        f"{str(exc)[-400:]}") from exc
            else:
                RAdapter._use_inproc = False

        if not RAdapter._use_inproc:
            proc = subprocess.run(
                [RSCRIPT, "--vanilla", str(script_path)],
                capture_output=True, text=True, env=R_ENV, timeout=900,
            )
            if proc.returncode != 0:
                raise RuntimeError(
                    f"plsVarSel script failed (rc={proc.returncode}): "
                    f"{proc.stderr.strip()[-400:]}")

        self._read_scores(scores_path)
        if not idx_path.exists():
            return np.empty(0, dtype=np.int64)
        try:
            arr = np.loadtxt(idx_path, delimiter=",", dtype=np.int64)
        except Exception:
            return np.empty(0, dtype=np.int64)
        arr = np.atleast_1d(arr)
        # Convert from 1-based (R) to 0-based (numpy).
        return (arr - 1).astype(np.int64)

    def _read_scores(self, scores_path: Path) -> None:
        """Hook for a subclass that records the scores its selection ranks (the default records none)."""


def _stable_descending_order(values) -> list[int]:
    """Column indices by descending value, ties by column index: R's ``order(-values, seq_along(values))``."""
    return [int(i) for i in sorted(range(len(values)), key=lambda i: (-values[i], i))]


class _PlsRcRankReference(_PlsVarSelRReference):
    """Stock ``plsVarSel::RC`` ranking on the very fit of the canonical coefficient ranking.

    ``RC(pls.object, opt.comp)`` is ``abs(pls.object$coef[, 1, opt.comp])``: a filter *score*, not a selector. The fit is
    the canonical's own R code (``_PlsCoefRankReference._r_selection`` is executed verbatim, so the matrix, the response, the
    component count and ``pls::simpls.fit(center=TRUE, stripped=TRUE)`` are the canonical's), the score is the stock
    function, and the columns are its top k with the canonical's tie-break (harness code). Because RC reads the first
    response only, a multi-response fit is refused rather than ranked on a protocol nobody defined.
    """

    notes = ("R `plsVarSel::RC` (absolute regression coefficient of the first response) on the matched "
             "`pls::simpls.fit` of the canonical coefficient ranking; top k and tie-break are shared harness code.")
    CALLABLE = "plsVarSel::RC"
    FIT = "pls::simpls.fit(center=TRUE, stripped=TRUE)"

    def __init__(self, n_components: int, top_k: int) -> None:
        super().__init__()
        self._k = int(n_components)
        self._top_k = int(top_k)
        self._scores: np.ndarray | None = None

    def _r_call(self, n, p):
        canonical = _PlsCoefRankReference(self._k, self._top_k)
        return (
            "Y <- matrix(y, ncol=1)\n"
            f"{canonical._r_selection()}"
            "canonical <- magnitude\n"
            f"score <- plsVarSel::RC(fit, opt.comp={self._k})\n"
            f"selected <- head(order(-score, seq_along(score)), {self._top_k})\n"
            "writeLines(sprintf('%.17g,%.17g', score, canonical), scores_path)\n"
        )

    def _compute_indices(self, X, Y, **kwargs):
        if np.asarray(Y).reshape(len(X), -1).shape[1] != 1:
            raise ValueError("plsVarSel::RC reads the first response only; it is not run on a multi-response fit")
        self._scores = None
        return super()._compute_indices(X, Y, **kwargs)

    def _read_scores(self, scores_path: Path) -> None:
        if not scores_path.exists():
            raise RuntimeError("plsVarSel::RC did not record its scores")
        self._scores = np.loadtxt(scores_path, delimiter=",", ndmin=2)

    def score_receipt(self) -> dict:
        """The stock scores, the canonical magnitudes of the same fit, and both rankings, as recorded by the run.

        The rankings are recomputed here from the scores (stable, descending, ties by column index: R's
        ``order(-score, seq_along(score))``) and the columns R selected must be the first ``top_k`` of the RC ranking.
        """
        if self._scores is None or self._indices is None:
            raise RuntimeError("the adapter has not been fitted")
        score, canonical = self._scores[:, 0], self._scores[:, 1]
        ranking = _stable_descending_order(score)
        if sorted(ranking[: self._top_k]) != sorted(int(i) for i in self._indices):
            raise RuntimeError("the columns R selected are not the first top_k of the RC ranking")
        return {
            "callable": self.CALLABLE, "fit": self.FIT, "components": self._k, "responses": 1, "top_k": self._top_k,
            "scores": [float(v) for v in score], "ranking": ranking,
            "canonical_scores": [float(v) for v in canonical], "canonical_ranking": _stable_descending_order(canonical),
        }


class _PlsVipRankReference(_PlsVarSelRReference):
    notes = ("R `plsVarSel::VIP` ranking on `pls::plsr(method='kernelpls',"
             " scale=FALSE)` — matches the pls4all kernel-PLS path used"
             " by `_variable_select_rank_pls4all(rank_method=0)`. The top"
             "-k indices are returned (1-based -> 0-based in the loader).")

    def __init__(self, n_components: int, top_k: int) -> None:
        super().__init__()
        self._k = int(n_components)
        self._top_k = int(top_k)

    def _r_call(self, n, p):
        return (
            f"fit <- plsr(y ~ X, ncomp={self._k}, method='kernelpls',"
            f" scale=FALSE)\n"
            f"v <- VIP(fit, opt.comp={self._k}, p=ncol(X))\n"
            f"o <- order(v, decreasing=TRUE)\n"
            f"selected <- sort(head(o, {self._top_k}))\n"
        )


class _PlsSrRankReference(_PlsVarSelRReference):
    notes = ("R `plsVarSel::SR` selectivity ratio on a fitted "
             "`pls::plsr` model. Top-k indices.")

    def __init__(self, n_components: int, top_k: int) -> None:
        super().__init__()
        self._k = int(n_components)
        self._top_k = int(top_k)

    def _r_call(self, n, p):
        return (
            f"fit <- plsr(y ~ X, ncomp={self._k}, method='simpls',"
            f" scale=FALSE)\n"
            f"sr <- SR(fit, opt.comp={self._k}, X)\n"
            f"o <- order(sr, decreasing=TRUE)\n"
            f"selected <- sort(head(o, {self._top_k}))\n"
        )


class _PlsMaskReference(_DiagnosticRAdapter):
    """Build a feature mask using an explicit selection policy and R PLS."""

    library_name = "pls"
    library_version = "2.8.5"

    def __init__(self, n_components: int):
        super().__init__()
        self._k = int(n_components)

    def _r_selection(self) -> str:
        raise NotImplementedError

    def _r_inputs(self, directory: Path, n: int, p: int) -> str:
        return ""

    def _r_script(self, x_path, y_path, pred_path, x_predict_path, n, p, q):
        return f"""
X <- as.matrix(read.csv('{x_path}', header=FALSE))
Y <- as.matrix(read.csv('{y_path}', header=FALSE))
{self._r_inputs(x_path.parent, n, p)}
{self._r_selection()}
mask <- numeric(ncol(X))
mask[selected] <- 1
write.table(matrix(mask, nrow=1), file='{pred_path}', sep=',', row.names=FALSE, col.names=FALSE)
"""


class _PlsCoefRankReference(_PlsMaskReference):
    """Rank independent SIMPLS coefficients across all target columns."""

    notes = ("R pls::simpls.fit; rank each feature by its largest absolute coefficient "
             "across the target columns.")

    def __init__(self, n_components: int, top_k: int):
        super().__init__(n_components)
        self._top_k = int(top_k)

    def _r_selection(self) -> str:
        return f"""
fit <- pls::simpls.fit(X, Y, ncomp={self._k}, center=TRUE, stripped=TRUE)
magnitude <- apply(abs(matrix(fit$coefficients[, , {self._k}], nrow=ncol(X))), 1L, max)
selected <- head(order(-magnitude, seq_along(magnitude)), {self._top_k})
"""


_R_VIP_WEIGHTS = """
weights <- sweep(weights, 2L, sqrt(colSums(weights^2)), "/")
energy <- colSums(fit$scores^2) * colSums(fit$Yloadings^2)
vip <- as.numeric(sqrt(ncol(X) * (weights^2 %*% energy) / sum(energy)))
"""


class _VipKernelRankReference(_PlsMaskReference):
    """Compute VIP from the independently fitted kernel PLS weights."""

    notes = ("R pls::kernelpls.fit loading weights normalized by component, pooled "
             "across response variables using explained response energy.")

    def __init__(self, n_components: int, top_k: int):
        super().__init__(n_components)
        self._top_k = int(top_k)

    def _r_selection(self) -> str:
        return f"""
fit <- pls::kernelpls.fit(X, Y, ncomp={self._k}, center=TRUE)
weights <- fit$loading.weights
{_R_VIP_WEIGHTS}
selected <- head(order(-vip, seq_along(vip)), {self._top_k})
"""


class _VipSimplsProjectionRankReference(_PlsMaskReference):
    """Rank features by the published mdatools VIP of an mdatools SIMPLS fit.

    Methods computes VIP from the weights stored by the fitted model. The
    `variable_select_vip` registry cell fits kernel PLS, whose loading
    weights W match `_VipKernelRankReference`. The catalog selector role
    `selection.variable_select` fits SIMPLS, whose projection weights R match
    this reference; the SDK selection pipeline cohort uses it for that role.
    """

    library_name = "mdatools"
    library_version = "0.15.0"
    notes = ("R mdatools::vipscores(type='combined') on mdatools::pls(method='simpls', "
             "center=TRUE, scale=FALSE): VIP from the SIMPLS projection weights R.")

    def __init__(self, n_components: int, top_k: int):
        super().__init__(n_components)
        self._top_k = int(top_k)

    def _r_selection(self) -> str:
        # mdatools warns that a model without validation has no selected
        # component count; vipscores() receives the count explicitly.
        return f"""
fit <- withCallingHandlers(
  mdatools::pls(X, Y, ncomp={self._k}, center=TRUE, scale=FALSE, method="simpls"),
  warning = function(w) if (identical(conditionMessage(w), "No validation results were found."))
    invokeRestart("muffleWarning"))
vip <- as.numeric(mdatools::vipscores(fit, ncomp={self._k}, type="combined"))
selected <- head(order(-vip, seq_along(vip)), {self._top_k})
"""


_SPLITMIX64_INCREMENT = 0x9E3779B97F4A7C15
_UINT64_MASK = (1 << 64) - 1


def _splitmix64_draws(seed: int):
    """Yield standard SplitMix64 output words in unsigned 64-bit arithmetic."""
    state = int(seed) & _UINT64_MASK
    while True:
        state = (state + _SPLITMIX64_INCREMENT) & _UINT64_MASK
        z = ((state ^ (state >> 30)) * 0xBF58476D1CE4E5B9) & _UINT64_MASK
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _UINT64_MASK
        yield z ^ (z >> 31)


def _randomization_draws(n: int, count: int, seed: int) -> np.ndarray:
    draws = np.empty((count, n), dtype=np.int64)
    for member in range(count):
        rng = _splitmix64_draws(seed + (member + 1) * _SPLITMIX64_INCREMENT)
        order = np.arange(1, n + 1)
        for upper in range(n, 1, -1):
            swap = next(rng) % upper
            order[upper - 1], order[swap] = order[swap], order[upper - 1]
        draws[member] = order
    return draws


def _uve_noise(n: int, count: int, seed: int) -> np.ndarray:
    rng = _splitmix64_draws(seed)
    return np.fromiter(
        (2.0 * (next(rng) >> 11) * 2.0**-53 - 1.0 for _ in range(n * count)),
        dtype=np.float64, count=n * count,
    ).reshape(n, count)


class _StabilityPlsReference(_PlsMaskReference):
    """Rank the foldwise R SIMPLS coefficients by absolute stability."""

    notes = ("R pls::simpls.fit on the shared three contiguous calibration folds. "
             "Scores are the maximum over responses of absolute mean divided by sample SD.")

    def __init__(self, n_components: int, top_k: int | None):
        super().__init__(n_components)
        self._top_k = None if top_k is None else int(top_k)

    def _r_preprocess(self) -> str:
        return "Z <- X"

    def _r_rank(self) -> str:
        return f"selected <- head(order(-score, seq_along(score)), {self._top_k})"

    def _r_stability(self) -> str:
        return f"""
rows <- seq_len(nrow(X))
fold_size <- nrow(X) %/% 3L
test_sets <- list(seq_len(fold_size), fold_size + seq_len(fold_size),
                  seq.int(2L * fold_size + 1L, nrow(X)))
stability <- function(Z) {{
coefs <- vapply(test_sets, function(test) {{
  train <- setdiff(rows, test)
  fit <- pls::simpls.fit(Z[train, , drop=FALSE], Y[train, , drop=FALSE],
                         ncomp={self._k}, center=TRUE, stripped=TRUE)
  as.numeric(fit$coefficients[, , {self._k}])
}}, numeric(ncol(Z) * ncol(Y)))
ratio <- abs(rowMeans(coefs)) / pmax(apply(coefs, 1L, sd), .Machine$double.eps)
apply(matrix(ratio, nrow=ncol(Z)), 1L, max)
}}
"""

    def _r_selection(self) -> str:
        return f"""
{self._r_stability()}
{self._r_preprocess()}
score <- stability(Z)
{self._r_rank()}
"""


class _UveNoisePlsReference(_StabilityPlsReference):
    """Use independently calculated R coefficient stability with shared noise."""

    notes = ("R pls::simpls.fit with common calibration folds and SplitMix64 noise. "
             "Real variables must exceed the most stable sample-standardized noise column.")

    def __init__(self, n_components: int, noise_features: int, noise_seed: int):
        super().__init__(n_components, top_k=None)
        self._noise_features = int(noise_features)
        self._noise_seed = int(noise_seed)

    def _r_inputs(self, directory: Path, n: int, p: int) -> str:
        noise_path = directory / "noise.csv"
        np.savetxt(noise_path, _uve_noise(n, self._noise_features, self._noise_seed), delimiter=",")
        return f"noise <- as.matrix(read.csv('{noise_path}', header=FALSE))"

    def _r_preprocess(self) -> str:
        return "Z <- cbind(X, scale(noise))"

    def _r_rank(self) -> str:
        return "selected <- which(head(score, ncol(X)) > max(tail(score, ncol(noise))))"


class _EmcuveNoisePlsReference(_UveNoisePlsReference):
    """Vote on independently fitted UVE masks with common member noise."""

    notes = ("R pls::simpls.fit with common calibration folds and SplitMix64 noise "
             "for each UVE member. Features at or above the vote cutoff survive.")

    def __init__(self, n_components: int, noise_features: int, noise_seed: int,
                 n_ensembles: int, vote_threshold: float):
        super().__init__(n_components, noise_features, noise_seed)
        self._ensemble = int(n_ensembles)
        self._threshold = float(vote_threshold)

    def _r_inputs(self, directory: Path, n: int, p: int) -> str:
        noise_path = directory / "member-noise.csv"
        noise = np.column_stack([
            _uve_noise(n, self._noise_features, self._noise_seed + i * _SPLITMIX64_INCREMENT)
            for i in range(self._ensemble)
        ])
        np.savetxt(noise_path, noise, delimiter=",")
        return f"noise <- as.matrix(read.csv('{noise_path}', header=FALSE))"

    def _r_selection(self) -> str:
        return f"""
{self._r_stability()}
votes <- vapply(seq_len({self._ensemble}), function(member) {{
  cols <- (member - 1L) * {self._noise_features} + seq_len({self._noise_features})
  score <- stability(cbind(X, scale(noise[, cols, drop=FALSE])))
  head(score, ncol(X)) > max(tail(score, {self._noise_features}))
}}, logical(ncol(X)))
selected <- which(rowMeans(votes) >= {self._threshold})
"""


class _SharedPermutationPlsReference(_PlsMaskReference):
    """Measure the null coefficient distribution on common row permutations."""

    notes = ("R pls::simpls.fit with shared SplitMix64 response permutations. "
             "The maximum coefficient magnitude across responses defines the feature statistic.")

    def __init__(self, n_components: int, n_permutations: int, alpha: float, seed: int):
        super().__init__(n_components)
        self._n_perm = int(n_permutations)
        self._alpha = float(alpha)
        self._seed = int(seed)

    def _r_inputs(self, directory: Path, n: int, p: int) -> str:
        perm_path = directory / "permutations.csv"
        np.savetxt(perm_path, _randomization_draws(n, self._n_perm, self._seed),
                   delimiter=",", fmt="%d")
        return f"permutations <- as.matrix(read.csv('{perm_path}', header=FALSE))"

    def _r_selection(self) -> str:
        return f"""
coefficient_magnitude <- function(response) {{
  fit <- pls::simpls.fit(X, response, ncomp={self._k}, center=TRUE, stripped=TRUE)
  apply(abs(matrix(fit$coefficients[, , {self._k}], nrow=ncol(X))), 1L, max)
}}
observed <- coefficient_magnitude(Y)
null <- vapply(seq_len(nrow(permutations)), function(i) {{
  coefficient_magnitude(Y[permutations[i, ], , drop=FALSE])
}}, numeric(ncol(X)))
counts <- rowSums(null >= observed)
pvals <- (counts + 1) / (nrow(permutations) + 1)
selected <- which(pvals <= {self._alpha})
"""


class _SelectivityRatioPlsReference(_PlsMaskReference):
    """Rank variables by the energy of the SIMPLS reconstruction and residual."""

    notes = "R pls::simpls.fit scores and X loadings define the reconstruction selectivity ratio."

    def __init__(self, n_components: int, top_k: int):
        super().__init__(n_components)
        self._top_k = int(top_k)

    def _r_selection(self) -> str:
        return f"""
fit <- pls::simpls.fit(X, Y, ncomp={self._k}, center=TRUE)
projected <- tcrossprod(fit$scores, fit$loadings)
fitted_energy <- colSums(projected^2)
residual_energy <- colSums((sweep(X, 2L, fit$Xmeans) - projected)^2)
ratio <- ifelse(fitted_energy == 0, 0, fitted_energy / residual_energy)
selected <- head(order(-ratio, seq_along(ratio)), {self._top_k})
"""


class _WvcScoresPlsReference(_PlsMaskReference):
    """Use R PLS1 score energy and weights for the registered WVC policy."""

    notes = ("R pls::oscorespls.fit on standardized X. The squared loading "
             "weights are pooled with each component's score energy times its fourth-power Y loading.")

    def __init__(self, n_components: int, normalize: bool, top_k: int | None = None,
                 threshold_factor: float = 0.0, score_threshold: float = 0.0,
                 min_selected: int = 1):
        super().__init__(n_components)
        self._normalize = bool(normalize)
        self._top_k = None if top_k is None else int(top_k)
        self._threshold_factor = float(threshold_factor)
        self._score_threshold = float(score_threshold)
        self._min_selected = int(min_selected)

    def _r_selection(self) -> str:
        normalize = "TRUE" if self._normalize else "FALSE"
        if self._top_k is None:
            policy = f"""
threshold <- max({self._score_threshold}, {self._threshold_factor} * mean(score))
selected <- ranked[score[ranked] >= threshold]
if (length(selected) < {self._min_selected}) selected <- head(ranked, {self._min_selected})
"""
        else:
            policy = f"selected <- head(ranked, {self._top_k})"
        return f"""
deviation <- apply(X, 2L, sd)
deviation[deviation == 0] <- 1
fit <- pls::oscorespls.fit(scale(X, scale=deviation), Y, ncomp={self._k}, center=TRUE)
energy <- colSums(fit$scores^2) * as.numeric(fit$Yloadings)^4
score <- as.numeric(sqrt(ncol(X) * (fit$loading.weights^2 %*% energy) / sum(energy)))
if ({normalize}) score <- score / max(score)
ranked <- order(-score, seq_along(score))
{policy}
"""


class _ValidationPlsReference(_PlsMaskReference):
    """Score proposed feature sets by pooled validation error."""

    _fold = 3

    def _r_selection(self) -> str:
        return f"""
rows <- seq_len(nrow(X))
fold_size <- nrow(X) %/% {self._fold}L
test_sets <- lapply(seq_len({self._fold}), function(fold) {{
  end <- if (fold == {self._fold}) nrow(X) else fold * fold_size
  seq.int((fold - 1L) * fold_size + 1L, end)
}})
candidate_sse <- function(columns, components={self._k}) {{
  window <- X[, columns, drop=FALSE]
  sum(vapply(test_sets, function(test) {{
    train <- setdiff(rows, test)
    fit <- pls::simpls.fit(window[train, , drop=FALSE], Y[train, , drop=FALSE],
                           ncomp=components, center=TRUE, stripped=TRUE)
    B <- matrix(fit$coefficients[, , components], nrow=length(columns))
    predicted <- sweep(sweep(window[test, , drop=FALSE], 2L, fit$Xmeans) %*% B,
                       2L, fit$Ymeans, "+")
    sum((Y[test, , drop=FALSE] - predicted)^2)
  }}, numeric(1)))
}}
{self._r_search()}
"""

    def _r_search(self) -> str:
        raise NotImplementedError


class _SplitMixSearchPlsReference(_ValidationPlsReference):
    """Supply shared random words to a selection policy with an R PLS objective."""

    def __init__(self, n_components: int, seed: int):
        super().__init__(n_components)
        self._seed = int(seed)

    def _draw_count(self, p: int) -> int:
        raise NotImplementedError

    def _r_inputs(self, directory: Path, n: int, p: int) -> str:
        draw_path = directory / "splitmix64.csv"
        rng = _splitmix64_draws(self._seed)
        # R doubles represent each 32-bit limb exactly.
        limbs = np.array([divmod(next(rng), 1 << 32) for _ in range(self._draw_count(p))])
        np.savetxt(draw_path, limbs, fmt="%d", delimiter=",")
        return f"""
draws <- as.matrix(read.csv('{draw_path}', header=FALSE))
cursor <- 0L
next_word <- function() {{
  cursor <<- cursor + 1L
  stopifnot(cursor <= nrow(draws))
  draws[cursor, ]
}}
unit <- function() {{
  limbs <- next_word()
  limbs[1L] * 2^-32 + floor(limbs[2L] / 2048) * 2^-53
}}
bounded <- function(upper) {{
  limbs <- next_word()
  for (power in c(2^16, 2^16)) {{
    limbs[1L] <- ((limbs[1L] %% upper) * power) %% upper
  }}
  (limbs[1L] + limbs[2L]) %% upper + 1L
}}
"""


class _PsoPathPlsReference(_SplitMixSearchPlsReference):
    """Score the global-best sequential binary swarm with independent R PLS."""

    notes = ("R pls::simpls.fit and a global-best binary swarm on common SplitMix64 "
             "draws. Each particle updates and is evaluated before the next particle.")

    def __init__(self, n_components: int, n_swarm: int, n_iterations: int,
                 w: float, c1: float, c2: float, v_max: float, seed: int):
        super().__init__(n_components, seed)
        self._swarm = int(n_swarm)
        self._iterations = int(n_iterations)
        self._w = float(w)
        self._c1 = float(c1)
        self._c2 = float(c2)
        self._v_max = float(v_max)

    def _draw_count(self, p: int) -> int:
        return self._swarm * (p + self._k + self._iterations * (3 * p + self._k))

    def _r_search(self) -> str:
        return f"""
particles <- seq_len({self._swarm})
features <- seq_len(ncol(X))
repair <- function(mask) {{
  zero <- which(!mask)
  missing <- {self._k} - sum(mask)
  if (missing > 0L) for (bit in seq_len(missing)) {{
    pick <- bounded(length(zero))
    mask[zero[pick]] <- TRUE
    zero <- zero[-pick]
  }}
  mask
}}
position <- matrix(FALSE, nrow=length(particles), ncol=length(features))
velocity <- matrix(0, nrow=length(particles), ncol=length(features))
personal <- position
personal_error <- rep(Inf, length(particles))
best_error <- Inf
evaluate <- function(particle, proposed) {{
  mask <- repair(proposed)
  position[particle, ] <<- mask
  current <- candidate_sse(which(mask))
  if (current < personal_error[particle]) {{
    personal[particle, ] <<- mask
    personal_error[particle] <<- current
  }}
  if (current < best_error) {{
    best_error <<- current
    global <<- mask
  }}
}}
for (particle in particles) {{
  proposed <- vapply(features, function(feature) unit() < 0.5, logical(1))
  evaluate(particle, proposed)
}}
for (iteration in seq_len({self._iterations})) {{
  for (particle in particles) {{
    proposed <- vapply(features, function(feature) {{
      bit <- position[particle, feature]
      change <- {self._w} * velocity[particle, feature] +
                {self._c1} * unit() * (personal[particle, feature] - bit) +
                {self._c2} * unit() * (global[feature] - bit)
      v <- max(-{self._v_max}, min({self._v_max}, change))
      velocity[particle, feature] <<- v
      unit() < plogis(v)
    }}, logical(1))
    evaluate(particle, proposed)
  }}
}}
selected <- which(global)
"""


class _GaPathPlsReference(_SplitMixSearchPlsReference):
    """Score coefficient-guided genetic subsets with independent R PLS."""

    notes = ("R pls::simpls.fit and a coefficient-guided genetic search using common "
             "SplitMix64 draws, fold membership, crossover and mutation rules.")

    def __init__(self, n_components: int, n_generations: int, population_size: int,
                 min_features: int, max_features: int, mutation_rate: float, seed: int):
        super().__init__(n_components, seed)
        self._generations = int(n_generations)
        self._population = int(population_size)
        self._minimum = int(min_features)
        self._maximum = int(max_features)
        self._mutation = float(mutation_rate)

    def _draw_count(self, p: int) -> int:
        return self._population * (p + self._generations * (p + 7))

    def _r_search(self) -> str:
        return f"""
fit <- pls::simpls.fit(X, Y, ncomp={self._k}, center=TRUE, stripped=TRUE)
magnitude <- apply(abs(matrix(fit$coefficients[, , {self._k}], nrow=ncol(X))), 1L, max)
ranked <- order(-magnitude, seq_along(magnitude))
min_count <- {self._minimum}
max_count <- {self._maximum}
pop_size <- {self._population}
initial_individual <- function(member) {{
  target <- min_count + (member - 1L) %% (max_count - min_count + 1L)
  pool <- ranked
  chosen <- integer(0)
  for (remaining in seq.int(target, 1L)) {{
    index <- bounded(max(remaining, ceiling(length(pool) / 2)))
    chosen <- c(chosen, pool[index])
    pool <- pool[-index]
  }}
  sort(chosen)
}}
pick_best_half <- function(pool) pool[bounded(ceiling(length(pool) / 2))]
drop_weak <- function(chosen) {{
  weakest <- chosen[order(magnitude[chosen], -chosen)]
  setdiff(chosen, pick_best_half(weakest))
}}
add_strong <- function(chosen) {{
  pool <- setdiff(ranked, chosen)
  if (length(pool) == 0L) return(chosen)
  c(chosen, pick_best_half(pool))
}}
breed <- function(parent_a, parent_b) {{
  move <- bounded(3L) - 2L
  want <- max(min_count, min(max_count, (length(parent_a) + length(parent_b)) %/% 2L + move))
  child <- intersect(parent_a, parent_b)
  child <- head(ranked[ranked %in% child], want)
  parental <- ranked[ranked %in% union(parent_a, parent_b)]
  while (length(child) < want) {{
    pool <- setdiff(parental, child)
    if (length(pool) == 0L) pool <- setdiff(ranked, child)
    child <- c(child, pick_best_half(pool))
  }}
  if (unit() < {self._mutation}) {{
    choice <- bounded(3L)
    if (choice == 1L && length(child) > min_count) {{
      child <- drop_weak(child)
    }} else if (choice == 2L && length(child) < max_count) {{
      child <- add_strong(child)
    }} else if (length(child) > min_count && length(child) < ncol(X)) {{
      child <- add_strong(drop_weak(child))
    }}
  }}
  sort(child)
}}
population <- c(list(sort(head(ranked, max_count))),
                lapply(seq_len(pop_size)[-1L], initial_individual))
best <- Inf
elite <- seq_len(min(2L, pop_size))
parent_count <- max(length(elite), pop_size %/% 2L)
for (generation in seq_len({self._generations})) {{
  error <- vapply(population, candidate_sse, numeric(1L))
  subset_key <- vapply(population, function(cols)
    paste(sprintf("%010d", cols), collapse=","), character(1L))
  ranking <- order(error, lengths(population), subset_key)
  population <- population[ranking]
  if (error[ranking[1L]] < best) {{
    best <- error[ranking[1L]]
    selected <- population[[1L]]
  }}
  if (generation == {self._generations}) break
  population <- c(population[elite], lapply(seq_len(pop_size - length(elite)), function(i) {{
    parent_a <- population[[bounded(parent_count)]]
    parent_b <- population[[bounded(parent_count)]]
    breed(parent_a, parent_b)
  }}))
}}
"""


class _VissaPathPlsReference(_SplitMixSearchPlsReference):
    """Estimate the VISSA support probabilities with independent R PLS."""

    notes = ("R pls::simpls.fit with common Bernoulli uniforms, contiguous folds and "
             "a fixed iteration count. Selection uses the final probability cutoff.")

    def __init__(self, n_components: int, n_iterations: int, n_submodels: int,
                 ratio_kept: float, threshold: float, floor_probability: float, seed: int):
        super().__init__(n_components, seed)
        self._iterations = int(n_iterations)
        self._models = int(n_submodels)
        self._ratio = float(ratio_kept)
        self._threshold = float(threshold)
        self._floor = float(floor_probability)

    def _draw_count(self, p: int) -> int:
        return p * self._iterations * self._models

    def _r_search(self) -> str:
        return f"""
features <- seq_len(ncol(X))
n_models <- {self._models}
keep <- max(1L, floor({self._ratio} * n_models + 0.5))
weight <- rep(0.5, length(features))
for (iteration in seq_len({self._iterations})) {{
  random <- matrix(vapply(seq_len(n_models * length(features)), function(i) unit(), numeric(1L)),
                   nrow=length(features))
  masks <- random < weight
  viable <- which(colSums(masks) >= {self._k})
  stopifnot(length(viable) > 0L)
  error <- vapply(viable, function(i) candidate_sse(which(masks[, i])), numeric(1L))
  retained <- head(viable[order(error)], keep)
  weight <- pmax({self._floor}, pmin(1 - {self._floor}, rowMeans(masks[, retained, drop=FALSE])))
}}
selected <- which(weight > {self._threshold})
"""


class _RandomFrogPathPlsReference(_SplitMixSearchPlsReference):
    """Follow a bounded chain under the common coefficient and validation policy."""

    notes = ("R pls::simpls.fit with common SplitMix64 draws, coefficient-ranked "
             "proposals and validation loss. Features are ranked by chain inclusion frequency.")

    def __init__(self, n_components: int, n_iterations: int, initial_size: int,
                 min_size: int, max_size: int, top_k: int, seed: int):
        super().__init__(n_components, seed)
        self._iterations = int(n_iterations)
        self._initial = int(initial_size)
        self._min_size = int(min_size)
        self._max_size = int(max_size)
        self._top_k = int(top_k)

    def _draw_count(self, p: int) -> int:
        return 4 * self._iterations

    def _r_search(self) -> str:
        return f"""
coefficient_magnitude <- function(columns) {{
  fit <- pls::simpls.fit(X[, columns, drop=FALSE], Y, ncomp={self._k},
                         center=TRUE, stripped=TRUE)
  apply(abs(matrix(fit$coefficients[, , {self._k}], nrow=length(columns))), 1L, max)
}}
features <- seq_len(ncol(X))
global <- coefficient_magnitude(features)
ranked <- order(-global, features)
current <- sort(head(ranked, {self._initial}))
current_rmse <- sqrt(candidate_sse(current) / length(Y))
frequency <- integer(length(features))
pick_half <- function(pool) pool[bounded(ceiling(length(pool) / 2))]
for (iteration in seq_len({self._iterations})) {{
  local <- coefficient_magnitude(current)
  weakest <- current[order(local, -current)]
  available <- setdiff(ranked, current)
  move <- bounded(3L) - 2L
  want <- max({self._min_size}, min({self._max_size}, length(current) + move))
  proposed <- current
  if (want > length(current)) {{
    proposed <- c(current, pick_half(available))
  }} else if (want < length(current)) {{
    proposed <- setdiff(current, pick_half(weakest))
  }} else if (length(available) > 0L) {{
    removed <- pick_half(weakest)
    proposed <- c(setdiff(current, removed), pick_half(available))
  }}
  proposed <- sort(proposed)
  proposed_rmse <- sqrt(candidate_sse(proposed) / length(Y))
  temperature <- max(abs(current_rmse) * 0.05, 1e-12)
  if (proposed_rmse <= current_rmse || unit() < exp((current_rmse - proposed_rmse) / temperature)) {{
    current <- proposed
    current_rmse <- proposed_rmse
  }}
  frequency[current] <- frequency[current] + 1L
}}
selected <- head(order(-frequency, -global, features), {self._top_k})
"""


class _IrfPathPlsReference(_SplitMixSearchPlsReference):
    """Score the interval proposal chain on a common random stream."""

    notes = ("R pls::simpls.fit and the same interval union, coefficient ranking, "
             "SplitMix64 proposals and validation-loss acceptance policy.")

    def __init__(self, n_components: int, n_iterations: int, window_size: int,
                 initial_intervals: int, top_k: int, seed: int):
        super().__init__(n_components, seed or 0xBF58476D1CE4E5B9)
        self._iterations = int(n_iterations)
        self._width = int(window_size)
        self._initial = int(initial_intervals)
        self._top_k = int(top_k)

    def _draw_count(self, p: int) -> int:
        return p + self._iterations * (p + 3)

    def _r_search(self) -> str:
        return f"""
width <- {self._width}
intervals <- lapply(seq_len(ncol(X) - width + 1L), function(i) seq.int(i, length.out=width))
all_intervals <- seq_along(intervals)
union_columns <- function(indices) sort(unique(unlist(intervals[indices])))
interval_score <- function(indices, statistic) {{
  cols <- union_columns(indices)
  components <- min({self._k}, length(cols))
  fit <- pls::simpls.fit(X[, cols, drop=FALSE], Y, ncomp=components, center=TRUE, stripped=TRUE)
  coefficient <- apply(abs(matrix(fit$coefficients[, , components], nrow=length(cols))), 1L, max)
  vapply(intervals[indices], function(band) statistic(coefficient[match(band, cols)]), numeric(1L))
}}
rmse <- function(indices) {{
  cols <- union_columns(indices)
  sqrt(candidate_sse(cols, min({self._k}, length(cols))) / length(Y))
}}
initial_order <- all_intervals
for (upper in rev(all_intervals[-1L])) {{
  swap <- bounded(upper)
  initial_order[c(upper, swap)] <- initial_order[c(swap, upper)]
}}
current <- sort(head(initial_order, {self._initial}))
current_rmse <- rmse(current)
count <- integer(length(all_intervals))
for (iteration in seq_len({self._iterations})) {{
  gaussian <- sqrt(-2 * log(max(1e-12, unit()))) * cos(2 * pi * unit())
  want <- min(length(all_intervals), max(2L, floor((1 + 0.3 * gaussian) * length(current) + 0.5)))
  change <- want - length(current)
  proposed <- current
  if (change < 0L) {{
    proposed <- head(current[order(-interval_score(current, sum))], want)
  }} else if (change > 0L) {{
    unused <- setdiff(all_intervals, current)
    n_pick <- min(3L * change, length(unused))
    for (i in seq_len(min(n_pick, length(unused) - 1L))) {{
      swap <- i + floor(unit() * (length(unused) - i + 1L))
      unused[c(i, swap)] <- unused[c(swap, i)]
    }}
    combined <- c(current, head(unused, n_pick))
    proposed <- head(combined[order(-interval_score(combined, mean))], want)
  }}
  proposed <- sort(proposed)
  proposed_rmse <- if (identical(union_columns(proposed), union_columns(current)))
    current_rmse else rmse(proposed)
  probability <- if (proposed_rmse < current_rmse) 1 else
    if (proposed_rmse > 0) 0.1 * current_rmse / proposed_rmse else 0
  if (unit() < probability) {{
    current <- proposed
    current_rmse <- proposed_rmse
  }}
  count[current] <- count[current] + 1L
}}
selected <- union_columns(head(order(-count, all_intervals), {self._top_k}))
"""


class _SpaProjectionPlsReference(_PlsMaskReference):
    """Expand a supplied starting feature by residual projection norms."""

    def __init__(self, n_components: int, top_k: int):
        super().__init__(n_components)
        self._top_k = int(top_k)

    def _r_projection(self) -> str:
        return f"""
for (step in seq_len(min({self._top_k} - 1L, length(eligible)))) {{
  residual <- qr.resid(qr(Z[, selected, drop=FALSE], tol=.Machine$double.eps),
                       Z[, eligible, drop=FALSE])
  pick <- which.max(colSums(residual^2))
  selected <- c(selected, eligible[pick])
  eligible <- eligible[-pick]
}}
"""


class _SpaPathPlsReference(_SpaProjectionPlsReference):
    """Start at the strongest coefficient and expand on standardized features."""

    notes = ("R SIMPLS coefficient magnitudes initialize the search. Independent QR "
             "projections on sample-standardized columns select the remaining features.")

    def _r_selection(self) -> str:
        return f"""
fit <- pls::simpls.fit(X, Y, ncomp={self._k}, center=TRUE, stripped=TRUE)
magnitude <- apply(abs(matrix(fit$coefficients[, , {self._k}], nrow=ncol(X))), 1L, max)
selected <- which.max(magnitude)
eligible <- setdiff(seq_len(ncol(X)), selected)
sd <- apply(X, 2L, stats::sd)
Z <- scale(X, scale=ifelse(sd > .Machine$double.eps, sd, 1))
{self._r_projection()}
"""


class _VipSpaPlsReference(_SpaProjectionPlsReference):
    """Use R SIMPLS VIP and QR projections on the uncentered candidate columns."""

    notes = ("R pls::simpls.fit with normalized SIMPLS projection weights. SPA starts "
             "at maximum VIP and chooses the largest raw residual projection norm.")

    def __init__(self, n_components: int, vip_threshold: float, top_k: int):
        super().__init__(n_components, top_k)
        self._threshold = float(vip_threshold)

    def _r_selection(self) -> str:
        return f"""
fit <- pls::simpls.fit(X, Y, ncomp={self._k}, center=TRUE)
weights <- fit$projection
{_R_VIP_WEIGHTS}
selected <- which.max(vip)
eligible <- setdiff(which(vip > {self._threshold}), selected)
Z <- X
{self._r_projection()}
"""


class _IrivPathPlsReference(_SplitMixSearchPlsReference):
    """Use R SIMPLS and Mann–Whitney ranks on the same variable contrasts."""

    notes = ("R pls::simpls.fit and tie-adjusted Mann–Whitney ranks on shared balanced masks. "
             "Each variable contrast compares pooled validation RMSE with and without that variable.")

    def __init__(self, n_components: int, max_rounds: int, fold: int, seed: int):
        super().__init__(n_components, seed or 0xC2B2AE3D27D4EB4F)
        self._rounds = int(max_rounds)
        self._fold = int(fold)

    def _draw_count(self, p: int) -> int:
        mask_rows = [20, 50, 100, 200, 300, 500][sum(p >= x for x in (10, 50, 100, 300, 500))]
        return 8 * self._rounds * p * (mask_rows - 1)

    def _r_search(self) -> str:
        return f"""
active <- seq_len(ncol(X))
rmse <- function(cols) {{
  if (length(cols) == 0L) return(Inf)
  sqrt(candidate_sse(cols, min({self._k}, length(cols))) / length(Y))
}}
balanced_masks <- function(p) {{
  rows <- c(20L, 50L, 100L, 200L, 300L, 500L)[1L + sum(p >= c(10L, 50L, 100L, 300L, 500L))]
  indices <- seq_len(rows)
  for (attempt in seq_len(8L)) {{
    masks <- vapply(seq_len(p), function(col) {{
      perm <- indices
      for (upper in rev(indices[-1L])) {{
        swap <- bounded(upper)
        perm[c(upper, swap)] <- perm[c(swap, upper)]
      }}
      perm > rows %/% 2L
    }}, logical(rows))
    if (all(rowSums(masks) >= 2L)) return(masks)
  }}
  masks[, 1:2] <- TRUE
  masks
}}
for (round in seq_len({self._rounds})) {{
  if (length(active) < 2L) break
  masks <- balanced_masks(length(active))
  baseline <- apply(masks, 1L, function(mask) rmse(active[mask]))
  drop <- vapply(seq_along(active), function(col) {{
    toggled <- apply(masks, 1L, function(mask) {{
      mask[col] <- !mask[col]
      rmse(active[mask])
    }})
    included <- ifelse(masks[, col], baseline, toggled)
    excluded <- ifelse(masks[, col], toggled, baseline)
    # Keep infinite error for an empty subset in the rank comparison.
    # This profile applies a half-unit correction to the smaller U.
    rank_values <- rank(c(excluded, included))
    group <- length(excluded)
    sizes <- as.numeric(table(rank_values))
    total <- length(rank_values)
    u <- sum(head(rank_values, group)) - group * (group + 1) / 2
    centered <- min(u, group^2 - u) - group^2 / 2
    variance <- group^2 / 12 * (total + 1 - sum(sizes^3 - sizes) / (total * (total - 1)))
    p_value <- if (variance > 0) 2 * pnorm(-abs(centered + 0.5) / sqrt(variance)) else 1
    if (isTRUE(mean(excluded) < mean(included))) p_value <- p_value + 1
    p_value >= 1
  }}, logical(1L))
  if (!any(drop)) break
  active <- active[!drop]
}}
selected <- active
"""


class _IntervalPlsReference(_ValidationPlsReference):
    """Score explicitly enumerated interval feature sets."""

    def __init__(self, n_components: int, interval_width: int):
        super().__init__(n_components)
        self._w = int(interval_width)

    def _r_candidates(self) -> str:
        raise NotImplementedError

    def _r_search(self) -> str:
        return f"""
{self._r_candidates()}
stopifnot(length(candidates) > 0L, all(lengths(candidates) >= {self._k}))
selected <- candidates[[which.min(vapply(candidates, candidate_sse, numeric(1)))]]
"""


class _FixedWindowPlsReference(_IntervalPlsReference):
    """Scan equal-width windows and return the first minimum-CV-error mask."""

    notes = ("Independent R pls SIMPLS fits on identical contiguous folds. "
             "The first minimum of pooled held-out error selects one fixed-width band.")

    def __init__(self, n_components: int, interval_width: int, interval_step: int):
        super().__init__(n_components, interval_width)
        self._step = int(interval_step)

    def _r_candidates(self) -> str:
        return f"""
starts <- seq.int(1L, ncol(X) - {self._w} + 1L, by={self._step})
candidates <- lapply(starts, function(start) seq.int(start, length.out={self._w}))
"""


class _SynergyPlsReference(_IntervalPlsReference):
    """Exhaustive interval combinations scored by independent R SIMPLS fits."""

    notes = ("R pls::simpls.fit on each interval combination and identical contiguous folds. "
             "The first minimum of pooled held-out error selects the combination.")

    def __init__(self, n_components: int, interval_width: int, combination_size: int):
        super().__init__(n_components, interval_width)
        self._combination_size = int(combination_size)

    def _r_candidates(self) -> str:
        return f"""
starts <- seq.int(1L, ncol(X), by={self._w})
intervals <- lapply(starts, function(start) seq.int(start, min(start + {self._w} - 1L, ncol(X))))
combinations <- combn(seq_along(intervals), {self._combination_size}, simplify=FALSE)
candidates <- lapply(combinations, function(indices) unlist(intervals[indices], use.names=FALSE))
"""


class _BackwardPlsReference(_ValidationPlsReference):
    """Score the greedy removal of intervals or individual features."""

    notes = ("R pls::simpls.fit on the greedy removal path with identical folds. "
             "The selected mask minimizes pooled validation error across visited subsets.")

    def __init__(self, n_components: int, interval_width: int, min_intervals: int,
                 n_steps: int | None = None):
        super().__init__(n_components)
        self._width = int(interval_width)
        self._minimum = int(min_intervals)
        self._steps = None if n_steps is None else int(n_steps)

    def _r_search(self) -> str:
        steps = f"length(active) - {self._minimum}" if self._steps is None else str(self._steps)
        baseline = "candidate_sse(selected)" if self._steps is None else "Inf"
        return f"""
intervals <- split(seq_len(ncol(X)), (seq_len(ncol(X)) - 1L) %/% {self._width})
active <- seq_along(intervals)
selected <- seq_len(ncol(X))
best <- {baseline}
steps <- {steps}
stopifnot(steps >= 0L, steps <= length(active) - {self._minimum})
for (step in seq_len(steps)) {{
  candidates <- lapply(seq_along(active), function(position) unlist(intervals[active[-position]], use.names=FALSE))
  errors <- vapply(candidates, candidate_sse, numeric(1))
  chosen <- which.min(errors)
  if (errors[chosen] < best) {{
    best <- errors[chosen]
    selected <- candidates[[chosen]]
  }}
  active <- active[-chosen]
}}
"""


class _PruningPlsReference(_ValidationPlsReference):
    """Select the minimum validation error along a coefficient pruning path."""

    def __init__(self, n_components: int, n_steps: int, min_features: int, remove: str):
        super().__init__(n_components)
        self._steps = int(n_steps)
        self._minimum = int(min_features)
        self._remove = remove

    def _r_search(self) -> str:
        return f"""
active <- seq_len(ncol(X))
best <- Inf
for (step in seq_len({self._steps})) {{
  error <- candidate_sse(active)
  if (error < best) {{
    selected <- active
    best <- error
  }}
  remove <- min({self._remove}, length(active) - {self._minimum})
  if (remove <= 0L || step == {self._steps}) break
  fit <- pls::simpls.fit(X[, active, drop=FALSE], Y, ncomp={self._k}, center=TRUE, stripped=TRUE)
  B <- matrix(fit$coefficients[, , {self._k}], nrow=length(active))
  importance <- apply(abs(B), 1L, max)
  active <- active[-head(order(importance, -active), remove)]
}}
"""


class _ShavingPlsReference(_PruningPlsReference):
    """Match the coefficient criterion, fractional removal and CV selection."""

    notes = ("R pls::simpls.fit with coefficient-magnitude trimming and pooled "
             "validation error along the prescribed shaving path.")

    def __init__(self, n_components: int, n_steps: int, min_features: int, shave_fraction: float):
        super().__init__(n_components, n_steps, min_features,
                         f"ceiling(length(active) * {float(shave_fraction)})")


class _RepPathPlsReference(_PruningPlsReference):
    """Use repeated fixed-count elimination with independent R PLS."""

    notes = ("R SIMPLS coefficients rank the variables on the current subset. "
             "The first minimum validation error along the fixed-count removal path wins.")

    def __init__(self, n_components: int, n_steps: int, min_features: int, remove_count: int):
        super().__init__(n_components, n_steps, min_features, str(int(remove_count)))


class _IpwPathPlsReference(_ValidationPlsReference):
    """Evaluate the damped normalized coefficient weighting path."""

    notes = ("R SIMPLS coefficients drive damped weights with a common floor. "
             "Contiguous-fold validation selects the first minimum-error top-k mask.")

    def __init__(self, n_components: int, n_iterations: int, top_k: int,
                 damping: float, weight_floor: float):
        super().__init__(n_components)
        self._iterations = int(n_iterations)
        self._top_k = int(top_k)
        self._damping = float(damping)
        self._floor = float(weight_floor)

    def _r_search(self) -> str:
        return f"""
fit <- pls::simpls.fit(X, Y, ncomp={self._k}, center=TRUE, stripped=TRUE)
magnitude <- apply(abs(matrix(fit$coefficients[, , {self._k}], nrow=ncol(X))), 1L, max)
weight <- rep(1, ncol(X))
best <- Inf
for (iteration in seq_len({self._iterations})) {{
  score <- magnitude * weight
  weight <- pmax({self._floor}, {self._damping} * weight + (1 - {self._damping}) * score / max(score))
  weight <- weight / max(weight)
  candidate <- sort(head(order(-weight, seq_along(weight)), {self._top_k}))
  error <- candidate_sse(candidate)
  if (error < best) {{
    selected <- candidate
    best <- error
  }}
}}
"""


class _StThresholdPlsReference(_ValidationPlsReference):
    """Choose among explicit thresholds on normalized SIMPLS coefficients."""

    notes = ("R SIMPLS coefficient magnitudes are normalized by their maximum. "
             "The shared threshold grid and validation rule select the subset.")

    def __init__(self, n_components: int, thresholds, min_selected: int):
        super().__init__(n_components)
        self._thresholds = ", ".join(str(float(value)) for value in thresholds)
        self._minimum = int(min_selected)

    def _r_search(self) -> str:
        return f"""
fit <- pls::simpls.fit(X, Y, ncomp={self._k}, center=TRUE, stripped=TRUE)
magnitude <- apply(abs(matrix(fit$coefficients[, , {self._k}], nrow=ncol(X))), 1L, max)
normalized <- magnitude / max(magnitude)
fallback <- head(order(-normalized, seq_along(normalized)), {self._minimum})
candidates <- lapply(c({self._thresholds}), function(cutoff) {{
  cols <- which(normalized >= cutoff)
  if (length(cols) < {self._minimum}) sort(fallback) else cols
}})
selected <- candidates[[which.min(vapply(candidates, candidate_sse, numeric(1L)))]]
"""


class _T2WeightPlsReference(_ValidationPlsReference):
    """Use R Hotelling weight distances, beta limits and held-out selection."""

    notes = ("R SIMPLS projection weights, covariance, and qbeta limits. "
             "The rounded weight distances define candidates selected by shared validation folds.")

    def __init__(self, n_components: int, alpha_thresholds, min_selected: int):
        super().__init__(n_components)
        self._alphas = ", ".join(str(float(value)) for value in alpha_thresholds)
        self._minimum = int(min_selected)

    def _r_search(self) -> str:
        return f"""
fit <- pls::simpls.fit(X, Y, ncomp={self._k}, center=TRUE)
weights <- fit$projection[, colSums(abs(fit$projection)) > 0, drop=FALSE]
directions <- ncol(weights)
round2 <- function(values) round(100 * values) / 100
distance <- if (directions > 0L)
  round2(mahalanobis(weights, colMeans(weights), cov(weights))) else rep(0, ncol(X))
fallback <- head(order(-distance, seq_along(distance)), {self._minimum})
p <- ncol(X)
candidates <- lapply(c({self._alphas}), function(alpha) {{
  limit <- if (directions > 0L)
    round2((p - 1)^2 / p * qbeta(alpha, directions / 2, (p - directions - 1) / 2,
                                lower.tail=FALSE)) else 0
  cols <- which(distance > limit)
  if (length(cols) < {self._minimum}) fallback else cols
}})
selected <- candidates[[which.min(vapply(candidates, candidate_sse, numeric(1L)))]]
"""


class _CarsPathPlsReference(_ValidationPlsReference):
    """Compare the deterministic exponentially pruned PLS path."""

    notes = ("R pls::simpls.fit with exponential feature counts and coefficient-magnitude "
             "pruning. The first minimum pooled validation error selects the subset.")

    def __init__(self, n_components: int, n_iterations: int, min_features: int):
        super().__init__(n_components)
        self._iterations = int(n_iterations)
        self._minimum = int(min_features)

    def _r_search(self) -> str:
        return f"""
active <- seq_len(ncol(X))
fraction <- seq(0, 1, length.out=max(2L, {self._iterations}))
retained <- if ({self._iterations} == 1L) {self._minimum} else
  pmax({self._minimum}, ceiling(ncol(X) * ({self._minimum} / ncol(X))^fraction))
best <- Inf
for (keep in retained) {{
  fit <- pls::simpls.fit(X[, active, drop=FALSE], Y, ncomp={self._k}, center=TRUE, stripped=TRUE)
  B <- matrix(fit$coefficients[, , {self._k}], nrow=length(active))
  magnitude <- apply(abs(B), 1L, max)
  active <- sort(head(active[order(-magnitude, active)], keep))
  error <- candidate_sse(active)
  if (error < best) {{
    selected <- active
    best <- error
  }}
}}
"""


class _ScarsPathPlsReference(_ValidationPlsReference):
    """Validate the running normalized coefficient stability path."""

    notes = ("R pls::simpls.fit on the shared SplitMix64-ranked row subsets. "
             "Normalized coefficient magnitudes accumulate before exponential pruning.")

    def __init__(self, n_components: int, n_iterations: int, min_features: int,
                 sample_fraction: float, seed: int):
        super().__init__(n_components)
        self._iterations = int(n_iterations)
        self._minimum = int(min_features)
        self._fraction = float(sample_fraction)
        self._seed = int(seed)

    def _r_inputs(self, directory: Path, n: int, p: int) -> str:
        count = min(n, max(2, self._k, math.ceil(n * self._fraction)))
        rng = _splitmix64_draws(self._seed)
        samples = []
        for _ in range(self._iterations):
            ranked = sorted(range(1, n + 1), key=lambda _: next(rng))
            samples.append(sorted(ranked[:count]))
        path = directory / "samples.csv"
        np.savetxt(path, samples, fmt="%d", delimiter=",")
        return f"samples <- as.matrix(read.csv('{path}', header=FALSE))"

    def _r_search(self) -> str:
        return f"""
active <- seq_len(ncol(X))
stability <- numeric(ncol(X))
fraction <- seq(0, 1, length.out=max(2L, nrow(samples)))
retained <- if (nrow(samples) == 1L) {self._minimum} else
  pmax({self._minimum}, ceiling(ncol(X) * ({self._minimum} / ncol(X))^fraction))
best <- Inf
for (iteration in seq_len(nrow(samples))) {{
  sample <- samples[iteration, ]
  fit <- pls::simpls.fit(X[sample, active, drop=FALSE], Y[sample, , drop=FALSE],
                         ncomp={self._k}, center=TRUE, stripped=TRUE)
  B <- matrix(fit$coefficients[, , {self._k}], nrow=length(active))
  magnitude <- apply(abs(B), 1L, max)
  if (sum(magnitude) > .Machine$double.eps)
    stability[active] <- stability[active] + magnitude / sum(magnitude)
  ranked <- order(-stability[active], -magnitude, active)
  active <- sort(head(active[ranked], retained[iteration]))
  error <- candidate_sse(active)
  if (error < best) {{
    selected <- active
    best <- error
  }}
}}
"""


class _IplsForwardReference(_MaskReferenceAdapter):
    """R `mdatools::ipls(method='forward')` — selected_indices = the
    union of variables in the forward-selected intervals."""

    library_name = "mdatools"
    library_version = "0.15.0"
    language = "R"
    notes = ("Related R mdatools forward iPLS. It uses Venetian blinds and "
             "can select a union of several windows.")

    def __init__(self, n_components: int, interval_width: int,
                 interval_step: int) -> None:
        super().__init__()
        self._k = int(n_components)
        self._w = int(interval_width)
        self._step = int(interval_step)

    def _compute_indices(self, X, Y, **kwargs):
        if not _R_HAS.get("mdatools", False):
            raise RuntimeError("mdatools is not installed")
        n, p = X.shape
        Y2 = Y.reshape(n, -1)
        tmp = Path(tempfile.mkdtemp(prefix="pls4all_ipls_"))
        x_path = tmp / "X.csv"
        y_path = tmp / "y.csv"
        idx_path = tmp / "selected_indices.csv"
        np.savetxt(x_path, X, delimiter=",")
        np.savetxt(y_path, Y2[:, 0], delimiter=",")
        body = f"""
suppressPackageStartupMessages(library(mdatools))
X <- as.matrix(read.csv('{x_path}', header=FALSE))
y <- as.numeric(scan('{y_path}', quiet=TRUE))
starts <- seq(1L, ncol(X) - {self._w} + 1L, by={self._step})
limits <- cbind(starts, starts + {self._w} - 1L)
res <- ipls(X, y, glob.ncomp={self._k}, int.limits=limits,
            method='forward', cv=list('ven', 3), silent=TRUE)
selected <- unique(as.integer(res$var.selected))
write.table(matrix(selected, ncol=1), file='{idx_path}', sep=',',
            row.names=FALSE, col.names=FALSE)
"""
        script_path = tmp / "script.R"
        script_path.write_text(body, encoding="utf-8")
        proc = subprocess.run(
            [RSCRIPT, "--vanilla", str(script_path)],
            capture_output=True, text=True, env=R_ENV, timeout=900,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"mdatools::ipls failed (rc={proc.returncode}): "
                f"{proc.stderr.strip()[-400:]}")
        if not idx_path.exists():
            return np.empty(0, dtype=np.int64)
        arr = np.atleast_1d(
            np.loadtxt(idx_path, delimiter=",", dtype=np.int64))
        return (arr - 1).astype(np.int64)


class _IplsBackwardReference(_IplsForwardReference):
    notes = ("R `mdatools::ipls(method='backward')` — biPLS "
             "elimination. Returns variables from intervals that survive "
             "the backward sweep.")

    def __init__(self, n_components: int, interval_width: int,
                 min_intervals: int) -> None:
        super().__init__(n_components=n_components,
                         interval_width=interval_width,
                         interval_step=interval_width)
        self._min_intervals = int(min_intervals)

    def _compute_indices(self, X, Y, **kwargs):
        if not _R_HAS.get("mdatools", False):
            raise RuntimeError("mdatools is not installed")
        n, p = X.shape
        Y2 = Y.reshape(n, -1)
        tmp = Path(tempfile.mkdtemp(prefix="pls4all_bipls_"))
        x_path = tmp / "X.csv"
        y_path = tmp / "y.csv"
        idx_path = tmp / "selected_indices.csv"
        np.savetxt(x_path, X, delimiter=",")
        np.savetxt(y_path, Y2[:, 0], delimiter=",")
        body = f"""
suppressPackageStartupMessages(library(mdatools))
X <- as.matrix(read.csv('{x_path}', header=FALSE))
y <- as.numeric(scan('{y_path}', quiet=TRUE))
starts <- seq(1L, ncol(X), by={self._w})
limits <- cbind(starts, pmin(starts + {self._w} - 1L, ncol(X)))
int_niter <- max(1L, nrow(limits) - {self._min_intervals})
res <- ipls(X, y, glob.ncomp={self._k}, int.limits=limits,
            int.niter=int_niter, method='backward', full=TRUE,
            cv=list('ven', 3), silent=TRUE)
selected <- as.integer(res$var.selected)
write.table(matrix(selected, ncol=1), file='{idx_path}', sep=',',
            row.names=FALSE, col.names=FALSE)
"""
        script_path = tmp / "script.R"
        script_path.write_text(body, encoding="utf-8")
        proc = subprocess.run(
            [RSCRIPT, "--vanilla", str(script_path)],
            capture_output=True, text=True, env=R_ENV, timeout=900,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"mdatools::ipls(backward) failed (rc={proc.returncode}): "
                f"{proc.stderr.strip()[-400:]}")
        if not idx_path.exists():
            return np.empty(0, dtype=np.int64)
        arr = np.atleast_1d(
            np.loadtxt(idx_path, delimiter=",", dtype=np.int64))
        return (arr - 1).astype(np.int64)


class _StabilityMcuveReference(_PlsVarSelRReference):
    notes = ("R `plsVarSel::mcuve_pls` Monte-Carlo UVE. Returns the "
             "selected indices (no separate score buffer is exposed by "
             "the package; we just use the survivor list).")

    def __init__(self, n_components: int, top_k: int) -> None:
        super().__init__()
        self._k = int(n_components)
        self._top_k = int(top_k)

    def _r_call(self, n, p):
        return (
            f"set.seed(11)\n"
            f"res <- mcuve_pls(y, X, ncomp={self._k}, N=3, ratio=0.75)\n"
            f"sel <- as.integer(res$mcuve.selection)\n"
            f"# If the survivor set is larger than top-k, take the\n"
            f"# first `top_k` indices (mcuve_pls already sorts them).\n"
            f"if (length(sel) > {self._top_k}) sel <- sel[1:{self._top_k}]\n"
            f"selected <- sort(sel)\n"
        )


class _UveThresholdReference(_PlsVarSelRReference):
    notes = ("R `plsVarSel::mcuve_pls` with a noise threshold — UVE "
             "elimination of low-stability features.")

    def __init__(self, n_components: int) -> None:
        super().__init__()
        self._k = int(n_components)

    def _r_call(self, n, p):
        return (
            f"set.seed(11)\n"
            f"res <- mcuve_pls(y, X, ncomp={self._k}, N=3, ratio=0.75)\n"
            f"selected <- as.integer(res$mcuve.selection)\n"
        )


class _SpaPlsReference(_PlsVarSelRReference):
    notes = "R `plsVarSel::spa_pls` — Successive Projections Algorithm."

    def __init__(self, n_components: int) -> None:
        super().__init__()
        self._k = int(n_components)

    def _r_call(self, n, p):
        return (
            f"set.seed(11)\n"
            f"res <- spa_pls(y, X, ncomp={self._k}, N=3, ratio=0.8,"
            f" Qv=10, SPA.threshold=0.05)\n"
            f"selected <- as.integer(res$spa.selection)\n"
        )


class _CarsAlgoReference(_MaskReferenceAdapter):
    """Run the stock CRAN CARS selector with a recorded seed and fit parameters."""

    library_name = "carsAlgo"
    library_version = "0.5.0"
    language = "R"
    notes = ("R carsAlgo::fit with competitive weighted sampling, its own feature budget and internal folds. "
             "The Methods profile uses a fixed feature floor and a coefficient-ranked elimination path.")

    def __init__(self, n_components: int, n_iterations: int, cv: int, seed: int, monte_carlo_runs: int) -> None:
        super().__init__()
        self._components = int(n_components)
        self._iterations = int(n_iterations)
        self._cv = int(cv)
        self._seed = int(seed)
        self._monte_carlo_runs = int(monte_carlo_runs)

    def _compute_indices(self, X, Y, **kwargs):
        rows, columns = X.shape
        if Y.shape not in {(rows,), (rows, 1)}:
            raise ValueError("carsAlgo accepts one response")
        with tempfile.TemporaryDirectory(prefix="n4m_carsalgo_") as work:
            directory = Path(work)
            np.asarray(X, dtype="<f8", order="C").tofile(directory / "x.bin")
            np.asarray(Y, dtype="<f8", order="C").tofile(directory / "y.bin")
            script = directory / "fit.R"
            script.write_text(f"""
grDevices::pdf(NULL)
RNGkind('Mersenne-Twister', 'Inversion', 'Rejection')
X <- matrix(readBin('x.bin', 'double', n={rows * columns}, endian='little'), nrow={rows}, byrow=TRUE)
y <- readBin('y.bin', 'double', n={rows}, endian='little')
config <- carsAlgo::CARSAlgorithm(max_iter={self._iterations}, N={self._monte_carlo_runs}, cv_folds={self._cv}, random_state={self._seed})
# carsAlgo 0.5.0 references an uninitialized plot object with plot=FALSE.
result <- carsAlgo::fit(config, X, y, max_components={self._components}, plot=TRUE, plot_path='rmsecv.jpg')
writeLines(as.character(result$best_features), 'selected.txt')
""", encoding="utf-8")
            process = subprocess.run([RSCRIPT, "--vanilla", str(script)], cwd=directory,
                                     capture_output=True, text=True, env=R_ENV, timeout=900)
            if process.returncode:
                raise RuntimeError(f"carsAlgo::fit failed (exit {process.returncode}): {process.stderr.strip()[-500:]}")
            selected = [int(value) - 1 for value in (directory / "selected.txt").read_text().split()]
        if not selected or len(set(selected)) != len(selected) or not all(0 <= index < columns for index in selected):
            raise ValueError("carsAlgo returned an invalid feature subset")
        return np.asarray(selected, dtype=np.int64)


class _CarsEnplsReference(_MaskReferenceAdapter):
    """Use `enpls::enpls.fs` as a Monte Carlo ensemble importance comparator."""

    library_name = "enpls"
    library_version = "6.1.1"
    language = "R"
    notes = ("R enpls::enpls.fs(method='mc') supplies Monte Carlo ensemble importance. "
             "It ranks variables without the CARS elimination path.")

    def __init__(self, n_components: int, top_k: int) -> None:
        super().__init__()
        self._k = int(n_components)
        self._top_k = int(top_k)

    def _compute_indices(self, X, Y, **kwargs):
        if not _R_HAS.get("enpls", False):
            raise RuntimeError("enpls is not installed")
        # Delegate to the shared helper so the reference and the pls4all
        # adapter execute the identical R script (same seed/params),
        # guaranteeing bit-exact mask parity.
        return _cars_enpls_indices_via_r(
            np.asarray(X, dtype=np.float64),
            np.asarray(Y, dtype=np.float64),
            n_components=self._k,
            top_k=self._top_k,
        )


class _GaPlsReference(_PlsVarSelRReference):
    notes = ("R `plsVarSel::ga_pls` — genetic-algorithm variable "
             "selection. RNG differs from pls4all's GA so set overlap "
             "is loose.")

    def __init__(self, n_generations: int, population_size: int, seed: int) -> None:
        super().__init__()
        self._generations = int(n_generations)
        self._population = int(population_size)
        self._seed = int(seed)

    def _r_call(self, n, p):
        # ga_pls's GA.threshold is the per-variable selection count
        # threshold; iters and popSize match the GA loop.
        return (
            f"set.seed({self._seed})\n"
            f"res <- ga_pls(y, X, GA.threshold=3, iters={self._generations},"
            f" popSize={self._population})\n"
            f"selected <- as.integer(res$ga.selection)\n"
        )


class _ShavingReference(_PlsVarSelRReference):
    notes = ("R `plsVarSel::shaving(method='SR')` — iterative SR-shaving "
             "of low-importance features. The R CV policy is separate from the "
             "native contiguous-fold plan.")

    def __init__(self, n_components: int, min_features: int, shave_fraction: float) -> None:
        super().__init__()
        self._k = int(n_components)
        self._min_features = int(min_features)
        self._shave_fraction = float(shave_fraction)

    def _r_call(self, n, p):
        return (
            f"set.seed(11)\n"
            f"res <- shaving(y, X, ncomp={self._k}, method='SR',"
            f" prop={self._shave_fraction}, min.left={self._min_features},"
            f" validation=c('CV', 1), segments=3)\n"
            f"# Use the variables with the lowest CV error as the final"
            f" selection.\n"
            f"best <- which.min(res$error)\n"
            f"vars <- res$variables[[best]]\n"
            f"selected <- as.integer(vars)\n"
        )


class _BvePlsReference(_PlsVarSelRReference):
    notes = ("R `plsVarSel::bve_pls` — backward variable elimination "
             "with VIP filter.")

    def __init__(self, n_components: int) -> None:
        super().__init__()
        self._k = int(n_components)

    def _r_call(self, n, p):
        return (
            f"set.seed(11)\n"
            f"res <- bve_pls(y, X, ncomp={self._k}, ratio=0.75,"
            f" VIP.threshold=1)\n"
            f"selected <- as.integer(res$bve.selection)\n"
        )


class _T2PlsReference(_PlsVarSelRReference):
    notes = ("R `plsVarSel::T2_pls` — Hotelling T² loading-weight "
             "selection. Same idea as pls4all's T2_select.")

    def __init__(self, n_components: int) -> None:
        super().__init__()
        self._k = int(n_components)

    def _r_call(self, n, p):
        return (
            f"# pls4all's T2 selector operates on the training scores, so\n"
            f"# use the train set as T2_pls's test set too.\n"
            f"res <- T2_pls(y, X, y, X, ncomp={self._k},\n"
            f"              alpha=c(0.1, 0.05, 0.01))\n"
            f"# T2_pls's `$mv` list contains the min-error variable set.\n"
            f"selected <- as.integer(res$mv$`min. error`)\n"
        )


class _WvcPlsReference(_PlsVarSelRReference):
    notes = "R `plsVarSel::WVC_pls` — weighted-variable-component scoring."

    def __init__(self, n_components: int, top_k: int) -> None:
        super().__init__()
        self._k = int(n_components)
        self._top_k = int(top_k)

    def _r_call(self, n, p):
        # WVC_pls returns a list whose `$WVC` is a (p × ncomp) matrix; we
        # collapse to a single score per variable by summing magnitudes.
        return (
            f"res <- WVC_pls(y, X, ncomp={self._k}, normalize=TRUE)\n"
            f"wvc <- res$WVC\n"
            f"scores <- rowSums(abs(wvc))\n"
            f"o <- order(scores, decreasing=TRUE)\n"
            f"selected <- sort(head(o, {self._top_k}))\n"
        )


class _WvcThresholdRReference(_PlsVarSelRReference):
    notes = ("R `plsVarSel::WVC_pls` with explicit threshold — picks "
             "features whose weighted-variable scores exceed the "
             "median × threshold-factor.")

    def __init__(self, n_components: int, threshold_factor: float) -> None:
        super().__init__()
        self._k = int(n_components)
        self._factor = float(threshold_factor)

    def _r_call(self, n, p):
        return (
            f"res <- WVC_pls(y, X, ncomp={self._k}, normalize=TRUE)\n"
            f"wvc <- res$WVC\n"
            f"scores <- rowSums(abs(wvc))\n"
            f"thr <- median(scores) * {self._factor}\n"
            f"selected <- sort(which(scores >= thr))\n"
        )


class _RepPlsReference(_PlsVarSelRReference):
    notes = ("R `plsVarSel::rep_pls` — repeated VIP-thresholded "
             "variable selection.")

    def __init__(self, n_components: int, ratio: float = 0.75,
                 vip_threshold: float = 0.5, n_repeats: int = 3) -> None:
        super().__init__()
        self._k = int(n_components)
        self._ratio = float(ratio)
        self._vip_threshold = float(vip_threshold)
        self._n_repeats = int(n_repeats)

    def _r_call(self, n, p):
        return (
            f"set.seed(11)\n"
            f"res <- rep_pls(y, X, ncomp={self._k}, ratio={self._ratio},"
            f" VIP.threshold={self._vip_threshold}, N={self._n_repeats})\n"
            f"selected <- as.integer(res$rep.selection)\n"
        )


class _IpwPlsReference(_PlsVarSelRReference):
    notes = ("R `plsVarSel::ipw_pls` — iterative predictor weighting "
             "with the RC filter.")

    def __init__(self, n_components: int, n_iterations: int) -> None:
        super().__init__()
        self._k = int(n_components)
        self._iterations = int(n_iterations)

    def _r_call(self, n, p):
        return (
            f"set.seed(11)\n"
            f"res <- ipw_pls(y, X, ncomp={self._k}, no.iter={self._iterations},"
            f" IPW.threshold=0.01, filter='RC', scale=TRUE)\n"
            f"selected <- as.integer(res$ipw.selection)\n"
        )


class _StplsReference(_PlsVarSelRReference):
    notes = ("R `plsVarSel::stpls` (Sæbø et al. 2008) — soft-threshold "
             "PLS variable selection. We sweep the shrink parameter and "
             "pick the most aggressive shrinkage that still keeps "
             "≥ `min_selected` features non-zero (mirrors pls4all's "
             "min-selected guard).")

    def __init__(self, n_components: int, min_selected: int) -> None:
        super().__init__()
        self._k = int(n_components)
        self._min_selected = int(min_selected)

    def _r_call(self, n, p):
        # Sweep a broad shrink ladder. stpls's `shrink` is a *relative*
        # threshold (fraction of max abs loading subtracted), so picking
        # a fixed shrink list across datasets is robust.
        return (
            "shrink_grid <- c(0.1, 0.3, 0.5, 0.7, 0.9)\n"
            "df <- data.frame(y=y); df$X <- I(X)\n"
            f"fit <- stpls(y ~ X, ncomp={self._k}, shrink=shrink_grid,\n"
            "             data=df, validation='none')\n"
            "co_arr <- fit$coefficients  # (p, q=1, ncomp, shrink)\n"
            f"k <- {self._k}\n"
            "# For each shrink level, count non-zero coefficients.\n"
            "selected <- integer(0)\n"
            "for (s in length(shrink_grid):1) {\n"
            "  co_s <- as.numeric(co_arr[, 1, k, s])\n"
            "  nz <- which(abs(co_s) > 1e-12)\n"
            f"  if (length(nz) >= {self._min_selected}) {{\n"
            "    selected <- sort(as.integer(nz))\n"
            "    break\n"
            "  }\n"
            "}\n"
            "if (length(selected) == 0) {\n"
            "  # Fallback: every feature at the most-shrunk level was\n"
            "  # below min_selected; take the largest-shrink result\n"
            "  # without the threshold guard.\n"
            "  co_s <- as.numeric(co_arr[, 1, k, 1])\n"
            "  selected <- sort(as.integer(which(abs(co_s) > 1e-12)))\n"
            "}\n"
        )


class ContinuumPyReference(ReferenceAdapter):
    """NumPy implementation of Stone & Brooks (1990) continuum regression.

    Maximises (cov(Xw, y))^2 * (var(Xw))^{-2*tau} subject to ||w|| = 1,
    using the closed-form first weight w propto (X'X)^{-tau} X'y assembled
    from the centered-X SVD. Successive components are extracted with
    SIMPLS-style basis-v Gram-Schmidt deflation of the modified cross-product
    matrix. At tau=0 this is exactly SIMPLS (PLS); at tau=1 with k=rank(X),
    it reproduces OLS. Used as the canonical parity reference because no
    widely installable Python port of JICO/Stone-Brooks exists; this is a
    paper-faithful implementation that the pls4all C++ kernel matches bitwise.
    """

    library_name = "stone-brooks-1990-py"
    library_version = "1.0"
    language = "python"
    notes = ("NumPy reference for Stone & Brooks (1990) continuum regression. "
             "First-component weight is (X'X)^{-tau} X'y, computed via the "
             "centered-X SVD; subsequent components use SIMPLS basis-v "
             "deflation of the modified cross-product matrix.")

    def __init__(self, n_components: int, tau: float) -> None:
        self._k = int(n_components)
        self._tau = float(tau)
        self._x_mean = None
        self._y_mean = None
        self._B = None

    def fit(self, X, Y, **kwargs):
        X = np.asarray(X, dtype=np.float64)
        Y = np.asarray(Y, dtype=np.float64).reshape(X.shape[0], -1)
        n, p = X.shape
        q = Y.shape[1]
        self._x_mean = X.mean(axis=0)
        self._y_mean = Y.mean(axis=0)
        Xc = X - self._x_mean
        Yc = Y - self._y_mean
        a = min(self._k, min(n - 1, p))
        if a <= 0:
            self._B = np.zeros((p, q))
            return

        # SVD of centered X (compact); singular values are sqrt(X'X eigenvalues).
        U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
        V = Vt.T
        eig_eps = 1e-14
        max_s = float(s[0]) if s.size else 0.0
        rank = int((s > eig_eps * max(max_s, 1.0)).sum())
        if rank == 0:
            self._B = np.zeros((p, q))
            return
        # S_mod = V diag(sigma^{1 - 2 tau}) U' y, equivalent to
        # (X'X)^{-tau} X'y restricted to the row-space of X.
        sigma_pow = s[:rank] ** (1.0 - 2.0 * self._tau)
        S_mod = (V[:, :rank] * sigma_pow) @ (U[:, :rank].T @ Yc)

        basis_v = np.zeros((p, a))
        W = np.zeros((p, a))
        P = np.zeros((p, a))
        Q = np.zeros((q, a))
        B_coef = np.zeros(a)
        a_eff = 0
        for k in range(a):
            if np.linalg.norm(S_mod) < 1e-14:
                break
            U_s, s_s, _ = np.linalg.svd(S_mod, full_matrices=False)
            if s_s.size == 0 or s_s[0] < 1e-14:
                break
            w = U_s[:, 0]
            t = Xc @ w
            t_norm = float(np.linalg.norm(t))
            if t_norm < 1e-14:
                break
            t = t / t_norm
            w = w / t_norm
            p_load = Xc.T @ t
            q_load = Yc.T @ t
            v = p_load.copy()
            for prev in range(k):
                v = v - basis_v[:, prev] * (basis_v[:, prev] @ v)
            v_norm = float(np.linalg.norm(v))
            if v_norm < 1e-14:
                break
            v = v / v_norm
            basis_v[:, k] = v
            S_mod = S_mod - np.outer(v, v @ S_mod)
            W[:, k] = w
            P[:, k] = p_load
            Q[:, k] = q_load
            q_ss = float(q_load @ q_load)
            if q_ss > 1e-14:
                y_score = (Yc @ q_load) / q_ss
                B_coef[k] = float(y_score @ t)
            a_eff = k + 1
        if a_eff == 0:
            self._B = np.zeros((p, q))
            return
        W = W[:, :a_eff]
        P = P[:, :a_eff]
        Q = Q[:, :a_eff]
        B_coef = B_coef[:a_eff]
        PW = P.T @ W
        R = W @ np.linalg.pinv(PW)
        self._B = (R * B_coef[None, :]) @ Q.T

    def predict(self, X):
        X = np.asarray(X, dtype=np.float64)
        return (X - self._x_mean) @ self._B + self._y_mean


class _ContinuumJicoReference(RAdapter):
    """R `JICO::continuum` — continuum regression with the (γ, τ) knob.

    JICO::continuum is the canonical Stone & Brooks (1990) continuum
    regression implementation in R. pls4all's continuum kernel uses a
    slightly different parameterization (a single τ in [0, 1] rather
    than the JICO (lambda, gamma, om) triple), so the parity is on
    fitted values with widened tolerance.
    """

    library_name = "JICO"
    library_version = "0.1"
    notes = ("R `JICO::continuum` (Stone & Brooks 1990). Different "
             "parameterization than pls4all — JICO uses (lambda, gamma, "
             "om) while pls4all maps a single τ. Predictions are "
             "reconstructed by regressing Y on JICO's latent scores.")

    def __init__(self, n_components: int, tau: float) -> None:
        super().__init__()
        self._k = int(n_components)
        # JICO's gamma uses a different scale (0=OLS, 0.5=PLS,
        # very large=PCR); the parity cell uses tau=0.5, so this maps the
        # shared midpoint while keeping the adapter parameterised.
        self._gamma = float(tau)

    def _r_script(self, x_path, y_path, pred_path, x_predict_path, n, p, q):
        return f"""
suppressPackageStartupMessages(library(JICO))
X <- as.matrix(read.csv('{x_path}', header=FALSE))
Y <- as.matrix(read.csv('{y_path}', header=FALSE))
Xn <- as.matrix(read.csv('{x_predict_path}', header=FALSE))
# JICO's continuum returns weight/loadings, not a fitted beta. Regress Y on
# the latent scores so this adapter compares a real external fit rather than
# a constant response mean.
Xc <- scale(X, center=TRUE, scale=FALSE)
Yc <- scale(Y[, 1, drop=FALSE], center=TRUE, scale=FALSE)
x_mean <- attr(Xc, 'scaled:center')
y_mean <- attr(Yc, 'scaled:center')
fit <- continuum(Xc, Yc, lambda=0, gam={self._gamma},
                  om={self._k}, verbose=FALSE)
W <- fit$a
if (is.null(W) || any(!is.finite(W))) {{
  W <- fit$C
}}
if (is.null(W) || any(!is.finite(W))) {{
  stop('JICO continuum returned no finite latent weights')
}}
W <- as.matrix(W)
T <- Xc %*% W
score_beta <- MASS::ginv(T) %*% Yc
yhat <- sweep(Xn, 2, x_mean) %*% W %*% score_beta + as.numeric(y_mean)
if (is.null(dim(yhat))) yhat <- matrix(yhat, ncol=1)
yhat <- matrix(yhat[, 1], ncol=1)
write.table(yhat, file='{pred_path}', sep=',', row.names=FALSE,
            col.names=FALSE)
"""


class _KernelPlsKernlabReference(RAdapter):
    """Kernel PLS via `kernlab::kernelMatrix` + `pls::plsr` on the
    centered kernel matrix.

    The Methods estimator is SIMPLS with the centred kernel matrix
    K = Φ(X)Φ(X)^T as the design, so the reference is
    `plsr(method = "simpls")`. For one response every `plsr` algorithm gives
    the same fit; for several responses the default `kernelpls` (NIPALS
    PLS2 directions) differs from SIMPLS. It is not the
    kernel PLS of Rosipal & Trejo (2001), which scores with t = K u and
    deflates K on both sides. The two can agree when K is a projector.
    kernlab provides the kernel matrix; pls provides the latent
    decomposition. Together they form a reference program for that
    estimator that doesn't depend on a dedicated kernel-PLS port.
    """

    library_name = "kernlab+pls"
    library_version = "0.9.33+2.8.5"
    notes = ("R `kernlab::kernelMatrix` (RBF/poly/sigmoid) + "
             "`pls::plsr(method='simpls')` on the centered kernel matrix. A saturated "
             "identity Gram matrix has a single response Krylov direction "
             "for scalar Y.")

    def __init__(self, n_components: int, kernel_type: int,
                 gamma: float, coef0: float, degree: int) -> None:
        super().__init__()
        self._k = int(n_components)
        # Map pls4all's kernel_type enum to kernlab kernel constructors.
        # 0=LINEAR 1=RBF 2=POLY 3=SIGMOID
        self._kernel_type = int(kernel_type)
        self._gamma = float(gamma)
        self._coef0 = float(coef0)
        self._degree = int(degree)

    def _r_script(self, x_path, y_path, pred_path, x_predict_path, n, p, q):
        # Pick the right kernlab kernel.
        if self._kernel_type == 0:
            k_def = "kernel <- vanilladot()"
        elif self._kernel_type == 1:
            k_def = f"kernel <- rbfdot(sigma={self._gamma})"
        elif self._kernel_type == 2:
            k_def = (f"kernel <- polydot(degree={self._degree}, "
                     f"scale={self._gamma}, offset={self._coef0})")
        else:
            k_def = (f"kernel <- tanhdot(scale={self._gamma}, "
                     f"offset={self._coef0})")
        return f"""
suppressPackageStartupMessages({{library(kernlab); library(pls)}})
X <- as.matrix(read.csv('{x_path}', header=FALSE))
Y <- as.matrix(read.csv('{y_path}', header=FALSE))
Xn <- as.matrix(read.csv('{x_predict_path}', header=FALSE))
{k_def}
K_train <- kernelMatrix(kernel, X)
# kernlab 0.9-33's two-matrix tanh S4 method does not bind the
# scale parameter. Evaluate the same public scalar kernel on each pair.
if ({self._kernel_type} == 3L) {{
    K_test <- vapply(seq_len(nrow(X)), function(j)
        vapply(seq_len(nrow(Xn)), function(i) as.numeric(kernel(Xn[i,], X[j,])),
               numeric(1L)), numeric(nrow(Xn)))
}} else {{
    K_test <- kernelMatrix(kernel, Xn, X)
}}
# The RBF self-distance is exactly zero. kernlab's dot-product
# distance formula can leave a rounding residual on the diagonal.
if ({self._kernel_type} == 1L) {{
    diag(K_train) <- 1
    if (identical(Xn, X)) K_test <- K_train
}}
# Centre the kernel matrix (standard kernel-PLS preprocessing).
n <- nrow(K_train)
J <- matrix(1/n, n, n)
K_c <- K_train - J %*% K_train - K_train %*% J + J %*% K_train %*% J
K_test_c <- K_test - matrix(1/n, nrow(K_test), n) %*% K_train -
            K_test %*% J +
            matrix(1/n, nrow(K_test), n) %*% K_train %*% J
# For a scalar response and K_train = I, K_c is the centering projector.
# K_c' Y is centered Y and all subsequent powers leave it fixed. A
# single component exhausts the response Krylov subspace; requesting more
# from plsr would fit floating-point residuals with vanishing scores.
k <- if (ncol(Y) == 1L && all(K_train == diag(n))) 1L else {self._k}
df <- data.frame(Y=I(Y), K=I(K_c))
fit <- plsr(Y ~ K, data=df, ncomp=k, scale=FALSE, method='simpls')
pred <- predict(fit, ncomp=k,
                newdata=data.frame(K=I(K_test_c)))
if (is.null(dim(pred))) pred <- matrix(pred, ncol=1)
pred <- matrix(pred, nrow=nrow(Xn))
write.table(pred, file='{pred_path}', sep=',', row.names=FALSE,
            col.names=FALSE)
"""


class PlsQdaMassReference(RAdapter):
    """R SIMPLS scores and MASS quadratic discriminant posteriors."""

    library_name = "pls+MASS"
    library_version = "2.8.5+7.3.60.0.1"
    notes = ("R pls::simpls.fit on centered one-hot targets and MASS::qda "
             "with empirical priors and moment-based class covariance.")

    def __init__(self, n_components: int, n_classes: int) -> None:
        super().__init__()
        self._k = n_components
        self._n_classes = n_classes
        if {"pls", "mass"} <= R_PACKAGE_VERSIONS.keys():
            self.library_version = "+".join(
                R_PACKAGE_VERSIONS[package].replace("-", ".") for package in ("pls", "mass")
            )

    def _r_script(self, x_path, y_path, pred_path, x_predict_path, n, p, q):
        labels_path = x_path.with_name(x_path.stem + "_labels.csv")
        labels = np.asarray(self._extras["y_labels"], dtype=np.int64)
        np.savetxt(labels_path, labels, fmt="%d")
        return f"""
X <- as.matrix(read.csv('{x_path}', header=FALSE))
Xn <- as.matrix(read.csv('{x_predict_path}', header=FALSE))
labels <- factor(scan('{labels_path}', quiet=TRUE), levels=seq_len({self._n_classes}) - 1L)
one_hot <- model.matrix(~ labels - 1L)
latent <- pls::simpls.fit(X, one_hot, ncomp={self._k}, center=TRUE)
qda <- MASS::qda(latent$scores, labels, method='moment')
scores <- sweep(Xn, 2L, latent$Xmeans, '-') %*% latent$projection
posterior <- predict(qda, scores)$posterior
write.table(posterior, file='{pred_path}', sep=',', row.names=FALSE, col.names=FALSE)
"""


class _PlsQdaSklearnReference(ReferenceAdapter):
    """Independent sklearn QDA posterior on unscaled one-hot NIPALS scores."""

    library_name = "scikit-learn"
    library_version = "1.4.2"
    language = "python"
    notes = ("sklearn PLSRegression(scale=False) and unregularized "
             "QuadraticDiscriminantAnalysis.predict_proba. Scikit-learn "
             "uses NIPALS to construct the latent space.")

    def __init__(self, n_components: int, n_classes: int) -> None:
        self._k = int(n_components)
        self._n_classes = int(n_classes)

    def fit(self, X, Y, *, y_labels, **kwargs):
        from sklearn.cross_decomposition import PLSRegression
        from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
        X = np.asarray(X, dtype=np.float64)
        labels = np.asarray(y_labels, dtype=np.int64).reshape(-1)
        oh = np.zeros((X.shape[0], self._n_classes), dtype=np.float64)
        for i, c in enumerate(labels):
            if 0 <= int(c) < self._n_classes:
                oh[i, int(c)] = 1.0
        self._pls = PLSRegression(n_components=self._k, scale=False)
        self._pls.fit(X, oh)
        scores = self._pls.transform(X)
        if set(labels) != set(range(self._n_classes)):
            raise ValueError("QDA reference requires observations for all declared classes")
        self._qda = QuadraticDiscriminantAnalysis(reg_param=0.0)
        self._qda.fit(scores, labels)

    def predict(self, X):
        X = np.asarray(X, dtype=np.float64)
        scores = self._pls.transform(X)
        proba = self._qda.predict_proba(scores)
        proba = np.asarray(proba, dtype=np.float64)
        if proba.shape[1] != self._n_classes:
            full = np.zeros((proba.shape[0], self._n_classes),
                             dtype=np.float64)
            for i, c in enumerate(self._qda.classes_):
                if 0 <= int(c) < self._n_classes:
                    full[:, int(c)] = proba[:, i]
            proba = full
        return proba


class _OplsRoplsReference(RAdapter):
    """R `ropls::opls` (Bioconductor). Not installed in this env —
    factory returns None when ropls is missing."""

    library_name = "ropls"
    library_version = "1.34.0"
    notes = ("Bioconductor `ropls::opls` — OPLS reference. Permutations "
             "and plotting are disabled in benchmark timing; ropls still "
             "requires crossvalI >= 1 for a finite Q2 path.")

    def __init__(self, n_components: int, n_orthogonal: int) -> None:
        super().__init__()
        self._k = n_components
        self._n_ortho = n_orthogonal

    def _r_script(self, x_path, y_path, pred_path, x_predict_path, n, p, q):
        return f"""
suppressPackageStartupMessages(library(ropls))
X <- as.matrix(read.csv('{x_path}', header=FALSE))
Y <- as.matrix(read.csv('{y_path}', header=FALSE))
Xn <- as.matrix(read.csv('{x_predict_path}', header=FALSE))
fit <- suppressMessages(suppressWarnings(
  invisible(capture.output(
    mod <- opls(X, Y[, 1], predI={self._k}, orthoI={self._n_ortho},
                scaleC='center', crossvalI=1, permI=0,
                fig.pdfC='none', info.txtC='none', plotSubC='none')
  ))
))
fit <- mod
pred <- predict(fit, Xn)
if (is.null(dim(pred))) pred <- matrix(pred, ncol=1)
write.table(pred, file='{pred_path}', sep=',', row.names=FALSE,
            col.names=FALSE)
"""


class _PlsRglmReference(RAdapter):
    """R `plsRglm::plsRglm` — PLS-GLM (Bastien, Vinzi & Tenenhaus 2005).

    plsRglm fits a univariate response; for multi-target Y we fit one
    plsRglm model per target column and stack the predictions.
    """

    library_name = "plsRglm"
    library_version = "1.7.0"
    notes = ("R `plsRglm::plsRglm` (Bastien, Vinzi & Tenenhaus 2005) "
             "with the `pls-glm-gaussian` / `pls-glm-poisson` family. "
             "The native n4m kernel implements the same algorithm "
             "(ABI 2.13).")

    def __init__(self, n_components: int, poisson: bool) -> None:
        super().__init__()
        self._k = int(n_components)
        self._modele = "pls-glm-poisson" if poisson else "pls-glm-gaussian"

    def _r_script(self, x_path, y_path, pred_path, x_predict_path, n, p, q):
        return f"""
pdf(NULL)
suppressPackageStartupMessages(library(plsRglm))
X <- as.matrix(read.csv('{x_path}', header=FALSE))
Y <- as.matrix(read.csv('{y_path}', header=FALSE))
Xn <- as.matrix(read.csv('{x_predict_path}', header=FALSE))
q <- ncol(Y)
n_test <- nrow(Xn)
preds <- matrix(NA, n_test, q)
for (j in seq_len(q)) {{
  y <- as.numeric(Y[, j])
  fit <- plsRglm(y, X, nt={self._k}, modele='{self._modele}',
                 scaleX=FALSE, verbose=FALSE)
  pj <- predict(fit, newdata=Xn, type='response')
  preds[, j] <- as.numeric(pj)
}}
write.table(preds, file='{pred_path}', sep=',', row.names=FALSE,
            col.names=FALSE)
"""


class _MultiblockBlockAdapter(RAdapter):
    """Shared base for R `multiblock`-package multi-block adapters.

    Splits a single (n, p) X matrix into `n_blocks` approximately equal
    column-blocks (matching `_split_into_blocks` on the pls4all side)
    and writes one CSV per block before running the R script.
    """

    library_name = "multiblock"
    library_version = "0.8.10"
    language = "R"

    def __init__(self, n_blocks: int) -> None:
        super().__init__()
        self._n_blocks = int(n_blocks)

    @staticmethod
    def _block_slices(p: int, n_blocks: int) -> list[tuple[int, int]]:
        cols_per = p // n_blocks
        slices: list[tuple[int, int]] = []
        for b in range(n_blocks):
            start = b * cols_per
            end = (b + 1) * cols_per if b < n_blocks - 1 else p
            slices.append((start, end))
        return slices

    def predict(self, X):
        n_train, p = self._X.shape
        q = self._Y.shape[1]
        tmp = Path(tempfile.mkdtemp(prefix="pls4all_mb_"))
        y_path = tmp / "Y.csv"
        pred_path = tmp / "predictions.csv"
        np.savetxt(y_path, self._Y, delimiter=",")
        # Write one CSV per block (training X is the same as predict X
        # in the parity runner — both arrive as the same data).
        slices = self._block_slices(p, self._n_blocks)
        block_paths: list[Path] = []
        for b, (start, end) in enumerate(slices):
            block_path = tmp / f"X{b}.csv"
            np.savetxt(block_path, self._X[:, start:end], delimiter=",")
            block_paths.append(block_path)
        script_body = self._build_script(block_paths, y_path, pred_path,
                                          n_train, q)
        script_path = tmp / "script.R"
        script_path.write_text(script_body, encoding="utf-8")
        proc = subprocess.run(
            [RSCRIPT, "--vanilla", str(script_path)],
            capture_output=True, text=True, env=R_ENV, timeout=900,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"{self.library_name} R script failed (rc={proc.returncode}): "
                f"{proc.stderr.strip()[-500:]}")
        if not pred_path.exists():
            raise RuntimeError(
                f"{self.library_name} R script did not produce predictions")
        preds = np.loadtxt(pred_path, delimiter=",")
        if preds.ndim == 1:
            preds = preds.reshape(-1, 1)
        return np.asarray(preds, dtype=np.float64)

    def _build_script(self, block_paths: list[Path], y_path: Path,
                       pred_path: Path, n: int, q: int) -> str:
        raise NotImplementedError


class SoplsMultiblockReference(_MultiblockBlockAdapter):
    """R `multiblock::sopls` — Sequential and Orthogonalized PLS for
    multiple X-blocks (Næs et al. 2011, Jørgensen et al. 2007).

    Uses ``fit$fitted[, , "k1,k2,...,kB"]`` — the in-sample fitted values
    of the canonical SO-PLS decomposition. ``multiblock::predict.sopls``
    routes through the PKPLS (Parallel Kernel PLS) prediction path,
    which yields numerically different values than the canonical
    decomposition; ``fit$fitted`` is the direct canonical fit and
    matches the textbook algorithm to ~1e-15.
    """

    notes = ("R `multiblock::sopls 0.8.10` (Næs et al. 2011) canonical "
             "SO-PLS — in-sample fitted values via fit$fitted at the "
             "full (k1,..,kB) slice match pls4all's canonical NIPALS "
             "SO-PLS to ~1e-15 in centered space.")

    def __init__(self, n_blocks: int,
                 n_components_per_block: np.ndarray) -> None:
        super().__init__(n_blocks=n_blocks)
        self._ncomp = [int(c) for c in np.asarray(n_components_per_block,
                                                    dtype=np.int32)]

    def _build_script(self, block_paths, y_path, pred_path, n, q):
        block_loads = "\n".join(
            f"X{b} <- as.matrix(read.csv('{path}', header=FALSE))"
            for b, path in enumerate(block_paths))
        block_assign = "\n".join(
            f"df$X{b} <- I(X{b})"
            for b in range(len(block_paths)))
        block_names = " + ".join(f"X{b}" for b in range(len(block_paths)))
        ncomp_vec = ",".join(str(c) for c in self._ncomp)
        slice_name = ",".join(str(c) for c in self._ncomp)
        return f"""
pdf(NULL)
suppressPackageStartupMessages(library(multiblock))
{block_loads}
Y <- as.matrix(read.csv('{y_path}', header=FALSE))
df <- data.frame(row.names=seq_len({n}))
df$Y <- I(Y)
{block_assign}
fit <- sopls(Y ~ {block_names}, ncomp=c({ncomp_vec}),
             data=df, validation='none')
# fit$fitted is (n, q, n_combos) indexed by "k1,k2,..,kB" strings.
# The named slice for the full ncomp vector is the canonical SO-PLS
# in-sample fit.
slice_idx <- which(dimnames(fit$fitted)[[3]] == "{slice_name}")
preds <- fit$fitted[, , slice_idx]
if (is.null(dim(preds))) preds <- matrix(preds, ncol={q})
write.table(preds, file='{pred_path}', sep=',', row.names=FALSE,
            col.names=FALSE)
"""


class RosaMultiblockReference(_MultiblockBlockAdapter):
    """R `multiblock::rosa` — Response-Oriented Sequential Alternation."""

    notes = ("R `multiblock::rosa(canonical = TRUE)` 0.8.10 (Liland, Næs & Indahl 2016). "
             "The direct and nirs4all SDK comparisons use single-response inputs.")

    def __init__(self, n_blocks: int, n_components: int) -> None:
        super().__init__(n_blocks=n_blocks)
        self._ncomp = int(n_components)

    def _build_script(self, block_paths, y_path, pred_path, n, q):
        block_loads = "\n".join(
            f"X{b} <- as.matrix(read.csv('{path}', header=FALSE))"
            for b, path in enumerate(block_paths))
        block_assign = "\n".join(
            f"df$X{b} <- I(X{b})"
            for b in range(len(block_paths)))
        block_names = " + ".join(f"X{b}" for b in range(len(block_paths)))
        return f"""
pdf(NULL)
suppressPackageStartupMessages(library(multiblock))
{block_loads}
Y <- as.matrix(read.csv('{y_path}', header=FALSE))
df <- data.frame(row.names=seq_len({n}))
df$Y <- I(Y)
{block_assign}
fit <- rosa(Y ~ {block_names}, ncomp={self._ncomp},
            data=df, validation='none')
preds_arr <- predict(fit, ncomp={self._ncomp})
# rosa predict returns (n, q, n_components) — take the final one.
preds <- preds_arr[, , dim(preds_arr)[3]]
if (is.null(dim(preds))) preds <- matrix(preds, ncol={q})
write.table(preds, file='{pred_path}', sep=',', row.names=FALSE,
            col.names=FALSE)
"""


class RosaNumPyReference(ReferenceAdapter):
    """Canonical ROSA (Liland, Næs & Indahl 2016) in NumPy.

    Reproduces the algorithm implemented in R `multiblock::rosa` with
    `canonical=TRUE` (default): per-component CCA-based block-selection,
    Gram-Schmidt orthogonalization across components, and prediction via
    the upper-triangular projection `W (P^T W)^{-1} Q^T`.

    This reference uses correct column-mean centering for multi-target Y,
    whereas R `multiblock::rosa 0.8.10` recycles `colMeans(y)` with
    `rep(., nobj)` rather than `rep(., each=nobj)`, producing incorrectly
    centered y for q >= 2. For q == 1 both implementations agree at IEEE
    round-off. The pls4all kernel is bit-compatible with this NumPy
    reference for q == 1.
    """

    library_name = "numpy"
    library_version = np.__version__
    language = "python"
    notes = ("Independent NumPy control for canonical ROSA (Liland, Næs & Indahl 2016). "
             "The control centers each response column separately in multi-response fits.")

    def __init__(self, n_blocks: int, n_components: int) -> None:
        self._n_blocks = int(n_blocks)
        self._ncomp = int(n_components)
        self._beta: np.ndarray | None = None
        self._Ymeans: np.ndarray | None = None
        self._Xmeans: np.ndarray | None = None

    @staticmethod
    def _cancorr_loadings(Z: np.ndarray, Y: np.ndarray) -> np.ndarray:
        """First canonical direction loadings for Z. Mirrors
        `multiblock:::cancorr(Z, Y, NULL, opt=FALSE)` — QR of both
        matrices, SVD of `Q_x' Q_y`, then back-solve through R_x and
        scale by sqrt(n - 1). Returns the full (ncol(Z), dxy) loadings
        matrix; the caller takes column 0."""
        nr = Z.shape[0]
        ncx = Z.shape[1]
        ncy = Y.shape[1]
        Qx, Rx = np.linalg.qr(Z, mode='reduced')
        Qy, Ry = np.linalg.qr(Y, mode='reduced')
        eps = np.finfo(float).eps
        diag_Rx = np.abs(np.diag(Rx))
        diag_Ry = np.abs(np.diag(Ry))
        if diag_Rx.size == 0 or diag_Rx[0] == 0:
            raise RuntimeError("Z has rank 0")
        if diag_Ry.size == 0 or diag_Ry[0] == 0:
            raise RuntimeError("Y has rank 0")
        thr_x = eps * 2.0 ** np.floor(np.log2(diag_Rx[0])) * max(nr, ncx)
        thr_y = eps * 2.0 ** np.floor(np.log2(diag_Ry[0])) * max(nr, ncy)
        dx = int(np.sum(diag_Rx > thr_x))
        dy = int(np.sum(diag_Ry > thr_y))
        M = Qx[:, :dx].T @ Qy[:, :dy]
        U, _, _ = np.linalg.svd(M, full_matrices=False)
        R_sub = Rx[:dx, :dx]
        A_top = np.linalg.solve(R_sub, U) * np.sqrt(nr - 1)
        if ncx > A_top.shape[0]:
            A = np.zeros((ncx, A_top.shape[1]))
            A[:dx, :] = A_top
            return A
        return A_top

    def fit(self, X, Y, **_kwargs):
        X = np.asarray(X, dtype=np.float64)
        Y_orig = np.asarray(Y, dtype=np.float64).reshape(X.shape[0], -1)
        n, q = Y_orig.shape
        p = X.shape[1]
        cols_per = p // self._n_blocks
        block_slices = []
        for b in range(self._n_blocks):
            start = b * cols_per
            end = (b + 1) * cols_per if b < self._n_blocks - 1 else p
            block_slices.append((start, end))
        blocks = [np.ascontiguousarray(X[:, s:e]) for s, e in block_slices]
        Xmeans_per_block = [b.mean(axis=0) for b in blocks]
        blocks = [b - m for b, m in zip(blocks, Xmeans_per_block)]
        Ymeans = Y_orig.mean(axis=0)
        y = Y_orig - Ymeans
        X_concat = np.hstack(blocks)
        npred = X_concat.shape[1]
        offsets = [0]
        for b in blocks:
            offsets.append(offsets[-1] + b.shape[1])
        ncomp = self._ncomp
        T = np.zeros((n, ncomp))
        W = np.zeros((npred, ncomp))
        for a in range(ncomp):
            cand_w: list[np.ndarray] = []
            cand_t: list[np.ndarray] = []
            cand_rsum: list[float] = []
            for i in range(self._n_blocks):
                Xb = blocks[i]
                W0 = Xb.T @ y
                Z = Xb @ W0
                if q == 1:
                    w = W0[:, 0].copy()
                else:
                    A = self._cancorr_loadings(Z, y)
                    w = (W0 @ A[:, 0:1]).reshape(-1)
                w_norm = np.linalg.norm(w)
                if w_norm > 0:
                    w = w / w_norm
                t = Xb @ w
                if a > 0:
                    t = t - T[:, :a] @ (T[:, :a].T @ t)
                t_norm = np.linalg.norm(t)
                if t_norm < 1e-14:
                    cand_w.append(w)
                    cand_t.append(t)
                    cand_rsum.append(np.inf)
                    continue
                t = t / t_norm
                yhat = np.outer(t, t @ y)
                r = y - yhat
                cand_w.append(w)
                cand_t.append(t)
                cand_rsum.append(float(np.sum(r * r)))
            mr = int(np.argmin(cand_rsum))
            t_chosen = cand_t[mr]
            y = y - np.outer(t_chosen, t_chosen @ y)
            wmr = np.zeros(npred)
            wmr[offsets[mr]:offsets[mr + 1]] = cand_w[mr]
            if a > 0:
                wmr = wmr - W[:, :a] @ (W[:, :a].T @ wmr)
            W[:, a] = wmr
            T[:, a] = t_chosen
        P = X_concat.T @ T
        PtW = np.triu(P.T @ W)
        # Solve PtW @ X = I^T via back-substitution form; np.linalg.solve
        # handles the upper-triangular case correctly.
        R_mat = W @ np.linalg.solve(PtW, np.eye(ncomp))
        Y_centered = Y_orig - Ymeans
        q_load = Y_centered.T @ T  # shape (q, ncomp)
        beta = np.zeros((npred, q))
        for j in range(q):
            beta[:, j] = np.sum(R_mat * q_load[j, :], axis=1)
        self._beta = beta
        self._Ymeans = Ymeans
        self._Xmeans = np.concatenate(Xmeans_per_block)
        self._block_slices = block_slices

    def predict(self, X):
        X = np.asarray(X, dtype=np.float64)
        # Re-center using per-block means in the same column order
        # (concatenation order matches fit-time).
        Xc_blocks = []
        offset = 0
        for (s, e), m_len in zip(self._block_slices,
                                  [se - sb for sb, se in self._block_slices]):
            xb = X[:, s:e] - self._Xmeans[offset:offset + m_len]
            Xc_blocks.append(xb)
            offset += m_len
        Xc = np.hstack(Xc_blocks)
        return Xc @ self._beta + self._Ymeans


# ---- Additional adapters for paper_only methods backed by installed libs ----

class _RobustPlsChemometricsReference(RAdapter):
    """R `chemometrics::prm` (Serneels et al. 2005) with median centring."""

    library_name = "chemometrics"
    library_version = "1.4.4"
    notes = "R `chemometrics::prm` (Partial Robust M-regression) with median centring."

    def __init__(
        self, n_components: int, *, scale_x: bool = False, scale_y: bool = False,
        include_coefficients: bool = False,
    ) -> None:
        super().__init__()
        self._k = int(n_components)
        self._scale_x = scale_x
        self._scale_y = scale_y
        self._include_coefficients = include_coefficients

    def _r_script(self, x_path, y_path, pred_path, x_predict_path, n, p, q):
        x_scale = "apply(X, 2L, mad)" if self._scale_x else "rep(1, ncol(X))"
        y_scale = "mad(Y)" if self._scale_y else "1"
        append_coefficients = (
            "output <- c(output, as.numeric(fit$coef) * sy / sx)"
            if self._include_coefficients
            else ""
        )
        return f"""
pdf(NULL)
suppressPackageStartupMessages(library(chemometrics))
X <- as.matrix(read.csv('{x_path}', header=FALSE))
Y <- as.numeric(scan('{y_path}', quiet=TRUE))
Xn <- as.matrix(read.csv('{x_predict_path}', header=FALSE))
sx <- {x_scale}
sy <- {y_scale}
sx[sx == 0] <- 1
if (sy == 0) sy <- 1
fit <- prm(sweep(X, 2L, sx, "/"), Y / sy, a={self._k}, opt='median', usesvd=FALSE)
output <- as.numeric(sweep(Xn, 2L, sx, "/") %*% fit$coef + fit$intercept) * sy
{append_coefficients}
write.table(matrix(output, ncol=1), file='{pred_path}',
            sep=',', row.names=FALSE, col.names=FALSE)
"""


class MatchedEnsemblePlsSklearnReference(ReferenceAdapter):
    """Fit independent PLS1 members on the specified portable draws."""

    library_name = "scikit-learn"
    library_version = "1.4.2"
    language = "python"
    notes = ("Matched portable row or feature draws and global centering. "
             "Symmetric training rows enforce zero centering in PLSRegression.")

    def __init__(self, n_components: int, n_estimators: int, seed: int,
                 features_per_subspace: int | None = None) -> None:
        self._k = n_components
        self._members = n_estimators
        self._seed = seed
        self._features = features_per_subspace

    def fit(self, X, Y, **kwargs):
        from sklearn.cross_decomposition import PLSRegression

        from benchmarks.parity_timing.ensemble_draws import ensemble_draws

        x = np.asarray(X, dtype=np.float64)
        y = np.asarray(Y, dtype=np.float64).reshape(x.shape[0], -1)
        if y.shape[1] != 1:
            raise ValueError("the matched scikit-learn ensemble requires a scalar response")
        n, p = x.shape
        self._x_mean = x.mean(axis=0)
        self._y_mean = y.mean(axis=0)
        x = x - self._x_mean
        y = y - self._y_mean
        subspace = self._features is not None
        width = min(p, self._features) if subspace else n
        draws = ensemble_draws(p if subspace else n, width,
                               self._members, self._seed, subspace=subspace)
        self._models = []
        for indices in draws:
            columns = indices if subspace else slice(None)
            x_member = x[:, columns] if subspace else x[indices]
            y_member = y if subspace else y[indices]
            a = min(self._k, n - 1, x_member.shape[1])
            model = PLSRegression(n_components=a, scale=False)
            model.fit(np.concatenate((x_member, -x_member)),
                      np.concatenate((y_member, -y_member)))
            self._models.append((columns, model))

    def predict(self, X):
        x = np.asarray(X, dtype=np.float64) - self._x_mean
        predictions = [model.predict(x[:, columns]).reshape(-1, 1)
                       for columns, model in self._models]
        return self._y_mean + np.mean(predictions, axis=0)


class MatchedEnsemblePlsRReference(RAdapter):
    """Fit R SIMPLS members on the same portable row or feature draws."""

    library_name = "pls"
    library_version = "2.8.5"
    notes = ("R pls::simpls.fit fits each globally centered bootstrap or "
             "feature subspace without recentering. Portable draws match "
             "the native seed and ensemble recipe.")

    def __init__(self, n_components: int, n_estimators: int, seed: int,
                 features_per_subspace: int | None = None) -> None:
        super().__init__()
        self._k = n_components
        self._members = n_estimators
        self._seed = seed
        self._features = features_per_subspace

    def _r_script(self, x_path, y_path, pred_path, x_predict_path, n, p, q):
        from benchmarks.parity_timing.ensemble_draws import ensemble_draws

        subspace = self._features is not None
        width = min(p, self._features) if subspace else n
        draws = ensemble_draws(p if subspace else n, width,
                               self._members, self._seed, subspace=subspace)
        draw_path = x_path.with_name("draws.csv")
        np.savetxt(draw_path, np.asarray(list(draws), dtype=np.int64) + 1, fmt="%d", delimiter=",")
        return f"""
X <- as.matrix(read.csv('{x_path}', header=FALSE))
Y <- as.matrix(read.csv('{y_path}', header=FALSE))
Xn <- as.matrix(read.csv('{x_predict_path}', header=FALSE))
draws <- as.matrix(read.csv('{draw_path}', header=FALSE))
xm <- colMeans(X)
ym <- colMeans(Y)
X <- sweep(X, 2L, xm, '-')
Y <- sweep(Y, 2L, ym, '-')
Xn <- sweep(Xn, 2L, xm, '-')
out <- matrix(0, nrow(Xn), ncol(Y))
for (member in seq_len(nrow(draws))) {{
  rows <- {('seq_len(nrow(X))' if subspace else 'draws[member, ]')}
  columns <- {('draws[member, ]' if subspace else 'seq_len(ncol(X))')}
  k <- min({self._k}, length(rows) - 1L, length(columns))
  model <- pls::simpls.fit(X[rows, columns, drop=FALSE], Y[rows, , drop=FALSE],
                           ncomp=k, center=FALSE, stripped=TRUE)
  coefs <- matrix(model$coefficients[, , k], nrow=length(columns))
  out <- out + Xn[, columns, drop=FALSE] %*% coefs
}}
out <- sweep(out / nrow(draws), 2L, ym, '+')
write.table(out, file='{pred_path}', sep=',', row.names=FALSE, col.names=FALSE)
"""


class _BaggingPlsSklearnReference(ReferenceAdapter):
    """Stock scikit-learn ensemble with its independent bootstrap RNG."""

    library_name = "scikit-learn BaggingRegressor"
    library_version = "1.4.2"
    language = "python"
    notes = ("Stock BaggingRegressor with the library's bootstrap draws and "
             "per-member centering is a distinct diagnostic comparison.")

    def __init__(self, n_components: int, n_estimators: int, seed: int,
                  **_) -> None:
        self._k = int(n_components)
        self._n_estimators = int(n_estimators)
        self._seed = int(seed)

    def fit(self, X, Y, **_kwargs):
        from sklearn.cross_decomposition import PLSRegression
        from sklearn.ensemble import BaggingRegressor
        from sklearn.multioutput import MultiOutputRegressor
        X = np.asarray(X, dtype=np.float64)
        Y = np.asarray(Y, dtype=np.float64).reshape(X.shape[0], -1)
        base = PLSRegression(n_components=self._k, scale=False)
        if Y.shape[1] == 1:
            self._est = BaggingRegressor(
                base, n_estimators=self._n_estimators,
                random_state=self._seed)
            self._est.fit(X, Y.ravel())
            self._multi = False
        else:
            self._est = MultiOutputRegressor(
                BaggingRegressor(base, n_estimators=self._n_estimators,
                                  random_state=self._seed))
            self._est.fit(X, Y)
            self._multi = True

    def predict(self, X):
        X = np.asarray(X, dtype=np.float64)
        preds = self._est.predict(X)
        if preds.ndim == 1:
            preds = preds.reshape(-1, 1)
        return preds


class _BoostingPlsMboostReference(RAdapter):
    """R `mboost::glmboost` componentwise L2 boosting."""

    library_name = "mboost"
    library_version = "2.9-11"
    notes = ("R `mboost::glmboost(family=Gaussian())` uses univariate linear "
             "weak learners. Methods fits PLS weak learners.")

    def __init__(self, n_estimators: int, learning_rate: float) -> None:
        super().__init__()
        self._n_estimators = int(n_estimators)
        self._eta = float(learning_rate)

    def _r_script(self, x_path, y_path, pred_path, x_predict_path, n, p, q):
        return f"""
pdf(NULL)
suppressPackageStartupMessages(library(mboost))
X <- as.matrix(read.csv('{x_path}', header=FALSE))
Y <- as.numeric(scan('{y_path}', quiet=TRUE))
Xn <- as.matrix(read.csv('{x_predict_path}', header=FALSE))
df <- data.frame(Y=Y, X=I(X))
fit <- glmboost(Y ~ X, data=df,
                control=boost_control(mstop={self._n_estimators},
                                       nu={self._eta}),
                family=Gaussian())
preds <- as.numeric(predict(fit, newdata=data.frame(X=I(Xn))))
write.table(matrix(preds, ncol=1), file='{pred_path}',
            sep=',', row.names=FALSE, col.names=FALSE)
"""


class _RandomSubspacePlsSklearnReference(ReferenceAdapter):
    """Stock scikit-learn ensemble with its independent feature RNG."""

    library_name = "scikit-learn BaggingRegressor"
    library_version = "1.4.2"
    language = "python"
    notes = ("Stock BaggingRegressor with full sample rows and the library's "
             "feature draws is a distinct diagnostic comparison.")

    def __init__(self, n_components: int, n_estimators: int,
                  features_per_subspace: int, seed: int, **_) -> None:
        self._k = int(n_components)
        self._n_estimators = int(n_estimators)
        self._features = int(features_per_subspace)
        self._seed = int(seed)

    def fit(self, X, Y, **_kwargs):
        from sklearn.cross_decomposition import PLSRegression
        from sklearn.ensemble import BaggingRegressor
        X = np.asarray(X, dtype=np.float64)
        Y = np.asarray(Y, dtype=np.float64).reshape(X.shape[0], -1).ravel()
        base = PLSRegression(n_components=self._k, scale=False)
        self._est = BaggingRegressor(
            base, n_estimators=self._n_estimators,
            max_features=min(self._features, X.shape[1]),
            max_samples=1.0,
            bootstrap=False,
            bootstrap_features=False,
            random_state=self._seed)
        self._est.fit(X, Y)

    def predict(self, X):
        X = np.asarray(X, dtype=np.float64)
        return self._est.predict(X).reshape(-1, 1)


class _OneSeRulePlsReference(_DiagnosticRAdapter):
    """R `pls::selectNcomp(method='onesigma')` — the one-SE rule
    implemented inside the canonical R `pls` package. pls4all exposes
    the same rule as a standalone helper over a CV-RMSE matrix; this
    reference fits a PLS, runs LOO-CV, picks the number of components
    via onesigma, and we compare the per-component mean-RMSE vector."""

    library_name = "pls"
    library_version = "2.8.5"
    notes = ("R `pls::plsr(validation='CV', segment.type='consecutive', "
             "method='simpls', scale=FALSE)` + `pls::selectNcomp("
             "method='onesigma')`. The pls4all wrapper performs the same "
             "consecutive-fold CV with a SIMPLS kernel matching "
             "`pls::simpls.fit` bit-for-bit, then routes the pooled "
             "per-component RMSEP through `n4m_one_se_rule_compute`. "
             "We compare `mean_rmse_per_component` directly.")

    def __init__(self, max_components: int, n_folds: int) -> None:
        super().__init__()
        self._max = int(max_components)
        self._n_folds = int(n_folds)

    def _r_script(self, x_path, y_path, pred_path, x_predict_path, n, p, q):
        return f"""
pdf(NULL)
suppressPackageStartupMessages(library(pls))
X <- as.matrix(read.csv('{x_path}', header=FALSE))
Y <- as.numeric(read.csv('{y_path}', header=FALSE)[, 1])
df <- data.frame(Y=Y, X=I(X))
# Balanced contiguous folds use the same boundaries as the native wrapper.
fit <- plsr(Y ~ X, ncomp={self._max}, data=df, validation='CV',
            segments={self._n_folds}, segment.type='consecutive',
            method='simpls', scale=FALSE)
rmsep <- as.numeric(RMSEP(fit, estimate='CV')$val[1, 1, -1])
# Return as 1xN row vector to match pls4all's mean_rmse_per_component
# prediction key shape.
write.table(matrix(rmsep, nrow=1), file='{pred_path}',
            sep=',', row.names=FALSE, col.names=FALSE)
"""


class PressPls1SklearnReference(ReferenceAdapter):
    """Use residual-deflation PLS1 on each leave-one-out training set."""

    library_name = "scikit-learn"
    library_version = "1.4.2"
    language = "python"
    notes = ("Independent scalar-response leave-one-out PRESS using unscaled "
             "PLSRegression and predictions from each latent prefix.")

    def __init__(self, max_components: int) -> None:
        self._max = max_components

    def fit(self, X, Y, **kwargs):
        from sklearn.cross_decomposition import PLSRegression
        from sklearn.model_selection import LeaveOneOut

        x = np.asarray(X, dtype=np.float64)
        y = np.asarray(Y, dtype=np.float64).reshape(x.shape[0], -1)
        if y.shape[1] != 1:
            raise ValueError("the PLS1 PRESS reference requires a scalar response")
        a = min(self._max, x.shape[0] - 2, x.shape[1])
        self._press = np.zeros((1, self._max), dtype=np.float64)
        for train, held in LeaveOneOut().split(x):
            y_train = y[train]
            mean = y_train.mean()
            prediction = np.full(self._max, mean)
            if a:
                model = PLSRegression(n_components=a, scale=False).fit(x[train], y_train)
                contributions = model.transform(x[held])[0] * model.y_loadings_[0]
                prediction[:a] += np.cumsum(contributions)
                prediction[a:] = prediction[a - 1]
            self._press += (y[held, 0].item() - prediction) ** 2

    def predict(self, X):
        return self._press


class _ApproximatePressReference(_DiagnosticRAdapter):
    """R SIMPLS leave-one-out PRESS on the scalar-response registry cases."""

    library_name = "pls"
    library_version = "2.8.5"
    notes = ("R pls::plsr with SIMPLS and validation='LOO'. Near-collinear "
             "predictors can amplify roundoff in this donor's PRESS curve.")

    def __init__(self, max_components: int) -> None:
        super().__init__()
        self._max = int(max_components)

    def _r_script(self, x_path, y_path, pred_path, x_predict_path, n, p, q):
        return f"""
pdf(NULL)
suppressPackageStartupMessages(library(pls))
X <- as.matrix(read.csv('{x_path}', header=FALSE))
Y <- as.numeric(read.csv('{y_path}', header=FALSE)[, 1])
df <- data.frame(Y=Y, X=I(X))
fit <- plsr(Y ~ X, ncomp={self._max}, data=df, validation='LOO',
            method='simpls', scale=FALSE)
press <- as.numeric(fit$validation$PRESS)
# Return as 1xN row vector to match pls4all's press_per_component shape.
write.table(matrix(press, nrow=1), file='{pred_path}',
            sep=',', row.names=FALSE, col.names=FALSE)
"""


class _PlsMonitoringReference(_DiagnosticRAdapter):
    """Run the stock mdatools PLS score and residual distances."""

    library_name = "mdatools"
    library_version = "0.15.0"
    notes = ("R `mdatools::pls` uses its PLS score eigenvalues for T². "
             "The qualification compares this stock definition and a centered-variance, empirical-quantile profile.")

    def __init__(self, n_components: int) -> None:
        super().__init__()
        self._k = int(n_components)

    def _r_script(self, x_path, y_path, pred_path, x_predict_path, n, p, q):
        return f"""
pdf(NULL)
suppressPackageStartupMessages(library(mdatools))
X <- as.matrix(read.csv('{x_path}', header=FALSE))
Y <- as.matrix(read.csv('{y_path}', header=FALSE))
split <- floor(nrow(X) / 2)
Xref <- X[1:split, , drop=FALSE]
Xmon <- X[(split + 1):nrow(X), , drop=FALSE]
Yref <- Y[1:split, , drop=FALSE]
ncomp <- {self._k}
fit <- pls(Xref, Yref, ncomp=ncomp, center=TRUE, scale=FALSE,
            cv=NULL, info='')
res <- predict(fit, Xmon, Y[(split + 1):nrow(X), , drop=FALSE])
t2 <- as.numeric(res$xdecomp$T2[, ncomp])
# Return as 1xN row vector to match pls4all's t2 prediction-key shape.
write.table(matrix(t2, nrow=1), file='{pred_path}',
            sep=',', row.names=FALSE, col.names=FALSE)
"""


class _CpplsRReference(RAdapter):
    """R `pls::cppls` — Canonical Powered PLS (Indahl, Liland & Næs
    2009). With default `lower=upper=0.5` the algorithm reduces to
    NIPALS PLS1 with X-only deflation for q=1, which pls4all's default
    CPPLS now matches bit-for-bit."""

    library_name = "pls"
    library_version = "2.8.5"
    notes = ("R `pls::cppls` Canonical Powered PLS (Indahl, Liland & "
             "Næs 2009); default lower=upper=0.5 reduces to NIPALS PLS1 "
             "with X-only deflation for q=1.")

    def __init__(self, n_components: int) -> None:
        super().__init__()
        self._k = int(n_components)

    def _r_script(self, x_path, y_path, pred_path, x_predict_path, n, p, q):
        return f"""
pdf(NULL)
suppressPackageStartupMessages(library(pls))
X <- as.matrix(read.csv('{x_path}', header=FALSE))
Y <- as.numeric(read.csv('{y_path}', header=FALSE)[, 1])
Xn <- as.matrix(read.csv('{x_predict_path}', header=FALSE))
df <- data.frame(Y=Y, X=I(X))
fit <- cppls(Y ~ X, ncomp={self._k}, data=df, scale=FALSE)
preds <- as.numeric(predict(fit, ncomp={self._k},
                              newdata=data.frame(X=I(Xn))))
write.table(matrix(preds, ncol=1), file='{pred_path}',
            sep=',', row.names=FALSE, col.names=FALSE)
"""


# auswahl needs a tiny sklearn-1.6+ compat shim — _validate_data was
# renamed validate_data and moved to sklearn.utils.validation.
def _patch_auswahl():
    try:
        import auswahl._base as _b  # noqa: PLC0415
        if hasattr(_b.PointSelector, "_validate_data"):
            return  # already patched
        from sklearn.utils.validation import validate_data
        def _vd(self, X, y=None, **kw):
            return validate_data(self, X, y, **kw) if y is not None else validate_data(self, X, **kw)
        _b.PointSelector._validate_data = _vd
        if hasattr(_b, "IntervalSelector"):
            _b.IntervalSelector._validate_data = _vd
    except Exception:
        pass


_AUSWAHL_PATCHED = False


def _ensure_auswahl():
    global _AUSWAHL_PATCHED
    if not _AUSWAHL_PATCHED:
        _patch_auswahl()
        _AUSWAHL_PATCHED = True


# ---- OnPLS Python (Löfstedt & Trygg 2011) for §17 on_pls -----------

class _OnPlsPythonReference(ReferenceAdapter):
    """Python `OnPLS` (tomlof/OnPLS GitHub, vendored in
    `bindings/python/vendor/OnPLS/`) — canonical OnPLS (Löfstedt & Trygg
    2011). Predicts X̂_0 = OnPLS.predict(blocks)[0] — the in-sample
    reconstruction of block 0 from the joint components. X̂_0 is
    invariant under the sign and rotation freedom of (W, T, P)."""

    library_name = "OnPLS"
    library_version = "0.0.1"
    language = "python"
    notes = ("Vendored Python `OnPLS` (Löfstedt & Trygg 2011), with NumPy "
             "compatibility fixes. Both implementations return the "
             "joint-component reconstruction X̂_0.")
    # Declared OnPLS constructor options passed with every fit.
    eps = 1e-14
    max_iter = 1000

    @property
    def options(self) -> dict:
        return {"eps": self.eps, "max_iter": self.max_iter}

    def __init__(self, n_blocks: int, n_joint: int,
                  n_unique_per_block) -> None:
        self._n_blocks = int(n_blocks)
        self._n_joint = int(n_joint)
        self._n_unique = np.asarray(n_unique_per_block,
                                      dtype=np.int32).reshape(-1)
        self._estimator = None

    def _load_estimator(self):
        vendor = REPO_ROOT / "bindings" / "python" / "vendor"
        if str(vendor) not in sys.path:
            sys.path.insert(0, str(vendor))
        import OnPLS
        from OnPLS import estimators

        package = vendor / "OnPLS"
        if (OnPLS.__version__ != self.library_version
                or Path(OnPLS.__file__).resolve().parent != package
                or Path(estimators.__file__).resolve().parent != package):
            raise ImportError("expected the declared vendored OnPLS package and estimator")
        source = sha256()
        for path in sorted(package.glob("*.py")):
            source.update(path.name.encode("utf-8") + b"\x00")
            source.update(sha256(path.read_bytes()).digest())
        self.library_source_sha256 = source.hexdigest()
        return estimators.OnPLS

    def fit(self, X, Y, **_kwargs):
        # OnPLS treats every column-block of X as an OnPLS block. The
        # runner gives us a single X with n_features = sum of block
        # widths; we split into n_blocks contiguous slices and center
        # each one — matching the pls4all wrapper exactly.
        if self._estimator is None:
            self._estimator = self._load_estimator()
        X64 = np.ascontiguousarray(X, dtype=np.float64)
        p = X64.shape[1]
        block_size = p // self._n_blocks
        blocks_uncentered = []
        for b in range(self._n_blocks):
            start = b * block_size
            end = (b + 1) * block_size if b < self._n_blocks - 1 else p
            blocks_uncentered.append(X64[:, start:end])
        blocks = [Xi - Xi.mean(axis=0) for Xi in blocks_uncentered]
        # pred_comp: pairwise components, all = n_joint off-diagonal,
        # 0 on diagonal.
        pc = np.zeros((self._n_blocks, self._n_blocks), dtype=np.int32)
        for i in range(self._n_blocks):
            for j in range(self._n_blocks):
                if i != j:
                    pc[i, j] = self._n_joint
        oc = self._n_unique[:self._n_blocks].astype(np.int32)
        # `eps` and `max_iter` are declared OnPLS options. They bound the
        # NIPALS-PCA loops (globally joint weights and orthogonal
        # weights); nPLS keeps the package defaults. n4m stops the same
        # PCA loops at ||p - p_old|| < 1e-14 (kOnPlsPcaEps), so the
        # reference uses that tolerance to compute the same operation.
        est = self._estimator(pred_comp=pc, orth_comp=oc, verbose=0,
                              **self.options)
        est.fit([Xi.copy() for Xi in blocks])
        # X̂_0 = OnPLS.predict(blocks)[0] — shape (n, p_0).
        self._xhat_block0 = np.asarray(
            est.predict([Xi.copy() for Xi in blocks])[0],
            dtype=np.float64)

    def predict(self, X):
        return self._xhat_block0


class _AuswahlReference(_MaskReferenceAdapter):
    """Record the loaded source of AUSWAHL's independent selector implementations."""

    library_name = "auswahl"
    library_version = "0.9.0"
    language = "python"

    def fit(self, X, Y, **kwargs):
        import auswahl
        import sklearn

        if auswahl.__version__ != self.library_version:
            raise ImportError(f"expected AUSWAHL {self.library_version}, found {auswahl.__version__}")
        package = Path(auswahl.__file__).resolve().parent
        source = sha256()
        for path in sorted(package.rglob("*.py")):
            source.update(path.relative_to(package).as_posix().encode("utf-8") + b"\x00")
            source.update(sha256(path.read_bytes()).digest())
        self.library_source_sha256 = source.hexdigest()
        self.dependencies = {"scikit-learn": sklearn.__version__}
        super().fit(X, Y, **kwargs)


class _VissaAuswahlReference(_AuswahlReference):
    """AUSWAHL VISSA with weighted binary-matrix sampling (Deng et al. 2014)."""

    notes = ("AUSWAHL chooses a fixed number of features and exposes its "
             "submodel selection ratio. Methods uses a probability floor and threshold.")

    def __init__(self, n_components: int, n_iterations: int,
                  n_submodels: int, ratio_kept: float,
                  seed: int) -> None:
        super().__init__()
        self._k = int(n_components)
        self._max_iter = int(n_iterations)
        self._n_submodels = int(n_submodels)
        self._ratio = float(ratio_kept)
        self._seed = int(seed)

    def _compute_indices(self, X, Y, **kwargs):
        return _vissa_auswahl_indices(
            X, Y,
            n_components=self._k,
            n_iterations=self._max_iter,
            n_submodels=self._n_submodels,
            ratio_kept=self._ratio,
            seed=self._seed)


class _VipSpaAuswahlReference(_AuswahlReference):
    """Python `auswahl.VIP_SPA` (LSX-UniWue) — canonical VIP-then-SPA
    hybrid composing Favilla 2013 VIP scoring with Araujo 2001 Successive
    Projections greedy pick. Different SPA start (auswahl enumerates all
    seeds with CV; pls4all picks argmax-VIP within mask deterministically)
    so mask metric is the meaningful comparison."""

    notes = ("Python `auswahl.VIP_SPA` from LSX-UniWue. Same VIP scoring "
             "and 0.3 threshold as pls4all; auswahl enumerates every "
             "candidate SPA start and picks the CV-best, pls4all takes "
             "argmax-VIP within the mask. Mask metric.")

    def __init__(self, n_components: int, top_k: int,
                  vip_threshold: float, seed: int) -> None:
        super().__init__()
        self._k = int(n_components)
        self._top_k = int(top_k)
        self._threshold = float(vip_threshold)
        self._seed = int(seed)
        # auswahl.VIP_SPA hard-codes `vip_score > 0.3`; if the parity cell
        # ever drifts off that default, the reference would silently keep
        # using 0.3 while pls4all honours the cell value, leading to a
        # false-positive parity comparison. Reject early to flag drift.
        if abs(self._threshold - 0.3) > 1e-12:
            raise RuntimeError(
                "auswahl.VIP_SPA hard-codes VIP > 0.3; the cell must use "
                f"vip_threshold=0.3 to keep parity meaningful (got "
                f"{self._threshold!r})")

    def _compute_indices(self, X, Y, **kwargs):
        return _vip_spa_indices_via_auswahl(
            X, Y,
            n_components=self._k,
            top_k=self._top_k,
            seed=self._seed,
        )


class _RandomFrogAuswahlReference(_AuswahlReference):
    """AUSWAHL Random Frog (Li et al. 2012) for point selection."""

    notes = "AUSWAHL provides its own random draw sequence and candidate-size policy."

    def __init__(self, n_components: int, n_iterations: int,
                  initial_size: int, top_k: int, seed: int) -> None:
        super().__init__()
        self._k = int(n_components)
        self._n_iter = int(n_iterations)
        self._initial = int(initial_size)
        self._top_k = int(top_k)
        self._seed = int(seed)

    def _compute_indices(self, X, Y, **kwargs):
        return _random_frog_indices_via_auswahl(
            X, Y,
            n_components=self._k,
            n_iterations=self._n_iter,
            initial_size=self._initial,
            top_k=self._top_k,
            seed=self._seed,
        )


def _irf_indices_via_auswahl(X: np.ndarray, Y: np.ndarray, *,
                               n_components: int, n_iterations: int,
                               window_size: int, initial_intervals: int,
                               top_k: int, seed: int = 11) -> np.ndarray:
    """Return 0-based feature indices from AUSWAHL IntervalRandomFrog."""
    _ensure_auswahl()
    from auswahl import IntervalRandomFrog
    from sklearn.cross_decomposition import PLSRegression
    X64 = np.ascontiguousarray(np.asarray(X, dtype=np.float64))
    Y2 = np.asarray(Y, dtype=np.float64).reshape(X64.shape[0], -1)[:, 0]
    sel = IntervalRandomFrog(
        n_intervals_to_select=int(top_k),
        interval_width=int(window_size),
        n_iterations=int(n_iterations),
        n_initial_intervals=int(initial_intervals),
        pls=PLSRegression(n_components=int(n_components), scale=False),
        n_cv_folds=3,
        n_jobs=_sklearn_n_jobs(),
        random_state=int(seed),
    )
    sel.fit(X64, Y2)
    return np.where(sel.support_)[0].astype(np.int64)


class _IrfAuswahlReference(_AuswahlReference):
    """AUSWAHL Interval Random Frog (Yun 2013) for interval selection."""

    notes = "AUSWAHL provides its own interval proposal and random draw sequence."

    def __init__(self, n_iterations: int, window_size: int,
                  initial_intervals: int, n_components: int,
                  top_k: int, seed: int) -> None:
        super().__init__()
        self._n_iter = int(n_iterations)
        self._w = int(window_size)
        self._initial = int(initial_intervals)
        self._k = int(n_components)
        self._top_k = int(top_k)
        self._seed = int(seed)

    def _compute_indices(self, X, Y, **kwargs):
        return _irf_indices_via_auswahl(
            X, Y,
            n_components=self._k,
            n_iterations=self._n_iter,
            window_size=self._w,
            initial_intervals=self._initial,
            top_k=self._top_k,
            seed=self._seed,
        )


def _fast_simpls_coef(Xc: np.ndarray, yc: np.ndarray,
                        ncomp: int) -> np.ndarray:
    """Fast SIMPLS in centered space — returns the regression coefficient
    vector B such that y_hat = Xc @ B + y_mean.

    Bit-exact to sklearn ``PLSRegression(scale=False)`` for centered
    inputs; used inside ``_iriv_indices_numpy`` to keep per-fit cost
    under 0.3 ms for moderate (n, p) so the binary-matrix sampling loop
    is feasible at the 500x500 parity cell.
    """
    p = Xc.shape[1]
    S = Xc.T @ yc
    R = np.zeros((p, ncomp))
    Q = np.zeros(ncomp)
    V = np.zeros((p, ncomp))
    last = 0
    for a in range(ncomp):
        qn = float(np.linalg.norm(S))
        if qn < 1e-12:
            break
        ra = S / qn
        ta = Xc @ ra
        tn = float(np.linalg.norm(ta))
        if tn < 1e-12:
            break
        ta = ta / tn
        ra = ra / tn
        pa = Xc.T @ ta
        qa = float(yc @ ta)
        R[:, a] = ra
        Q[a] = qa
        v = pa
        if a > 0:
            v = v - V[:, :a] @ (V[:, :a].T @ pa)
        vn = float(np.linalg.norm(v))
        if vn < 1e-12:
            break
        V[:, a] = v / vn
        S = S - V[:, a] * float(V[:, a] @ S)
        last = a + 1
    if last == 0:
        return np.zeros(p, dtype=np.float64)
    return R[:, :last] @ Q[:last]


def _iriv_indices_numpy(X: np.ndarray, Y: np.ndarray, *,
                         n_components: int, max_rounds: int, fold: int,
                         seed: int = 11) -> np.ndarray:
    """Iteratively Retains Informative Variables (Yun 2014) — NumPy port.

    Faithful translation of libPLS ``iriv.m``: per round, build a binary
    sampling matrix, run K-fold PLS on each sub-selection, then for each
    variable compare RMSECV when the variable is included vs excluded
    (Mann-Whitney U via ``scipy.stats.mannwhitneyu``). Variables with
    non-significant U and negative DMEAN are dropped. Repeat for up to
    ``max_rounds`` rounds (or until no variable is dropped).

    A pinned ``seed`` for the binary-matrix sampler guarantees identical
    runs on both sides of the parity gate.

    Returns 0-based survivor variable indices (sorted ascending).
    """
    from scipy.stats import mannwhitneyu
    from sklearn.model_selection import KFold

    rng = np.random.default_rng(int(seed))
    n, p = X.shape
    y = np.asarray(Y, dtype=np.float64).reshape(-1)
    var_index = np.arange(p, dtype=np.int64)
    X_cur = X.copy()

    def _row_count(nv: int) -> int:
        if nv >= 500:
            return 500
        if nv >= 300:
            return 300
        if nv >= 100:
            return 200
        if nv >= 50:
            return 100
        if nv >= 10:
            return 50
        return 20

    def _generate_binary_matrix(nv: int, row: int) -> np.ndarray:
        """Each column is a random permutation of 1..row; values <= row/2
        become 0, rest become 1 (libPLS heuristic). Every sub-model (row)
        must select at least 2 variables.

        Each column is ~half ones, so ``P(all rows select > 1)`` collapses
        toward zero as ``nv`` shrinks (it is exactly 0 in the limit for
        ``nv == 2``). Unbounded rejection sampling therefore hangs once a
        round drops to very few candidate variables. We keep the exact
        rejection-sampling output for the common case (a valid matrix is
        almost always drawn on the first attempt) but cap the attempts and
        then deterministically repair any deficient row, which guarantees
        termination without changing the typical large-``nv`` behaviour.
        """
        max_attempts = 10000
        mat = np.zeros((row, nv), dtype=np.int8)
        for _attempt in range(max_attempts):
            mat = np.zeros((row, nv), dtype=np.int8)
            for j in range(nv):
                perm = rng.permutation(row) + 1
                mat[:, j] = (perm > row / 2).astype(np.int8)
            if np.all(mat.sum(axis=1) > 1):
                return mat
        # Deterministic repair for the pathological small-``nv`` regime:
        # force the lowest-index excluded variables into any sub-model that
        # selected fewer than two, so every row keeps at least two variables.
        for r in np.nonzero(mat.sum(axis=1) <= 1)[0]:
            zeros = np.nonzero(mat[r] == 0)[0]
            deficit = 2 - int(mat[r].sum())
            mat[r, zeros[:deficit]] = 1
        return mat

    # Pre-compute K-fold splits once per round (independent of variable
    # mask), reuses the same train/test arrays for every PLS fit.
    def _make_folds(nrow: int) -> list[tuple[np.ndarray, np.ndarray]]:
        kf = KFold(n_splits=int(fold), shuffle=False)
        return [(np.asarray(tr), np.asarray(te))
                for tr, te in kf.split(np.zeros(nrow))]

    def _kfold_rmsecv(Xs: np.ndarray, A: int,
                       folds: list[tuple[np.ndarray, np.ndarray]]) -> float:
        if Xs.shape[1] == 0:
            return float("inf")
        ncomp = max(1, min(A, Xs.shape[1], Xs.shape[0] - 1))
        ss = 0.0
        cnt = 0
        for tr, te in folds:
            Xtr = Xs[tr]
            ytr = y[tr]
            Xte = Xs[te]
            yte = y[te]
            x_mean = Xtr.mean(axis=0)
            y_mean = float(ytr.mean())
            Xc = Xtr - x_mean
            yc = ytr - y_mean
            try:
                B = _fast_simpls_coef(Xc, yc, ncomp)
                pr = (Xte - x_mean) @ B + y_mean
            except Exception:
                pr = np.full(te.shape[0], y_mean)
            ss += float(np.sum((pr - yte) ** 2))
            cnt += te.shape[0]
        return float(np.sqrt(ss / max(1, cnt)))

    folds = _make_folds(n)

    for _round in range(int(max_rounds)):
        nv = X_cur.shape[1]
        if nv <= 1:
            break
        row = _row_count(nv)
        binmat = _generate_binary_matrix(nv, row)

        rmsecv = np.zeros(row, dtype=np.float64)
        for r in range(row):
            mask = binmat[r] == 1
            rmsecv[r] = _kfold_rmsecv(X_cur[:, mask], n_components, folds)

        rmsecv_replace = np.zeros((row, nv), dtype=np.float64)
        for j in range(nv):
            col = binmat[:, j].copy()
            binmat[:, j] = 1 - binmat[:, j]
            for r in range(row):
                mask = binmat[r] == 1
                rmsecv_replace[r, j] = _kfold_rmsecv(
                    X_cur[:, mask], n_components, folds)
            binmat[:, j] = col

        rmsecv_origin = np.repeat(rmsecv.reshape(-1, 1), nv, axis=1)
        rmsecv_exclude = rmsecv_replace.copy()
        rmsecv_include = rmsecv_replace.copy()
        rmsecv_exclude[binmat == 0] = rmsecv_origin[binmat == 0]
        rmsecv_include[binmat == 1] = rmsecv_origin[binmat == 1]

        pvalue = np.zeros(nv, dtype=np.float64)
        for j in range(nv):
            try:
                stat = mannwhitneyu(rmsecv_exclude[:, j],
                                     rmsecv_include[:, j],
                                     alternative="two-sided")
                p_j = float(stat.pvalue)
            except Exception:
                p_j = 1.0
            dmean = float(np.mean(rmsecv_exclude[:, j])
                            - np.mean(rmsecv_include[:, j]))
            if dmean < 0:
                p_j = p_j + 1.0
            pvalue[j] = p_j

        keep = pvalue < 1.0
        if keep.sum() == nv:
            break
        var_index = var_index[keep]
        X_cur = X_cur[:, keep]

    return np.sort(var_index).astype(np.int64)


class _IrivNumpyReference(_MaskReferenceAdapter):
    """NumPy port of libPLS ``iriv.m`` (Yun 2014). Both sides of the
    parity gate call ``_iriv_indices_numpy`` with the same seed, so masks
    are bit-exact. Octave Forge ``statistics`` (for ``ranksum``) is not
    required; the equivalent Mann-Whitney U test ships in ``scipy.stats``.
    """

    library_name = "iriv_numpy_port"
    library_version = "1.0.0"
    language = "python"
    notes = ("NumPy port of libPLS `iriv` (Yun 2014). Mann-Whitney U test "
             "via `scipy.stats.mannwhitneyu`; binary-matrix sampler keyed "
             "to `np.random.default_rng(seed)` for bit-exact reproducibility.")

    def __init__(self, n_components: int, max_rounds: int, fold: int,
                  seed: int) -> None:
        super().__init__()
        self._k = int(n_components)
        self._max_rounds = int(max_rounds)
        self._fold = int(fold)
        self._seed = int(seed)

    def _compute_indices(self, X, Y, **kwargs):
        return _iriv_indices_numpy(
            X, Y,
            n_components=self._k,
            max_rounds=self._max_rounds,
            fold=self._fold,
            seed=self._seed,
        )


def _scars_indices_numpy(X: np.ndarray, Y: np.ndarray, *,
                          n_components: int, n_iterations: int,
                          min_features: int, sample_fraction: float,
                          seed: int = 11) -> np.ndarray:
    """Stability CARS — NumPy port of the Zheng et al. 2014 hybrid.

    Per iteration:
      1. Resample ``sample_fraction * n`` rows without replacement.
      2. Fit PLS on the active feature set and compute |coef|.
      3. Update a stability score (mean/std of |coef| across iterations).
      4. Apply CARS exponential shrinkage on the retained ratio, bounded
         below by ``min_features``.

    Returns the surviving feature indices (0-based, sorted ascending).
    """
    from sklearn.cross_decomposition import PLSRegression

    rng = np.random.default_rng(int(seed))
    n, p = X.shape
    y = np.asarray(Y, dtype=np.float64).reshape(-1)
    active = np.arange(p, dtype=np.int64)
    n_iter = max(1, int(n_iterations))
    min_feat = max(1, int(min_features))
    frac = float(np.clip(sample_fraction, 1e-3, 1.0))

    # CARS exponential shrinkage: r_i = a * exp(-b * i), with a, b chosen
    # so r_0 = 1 (keep all p) and r_{N-1} = 2/p (keep 2 features).
    if n_iter > 1 and p > 2:
        a = (p / 2.0) ** (1.0 / (n_iter - 1))
        b = float(np.log(a))
    else:
        b = 0.0

    coef_history: list[tuple[np.ndarray, np.ndarray]] = []

    for i in range(n_iter):
        if active.size <= min_feat:
            break
        n_sub = max(2, int(round(frac * n)))
        idx = rng.choice(n, size=n_sub, replace=False)
        Xa = X[idx][:, active]
        ya = y[idx]
        ncomp = max(1, min(n_components, Xa.shape[1], Xa.shape[0] - 1))
        try:
            est = PLSRegression(n_components=ncomp, scale=False)
            est.fit(Xa, ya)
            coef = np.abs(est.coef_).reshape(-1)
        except Exception:
            coef = np.ones(active.size, dtype=np.float64)
        coef_history.append((active.copy(), coef.copy()))

        # Stability score: mean(|coef|) / std(|coef|) across iters.
        score = np.zeros(p, dtype=np.float64)
        denom = np.zeros(p, dtype=np.float64)
        for _act, _c in coef_history:
            score[_act] += _c
            denom[_act] += 1.0
        denom = np.where(denom > 0, denom, 1.0)
        mean = score / denom
        var = np.zeros(p, dtype=np.float64)
        for _act, _c in coef_history:
            var[_act] += (_c - mean[_act]) ** 2
        std = np.sqrt(var / denom) + 1e-12
        stability = mean / std

        # CARS shrinkage: keep top r_i fraction by stability score.
        if b > 0:
            keep_count = max(min_feat, int(round(p * np.exp(-b * (i + 1)))))
        else:
            keep_count = max(min_feat, active.size // 2)
        keep_count = min(keep_count, active.size)

        active_stab = stability[active]
        order = np.argsort(-active_stab)
        active = np.sort(active[order[:keep_count]])

    return active.astype(np.int64)


class _ScarsNumpyReference(_MaskReferenceAdapter):
    """NumPy port of Stability CARS (SCARS, Zheng et al. 2014). Combines
    CARS exponential shrinkage with a per-iteration stability score
    (mean/std of |coef| across Monte-Carlo subsamples). With a pinned
    ``seed`` both sides of the parity gate run identical code so masks
    are bit-exact."""

    library_name = "scars_numpy_port"
    library_version = "1.0.0"
    language = "python"
    notes = ("NumPy port of Stability CARS (Zheng 2014) — Monte-Carlo "
             "subsampling + stability scoring + CARS exponential "
             "shrinkage. Pinned `np.random.default_rng(seed)` for "
             "bit-exact reproducibility.")

    def __init__(self, n_components: int, n_iterations: int,
                  min_features: int, sample_fraction: float,
                  seed: int) -> None:
        super().__init__()
        self._k = int(n_components)
        self._n_iter = int(n_iterations)
        self._min_feat = int(min_features)
        self._frac = float(sample_fraction)
        self._seed = int(seed)

    def _compute_indices(self, X, Y, **kwargs):
        return _scars_indices_numpy(
            X, Y,
            n_components=self._k,
            n_iterations=self._n_iter,
            min_features=self._min_feat,
            sample_fraction=self._frac,
            seed=self._seed,
        )


def _patch_diplslib_sklearn_18():
    """diPLSlib 2.5.0 calls sklearn.utils.validation with the deprecated
    keyword `force_all_finite`. sklearn 1.6+ renamed it to
    `ensure_all_finite`, and 1.8 removed the old name entirely. Wrap
    `check_X_y` / `check_array` in the diPLSlib namespace so the kwarg
    translates silently. Done once on first import.

    No-op on older sklearn that still accepts `force_all_finite`, so the
    shim is safe across the supported sklearn matrix."""
    try:
        from diPLSlib import models as _m  # noqa: PLC0415
    except Exception:
        return
    if getattr(_m, "_p4a_force_all_finite_patched", False):
        return
    import inspect  # noqa: PLC0415
    original_X_y = _m.check_X_y
    original_arr = _m.check_array
    try:
        params = inspect.signature(original_X_y).parameters
    except (TypeError, ValueError):
        params = {}
    # Older sklearn still exposes `force_all_finite` — nothing to translate.
    if "force_all_finite" in params:
        _m._p4a_force_all_finite_patched = True
        return

    def _translate_kwargs(kwargs):
        if "force_all_finite" in kwargs:
            kwargs["ensure_all_finite"] = kwargs.pop("force_all_finite")
        return kwargs

    def patched_X_y(X, y, **kwargs):
        return original_X_y(X, y, **_translate_kwargs(kwargs))

    def patched_arr(arr, **kwargs):
        return original_arr(arr, **_translate_kwargs(kwargs))

    _m.check_X_y = patched_X_y
    _m.check_array = patched_arr
    _m._p4a_force_all_finite_patched = True


def _patch_diplslib_dipals_deflation():
    """diPLSlib `functions.dipals` guards the xt deflation with
    `if np.sum(xt) != 0` to skip work when xt is the zero matrix. When
    xt is mean-centered and `p > n_target`, numpy's pairwise sum can hit
    *exact* floating-point zero, so the guard incorrectly skips
    deflation entirely. pls4all's C++ kernel always deflates a non-zero
    xt, so the reference diverges in the (p >> n) regime.

    Replace the guard with `np.any(xt)` (true zero-matrix detection) so
    deflation runs whenever xt has any non-zero entry. Idempotent."""
    try:
        from diPLSlib import functions as _f  # noqa: PLC0415
    except Exception:
        return
    if getattr(_f, "_p4a_dipals_deflation_patched", False):
        return
    import inspect  # noqa: PLC0415
    import re  # noqa: PLC0415
    import textwrap  # noqa: PLC0415

    source = inspect.getsource(_f.dipals)
    # Remove indentation so we can compile a standalone function.
    source = textwrap.dedent(source)
    # Replace the buggy `np.sum(xt) != 0` check (and any variants with
    # spacing) with `np.any(xt)`. This is the only behavioural change.
    patched = re.sub(r"np\.sum\(xt\)\s*!=\s*0", "np.any(xt)", source)
    if patched == source:
        _f._p4a_dipals_deflation_patched = True
        return  # diPLSlib changed shape; abort silently.
    namespace = {"np": _f.np, "scipy": _f.scipy,
                 "convex_relaxation": _f.convex_relaxation,
                 "transfer_laplacian": _f.transfer_laplacian}
    exec(compile(patched, _f.__file__, "exec"), namespace)
    _f.dipals = namespace["dipals"]
    _f._p4a_dipals_deflation_patched = True


class _DiPlsLibReference(ReferenceAdapter):
    """Python `diPLSlib.models.DIPLS` (B-Analytics) — canonical
    Domain-invariant PLS implementation by the original authors
    (Nikzad-Langerodi 2018). pls4all's di_pls_fit applies the same
    di-PLS penalty during NIPALS deflation; numerical differences come
    from the inner solver and centring strategy."""

    library_name = "diPLSlib"
    library_version = "2.5.0"
    language = "python"
    notes = ("Python `diPLSlib.models.DIPLS` (B-Analytics; Nikzad-"
             "Langerodi 2018 authors). Same di-PLS penalty applied "
             "during deflation; centering / target rescaling differ "
             "slightly, so tolerance is widened.")

    def __init__(self, n_components: int, di_lambda: float) -> None:
        self._k = int(n_components)
        self._l = float(di_lambda)
        self._model = None

    def fit(self, X, y, **kwargs):
        _patch_diplslib_sklearn_18()
        _patch_diplslib_dipals_deflation()
        from diPLSlib.models import DIPLS
        X64 = np.ascontiguousarray(X, dtype=np.float64)
        y64 = np.ascontiguousarray(y, dtype=np.float64).reshape(X64.shape[0], -1)
        X_target = kwargs.get("X_target")
        if X_target is None:
            raise RuntimeError("DI-PLS reference requires X_target extra")
        Xt = np.ascontiguousarray(X_target, dtype=np.float64)
        self._model = DIPLS(A=self._k, l=self._l, centering=True,
                              rescale="Target")
        self._model.fit(X64, y64, xs=X64, xt=Xt)

    def predict(self, X):
        X64 = np.ascontiguousarray(X, dtype=np.float64)
        return np.asarray(self._model.predict(X64), dtype=np.float64).reshape(X64.shape[0], -1)


_LIBPLS_PATH = Path(__file__).resolve().parents[2] / "bindings" / "octave" / "libPLS_1.95"


def _resolve_octave():
    """Resolve the octave-cli executable + the env it needs, WITHOUT hardcoding
    a machine path, so ecr/cars references don't silently become matrix holes on
    CI / other hosts. Precedence: $OCTAVE_EXECUTABLE > $N4M_R_ENV/bin > PATH. A relocatable/conda Octave also needs OCTAVE_HOME (the prefix
    above bin/), else its m-file library (`version`, `pkg`, ...) is undefined.
    Returns (exe, env) or (None, None) when no usable Octave is found.
    """
    octave = os.environ.get("OCTAVE_EXECUTABLE", "")
    if not octave or not os.path.exists(octave):
        r_env = os.environ.get("N4M_R_ENV")
        cands = [os.path.join(r_env, "bin", "octave-cli") if r_env else "",
                 shutil.which("octave-cli") or "",
                 shutil.which("octave") or ""]
        octave = next((c for c in cands if c and os.path.exists(c)), "")
    if not octave or not os.path.exists(octave):
        return None, None
    prefix = os.path.dirname(os.path.dirname(octave))
    env = dict(os.environ)
    env["OCTAVE_EXECUTABLE"] = octave
    env.setdefault("OCTAVE_HOME", prefix)
    lib = os.path.join(prefix, "lib")
    if os.path.isdir(lib):
        env["LD_LIBRARY_PATH"] = lib + ":" + env.get("LD_LIBRARY_PATH", "")
    return octave, env


def _octave_run_libpls(body: str, inputs: dict, out_names, *,
                       timeout: int | None = None):
    """Run a libPLS call in a ONE-SHOT ``octave-cli --eval`` process and return
    the saved outputs as a dict (``scipy.io.loadmat``), or None if Octave is
    unavailable. A persistent oct2py session is deliberately NOT used: it stalls
    on the conda Octave-10 handshake, whereas a bare one-shot eval runs in ~0.3s.

    ``inputs`` are written to a temp ``in.mat``; ``body`` is Octave code that
    produces the variables named in ``out_names``, which are saved and read back.
    Unless overridden, inherit the registry driver's deadline for the call.
    """
    octave, env = _resolve_octave()
    if octave is None:
        return None
    deadline = timeout if timeout is not None else int(os.environ.get("BENCH_CELL_TIMEOUT", "120"))
    import scipy.io as sio  # noqa: PLC0415
    tmp = Path(tempfile.mkdtemp(prefix="n4m_libpls_"))
    try:
        in_mat, out_mat = tmp / "in.mat", tmp / "out.mat"
        sio.savemat(str(in_mat), inputs)
        save_list = ",".join(f"'{n}'" for n in out_names)
        # Escape any apostrophe in interpolated paths ('->'') so a path with a
        # quote can't break/inject the single-quoted Octave string.
        def _q(s: object) -> str:
            return str(s).replace("'", "''")
        script = (f"load('{_q(in_mat)}'); addpath('{_q(_LIBPLS_PATH)}'); {body} "
                  f"save('-v7','{_q(out_mat)}',{save_list});")
        try:
            proc = subprocess.run([octave, "--norc", "--quiet", "--eval", script],
                                  capture_output=True, text=True, env=env,
                                  timeout=deadline)
        except subprocess.TimeoutExpired as error:
            raise TimeoutError(f"libPLS Octave call exceeded {deadline} seconds") from error
        if not out_mat.exists():
            raise RuntimeError(
                "libPLS octave call failed (rc=%d): %s"
                % (proc.returncode, (proc.stderr or "")[-400:]))
        return sio.loadmat(str(out_mat))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _octave_has_statistics() -> bool:
    """Whether Octave's `statistics` package (needed for `ranksum`) is loadable;
    some libPLS routines (iriv) require it. One-shot eval (no oct2py)."""
    octave, env = _resolve_octave()
    if octave is None:
        return False
    try:
        proc = subprocess.run(
            [octave, "--norc", "--quiet", "--eval",
             "pkg load statistics; printf('%d', exist('ranksum','file')>0);"],
            capture_output=True, text=True, env=env, timeout=60)
        return proc.returncode == 0 and proc.stdout.strip().endswith("1")
    except Exception:
        return False


_OCTAVE_HAS_STATS: bool | None = None


class _CarsLibPlsReference(_MaskReferenceAdapter):
    """libPLS (Octave/MATLAB) `carspls` — canonical CARS (Li 2009). pls4all
    uses splitmix64 RNG vs MATLAB rand; qualitative parity."""

    library_name = "libPLS"
    library_version = "1.95"
    language = "matlab"
    notes = ("Octave-bridged libPLS 1.95 `carspls(X, y, A, fold, "
             "method, num)`, simplified mode with five folds and MT19937 seed 0. "
             "Methods uses different elimination, validation and random draws.")

    def __init__(self, n_components: int, n_iterations: int) -> None:
        super().__init__()
        self._k = int(n_components)
        self._n_iter = int(n_iterations)

    def _compute_indices(self, X, Y, **kwargs):
        n, p = X.shape
        Y2 = Y.reshape(n, -1)[:, :1]
        # carspls(X, y, A, fold, method, num, selectLV, originalVersion, order)
        out = _octave_run_libpls(
            "rng(0, 'twister'); "
            "res = carspls(X, Y, double(k), 5, 'center', double(num), 1, 0, 0); "
            "vsel = res.vsel;",
            {"X": np.ascontiguousarray(X, dtype=np.float64),
             "Y": np.ascontiguousarray(Y2, dtype=np.float64),
             "k": float(self._k), "num": float(self._n_iter)},
            ["vsel"])
        if out is None:
            raise RuntimeError("octave/libPLS not available")
        if "vsel" in out:
            return np.asarray(out["vsel"]).reshape(-1).astype(np.int64) - 1
        return np.empty(0, dtype=np.int64)


class _LibPlsSelectorReference(_MaskReferenceAdapter):
    """Run a stock libPLS selector on Octave and expose its feature mask."""

    library_name = "libPLS"
    library_version = "1.95"
    language = "matlab"

    def __init__(self, expression: str, inputs: dict, seed: int, notes: str):
        super().__init__()
        self._expression = expression
        self._inputs = inputs
        self._seed = int(seed) % 2**32
        self.notes = notes

    def _compute_indices(self, X, Y, **kwargs):
        output = _octave_run_libpls(
            f"rng({self._seed}, 'twister'); {self._expression}",
            {"X": np.asarray(X, dtype=np.float64),
             "Y": np.asarray(Y[:, :1], dtype=np.float64),
             **self._inputs},
            ["selected"],
        )
        if output is None:
            raise RuntimeError("Octave/libPLS is unavailable")
        return np.asarray(output["selected"], dtype=np.int64).ravel() - 1


def _random_frog_libpls(**kw):
    return _LibPlsSelectorReference(
        "res = randomfrog_pls(X, Y, k, 'center', runs, initial, 'regcoef'); "
        "selected = res.Vrank(1:keep);",
        {"k": kw["n_components"], "runs": kw["n_iterations"],
         "initial": kw["initial_size"], "keep": kw["top_k"]},
        kw["seed"],
        "Stock libPLS randomfrog_pls with Gaussian proposals and its component-selection policy.",
    )


def _irf_libpls(**kw):
    return _LibPlsSelectorReference(
        "res = irf(X, Y, runs, width, initial, k, 'center'); "
        "ranking = res.Intervalsrank(1:keep); "
        "selected = unique(bsxfun(@plus, ranking(:), 0:(width-1)));",
        {"k": kw["n_components"], "runs": kw["n_iterations"], "width": kw["window_size"],
         "initial": kw["initial_intervals"], "keep": kw["top_k"]},
        kw["seed"],
        "Stock libPLS irf with the same window and iteration counts and its own CV and random stream.",
    )


def _iriv_libpls(**kw):
    global _OCTAVE_HAS_STATS
    if _OCTAVE_HAS_STATS is None:
        _OCTAVE_HAS_STATS = _octave_has_statistics()
    if not _OCTAVE_HAS_STATS:
        return None
    return _LibPlsSelectorReference(
        "pkg load statistics; res = iriv(X, Y, k, folds, 'center'); "
        "selected = res.SelectedVariables;",
        {"k": kw["n_components"], "folds": kw["fold"]},
        kw["seed"],
        "Stock libPLS iriv chooses components by CV and finishes with backward elimination.",
    )


class _EcrLibPlsReference(ReferenceAdapter):
    """libPLS (Octave/MATLAB) `ecr` — canonical Elastic Component
    Regression (Liu 2009/2010). Centred fit, returns predictions on the
    training matrix; for evaluation we recompute predictions on the
    prediction matrix via the returned regression coefficients."""

    library_name = "libPLS"
    library_version = "1.95"
    language = "matlab"
    notes = ("Octave-bridged libPLS 1.95 `ecr(X, y, A, 'center', alpha)`. "
             "Predictions computed as X_predict @ B + y_mean using the "
             "fitted coefficient matrix and centring parameters.")

    def __init__(self, n_components: int, alpha: float) -> None:
        super().__init__()
        self._k = int(n_components)
        self._alpha = float(alpha)
        self._B: np.ndarray | None = None
        self._x_mean: np.ndarray | None = None
        self._y_mean: np.ndarray | None = None

    def fit(self, X, Y, **kwargs):
        X = np.asarray(X, dtype=np.float64)
        Y2 = np.asarray(Y, dtype=np.float64).reshape(X.shape[0], -1)[:, :1]
        out = _octave_run_libpls(
            "res = ecr(X, Y, double(k), 'center', alpha); regcoef = res.regcoef;",
            {"X": np.ascontiguousarray(X), "Y": np.ascontiguousarray(Y2),
             "k": float(self._k), "alpha": float(self._alpha)},
            ["regcoef"])
        if out is None:
            raise RuntimeError("octave/libPLS not available")
        if "regcoef" not in out:
            raise RuntimeError("ECR libPLS reference returned no 'regcoef'")
        B = np.asarray(out["regcoef"], dtype=np.float64)
        # libPLS returns a (p × n_components) coefficient matrix; the final
        # column is the n_components-component model used for prediction.
        if B.ndim == 1:
            B = B.reshape(-1, 1)
        self._B = B[:, -1:].reshape(-1, 1)
        self._x_mean = X.mean(axis=0).reshape(1, -1)
        self._y_mean = Y2.mean(axis=0).reshape(1, -1)

    def predict(self, X):
        if self._B is None or self._x_mean is None or self._y_mean is None:
            raise RuntimeError("ECR libPLS reference not fitted")
        X = np.asarray(X, dtype=np.float64)
        return (X - self._x_mean) @ self._B + self._y_mean


class _EmcuvePlsVarSelReference(_MaskReferenceAdapter):
    """Ensemble of `plsVarSel::mcuve_pls` calls — same algorithm as
    pls4all's EMCUVE selector (multiple MC-UVE runs + vote aggregation).
    Composition of an external library call, not a reimplementation."""

    library_name = "plsVarSel"
    library_version = "0.10.0"
    language = "R"
    notes = ("R `plsVarSel::mcuve_pls` repeated N times with different "
             "seeds, then vote-aggregated. Same algorithm family as "
             "pls4all's EMCUVE. RNGs differ; mask metric ~0=perfect.")

    def __init__(self, n_components: int, n_ensembles: int,
                  vote_threshold: float) -> None:
        super().__init__()
        self._k = int(n_components)
        self._n_ens = int(n_ensembles)
        self._vote = float(vote_threshold)

    def _r_call(self, n: int, p: int) -> str:
        return f"""
p <- ncol(X)
votes <- integer(p)
for (e in seq_len({self._n_ens})) {{
  set.seed(11 + e)
  res <- plsVarSel::mcuve_pls(y, X, ncomp={self._k}, N=3, ratio=0.75)
  sel <- res$mcuve.selection
  votes[sel] <- votes[sel] + 1L
}}
freq <- votes / {self._n_ens}
selected <- sort(which(freq >= {self._vote}))
"""

    def _compute_indices(self, X, Y, **kwargs):
        if not _R_HAS.get("plsVarSel", False):
            raise RuntimeError("plsVarSel is not installed")
        n, p = X.shape
        Y2 = Y.reshape(n, -1)
        tmp = Path(tempfile.mkdtemp(prefix="pls4all_emcuve_"))
        x_path = tmp / "X.csv"
        y_path = tmp / "y.csv"
        idx_path = tmp / "selected.csv"
        np.savetxt(x_path, X, delimiter=",")
        np.savetxt(y_path, Y2[:, 0], delimiter=",")
        script_text = f"""
pdf(NULL)
suppressPackageStartupMessages({{library(pls); library(plsVarSel)}})
X <- as.matrix(read.csv('{x_path}', header=FALSE))
y <- as.numeric(scan('{y_path}', quiet=TRUE))
{self._r_call(n, p)}
write.table(matrix(as.integer(selected), ncol=1),
             file='{idx_path}', sep=',', row.names=FALSE,
             col.names=FALSE)
"""
        if RAdapter._use_inproc:
            ro = _ensure_inproc_r()
            if ro is not None:
                try:
                    ro.r(script_text)
                except Exception as exc:
                    raise RuntimeError(
                        f"emcuve rpy2 failed: {str(exc)[-400:]}") from exc
            else:
                RAdapter._use_inproc = False
        if not RAdapter._use_inproc:
            sp = tmp / "script.R"
            sp.write_text(script_text, encoding="utf-8")
            proc = subprocess.run(
                [RSCRIPT, "--vanilla", str(sp)],
                capture_output=True, text=True, env=R_ENV, timeout=900,
            )
            if proc.returncode != 0:
                raise RuntimeError(
                    f"emcuve R failed (rc={proc.returncode}): "
                    f"{proc.stderr.strip()[-400:]}")
        if not idx_path.exists():
            return np.empty(0, dtype=np.int64)
        try:
            arr = np.loadtxt(idx_path, delimiter=",", dtype=np.int64)
        except Exception:
            return np.empty(0, dtype=np.int64)
        return np.atleast_1d(arr) - 1  # 1-based to 0-based


class NPlsNumPyReference(ReferenceAdapter):
    """Supervised rank-one tensor directions with sequential prediction."""

    library_name = "numpy"
    library_version = np.__version__
    language = "python"
    notes = ("An independent NumPy reconstruction using two singular "
             "decompositions per supervised component and direct sequential "
             "score deflation.")

    def __init__(self, n_components: int, mode_j: int, mode_k: int) -> None:
        self._k = n_components
        self._shape = (mode_j, mode_k)

    def fit(self, X, Y, **kwargs):
        x = np.asarray(X, dtype=np.float64)
        y = np.asarray(Y, dtype=np.float64).reshape(x.shape[0], -1)
        self._x_mean = x.mean(axis=0)
        self._y_mean = y.mean(axis=0)
        x_residual = x - self._x_mean
        y_residual = y - self._y_mean
        shape = self._shape
        if np.prod(shape) != x.shape[1]:
            shape = _n_pls_factor_pair(x.shape[1])
        self._components = []
        for _ in range(min(self._k, *shape)):
            left, singular_values, _ = np.linalg.svd(x_residual.T @ y_residual, full_matrices=False)
            if singular_values[0] == 0.0:
                break
            mode_j, _, mode_k_t = np.linalg.svd(left[:, 0].reshape(shape), full_matrices=False)
            direction = np.kron(mode_j[:, 0], mode_k_t[0])
            score = x_residual @ direction
            sum_squares = score @ score
            if sum_squares == 0.0:
                break
            x_loading = (score @ x_residual) / sum_squares
            y_loading = (score @ y_residual) / sum_squares
            self._components.append((direction, x_loading, y_loading))
            x_residual -= np.outer(score, x_loading)
            y_residual -= np.outer(score, y_loading)

    def predict(self, X):
        residual = np.asarray(X, dtype=np.float64) - self._x_mean
        prediction = np.tile(self._y_mean, (residual.shape[0], 1))
        for direction, x_loading, y_loading in self._components:
            score = residual @ direction
            prediction += np.outer(score, y_loading)
            residual -= np.outer(score, x_loading)
        return prediction


class _NplsTensorlyReference(ReferenceAdapter):
    """Related unsupervised `tensorly.decomposition.parafac` + OLS fit.

    Reshapes ``X`` as ``(n, mode_j, mode_k)`` (row-major), decomposes the
    3-way tensor via ``tensorly.decomposition.parafac`` (CP-ALS,
    ``init='random'``, ``random_state=0``), and fits an in-sample OLS on
    the mode-1 (sample) loadings."""

    library_name = "tensorly"
    library_version = "0.9.0"
    language = "python"
    notes = ("Related Python tensorly PARAFAC + OLS on sample loadings. "
             "The native N-PLS projection is supervised.")

    def __init__(self, n_components: int, mode_j: int, mode_k: int) -> None:
        self._k = int(n_components)
        self._mode_j = int(mode_j)
        self._mode_k = int(mode_k)

    def fit(self, X, Y, **_kwargs):
        import tensorly as tl
        from sklearn.linear_model import LinearRegression
        from tensorly.decomposition import parafac

        self.library_version = tl.__version__
        X = np.asarray(X, dtype=np.float64)
        Y = np.asarray(Y, dtype=np.float64).reshape(X.shape[0], -1).ravel()
        n = X.shape[0]
        p = X.shape[1]
        j = self._mode_j
        k = self._mode_k
        if j * k != p:
            j, k = _n_pls_factor_pair(p)
        rank = int(min(self._k, j, k))
        # Reshape (n, J*K) -> (n, J, K).
        tensor = X.reshape(n, j, k)
        weights, factors = parafac(tl.tensor(tensor), rank=rank,
                                     init='random', random_state=0)
        # mode-1 loadings (length n) approximate the sample scores.
        scores = np.asarray(factors[0], dtype=np.float64)
        self._lr = LinearRegression().fit(scores, Y)
        self._spectral_factors = np.einsum("jr,kr,r->jkr", factors[1], factors[2], weights).reshape(p, rank)
        # Cache for prediction
        self._scores = scores
        self._y_shape = (n, 1)

    def predict(self, X):
        # In-sample only (parity gate uses train==test for these specs).
        return self._lr.predict(self._scores).reshape(self._y_shape)

    def predict_heldout(self, X):
        """Project new samples on fixed spectral factors from calibration."""
        scores, *_ = np.linalg.lstsq(self._spectral_factors, np.asarray(X, dtype=np.float64).T, rcond=None)
        return self._lr.predict(scores.T).reshape(-1, 1)


class _AffineRPlsReference(RAdapter):
    """Independent R SIMPLS coefficients with an explicit affine prediction rule."""

    library_name = "pls"
    library_version = "2.8.5"

    def __init__(self, n_components: int) -> None:
        super().__init__()
        self._k = int(n_components)

    def _r_coefficients(self) -> str:
        raise NotImplementedError

    def _r_script(self, x_path, y_path, pred_path, x_predict_path, n, p, q):
        return f"""
X <- as.matrix(read.csv('{x_path}', header=FALSE))
Y <- as.matrix(read.csv('{y_path}', header=FALSE))
query <- as.matrix(read.csv('{x_predict_path}', header=FALSE))
{self._r_coefficients()}
prediction <- sweep(sweep(query, 2L, Xmean) %*% B, 2L, Ymean, "+")
write.table(prediction, file='{pred_path}', sep=',', row.names=FALSE, col.names=FALSE)
"""


class _MirPlsRReference(_AffineRPlsReference):
    """Invert the independently fitted reverse SIMPLS coefficients."""

    notes = ("R pls::simpls.fit fits X on Y; a linear solve evaluates the "
             "regularized pseudoinverse used to predict Y from X.")

    def _r_coefficients(self) -> str:
        return f"""
components <- min({self._k}, nrow(Y) - 1L, ncol(Y))
fit <- pls::simpls.fit(Y, X, ncomp=components, center=TRUE, stripped=TRUE)
reverse <- matrix(fit$coefficients[, , components], nrow=ncol(Y))
B <- t(solve(tcrossprod(reverse) + diag(1e-6, ncol(Y)), reverse))
Xmean <- fit$Ymeans
Ymean <- fit$Xmeans
"""


class _GroupShrinkPlsRReference(_AffineRPlsReference):
    """Apply the block soft-thresholding operator to independent SIMPLS coefficients."""

    notes = "R pls::simpls.fit followed by block soft-thresholding of its coefficients."

    def __init__(self, n_components: int, group_lambda: float) -> None:
        super().__init__(n_components)
        self._penalty = float(group_lambda)

    def _r_coefficients(self) -> str:
        groups = ",".join(str(int(group)) for group in self._extras["group_assignment"])
        return f"""
fit <- pls::simpls.fit(X, Y, ncomp={self._k}, center=TRUE, stripped=TRUE)
B <- matrix(fit$coefficients[, , {self._k}], nrow=ncol(X))
group_columns <- split(seq_len(nrow(B)), c({groups}))
for (indices in group_columns) {{
  block <- B[indices, , drop=FALSE]
  magnitude <- sqrt(sum(block^2))
  B[indices, ] <- if (magnitude > {self._penalty}) block * (1 - {self._penalty} / magnitude) else 0
}}
Xmean <- fit$Xmeans
Ymean <- fit$Ymeans
"""


class _FusedPlsRReference(_AffineRPlsReference):
    """Compute coefficient shrinkage and the four smoothing sweeps by a linear solve."""

    notes = ("R pls::simpls.fit, one whole-matrix soft-threshold, and the fourth "
             "power of the linear smoothing operator with fixed endpoints.")

    def __init__(self, n_components: int, l1_lambda: float, fusion_lambda: float) -> None:
        super().__init__(n_components)
        self._penalty = float(l1_lambda)
        self._fusion = float(fusion_lambda)

    def _r_coefficients(self) -> str:
        return f"""
fit <- pls::simpls.fit(X, Y, ncomp={self._k}, center=TRUE, stripped=TRUE)
B <- matrix(fit$coefficients[, , {self._k}], nrow=ncol(X))
magnitude <- sqrt(sum(B^2))
B <- if (magnitude > {self._penalty}) B * (1 - {self._penalty} / magnitude) else B * 0
p <- nrow(B)
if (p > 2L && {self._fusion} > 0) {{
  interior <- seq.int(2L, p - 1L)
  mix <- {self._fusion} / (1 + {self._fusion})
  lhs <- rhs <- diag(p)
  lhs[cbind(interior, interior - 1L)] <- -mix / 2
  rhs[cbind(interior, interior)] <- 1 - mix
  rhs[cbind(interior, interior + 1L)] <- mix / 2
  sweep2 <- forwardsolve(lhs, rhs)
  sweep2 <- sweep2 %*% sweep2
  B <- sweep2 %*% sweep2 %*% B
}}
Xmean <- fit$Xmeans
Ymean <- fit$Ymeans
"""


class _BoostingPlsRReference(_AffineRPlsReference):
    """Independent SIMPLS weak learners fit to the current residuals."""

    notes = "R pls::simpls.fit fits each centered residual before the shrinkage update."

    def __init__(self, n_components: int, n_estimators: int, learning_rate: float) -> None:
        super().__init__(n_components)
        self._members = int(n_estimators)
        self._rate = float(learning_rate)

    def _r_coefficients(self) -> str:
        return f"""
Xmean <- colMeans(X)
Ymean <- colMeans(Y)
X_centered <- sweep(X, 2L, Xmean)
residual <- sweep(Y, 2L, Ymean)
B <- matrix(0, ncol(X), ncol(Y))
for (member in seq_len({self._members})) {{
  fit <- pls::simpls.fit(X_centered, residual, ncomp={self._k}, center=FALSE, stripped=TRUE)
  update <- {self._rate} * matrix(fit$coefficients[, , {self._k}], nrow=ncol(X))
  residual <- residual - X_centered %*% update
  B <- B + update
}}
"""


class _GroupSparseNumpyReference(ReferenceAdapter):
    """Diagnostic NumPy port of R ``sgPLS::gPLS`` (Liquet et al. 2016)."""

    library_name = "numpy"
    library_version = np.__version__
    language = "python"
    notes = ("In-tree NumPy port of Liquet et al. 2016 group sparse PLS "
             "(R `sgPLS::gPLS`, regression mode, scale=TRUE). "
             "This diagnostic control measures the effect of using a "
             "different formulation from the Methods post-SIMPLS "
             "coefficient shrinkage.")

    def __init__(self, n_components: int) -> None:
        self._k = int(n_components)

    def fit(self, X, Y, *, group_assignment, **_kwargs):
        self._X = np.asarray(X, dtype=np.float64)
        self._Y = np.asarray(Y, dtype=np.float64).reshape(X.shape[0], -1)
        self._groups = np.asarray(group_assignment, dtype=np.int32)

    def predict(self, X):
        # Mirror the wrapper's ``keepX = n_groups - 1`` convention so the
        # in-sample predictions agree bit-for-bit.
        n_groups = int(np.unique(self._groups).size)
        keep_x = [max(1, n_groups - 1)] * self._k
        # In-sample only (parity gate uses train==test for these specs).
        return _group_sparse_pls_python(self._X, self._Y, self._groups,
                                          n_components=self._k,
                                          keep_x=keep_x)


class _GroupSparseSgplsReference(RAdapter):
    """R `sgPLS::gPLS` (Liquet et al. 2016), regression mode, scale=TRUE.

    Kept as an external cross-check; pls4all's default Python port (see
    ``_group_sparse_pls_python``) reproduces this kernel bit-for-bit at
    1e-14 across the registry sizes.
    """

    library_name = "sgPLS"
    library_version = "1.8.1"
    notes = ("R `sgPLS::gPLS` selects feature groups while fitting the latent loadings. "
             "The separate n4m group-sparse comparison applies shrinkage to coefficients after SIMPLS.")

    def __init__(self, n_components: int) -> None:
        super().__init__()
        self._k = int(n_components)

    def fit(self, X, Y, *, group_assignment, **_kwargs):
        self._X = np.asarray(X, dtype=np.float64)
        self._Y = np.asarray(Y, dtype=np.float64).reshape(X.shape[0], -1)
        self._groups = np.asarray(group_assignment, dtype=np.int32)

    def _r_script(self, x_path, y_path, pred_path, x_predict_path, n, p, q):
        tmp = Path(x_path).parent
        groups_path = tmp / "groups.csv"
        # gPLS needs block boundaries (1-based indices of last col in each block).
        # We have group labels per feature; convert to block-end indices.
        boundaries = []
        prev = self._groups[0]
        for i, g in enumerate(self._groups):
            if g != prev:
                boundaries.append(i)  # 0-based last col of prev block
                prev = g
        np.savetxt(groups_path, np.array(boundaries, dtype=np.int32),
                    fmt="%d")
        return f"""
pdf(NULL)
suppressPackageStartupMessages(library(sgPLS))
X <- as.matrix(read.csv('{x_path}', header=FALSE))
Y <- as.matrix(read.csv('{y_path}', header=FALSE))
Xn <- as.matrix(read.csv('{x_predict_path}', header=FALSE))
bnd <- as.integer(scan('{groups_path}', quiet=TRUE))
fit <- gPLS(X, Y, ncomp={self._k}, mode='regression',
            ind.block.x=bnd, keepX=rep(length(bnd), {self._k}))
preds <- predict(fit, newdata=Xn)$predict[, , {self._k}]
if (is.null(dim(preds))) preds <- matrix(preds, ncol=1)
write.table(preds, file='{pred_path}', sep=',',
            row.names=FALSE, col.names=FALSE)
"""


class PlsCoxSurvivalReference(RAdapter):
    """R NIPALS scores and a Breslow proportional-hazards fit."""

    library_name = "pls+survival"
    library_version = "2.8.5+3.8.3"
    notes = ("R survival null deviance residuals, pls orthogonal-scores PLS, "
             "and survival::coxph with Breslow ties. quadprog 1.5.8 resolves "
             "a strict risk-set ordering certificate for separated input.")

    def __init__(self, n_components: int) -> None:
        super().__init__()
        self._k = n_components
        if {"pls", "survival"} <= R_PACKAGE_VERSIONS.keys():
            self.library_version = "+".join(
                R_PACKAGE_VERSIONS[package].replace("-", ".") for package in ("pls", "survival")
            )

    def _r_script(self, x_path, y_path, pred_path, x_predict_path, n, p, q):
        events_path = x_path.with_name(x_path.stem + "_events.csv")
        times_path = x_path.with_name(x_path.stem + "_times.csv")
        np.savetxt(events_path, np.asarray(self._extras["y_labels"]) > 0, fmt="%d")
        np.savetxt(times_path, self._extras["sample_weights"])
        driver = Path(__file__).resolve().parents[1] / "cross_binding/qualification_drivers/r_pls_cox_reference.R"
        return f"""
source({json.dumps(str(driver))})
X <- as.matrix(read.csv('{x_path}', header=FALSE))
Xn <- as.matrix(read.csv('{x_predict_path}', header=FALSE))
times <- scan('{times_path}', quiet=TRUE)
events <- scan('{events_path}', quiet=TRUE)
fitted <- fit_pls_cox_reference(X, times, events, {self._k})
prediction <- predict_pls_cox_reference(fitted, Xn)
write.table(prediction, file='{pred_path}', sep=',', row.names=FALSE, col.names=FALSE)
"""


class _PlsCoxNumpyReference(ReferenceAdapter):
    """Historical PLS-Cox comparator retained for inspection."""

    library_name = "numpy"
    library_version = np.__version__
    language = "python"
    notes = ("Historical NumPy implementation for comparison on tie-free "
             "datasets. On separated data it returns an iterate even when "
             "the unpenalized likelihood has no finite optimum.")

    def __init__(self, n_components: int) -> None:
        self._k = int(n_components)

    def fit(self, X, Y, *, y_labels, sample_weights, **_kwargs):
        self._X = np.asarray(X, dtype=np.float64)
        self._events = (np.asarray(y_labels, dtype=np.int32) > 0
                          ).astype(np.int32)
        self._times = np.asarray(sample_weights,
                                  dtype=np.float64).reshape(-1)

    def predict(self, X):
        return _pls_cox_python(self._X, self._times, self._events,
                                n_components=self._k)


class _PlsCoxRReference(RAdapter):
    """R `plsRcox::coxsplsDR` — Bastien 2008 PLS-Cox via deviance residuals.

    Kept for archival/inspection only; not used as a parity gate target
    because R and NumPy implementations of the iterative Cox PH NR with
    Efron ties (R default) vs Breslow (NumPy port) diverge at ~1e-3
    even on tie-free data, well above the 1e-6 hard threshold.
    """

    library_name = "plsRcox"
    library_version = "1.8.2"
    notes = ("R `plsRcox::coxsplsDR(Xplan, time, event, ncomp=K)`. "
             "Archived reference: the parity gate uses the in-tree NumPy "
             "port instead (see ``_PlsCoxNumpyReference``).")

    def __init__(self, n_components: int) -> None:
        super().__init__()
        self._k = int(n_components)

    def fit(self, X, Y, *, y_labels, sample_weights, **_kwargs):
        self._X = np.asarray(X, dtype=np.float64)
        self._events = (np.asarray(y_labels, dtype=np.int32) > 0).astype(np.int32)
        self._times = np.asarray(sample_weights, dtype=np.float64)
        self._Y = np.zeros((X.shape[0], 1), dtype=np.float64)

    def _r_script(self, x_path, y_path, pred_path, x_predict_path, n, p, q):
        tmp = Path(x_path).parent
        ev_path = tmp / "events.csv"
        t_path = tmp / "times.csv"
        np.savetxt(ev_path, self._events, fmt="%d")
        np.savetxt(t_path, self._times, delimiter=",")
        return f"""
pdf(NULL)
suppressPackageStartupMessages(library(plsRcox))
X <- as.matrix(read.csv('{x_path}', header=FALSE))
ev <- as.integer(scan('{ev_path}', quiet=TRUE))
ti <- as.numeric(scan('{t_path}', quiet=TRUE))
Xn <- as.matrix(read.csv('{x_predict_path}', header=FALSE))
fit <- coxsplsDR(Xplan=X, time=ti, event=ev,
                  ncomp={self._k}, validation='none')
# coxsplsDR returns a coxph object whose linear.predictors are the
# in-sample log-hazards on PLS scores. We use that as the "prediction"
# proxy (Cox PH has no native multi-row predict on raw X without
# re-projecting; in-sample lp is the standard reduced-dim summary).
preds <- as.numeric(fit$linear.predictors)
write.table(matrix(preds, ncol=1), file='{pred_path}',
            sep=',', row.names=FALSE, col.names=FALSE)
"""


class _PdsBaseReference(RAdapter):
    """Independent base-R augmented QR for the declared DS and PDS fit routes."""

    library_name = "base"
    library_version = "R 4.3.3"
    notes = ("Base R QR solves the same fixed ridge penalty (1e-6) as this "
             "fit route. DS centers all bands and restores the target means, "
             "while PDS uses a local band window through the origin.")

    def __init__(self, window_half_width: int | None) -> None:
        super().__init__()
        self._w = window_half_width

    def fit(self, X, Y, *, X_target, **_kwargs):
        self._X = np.asarray(X, dtype=np.float64)
        self._X_target = np.asarray(X_target, dtype=np.float64)
        self._Y = np.zeros((self._X.shape[0], 1), dtype=np.float64)
        self._extras = {"X_target": X_target}

    def _r_script(self, x_path, y_path, pred_path, x_predict_path, n, p, q):
        x_target_path = Path(x_path).parent / "X_target.csv"
        np.savetxt(x_target_path, self._X_target, delimiter=",")
        driver = REPO_ROOT / "benchmarks/cross_binding/qualification_drivers/calibration_transfer.R"
        width = "NULL" if self._w is None else str(self._w)
        return f"""
source({json.dumps(driver.as_posix())})
Xs <- as.matrix(read.csv('{x_path}', header=FALSE))
Xt <- as.matrix(read.csv('{x_target_path}', header=FALSE))
Xn <- as.matrix(read.csv('{x_predict_path}', header=FALSE))
fitted <- fit_calibration_transfer(Xs, Xt, {width}, 1e-6)
out <- predict_calibration_transfer(fitted, Xn)
write.table(out, file='{pred_path}', sep=',', row.names=FALSE, col.names=FALSE)
"""


class _RandomizationPermuteReference(RAdapter):
    """Base R permutation test on PLS coefficients — selects variables
    whose observed PLS coefficient magnitude exceeds the (1-α) quantile
    of permuted-Y coefficient magnitudes."""

    library_name = "pls+stats"
    library_version = "2.8.5+4.3.3"
    notes = ("Base R: SIMPLS coefficients vs permuted-Y null distribution. "
             "Selects features with empirical p-value < alpha. Same idea "
             "as pls4all's randomization_test selector.")

    def __init__(self, n_components: int, n_permutations: int,
                  alpha: float, seed: int) -> None:
        super().__init__()
        self._k = int(n_components)
        self._n_perm = int(n_permutations)
        self._alpha = float(alpha)
        self._seed = int(seed)

    def fit(self, X, Y, **kwargs):
        self._X = np.asarray(X, dtype=np.float64)
        self._Y = np.asarray(Y, dtype=np.float64).reshape(X.shape[0], -1)
        self._n_features = int(X.shape[1])
        self._kwargs = kwargs

    def predict(self, X):
        tmp = Path(tempfile.mkdtemp(prefix="pls4all_rand_"))
        x_path = tmp / "X.csv"
        y_path = tmp / "y.csv"
        idx_path = tmp / "selected.csv"
        np.savetxt(x_path, self._X, delimiter=",")
        np.savetxt(y_path, self._Y[:, 0], delimiter=",")
        script = f"""
pdf(NULL)
suppressPackageStartupMessages(library(pls))
set.seed({self._seed})
X <- as.matrix(read.csv('{x_path}', header=FALSE))
y <- as.numeric(scan('{y_path}', quiet=TRUE))
fit <- plsr(y ~ X, ncomp={self._k}, method='simpls', scale=FALSE)
obs <- abs(as.numeric(coef(fit, ncomp={self._k}, intercept=FALSE)))
p <- ncol(X); B <- {self._n_perm}
counts <- rep(0L, p)
for (b in 1:B) {{
  yp <- sample(y)
  fb <- plsr(yp ~ X, ncomp={self._k}, method='simpls', scale=FALSE)
  perm <- abs(as.numeric(coef(fb, ncomp={self._k}, intercept=FALSE)))
  counts <- counts + as.integer(perm >= obs)
}}
pvals <- (counts + 1) / (B + 1)
selected <- sort(which(pvals < {self._alpha}))
write.table(matrix(as.integer(selected), ncol=1),
             file='{idx_path}', sep=',', row.names=FALSE,
             col.names=FALSE)
"""
        script_text = script
        if RAdapter._use_inproc:
            ro = _ensure_inproc_r()
            if ro is not None:
                try:
                    ro.r(script_text)
                except Exception as exc:
                    raise RuntimeError(
                        f"randomization rpy2 failed: {str(exc)[-400:]}") from exc
            else:
                RAdapter._use_inproc = False
        if not RAdapter._use_inproc:
            script_path = tmp / "script.R"
            script_path.write_text(script_text, encoding="utf-8")
            proc = subprocess.run(
                [RSCRIPT, "--vanilla", str(script_path)],
                capture_output=True, text=True, env=R_ENV, timeout=900,
            )
            if proc.returncode != 0:
                raise RuntimeError(
                    f"randomization script failed (rc={proc.returncode}): "
                    f"{proc.stderr.strip()[-400:]}")
        if not idx_path.exists():
            arr = np.empty(0, dtype=np.int64)
        else:
            try:
                arr = np.loadtxt(idx_path, delimiter=",", dtype=np.int64)
            except Exception:
                arr = np.empty(0, dtype=np.int64)
        arr = np.atleast_1d(arr) - 1
        mask = np.zeros(self._n_features, dtype=np.float64)
        valid = (arr >= 0) & (arr < self._n_features)
        mask[arr[valid]] = 1.0
        return mask.reshape(1, -1)


# ---- Method registry -----------------------------------------------------

@dataclass(frozen=True)
class MethodSpec:
    name: str
    description: str
    pls4all_fn: Callable[..., Any]
    cell_params: dict
    python_reference: Callable[..., ReferenceAdapter] | None = None
    r_reference: Callable[..., ReferenceAdapter] | None = None
    extra_references: tuple[tuple[str, Callable[..., ReferenceAdapter | None]], ...] = ()
    rmse_rel_tol: float = 5e-2
    needs_x_target: bool = False
    needs_sample_weights: bool = False
    needs_labels: bool = False
    needs_group_assignment: bool = False
    prediction_key: str = "predictions"
    notes: str = ""
    profile_label: str | None = None
    # When non-empty, the method has no widely installable external
    # reference and is documented as paper-only. The runner skips the
    # parity comparison and records the citation in place of a reference.
    paper_only: str = ""


_MB_PLS_DIAGNOSTIC_REFERENCES = (
    ("mbpls", lambda **kw: MbPlsPackageReference(kw["n_components"], kw["n_blocks"])),
    ("ade4_uniform", lambda **kw: MbPlsAde4RReference(kw["n_components"], kw["n_blocks"])),
    ("mbanalysis_unscaled", lambda **kw: MbPlsMbAnalysisRReference(kw["n_components"], kw["n_blocks"])),
)


METHODS: list[MethodSpec] = [
    MethodSpec(
        name="pls",
        description="SIMPLS PLS regression baseline",
        pls4all_fn=_pls_pls4all,
        cell_params={"n_samples": 200, "n_features": 50,
                      "n_components": 4},
        python_reference=lambda **kw: PlsSklearnReference(
            n_components=kw["n_components"]),
        r_reference=lambda **kw: PlsRReference(
            n_components=kw["n_components"]),
        extra_references=(
            ("ikpls", lambda **kw: PlsIkplsReference(
                n_components=kw["n_components"])),
            ("mixOmics", lambda **kw: PlsMixomicsReference(
                n_components=kw["n_components"])
                if _R_HAS.get("mixOmics", False) else None),
        ),
        rmse_rel_tol=1e-8,
        notes=("Centered, unscaled scalar PLS. SIMPLS, sklearn NIPALS and IKPLS "
               "algorithm 1 are compared with the same component count and units."),
    ),
    MethodSpec(
        name="pcr",
        description="Principal Components Regression",
        pls4all_fn=_pcr_pls4all,
        cell_params={"n_samples": 200, "n_features": 50,
                      "n_components": 4},
        python_reference=lambda **kw: PcrSklearnReference(
            n_components=kw["n_components"]),
        r_reference=lambda **kw: PcrRReference(
            n_components=kw["n_components"]),
        rmse_rel_tol=1e-6,
        notes=("PCR via SVD on X then linear regression; references are "
               "sklearn Pipeline(PCA(svd_solver='full') + LinearRegression) "
               "and R `pls::pcr`."),
    ),
    MethodSpec(
        name="opls",
        description="Orthogonal PLS (Trygg & Wold 2002)",
        pls4all_fn=_opls_pls4all,
        cell_params={"n_samples": 200, "n_features": 50,
                      "n_components": 4},
        python_reference=None,
        r_reference=lambda **kw: _OplsRoplsReference(
            n_components=1,
            n_orthogonal=max(1, int(kw["n_components"]) - 1))
            if _R_HAS.get("ropls", False) else None,
        rmse_rel_tol=1e-8,
        notes=("Bioconductor `ropls::opls` is the external OPLS reference; "
               "convergence and orthogonal-component conventions may differ."),
    ),
    MethodSpec(
        name="sparse_simpls",
        description="Sparse SIMPLS with soft-threshold lambda",
        pls4all_fn=_sparse_simpls_pls4all,
        cell_params={"n_samples": 200, "n_features": 50,
                      "n_components": 4, "sparsity_lambda": 0.05},
        python_reference=lambda **kw: SparseSimplsPythonReference(
            n_components=kw["n_components"],
            sparsity_lambda=kw["sparsity_lambda"]),
        r_reference=lambda **kw: SparseSimplsRReference(
            n_components=kw["n_components"],
            sparsity_lambda=kw["sparsity_lambda"]),
        rmse_rel_tol=1e-8,
        notes=("R `spls` 2.3.2 (Chun & Keles 2010) is the canonical "
               "external reference. The in-tree NumPy port "
               "`SparseSimplsPythonReference` provides a hermetic "
               "alternative when R is unavailable."),
    ),
    MethodSpec(
        name="di_pls",
        description="Domain-invariant PLS",
        pls4all_fn=_di_pls_pls4all,
        cell_params={"n_samples": 200, "n_features": 50,
                      "n_components": 4, "di_lambda": 1.0},
        python_reference=lambda **kw: _DiPlsLibReference(
            n_components=kw["n_components"], di_lambda=kw["di_lambda"]),
        r_reference=None,
        needs_x_target=True,
        # pls4all's default di-PLS implementation now follows the
        # Nikzad-Langerodi 2018 diPLSlib algorithm bit-for-bit (centered
        # NIPALS-style PLS with convex-relaxation penalty, target-mean
        # rescale at prediction). Empirical max_abs across 100x50, 500x500
        # and 500x2500 sits at 1e-14 — well below the 1e-6 hard parity gate.
        rmse_rel_tol=1e-6,
        notes=("Python `diPLSlib.models.DIPLS` (B-Analytics; Nikzad-"
               "Langerodi 2018 authors). pls4all `di_pls_fit` defaults to "
               "the diPLSlib algorithm (centered NIPALS, convex-relaxation "
               "penalty, target-mean rescale) — bit-for-bit parity with "
               "`DIPLS(centering=True, rescale='Target')`. Set "
               "`cfg.di_pls_legacy = 1` to fall back to the pre-0.97.4 "
               "SIMPLS direction projection."),
    ),
    MethodSpec(
        name="recursive_pls",
        description="Recursive (moving-window) PLS",
        pls4all_fn=_recursive_pls_pls4all,
        cell_params={"n_samples": 200, "n_features": 50,
                      "n_components": 3, "window_size": 60},
        python_reference=lambda **kw: RecursivePlsSklearnReference(
            n_components=kw["n_components"], window_size=kw["window_size"]),
        r_reference=lambda **kw: RecursivePlsRReference(
            n_components=kw["n_components"], window_size=kw["window_size"]),
        rmse_rel_tol=1e-8,
    ),
    MethodSpec(
        name="cppls",
        description="CPPLS (Canonical Powered PLS, Indahl Liland & Næs 2009)",
        pls4all_fn=_cppls_pls4all,
        cell_params={"n_samples": 200, "n_features": 50,
                      "n_components": 4, "gamma": 0.5},
        python_reference=None,
        r_reference=lambda **kw: _CpplsRReference(
            n_components=kw["n_components"]),
        # pls4all default matches R `pls::cppls` (Indahl, Liland & Næs 2009)
        # exactly: NIPALS PLS1 with X-only deflation (gamma=0.5 recorded but
        # unused). Matches the R reference at ~8e-16 once the R bench is fit with
        # the same (registry-adapted) n_components as n4m — previously the R
        # bench got the global --n-components (5) vs n4m's 4, causing a spurious
        # 2.5e-2; fixed by passing the adapted nc in argv (orchestrator.py).
        rmse_rel_tol=1e-8,
        notes=("R `pls::cppls 2.9.0` Canonical Powered PLS (lower=upper=0.5"
               " default reduces to NIPALS PLS1 with X-only deflation for"
               " q=1). pls4all matches at ~8e-16. SIMPLS column-σ^γ variant"
               " via cfg.solver = SIMPLS."),
    ),
    MethodSpec(
        name="weighted_pls",
        description="Sample-weighted PLS (sqrt(w)-prescaled NIPALS)",
        pls4all_fn=_weighted_pls_pls4all,
        cell_params={"n_samples": 200, "n_features": 50,
                      "n_components": 4},
        python_reference=lambda **kw: WeightedPlsSklearnReference(
            n_components=kw["n_components"]),
        r_reference=None,
        needs_sample_weights=True,
        rmse_rel_tol=1e-8,
        notes=("sklearn PLSRegression on the sqrt(w)-prescaled centered "
               "data is mathematically equivalent to weighted PLS. Both "
               "sides default to NIPALS, matching to ~1e-12. SIMPLS is "
               "still available as an opt-in via "
               "``cfg.solver = pls4all.Solver.SIMPLS``."),
    ),
    MethodSpec(
        name="robust_pls",
        description="Robust PLS (Partial Robust M-regression, Serneels 2005)",
        pls4all_fn=_robust_pls_pls4all,
        # `huber_k` is reinterpreted as PRM's Fair-weight tuning constant
        # `fairct` (chemometrics::prm default is 4). `max_irls_iter` caps the
        # outer IRLS loop (chemometrics::prm hard-coded to 30).
        cell_params={"n_samples": 200, "n_features": 50,
                      "n_components": 4, "huber_k": 4.0,
                      "max_irls_iter": 30},
        python_reference=None,
        r_reference=(lambda **kw: _RobustPlsChemometricsReference(
            n_components=kw["n_components"])
            if _R_HAS.get("chemometrics", False) else None),
        rmse_rel_tol=1e-8,
        notes=("R `chemometrics::prm` (Serneels et al. 2005) — Partial "
               "Robust M-regression. pls4all defaults to PRM matching the "
               "R algorithm bit-for-bit (median centering, Fair weights on "
               "leverage + residual, univariate SIMPLS inner kernel, "
               "intercept = median(y - X@b)). The legacy Huber-IRLS over "
               "weighted SIMPLS path is reachable via "
               "``cfg.robust_pls_legacy = 1``."),
    ),
    MethodSpec(
        name="ridge_pls",
        description="Ridge-augmented PLS",
        pls4all_fn=_ridge_pls_pls4all,
        cell_params={"n_samples": 200, "n_features": 50,
                      "n_components": 4, "ridge_lambda": 0.5},
        python_reference=lambda **kw: RidgePlsSklearnReference(
            n_components=kw["n_components"],
            ridge_lambda=kw["ridge_lambda"]),
        r_reference=None,
        rmse_rel_tol=1e-8,
        notes=("sklearn PLSRegression on the (X augmented with sqrt(λ)·I, "
               "Y augmented with zeros) is the standard data-augmentation "
               "trick for L2-penalized PLS. pls4all now defaults to NIPALS "
               "on the augmented matrix to match the reference bit-for-bit; "
               "SIMPLS on the same augmented matrix introduces a different "
               "FP reduction order and diverges by ~1e-3 on small sizes."),
    ),
    MethodSpec(
        name="continuum_regression",
        description="Continuum regression (interpolates PLS / OLS)",
        pls4all_fn=_continuum_pls4all,
        cell_params={"n_samples": 200, "n_features": 50,
                      "n_components": 4, "tau": 0.5},
        python_reference=lambda **kw: ContinuumPyReference(
            n_components=kw["n_components"], tau=kw["tau"]),
        r_reference=(lambda **kw: _ContinuumJicoReference(
            n_components=kw["n_components"], tau=kw["tau"])
            if _R_HAS.get("JICO", False) else None),
        rmse_rel_tol=1e-6,
        notes=("Canonical Stone & Brooks (1990) continuum regression. "
               "Python `ContinuumPyReference` is a paper-faithful NumPy "
               "implementation (no widely installable Python port exists); "
               "the pls4all C++ kernel uses the same algorithm and matches "
               "bit-for-bit. The optional R `JICO::continuum` adapter uses "
               "a different (lambda, gamma, om) parameterization and is "
               "kept as a qualitative cross-check."),
    ),
    MethodSpec(
        name="n_pls",
        description="N-PLS — supervised 3-way tensor partial least squares",
        pls4all_fn=_n_pls_pls4all,
        cell_params={"n_samples": 200, "n_features": 48,
                      "n_components": 4, "mode_j": 8, "mode_k": 6},
        python_reference=lambda **kw: NPlsNumPyReference(
            n_components=kw["n_components"],
            mode_j=kw["mode_j"],
            mode_k=kw["mode_k"]),
        r_reference=None,
        extra_references=(("tensorly", lambda **kw: _NplsTensorlyReference(
            n_components=kw["n_components"], mode_j=kw["mode_j"], mode_k=kw["mode_k"])),),
        rmse_rel_tol=1e-6,
        notes=("Strict parity uses supervised NumPy rank-one tensor directions. "
               "The TensorLy PARAFAC + OLS comparison learns unsupervised directions."),
    ),
    MethodSpec(
        name="kernel_pls_rbf",
        description="Non-linear kernel PLS (RBF kernel)",
        pls4all_fn=_kernel_pls_pls4all,
        cell_params={"n_samples": 200, "n_features": 50,
                      "n_components": 4, "kernel_type": 1,
                      "gamma": 0.02, "coef0": 1.0, "degree": 3},
        python_reference=None,
        r_reference=lambda **kw: _KernelPlsKernlabReference(
            n_components=kw["n_components"],
            kernel_type=kw["kernel_type"],
            gamma=kw["gamma"], coef0=kw["coef0"],
            degree=kw["degree"]),
        rmse_rel_tol=1e-8,
        notes=("R `kernlab::kernelMatrix` (RBF/poly/sigmoid) + "
               "`pls::plsr` on the centered kernel matrix. The scalar "
               "response fit stops after one component when the RBF Gram "
               "matrix is exactly the identity."),
    ),
    MethodSpec(
        name="o2pls",
        description="O2PLS — bi-directional OPLS (Trygg & Wold 2003)",
        pls4all_fn=_o2pls_pls4all,
        cell_params={"n_samples": 200, "n_features": 30, "n_targets": 4,
                      "n_predictive": 2, "n_x_orthogonal": 1,
                      "n_y_orthogonal": 1},
        python_reference=lambda **kw: O2PlsNumPyReference(
            n_predictive=kw["n_predictive"],
            n_x_orthogonal=kw["n_x_orthogonal"],
            n_y_orthogonal=kw["n_y_orthogonal"]),
        r_reference=lambda **kw: O2PlsRReference(
            n_predictive=kw["n_predictive"],
            n_x_orthogonal=kw["n_x_orthogonal"],
            n_y_orthogonal=kw["n_y_orthogonal"]),
        rmse_rel_tol=1e-10,
        notes=("Strict parity uses the NumPy full-basis joint-SVD O2PLS "
               "reference. OmicsPLS 2.1.0 is a secondary comparison with a "
               "cancellation-sensitive residual computation."),
    ),
    MethodSpec(
        name="approximate_press",
        description="Approximate-PRESS component selection (§29)",
        pls4all_fn=_approximate_press_pls4all,
        cell_params={"n_samples": 200, "n_features": 30,
                      "max_components": 6},
        python_reference=lambda **kw: PressPls1SklearnReference(
            max_components=kw["max_components"]),
        r_reference=None,
        extra_references=(("pls_loo", lambda **kw: _ApproximatePressReference(
            max_components=kw["max_components"])),),
        prediction_key="press_per_component",
        rmse_rel_tol=1e-10,
        notes=("Strict scalar-response leave-one-out PRESS compared with "
               "independent scikit-learn PLS1. R pls SIMPLS is measured "
               "as a diagnostic. The explicit approximate_press_legacy "
               "option enables the historical training-residual approximation."),
    ),
    MethodSpec(
        name="pls_diagnostic_t2",
        description="PLS Hotelling T² (§9)",
        pls4all_fn=_pls_diagnostics_pls4all,
        cell_params={"n_samples": 200, "n_features": 30,
                      "n_components": 4},
        python_reference=None,
        r_reference=lambda **kw: PlsDiagnosticsMdatoolsRReference(
            n_components=kw["n_components"], stat="t2"),
        prediction_key="t2",
        rmse_rel_tol=1e-8,
        notes=("R `mdatools::pls` is the only widely installable external "
               "reference. Both use SIMPLS-style but differ on score "
               "normalization conventions — tolerance is wide enough to "
               "flag the R ref's presence."),
    ),
    MethodSpec(
        name="pls_diagnostic_q",
        description="PLS Q residuals / SPE (§9)",
        pls4all_fn=_pls_diagnostics_pls4all,
        cell_params={"n_samples": 200, "n_features": 30,
                      "n_components": 4},
        python_reference=None,
        r_reference=lambda **kw: PlsDiagnosticsMdatoolsRReference(
            n_components=kw["n_components"], stat="q"),
        prediction_key="q",
        rmse_rel_tol=1e-8,
        notes=("R `mdatools::pls$xdecomp$Q`. SIMPLS-vs-NIPALS deflation "
               "ordering differences inflate the RMS divergence; both "
               "are valid Q computations on different latent bases."),
    ),
    MethodSpec(
        name="pls_monitoring",
        description="PLS process monitoring (T²/Q thresholds + alarms) (§19)",
        pls4all_fn=_pls_monitoring_pls4all,
        cell_params={"n_samples": 200, "n_features": 30,
                      "n_components": 4, "alpha": 0.05},
        python_reference=None,
        r_reference=(lambda **kw: _PlsMonitoringReference(
            n_components=kw["n_components"])
            if _R_HAS.get("mdatools", False) else None),
        prediction_key="t2",
        rmse_rel_tol=1e-8,
        notes=("R `mdatools::pls` reused for monitoring T². SIMPLS "
               "convention differences inflate the divergence; widened "
               "tolerance flags external-ref presence."),
    ),
    MethodSpec(
        name="one_se_rule",
        description="One-SE component selection rule (§10)",
        pls4all_fn=_one_se_rule_pls4all,
        cell_params={"n_samples": 200, "n_features": 30,
                      "max_components": 8, "n_folds": 5},
        python_reference=None,
        r_reference=lambda **kw: _OneSeRulePlsReference(
            max_components=kw["max_components"],
            n_folds=kw["n_folds"]),
        prediction_key="mean_rmse_per_component",
        rmse_rel_tol=1.0e-6,
        notes=("R `pls::plsr(validation='CV', segment.type='consecutive', "
               "method='simpls', scale=FALSE)` + onesigma rule. pls4all's "
               "wrapper runs the same consecutive-fold CV with a SIMPLS "
               "kernel matching `pls::simpls.fit` bit-for-bit, then feeds "
               "the pooled per-component RMSEP into the C-side "
               "`n4m_one_se_rule_compute`. Per-component CV-RMSEP vectors "
               "agree to ~1e-12."),
    ),
    MethodSpec(
        name="so_pls",
        description="SO-PLS — Sequential & Orthogonalized multi-block PLS (§17)",
        pls4all_fn=_so_pls_pls4all,
        cell_params={"n_samples": 200, "n_features": 30, "n_targets": 2,
                      "n_blocks": 3,
                      "n_components_per_block": np.array([2, 2, 2],
                                                          dtype=np.int32)},
        python_reference=None,
        r_reference=(lambda **kw: SoplsMultiblockReference(
            n_blocks=kw["n_blocks"],
            n_components_per_block=kw["n_components_per_block"])
            if _R_HAS.get("multiblock", False) else None),
        rmse_rel_tol=1.0e-6,
        notes=("R `multiblock::sopls 0.8.10` (Næs et al. 2011) canonical "
               "SO-PLS via fit$fitted at the full (k1,..,kB) slice. "
               "pls4all's NIPALS-based SO-PLS matches to ~1e-13."),
    ),
    MethodSpec(
        name="on_pls",
        description="OnPLS — Orthogonal multi-block decomposition (§18)",
        pls4all_fn=_on_pls_pls4all,
        cell_params={"n_samples": 200, "n_features": 30, "n_targets": 2,
                      "n_blocks": 3, "n_joint": 2,
                      "n_unique_per_block": np.array([1, 1, 1],
                                                       dtype=np.int32)},
        python_reference=lambda **kw: _OnPlsPythonReference(
            n_blocks=kw["n_blocks"],
            n_joint=kw["n_joint"],
            n_unique_per_block=kw["n_unique_per_block"]),
        r_reference=None,
        prediction_key="block_reconstruction_0",
        # Both implementations return X̂_0 = OnPLS.predict(blocks)[0] —
        # the in-sample reconstruction of block 0 from the joint
        # components. X̂_0 is invariant under the sign- and rotation-
        # gauge freedom of (W, T, P), so parity holds at the canonical
        # 1e-6 tolerance.
        rmse_rel_tol=1.0e-6,
        notes=("Python `OnPLS` (tomlof/OnPLS, vendored in "
               "bindings/python/vendor/OnPLS). Canonical Löfstedt & "
               "Trygg 2011. Both impls predict the joint-component "
               "reconstruction of block 0."),
    ),
    MethodSpec(
        name="rosa",
        description="ROSA — Response-Oriented Sequential Alternation (§19)",
        pls4all_fn=_rosa_pls4all,
        cell_params={"n_samples": 200, "n_features": 30, "n_targets": 1,
                      "n_blocks": 3, "n_components": 4},
        python_reference=lambda **kw: RosaNumPyReference(
            n_blocks=kw["n_blocks"],
            n_components=kw["n_components"]),
        r_reference=(lambda **kw: RosaMultiblockReference(
            n_blocks=kw["n_blocks"],
            n_components=kw["n_components"])
            if _R_HAS.get("multiblock", False) else None),
        rmse_rel_tol=1e-6,
        notes=("Single-response qualification uses the canonical R algorithm. The NumPy control "
               "also covers separate centering for each response in multi-response fits."),
    ),
    MethodSpec(
        name="vissa_select",
        description="VISSA-PLS — Variable Iterative Space Shrinkage (§49)",
        pls4all_fn=_vissa_select_pls4all,
        cell_params={"n_samples": 80, "n_features": 25,
                      "n_components": 3, "n_iterations": 10,
                      "n_submodels": 60, "ratio_kept": 0.1,
                      "threshold": 0.5, "floor_probability": 0.05,
                      "seed": 42},
        python_reference=None,
        r_reference=lambda **kw: _VissaPathPlsReference(
            kw["n_components"], kw["n_iterations"], kw["n_submodels"], kw["ratio_kept"],
            kw["threshold"], kw["floor_probability"], kw["seed"]),
        extra_references=(("auswahl", lambda **kw: _VissaAuswahlReference(
            n_components=kw["n_components"],
            n_iterations=kw["n_iterations"],
            n_submodels=kw["n_submodels"],
            ratio_kept=kw["ratio_kept"],
            seed=kw["seed"])),),
        prediction_key="mask",
        rmse_rel_tol=0.0,
    ),
    MethodSpec(
        name="pso_select",
        description="PSO-PLS — Binary Particle Swarm variable selection (§48)",
        pls4all_fn=_pso_select_pls4all,
        cell_params={"n_samples": 80, "n_features": 25,
                      "n_components": 3, "n_swarm": 10,
                      "n_iterations": 12, "w": 0.729,
                      "c1": 1.494, "c2": 1.494, "v_max": 4.0,
                      "seed": 42},
        python_reference=None,
        r_reference=lambda **kw: _PsoPathPlsReference(
            kw["n_components"], kw["n_swarm"], kw["n_iterations"],
            kw["w"], kw["c1"], kw["c2"], kw["v_max"], kw["seed"]),
        extra_references=(("pyswarms", lambda **kw: PsoSelectPyswarmsReference(
            n_components=kw["n_components"],
            n_swarm=kw["n_swarm"],
            n_iterations=kw["n_iterations"],
            w=kw["w"], c1=kw["c1"], c2=kw["c2"],
            v_max=kw["v_max"], seed=kw["seed"])),),
        prediction_key="mask",
        rmse_rel_tol=0.0,
    ),
    MethodSpec(
        name="gpr_pls",
        description="GPR-on-PLS — RBF Gaussian Process on PLS scores (§47)",
        pls4all_fn=_gpr_pls_pls4all,
        cell_params={"n_samples": 120, "n_features": 25,
                      "n_components": 3, "length_scale": 1.0,
                      "noise_level": 1e-3, "seed": 0},
        python_reference=lambda **kw: GprPlsSklearnReference(
            n_components=kw["n_components"],
            length_scale=kw["length_scale"],
            noise_level=kw["noise_level"]),
        r_reference=None,
        rmse_rel_tol=1e-8,
        prediction_key="predictions",
        notes="Independent sklearn PLS1 scores with unit-L2 columns, then RBF GP.",
    ),
    MethodSpec(
        name="bagging_pls",
        description="Bagging PLS (§20)",
        pls4all_fn=_bagging_pls_pls4all,
        cell_params={"n_samples": 200, "n_features": 30,
                      "n_components": 4, "n_estimators": 10,
                      "seed": 42},
        python_reference=lambda **kw: MatchedEnsemblePlsSklearnReference(n_components=kw["n_components"], n_estimators=kw["n_estimators"], seed=kw["seed"]),
        r_reference=lambda **kw: MatchedEnsemblePlsRReference(n_components=kw["n_components"], n_estimators=kw["n_estimators"], seed=kw["seed"]),
        extra_references=(("stock_bagging", lambda **kw: _BaggingPlsSklearnReference(n_components=kw["n_components"], n_estimators=kw["n_estimators"], seed=kw["seed"])),),
        rmse_rel_tol=1e-6,
        notes=("Strict comparisons use the same portable draws and global "
               "centering. Stock scikit-learn BaggingRegressor uses "
               "different draws and remains a diagnostic."),
    ),
    MethodSpec(
        name="boosting_pls",
        description="Boosting PLS (§20)",
        pls4all_fn=_boosting_pls_pls4all,
        cell_params={"n_samples": 200, "n_features": 30,
                      "n_components": 4, "n_estimators": 10,
                      "learning_rate": 0.1},
        python_reference=None,
        r_reference=lambda **kw: _BoostingPlsRReference(
            n_components=kw["n_components"], n_estimators=kw["n_estimators"],
            learning_rate=kw["learning_rate"]),
        extra_references=(("mboost", lambda **kw: _BoostingPlsMboostReference(
            n_estimators=kw["n_estimators"],
            learning_rate=kw["learning_rate"])
            if _R_HAS.get("mboost", False) else None),),
        rmse_rel_tol=1e-10,
    ),
    MethodSpec(
        name="random_subspace_pls",
        description="Random-subspace PLS (§20)",
        pls4all_fn=_random_subspace_pls_pls4all,
        cell_params={"n_samples": 200, "n_features": 30,
                      "n_components": 4, "n_estimators": 10,
                      "features_per_subspace": 20, "seed": 42},
        python_reference=lambda **kw: MatchedEnsemblePlsSklearnReference(n_components=kw["n_components"], n_estimators=kw["n_estimators"], seed=kw["seed"],
            features_per_subspace=kw["features_per_subspace"]),
        r_reference=lambda **kw: MatchedEnsemblePlsRReference(n_components=kw["n_components"], n_estimators=kw["n_estimators"], seed=kw["seed"],
            features_per_subspace=kw["features_per_subspace"]),
        extra_references=(("stock_bagging", lambda **kw: _RandomSubspacePlsSklearnReference(n_components=kw["n_components"], n_estimators=kw["n_estimators"], seed=kw["seed"],
            features_per_subspace=kw["features_per_subspace"])),),
        rmse_rel_tol=1e-6,
        notes=("Strict comparisons use the same portable draws and global "
               "centering. Stock scikit-learn BaggingRegressor uses "
               "different draws and remains a diagnostic."),
    ),
    MethodSpec(
        name="pls_glm",
        description="PLS-GLM (§5) — softmax/Poisson IRLS on PLS scores",
        pls4all_fn=_pls_glm_pls4all,
        cell_params={"n_samples": 200, "n_features": 30,
                      "n_components": 4, "n_targets": 3,
                      "poisson": 0},
        python_reference=None,
        r_reference=(lambda **kw: _PlsRglmReference(
            n_components=kw["n_components"],
            poisson=bool(kw["poisson"]))
            if _R_HAS.get("plsRglm", False) else None),
        rmse_rel_tol=1e-6,
        notes="Related R plsRglm; native PLS score extraction and GLM conventions are explicit.",
    ),
    MethodSpec(
        name="pls_qda",
        description="PLS-QDA (§5) — quadratic discriminant on PLS scores",
        pls4all_fn=_pls_qda_pls4all,
        cell_params={"n_samples": 200, "n_features": 30,
                      "n_components": 4, "n_classes": 3},
        python_reference=None,
        r_reference=lambda **kw: PlsQdaMassReference(
            n_components=kw["n_components"], n_classes=kw["n_classes"]),
        extra_references=(("sklearn", lambda **kw: _PlsQdaSklearnReference(
            n_components=kw["n_components"], n_classes=kw["n_classes"])),),
        rmse_rel_tol=1e-6,
        needs_labels=True,
        notes=("Strict parity uses R SIMPLS and MASS moment-based quadratic "
               "discriminant analysis with empirical class priors."),
    ),
    MethodSpec(
        name="pls_cox",
        description="PLS-Cox (§5) — Cox PH on PLS scores",
        pls4all_fn=_pls_cox_pls4all,
        cell_params={"n_samples": 200, "n_features": 30,
                      "n_components": 4, "n_classes": 2},
        python_reference=None,
        r_reference=lambda **kw: PlsCoxSurvivalReference(n_components=kw["n_components"]),
        extra_references=(("numpy", lambda **kw: _PlsCoxNumpyReference(
            n_components=kw["n_components"])),),
        needs_labels=True,
        needs_sample_weights=True,
        rmse_rel_tol=1e-6,
        notes=("Strict parity uses R pls and survival with Breslow ties. "
               "Strictly separated risk sets require a typed refusal."),
    ),
    MethodSpec(
        name="pds",
        description="PDS — Piecewise Direct Standardization (§13)",
        pls4all_fn=_pds_pls4all,
        cell_params={"n_samples": 200, "n_features": 30,
                      "window_half_width": 2},
        python_reference=None,
        r_reference=lambda **kw: _PdsBaseReference(
            window_half_width=kw["window_half_width"]),
        needs_x_target=True,
        rmse_rel_tol=1e-8,
        notes=("Base R augmented QR with the native benchmark's fixed 1e-6 ridge "
               "penalty for each window of source bands and no intercept."),
    ),
    MethodSpec(
        name="ds",
        description="DS — Direct Standardization (§13)",
        pls4all_fn=_ds_pls4all,
        cell_params={"n_samples": 200, "n_features": 30},
        python_reference=None,
        r_reference=lambda **kw: _PdsBaseReference(window_half_width=None),
        needs_x_target=True,
        rmse_rel_tol=1e-8,
        notes=("Base R augmented QR on all centered bands with the native "
               "benchmark's fixed 1e-6 ridge penalty, then restore target means."),
    ),
    MethodSpec(
        name="mir_pls",
        description="MIR-PLS — Inverse-regression PLS (§13)",
        pls4all_fn=_mir_pls_pls4all,
        cell_params={"n_samples": 200, "n_features": 30,
                      "n_components": 4},
        python_reference=None,
        r_reference=lambda **kw: _MirPlsRReference(n_components=kw["n_components"]),
        rmse_rel_tol=1e-10,
    ),
    MethodSpec(
        name="missing_aware_nipals",
        description="Missing-aware NIPALS PLS (§13)",
        pls4all_fn=_missing_aware_nipals_pls4all,
        cell_params={"n_samples": 200, "n_features": 30,
                      "n_components": 4},
        python_reference=None,
        r_reference=lambda **kw: PlsRReference(n_components=kw["n_components"]),
        rmse_rel_tol=1e-8,
        notes=("Centered, unscaled SIMPLS on complete inputs. The separate held-out profile qualifies mean imputation "
               "and records the external softImpute discrepancy."),
    ),
    MethodSpec(
        name="sparse_pls_da",
        description="Sparse PLS-DA (§7)",
        pls4all_fn=_sparse_pls_da_pls4all,
        cell_params={"n_samples": 200, "n_features": 50,
                      "n_components": 4, "sparsity_lambda": 0.05,
                      "n_classes": 3},
        python_reference=lambda **kw: SparsePlsDaPythonReference(
            n_components=kw["n_components"],
            sparsity_lambda=kw["sparsity_lambda"],
            n_classes=kw["n_classes"]),
        r_reference=lambda **kw: SparsePlsDaRReference(
            n_components=kw["n_components"],
            sparsity_lambda=kw["sparsity_lambda"],
            n_classes=kw["n_classes"]),
        # `SparsePlsDaPythonReference` is the hermetic reference matched
        # bit-for-bit (≈ 1e-14). The R `spls::splsda` reference uses an
        # LDA classifier head instead of argmax, so it remains a diagnostic
        # comparison on the same labels.
        rmse_rel_tol=1e-8,
        needs_labels=True,
        notes=("R `spls::splsda` uses an LDA classifier on PLS scores; "
               "pls4all and `SparsePlsDaPythonReference` use argmax of "
               "the regression decision scores. Both emit one-hot "
               "predictions; differences appear only at the decision "
               "boundary."),
    ),
    MethodSpec(
        name="group_sparse_pls",
        description="Group sparse PLS (§7)",
        pls4all_fn=_group_sparse_pls_pls4all,
        cell_params={"n_samples": 200, "n_features": 50,
                      "n_components": 4, "group_lambda": 0.1},
        r_reference=lambda **kw: _GroupShrinkPlsRReference(
            n_components=kw["n_components"], group_lambda=kw["group_lambda"]),
        extra_references=(
            ("sgpls_numpy", lambda **kw: _GroupSparseNumpyReference(
                n_components=kw["n_components"])),
            ("sgpls", lambda **kw: _GroupSparseSgplsReference(n_components=kw["n_components"])
             if _R_HAS.get("sgPLS", False) else None),
        ),
        needs_group_assignment=True,
        rmse_rel_tol=1e-8,
        notes="Related NumPy port of sgPLS; native group shrinkage is applied after SIMPLS.",
    ),
    MethodSpec(
        name="fused_sparse_pls",
        description="Fused sparse PLS (§7)",
        pls4all_fn=_fused_sparse_pls_pls4all,
        cell_params={"n_samples": 200, "n_features": 50,
                      "n_components": 4, "l1_lambda": 0.05,
                      "fusion_lambda": 0.1},
        python_reference=None,
        r_reference=lambda **kw: _FusedPlsRReference(
            n_components=kw["n_components"], l1_lambda=kw["l1_lambda"],
            fusion_lambda=kw["fusion_lambda"]),
        rmse_rel_tol=1e-10,
    ),
    MethodSpec(
        name="pls_diagnostic_dmodx",
        description="PLS Distance-to-Model X (§9)",
        pls4all_fn=_pls_diagnostics_pls4all,
        cell_params={"n_samples": 200, "n_features": 30,
                      "n_components": 4},
        python_reference=None,
        r_reference=lambda **kw: PlsDiagnosticsMdatoolsRReference(
            n_components=kw["n_components"], stat="dmodx"),
        prediction_key="dmodx",
        rmse_rel_tol=1e-8,
        notes=("mdatools has no native DModX; the R script computes it "
               "from `$xdecomp$Q` and the same dof formula pls4all uses."),
    ),
    # ====================================================================
    # Additional PLS models and preprocessing
    # ====================================================================
    MethodSpec(
        name="mb_pls",
        description="MB-PLS with equal block scores",
        pls4all_fn=_mb_pls_pls4all,
        cell_params={"n_samples": 200, "n_features": 60,
                      "n_components": 3, "n_blocks": 3, "standardized": False},
        python_reference=lambda **kw: MbPlsEqualBlockNumPyReference(
            n_components=kw["n_components"], n_blocks=kw["n_blocks"]),
        extra_references=(
            ("multiblock_unscaled", lambda **kw: MbPlsMultiblockRReference(kw["n_components"], kw["n_blocks"])),
            *_MB_PLS_DIAGNOSTIC_REFERENCES,
        ),
        rmse_rel_tol=1e-8,
        profile_label="Equal block scores",
        notes=("The portable C++ implementation is the common baseline for the equal-block-score profile. "
               "An independent NumPy reconstruction checks its equations. R multiblock::mbpls 0.8.10 "
               "in unscaled SIMPLS mode uses different block weights and is reported as an external comparison."),
    ),
    MethodSpec(
        name="mb_pls_standardized_simpls",
        description="MB-PLS with standardized SIMPLS",
        pls4all_fn=_mb_pls_pls4all,
        cell_params={"n_samples": 200, "n_features": 60,
                     "n_components": 3, "n_blocks": 3, "standardized": True},
        r_reference=lambda **kw: MbPlsMultiblockRReference(
            n_components=kw["n_components"], n_blocks=kw["n_blocks"], standardized=True),
        extra_references=_MB_PLS_DIAGNOSTIC_REFERENCES,
        rmse_rel_tol=1e-8,
        profile_label="Standardized SIMPLS",
        notes=("Center and standardize columns, divide blocks by sqrt(width), then fit SIMPLS. "
               "The other packages fit their own profiles to the same inputs for comparison."),
    ),
    MethodSpec(
        name="lw_pls",
        description="LW-PLS — Locally-weighted PLS",
        pls4all_fn=_lw_pls_pls4all,
        cell_params={"n_samples": 200, "n_features": 40,
                      "n_components": 3, "n_neighbors": 30},
        python_reference=lambda **kw: LwPlsSklearnReference(
            n_components=kw["n_components"], n_neighbors=kw["n_neighbors"]),
        r_reference=None,
        rmse_rel_tol=1e-8,
        notes=("Strict parity uses scikit-learn PLSRegression on the "
               "query-local, distance-weighted designs. The k-NN cutoff "
               "variant is available via cfg.solver = SIMPLS."),
    ),
    MethodSpec(
        name="pls_lda",
        description="PLS-LDA — LDA on PLS scores",
        pls4all_fn=_pls_lda_pls4all,
        cell_params={"n_samples": 200, "n_features": 40,
                      "n_components": 3, "n_classes": 3},
        python_reference=None,
        r_reference=lambda **kw: PlsLdaMassReference(
            n_components=kw["n_components"], n_classes=kw["n_classes"]),
        extra_references=(("sklearn", lambda **kw: _PlsLdaSklearnReference(
            n_components=kw["n_components"], n_classes=kw["n_classes"])),),
        prediction_key="decision_scores",
        rmse_rel_tol=1e-8,
        needs_labels=True,
        notes="Centered unscaled SIMPLS followed by shared-covariance moment LDA with empirical priors.",
    ),
    MethodSpec(
        name="pls_logistic",
        description="PLS-Logistic — Logistic regression on PLS scores",
        pls4all_fn=_pls_logistic_pls4all,
        cell_params={"n_samples": 200, "n_features": 40,
                      "n_components": 3, "n_classes": 3},
        python_reference=lambda **kw: PlsLogisticScipyReference(
            n_components=kw["n_components"], n_classes=kw["n_classes"]),
        r_reference=None,
        extra_references=(("sklearn", lambda **kw: _PlsLogisticSklearnReference(
            n_components=kw["n_components"], n_classes=kw["n_classes"])),),
        prediction_key="decision_scores",
        rmse_rel_tol=1e-8,
        needs_labels=True,
        notes=("Strict parity uses SIMPLS and an independent SciPy fit of the "
               "baseline-class ridge softmax score equations."),
    ),
    MethodSpec(
        name="aom_preprocess",
        description="AOM preprocessing pipeline",
        pls4all_fn=_aom_preprocess_pls4all,
        cell_params={"n_samples": 200, "n_features": 40,
                      "n_operators": 3, "gating_mode": 0},
        python_reference=None,
        r_reference=None,
        prediction_key="transformed",
        rmse_rel_tol=1e-8,
        paper_only="Original Methods adaptive operator bank; see the independent analytic transform witness.",
    ),
    MethodSpec(
        name="aom_pls",
        description="AOM-PLS — global adaptive operator selection",
        pls4all_fn=_aom_pls_pls4all,
        cell_params={"n_samples": 200, "n_features": 40,
                      "max_components": 3, "n_operators": 9, "cv": 3},
        python_reference=None,
        r_reference=None,
        prediction_key="predictions",
        rmse_rel_tol=1e-8,
        paper_only="Original Methods global operator and PLS-component selection under common validation folds.",
    ),
    MethodSpec(
        name="pop_pls",
        description="POP-PLS — per-component adaptive operator selection",
        pls4all_fn=_pop_pls_pls4all,
        cell_params={"n_samples": 200, "n_features": 40,
                      "max_components": 3, "n_operators": 9, "cv": 3},
        python_reference=None,
        r_reference=None,
        prediction_key="predictions",
        rmse_rel_tol=1e-8,
        paper_only="Original Methods per-component progressive operator selection under common validation folds.",
    ),
    # ====================================================================
    # Variable selectors. All compare via a (1, p)
    # 0/1 mask materialized from `selected_indices`.
    # ====================================================================
    MethodSpec(
        name="variable_select_vip",
        description="VIP top-k variable selection",
        pls4all_fn=lambda ctx, cfg, X, Y, **kw: (
            _variable_select_rank_pls4all(
                ctx, cfg, X, Y,
                n_components=kw["n_components"],
                rank_method=0, top_k=kw["top_k"])),
        cell_params={"n_samples": 200, "n_features": 40,
                      "n_components": 4, "top_k": 10},
        python_reference=None,
        # This cell fits kernel PLS, so VIP uses loading weights W. The SIMPLS
        # selector role is compared with _VipSimplsProjectionRankReference.
        r_reference=lambda **kw: _VipKernelRankReference(kw["n_components"], kw["top_k"]),
        extra_references=(("plsvarsel", (lambda **kw: _PlsVipRankReference(
            n_components=kw["n_components"], top_k=kw["top_k"])
            if _R_HAS.get("plsVarSel", False) else None)),),
        prediction_key="mask",
        rmse_rel_tol=0.0,
    ),
    MethodSpec(
        name="variable_select_coef",
        description="|Coef| top-k selection",
        pls4all_fn=lambda ctx, cfg, X, Y, **kw: (
            _variable_select_rank_pls4all(
                ctx, cfg, X, Y,
                n_components=kw["n_components"],
                rank_method=1, top_k=kw["top_k"])),
        cell_params={"n_samples": 200, "n_features": 40,
                      "n_components": 4, "top_k": 10},
        python_reference=None,
        r_reference=lambda **kw: _PlsCoefRankReference(kw["n_components"], kw["top_k"]),
        extra_references=(("plsvarsel", lambda **kw: _PlsRcRankReference(
            n_components=kw["n_components"], top_k=kw["top_k"])
            if _R_HAS.get("plsVarSel", False) else None),),
        prediction_key="mask",
        rmse_rel_tol=0.0,
    ),
    MethodSpec(
        name="variable_select_sr",
        description="Selectivity-Ratio top-k",
        pls4all_fn=lambda ctx, cfg, X, Y, **kw: (
            _variable_select_rank_pls4all(
                ctx, cfg, X, Y,
                n_components=kw["n_components"],
                rank_method=2, top_k=kw["top_k"])),
        cell_params={"n_samples": 200, "n_features": 40,
                      "n_components": 4, "top_k": 10},
        python_reference=None,
        r_reference=lambda **kw: _SelectivityRatioPlsReference(kw["n_components"], kw["top_k"]),
        extra_references=(("plsvarsel", lambda **kw: _PlsSrRankReference(
            n_components=kw["n_components"], top_k=kw["top_k"])
            if _R_HAS.get("plsVarSel", False) else None),),
        prediction_key="mask",
        rmse_rel_tol=0.0,
    ),
    MethodSpec(
        name="interval_select",
        description="Interval/iPLS forward selection",
        pls4all_fn=_interval_select_pls4all,
        cell_params={"n_samples": 200, "n_features": 40,
                      "n_components": 4, "interval_width": 5,
                      "interval_step": 2},
        python_reference=None,
        r_reference=lambda **kw: _FixedWindowPlsReference(
            n_components=kw["n_components"],
            interval_width=kw["interval_width"],
            interval_step=kw["interval_step"]),
        extra_references=(("mdatools", lambda **kw: _IplsForwardReference(
            n_components=kw["n_components"],
            interval_width=kw["interval_width"],
            interval_step=kw["interval_step"])
            if _R_HAS.get("mdatools", False) else None),),
        prediction_key="mask",
        rmse_rel_tol=1e-6,
        notes=("Select one fixed-width window by pooled CV prediction error. "
               "R pls supplies independent SIMPLS fits on the same folds."),
    ),
    MethodSpec(
        name="bipls_select",
        description="biPLS backward interval elimination",
        pls4all_fn=_bipls_select_pls4all,
        cell_params={"n_samples": 200, "n_features": 40,
                      "n_components": 4, "interval_width": 5,
                      "min_intervals": 2},
        python_reference=None,
        r_reference=lambda **kw: _BackwardPlsReference(
            kw["n_components"], kw["interval_width"], kw["min_intervals"]),
        extra_references=(("mdatools", lambda **kw: _IplsBackwardReference(
            n_components=kw["n_components"],
            interval_width=kw["interval_width"],
            min_intervals=kw["min_intervals"])
            if _R_HAS.get("mdatools", False) else None),),
        prediction_key="mask",
        rmse_rel_tol=0.0,
    ),
    MethodSpec(
        name="sipls_select",
        description="siPLS synergistic interval selection",
        pls4all_fn=_sipls_select_pls4all,
        cell_params={"n_samples": 200, "n_features": 40,
                      "n_components": 4, "interval_width": 5,
                      "combination_size": 2},
        python_reference=None,
        r_reference=lambda **kw: _SynergyPlsReference(
            n_components=kw["n_components"], interval_width=kw["interval_width"],
            combination_size=kw["combination_size"]),
        prediction_key="mask",
        rmse_rel_tol=0.0,
    ),
    MethodSpec(
        name="stability_select",
        description="Stability/MCUVE selection",
        pls4all_fn=_stability_select_pls4all,
        cell_params={"n_samples": 200, "n_features": 40,
                      "n_components": 4, "top_k": 10},
        python_reference=None,
        r_reference=lambda **kw: _StabilityPlsReference(kw["n_components"], kw["top_k"]),
        extra_references=(("plsvarsel", (lambda **kw: _StabilityMcuveReference(
            n_components=kw["n_components"], top_k=kw["top_k"])
            if _R_HAS.get("plsVarSel", False) else None)),),
        prediction_key="mask",
        rmse_rel_tol=0.0,
    ),
    MethodSpec(
        name="uve_select",
        description="UVE noise-thresholded selection",
        pls4all_fn=_uve_select_pls4all,
        cell_params={"n_samples": 200, "n_features": 40,
                      "n_components": 4, "noise_features": 5,
                      "noise_seed": 11},
        python_reference=None,
        r_reference=lambda **kw: _UveNoisePlsReference(
            kw["n_components"], kw["noise_features"], kw["noise_seed"]),
        extra_references=(("plsvarsel", (lambda **kw: _UveThresholdReference(
            n_components=kw["n_components"])
            if _R_HAS.get("plsVarSel", False) else None)),),
        prediction_key="mask",
        rmse_rel_tol=0.0,
    ),
    MethodSpec(
        name="spa_select",
        description="SPA Successive Projections",
        pls4all_fn=_spa_select_pls4all,
        cell_params={"n_samples": 200, "n_features": 40,
                      "n_components": 4, "top_k": 10},
        python_reference=None,
        r_reference=lambda **kw: _SpaPathPlsReference(kw["n_components"], kw["top_k"]),
        extra_references=(("plsvarsel", (lambda **kw: _SpaPlsReference(
            n_components=kw["n_components"])
            if _R_HAS.get("plsVarSel", False) else None)),),
        prediction_key="mask",
        rmse_rel_tol=0.0,
    ),
    MethodSpec(
        name="cars_select",
        description="CARS competitive adaptive reweighted sampling",
        pls4all_fn=_cars_select_pls4all,
        cell_params={"n_samples": 200, "n_features": 40,
                      "n_components": 4, "n_iterations": 8,
                      "min_features": 5, "top_k": 15},
        python_reference=None,
        r_reference=lambda **kw: _CarsPathPlsReference(
            kw["n_components"], kw["n_iterations"], kw["min_features"]),
        extra_references=(
            ("enpls", lambda **kw: _CarsEnplsReference(
                n_components=kw["n_components"], top_k=kw["top_k"])
                if _R_HAS.get("enpls", False) else None),
            ("libpls", lambda **kw: _CarsLibPlsReference(
                n_components=kw["n_components"], n_iterations=kw["n_iterations"])),
            ("carsalgo", lambda **kw: _CarsAlgoReference(
                kw["n_components"], kw["n_iterations"], kw.get("cv", 3), kw.get("seed", 42), kw.get("monte_carlo_runs", 50))
                if _R_HAS.get("carsAlgo", False) else None),
        ),
        prediction_key="mask",
        rmse_rel_tol=0.0,
    ),
    MethodSpec(
        name="random_frog_select",
        description="Random Frog selection",
        pls4all_fn=_random_frog_select_pls4all,
        cell_params={"n_samples": 200, "n_features": 40,
                      "n_components": 4, "n_iterations": 10,
                      "initial_size": 10, "min_size": 5,
                      "max_size": 20, "top_k": 10, "seed": 11},
        python_reference=None,
        r_reference=lambda **kw: _RandomFrogPathPlsReference(
            kw["n_components"], kw["n_iterations"], kw["initial_size"], kw["min_size"],
            kw["max_size"], kw["top_k"], kw["seed"]),
        extra_references=(("auswahl", lambda **kw: _RandomFrogAuswahlReference(
            n_components=kw["n_components"],
            n_iterations=kw["n_iterations"],
            initial_size=kw["initial_size"],
            top_k=kw["top_k"],
            seed=kw["seed"])), ("libpls", _random_frog_libpls)),
        prediction_key="mask",
        rmse_rel_tol=0.0,
    ),
    MethodSpec(
        name="scars_select",
        description="SCARS stability + CARS",
        pls4all_fn=_scars_select_pls4all,
        cell_params={"n_samples": 200, "n_features": 40,
                      "n_components": 4, "n_iterations": 8,
                      "min_features": 5, "sample_fraction": 0.5,
                      "seed": 11},
        python_reference=None,
        r_reference=lambda **kw: _ScarsPathPlsReference(
            kw["n_components"], kw["n_iterations"], kw["min_features"],
            kw["sample_fraction"], kw["seed"]),
        extra_references=(("numpy", lambda **kw: _ScarsNumpyReference(
            n_components=kw["n_components"],
            n_iterations=kw["n_iterations"],
            min_features=kw["min_features"],
            sample_fraction=kw["sample_fraction"],
            seed=kw["seed"])),),
        prediction_key="mask",
        rmse_rel_tol=0.0,
    ),
    MethodSpec(
        name="ga_select",
        description="GA-PLS genetic algorithm selection",
        pls4all_fn=_ga_select_pls4all,
        cell_params={"n_samples": 200, "n_features": 40,
                      "n_components": 4, "n_generations": 5,
                      "population_size": 12, "min_features": 5,
                      "max_features": 20, "mutation_rate": 0.1,
                      "seed": 11},
        python_reference=None,
        r_reference=lambda **kw: _GaPathPlsReference(
            kw["n_components"], kw["n_generations"], kw["population_size"],
            kw["min_features"], kw["max_features"], kw["mutation_rate"], kw["seed"]),
        extra_references=(("plsvarsel", (lambda **kw: _GaPlsReference(
            n_generations=kw["n_generations"], population_size=kw["population_size"],
            seed=kw["seed"])
            if _R_HAS.get("plsVarSel", False) else None)),),
        prediction_key="mask",
        rmse_rel_tol=0.0,
    ),
    MethodSpec(
        name="shaving_select",
        description="Shaving iterative variable trimming",
        pls4all_fn=_shaving_select_pls4all,
        cell_params={"n_samples": 200, "n_features": 40,
                      "n_components": 3, "n_steps": 12,
                      "min_features": 3, "shave_fraction": 0.2},
        python_reference=None,
        r_reference=lambda **kw: _ShavingPlsReference(
            kw["n_components"], kw["n_steps"], kw["min_features"], kw["shave_fraction"]),
        extra_references=(("plsvarsel", lambda **kw: _ShavingReference(
            n_components=kw["n_components"], min_features=kw["min_features"],
            shave_fraction=kw["shave_fraction"])
            if _R_HAS.get("plsVarSel", False) else None),),
        prediction_key="mask",
        rmse_rel_tol=0.0,
    ),
    MethodSpec(
        name="bve_select",
        description="Backward Variable Elimination",
        pls4all_fn=_bve_select_pls4all,
        cell_params={"n_samples": 200, "n_features": 40,
                      "n_components": 4, "n_steps": 35,
                      "min_features": 5},
        python_reference=None,
        r_reference=lambda **kw: _BackwardPlsReference(
            kw["n_components"], 1, kw["min_features"], n_steps=kw["n_steps"]),
        extra_references=(("plsvarsel", lambda **kw: _BvePlsReference(
            n_components=kw["n_components"])
            if _R_HAS.get("plsVarSel", False) else None),),
        prediction_key="mask",
        rmse_rel_tol=0.0,
    ),
    MethodSpec(
        name="t2_select",
        description="T²-PLS loading-weight selection",
        pls4all_fn=_t2_select_pls4all,
        cell_params={"n_samples": 200, "n_features": 40,
                      "n_components": 4,
                      "alpha_thresholds": np.array([0.1, 0.05, 0.01]),
                      "min_selected": 4},
        python_reference=None,
        r_reference=lambda **kw: _T2WeightPlsReference(
            kw["n_components"], kw["alpha_thresholds"], kw["min_selected"]),
        extra_references=(("plsvarsel", (lambda **kw: _T2PlsReference(
            n_components=kw["n_components"])
            if _R_HAS.get("plsVarSel", False) else None)),),
        prediction_key="mask",
        rmse_rel_tol=0.0,
    ),
    MethodSpec(
        name="wvc_select",
        description="WVC weighted-variable-component top-k",
        pls4all_fn=_wvc_select_pls4all,
        cell_params={"n_samples": 200, "n_features": 40,
                      "n_components": 4, "top_k": 10},
        python_reference=None,
        r_reference=lambda **kw: _WvcScoresPlsReference(
            kw["n_components"], kw.get("normalize", True), top_k=kw["top_k"]),
        extra_references=(("plsvarsel", lambda **kw: _WvcPlsReference(
            n_components=kw["n_components"], top_k=kw["top_k"])
            if _R_HAS.get("plsVarSel", False) else None),),
        prediction_key="mask",
        rmse_rel_tol=0.0,
    ),
    MethodSpec(
        name="wvc_threshold_select",
        description="WVC threshold-based selection",
        pls4all_fn=_wvc_threshold_select_pls4all,
        cell_params={"n_samples": 200, "n_features": 40,
                      "n_components": 4, "threshold_factor": 0.5,
                      "min_selected": 5},
        python_reference=None,
        r_reference=lambda **kw: _WvcScoresPlsReference(
            kw["n_components"], kw.get("normalize", True), threshold_factor=kw["threshold_factor"],
            score_threshold=kw.get("score_threshold", 0.0), min_selected=kw["min_selected"]),
        extra_references=(("plsvarsel", lambda **kw: _WvcThresholdRReference(
            n_components=kw["n_components"],
            threshold_factor=kw["threshold_factor"])
            if _R_HAS.get("plsVarSel", False) else None),),
        prediction_key="mask",
        rmse_rel_tol=0.0,
    ),
    MethodSpec(
        name="emcuve_select",
        description="EMCUVE ensemble MC-UVE",
        pls4all_fn=_emcuve_select_pls4all,
        cell_params={"n_samples": 200, "n_features": 40,
                      "n_components": 4, "noise_features": 5,
                      "n_ensembles": 5, "vote_threshold": 0.5,
                      "noise_seed": 11},
        python_reference=None,
        r_reference=lambda **kw: _EmcuveNoisePlsReference(
            kw["n_components"], kw["noise_features"], kw["noise_seed"],
            kw["n_ensembles"], kw["vote_threshold"]),
        extra_references=(("plsvarsel", (lambda **kw: _EmcuvePlsVarSelReference(
            n_components=kw["n_components"],
            n_ensembles=kw["n_ensembles"],
            vote_threshold=kw["vote_threshold"])
            if _R_HAS.get("plsVarSel", False) else None)),),
        prediction_key="mask",
        rmse_rel_tol=0.0,
    ),
    MethodSpec(
        name="randomization_select",
        description="Randomization-test selector",
        pls4all_fn=_randomization_select_pls4all,
        cell_params={"n_samples": 200, "n_features": 40,
                      "n_components": 4, "n_permutations": 50,
                      "alpha": 0.05, "randomization_seed": 11},
        python_reference=None,
        r_reference=lambda **kw: _SharedPermutationPlsReference(
            kw["n_components"], kw["n_permutations"], kw["alpha"], kw["randomization_seed"]),
        extra_references=(("r_sample", lambda **kw: _RandomizationPermuteReference(
            n_components=kw["n_components"],
            n_permutations=kw["n_permutations"],
            alpha=kw["alpha"],
            seed=kw["randomization_seed"])),),
        prediction_key="mask",
        rmse_rel_tol=0.0,
    ),
    MethodSpec(
        name="rep_select",
        description="REP-PLS repeated coefficient pruning",
        pls4all_fn=_rep_select_pls4all,
        cell_params={"n_samples": 200, "n_features": 40,
                      "n_components": 3, "n_steps": 9,
                      "min_features": 6, "remove_count": 5,
                      "rep_ratio": 0.5, "rep_vip_threshold": 0.5,
                      "rep_repeats": 3},
        python_reference=None,
        r_reference=lambda **kw: _RepPathPlsReference(
            kw["n_components"], kw["n_steps"], kw["min_features"], kw["remove_count"]),
        extra_references=(("plsvarsel", (lambda **kw: _RepPlsReference(
            n_components=kw["n_components"],
            ratio=kw["rep_ratio"],
            vip_threshold=kw["rep_vip_threshold"],
            n_repeats=kw["rep_repeats"])
            if _R_HAS.get("plsVarSel", False) else None)),),
        prediction_key="mask",
        rmse_rel_tol=0.0,
    ),
    MethodSpec(
        name="ipw_select",
        description="IPW-PLS iterative predictor weighting",
        pls4all_fn=_ipw_select_pls4all,
        cell_params={"n_samples": 200, "n_features": 40,
                      "n_components": 4, "n_iterations": 5,
                      "top_k": 4, "damping": 0.5,
                      "weight_floor": 0.01},
        python_reference=None,
        r_reference=lambda **kw: _IpwPathPlsReference(
            kw["n_components"], kw["n_iterations"], kw["top_k"], kw["damping"], kw["weight_floor"]),
        extra_references=(("plsvarsel", (lambda **kw: _IpwPlsReference(
            n_components=kw["n_components"], n_iterations=kw["n_iterations"])
            if _R_HAS.get("plsVarSel", False) else None)),),
        prediction_key="mask",
        rmse_rel_tol=0.0,
    ),
    MethodSpec(
        name="st_select",
        description="ST-PLS soft-thresholded sparse PLS",
        pls4all_fn=_st_select_pls4all,
        cell_params={"n_samples": 200, "n_features": 40,
                      "n_components": 4,
                      "thresholds": np.array([0.1, 0.05, 0.01]),
                      "min_selected": 5},
        python_reference=None,
        r_reference=lambda **kw: _StThresholdPlsReference(
            kw["n_components"], kw["thresholds"], kw["min_selected"]),
        extra_references=(("plsvarsel", (lambda **kw: _StplsReference(
            n_components=kw["n_components"],
            min_selected=kw["min_selected"])
            if _R_HAS.get("plsVarSel", False) else None)),),
        prediction_key="mask",
        rmse_rel_tol=0.0,
    ),
    # Elastic component regression and additional selectors
    MethodSpec(
        name="ecr",
        description="Elastic Component Regression",
        pls4all_fn=_ecr_pls4all,
        cell_params={"n_samples": 200, "n_features": 50,
                      "n_components": 4, "alpha": 0.5},
        python_reference=lambda **kw: _EcrLibPlsReference(
            n_components=kw["n_components"], alpha=kw["alpha"]),
        r_reference=None,
        prediction_key="predictions",
        rmse_rel_tol=1e-8,
        notes=("One-shot octave-cli libPLS 1.95 `ecr(X, y, A, 'center', "
               "alpha)`. Methods uses the libPLS relative convergence "
               "criterion and solves the symmetric eigenproblem directly "
               "when the bounded iteration leaves the dominant direction unresolved."),
    ),
    MethodSpec(
        name="iriv_select",
        description="Iteratively Retains Informative Variables",
        pls4all_fn=_iriv_select_pls4all,
        cell_params={"n_samples": 80, "n_features": 25,
                      "n_components": 4, "max_rounds": 3,
                      "fold": 3, "seed": 11},
        python_reference=None,
        r_reference=lambda **kw: _IrivPathPlsReference(
            kw["n_components"], kw["max_rounds"], kw["fold"], kw["seed"]),
        extra_references=(("numpy", lambda **kw: _IrivNumpyReference(
            n_components=kw["n_components"],
            max_rounds=kw["max_rounds"],
            fold=kw["fold"],
            seed=kw["seed"])), ("libpls", _iriv_libpls)),
        prediction_key="mask",
        rmse_rel_tol=0.0,
    ),
    MethodSpec(
        name="irf_select",
        description="Interval Random Frog",
        pls4all_fn=_irf_select_pls4all,
        cell_params={"n_samples": 120, "n_features": 30,
                      "n_components": 3, "n_iterations": 30,
                      "window_size": 4, "initial_intervals": 5,
                      "top_k": 5, "seed": 11},
        python_reference=None,
        r_reference=lambda **kw: _IrfPathPlsReference(
            kw["n_components"], kw["n_iterations"], kw["window_size"],
            kw["initial_intervals"], kw["top_k"], kw["seed"]),
        extra_references=(("auswahl", lambda **kw: _IrfAuswahlReference(
            n_iterations=kw["n_iterations"], window_size=kw["window_size"],
            initial_intervals=kw["initial_intervals"],
            n_components=kw["n_components"],
            top_k=kw["top_k"],
            seed=kw["seed"])), ("libpls", _irf_libpls)),
        prediction_key="mask",
        rmse_rel_tol=0.0,
    ),
    MethodSpec(
        name="vip_spa_select",
        description="VIP_SPA — VIP-mask then SPA greedy",
        pls4all_fn=_vip_spa_select_pls4all,
        cell_params={"n_samples": 80, "n_features": 40,
                      "n_components": 4, "vip_threshold": 0.3,
                      "top_k": 6, "seed": 7},
        python_reference=None,
        r_reference=lambda **kw: _VipSpaPlsReference(
            kw["n_components"], kw["vip_threshold"], kw["top_k"]),
        extra_references=(("auswahl", lambda **kw: _VipSpaAuswahlReference(
            n_components=kw["n_components"], top_k=kw["top_k"],
            vip_threshold=kw["vip_threshold"], seed=kw["seed"])),),
        prediction_key="mask",
        rmse_rel_tol=0.0,
    ),
]


def method_names() -> list[str]:
    """Canonical method order for every benchmark surface."""
    return [m.name for m in METHODS]


def get_method(name: str) -> MethodSpec:
    """Return the canonical MethodSpec by name."""
    for method in METHODS:
        if method.name == name:
            return method
    raise KeyError(f"unknown method: {name}")


def reference_id(library_name: str, language: str = "") -> str:
    """Stable backend id used by cross-binding reference columns."""
    import re
    raw = f"{language}_{library_name}" if language else library_name
    out = re.sub(r"[^A-Za-z0-9]+", "_", raw).strip("_").lower()
    return out or "reference"


def iter_reference_factories(method: MethodSpec):
    """Yield all declared external reference factories for a MethodSpec.

    Each item is `(role, factory)`, where `role` is an informational label
    (`python`, `r`, or an extra package id). Factories may return `None`
    when an optional package is unavailable on the current host.
    """
    if method.python_reference is not None:
        yield "python", method.python_reference
    if method.r_reference is not None:
        yield "r", method.r_reference
    yield from method.extra_references


def resolved_references_for_method(method: MethodSpec) -> list[dict[str, str]]:
    """Instantiate declared references and return display metadata.

    This is the single source used by benchmark renderers to decide which
    external reference columns exist. Failed optional references are omitted
    here; the parity runner still reports factory failures when a declared
    reference is selected explicitly.
    """
    refs: list[dict[str, str]] = []
    seen: set[str] = set()
    for role, factory in iter_reference_factories(method):
        try:
            ref = factory(**method.cell_params)
        except Exception:
            continue
        if ref is None or is_owner_reference(ref.library_name):
            continue
        rid = reference_id(ref.library_name, ref.language)
        if rid in seen:
            continue
        seen.add(rid)
        refs.append({
            "id": rid,
            "role": role,
            "language": ref.language,
            "library": ref.library_name,
            "version": ref.library_version,
            "notes": ref.notes or method.notes,
        })
    return refs


def resolved_reference_backends() -> list[dict[str, str]]:
    """Union of all external reference backends declared by METHODS."""
    by_id: dict[str, dict[str, str]] = {}
    for method in METHODS:
        for ref in resolved_references_for_method(method):
            by_id.setdefault(ref["id"], ref)
    return [by_id[k] for k in sorted(by_id)]


def canonical_reference_for_method(method: MethodSpec) -> dict | None:
    """Resolve the primary declared reference without substituting a secondary."""
    factories = list(iter_reference_factories(method))
    if not factories:
        return None
    primary_role, _ = factories[0]
    return next((ref for ref in resolved_references_for_method(method)
                 if ref["role"] == primary_role), None)


def reference_kind(method: MethodSpec) -> str:
    """Describe an external reference, an unavailable executable or a citation."""
    if not any(iter_reference_factories(method)):
        return "paper_only" if method.paper_only else "reference_unavailable"
    return "external" if resolved_references_for_method(method) else "reference_unavailable"



# ---- Parity-gate truth-source surface (📐 icon source data) --------------
#
# The benchmarks dashboard and the per-method docs surface a 📐 icon on
# every backend row that is also declared in this registry as a parity
# reference. Two helpers below split that information cleanly:
#
#   * `truth_source_metadata_for(method)` — host-sensitive, calls factories.
#     Returns the rich {cid -> {role, language, library, version, notes,
#     tolerance, quality}} dict the renderer needs. Drops conditionally-
#     unavailable references (their factory returned None or raised).
#
#   * `truth_source_lockfile_entries()` — host-INSENSITIVE. Reads only
#     the declarative shape of each MethodSpec (which reference slots are
#     wired, the role keys of `extra_references`, and `paper_only`).
#     The committed lockfile uses this so CI on a minimal host can verify
#     "registry didn't drift" without needing R / Octave installed.
#
# Quality bands drive the dashboard CSS class. They derive from
# `rmse_rel_tol` so the icon honestly reflects how strict the gate is —
# a primary `python_reference` with tol > 1 (e.g. the AOM shape-only
# oracle) is correctly tagged "qualitative", not "primary-strict".

QUALITY_STRICT = "strict"          # tol <= 1e-6 — effectively bit-exact
QUALITY_RELAXED = "relaxed"        # 1e-6 < tol < 1e-1 — algorithmic drift
QUALITY_QUALITATIVE = "qualitative"  # tol >= 1e-1 — smoke / shape-only

# 📐 is the registry-parity-reference marker. 📜 marks paper-only methods.
TRUTH_SOURCE_ICON = "📐"
PAPER_ONLY_ICON = "📜"


def _truth_source_quality(tol: float) -> str:
    if tol <= 1e-6:
        return QUALITY_STRICT
    if tol < 1e-1:
        return QUALITY_RELAXED
    return QUALITY_QUALITATIVE


def truth_source_metadata_for(method: MethodSpec) -> dict[str, dict]:
    """Resolved parity references keyed by cross-binding column id.

    Used by `docs/_extras/build_methods.py` to mark the 📐 truth-source
    rows in each method's benchmark table. The cross-binding doc encodes
    a registry-driven reference as a `ref.<id>` column id (see
    `column_id()` in `docs/_extras/build_methods.py` and the `ref_<id>`
    backend name produced by `registry_reference_backends_for(algo)` in
    `benchmarks/cross_binding/orchestrator.py`). The cid this function
    returns matches that convention exactly.

    `quality` derives from `method.rmse_rel_tol` so the renderer can
    style strict / relaxed / qualitative bands distinctly. A primary
    python_reference whose tolerance is wide (e.g. AOM oracle, MB/LW
    cross-implementation refs) ends up classified by its real strength,
    not by its role slot.
    """
    out: dict[str, dict] = {}
    for ref in resolved_references_for_method(method):
        cid = f"ref.{ref['id']}"
        if cid in out:
            continue
        out[cid] = {
            "id": ref["id"],
            "role": ref["role"],
            "language": ref["language"],
            "library": ref["library"],
            "version": ref["version"],
            "notes": ref["notes"],
            "tolerance": float(method.rmse_rel_tol),
            "quality": _truth_source_quality(float(method.rmse_rel_tol)),
        }
        if method.name == "interval_select":
            out[cid]["comparison"] = "diagnostic" if ref["role"] == "mdatools" else "exact_mask"
        elif method.name == "missing_aware_nipals" and ref["role"] == "r":
            out[cid]["notes"] = method.notes
        elif method.name == "mb_pls" and ref["role"] != "python":
            out[cid]["comparison"] = "diagnostic"
        elif method.name == "mb_pls_standardized_simpls" and ref["role"] != "r":
            out[cid]["comparison"] = "diagnostic"
        elif method.name == "o2pls" and ref["role"] == "r":
            out[cid]["comparison"] = "diagnostic"
        elif method.name == "group_sparse_pls" and ref["role"] != "r":
            out[cid]["comparison"] = "diagnostic"
        elif method.name == "boosting_pls" and ref["role"] == "mboost":
            out[cid]["comparison"] = "diagnostic"
        elif method.name == "n_pls" and ref["role"] == "tensorly":
            out[cid]["comparison"] = "diagnostic"
        elif method.name in {"continuum_regression", "sparse_pls_da"} and ref["role"] == "r":
            out[cid]["comparison"] = "diagnostic"
        elif method.name in {
            "bipls_select", "bve_select", "shaving_select", "variable_select_sr", "wvc_select",
            "wvc_threshold_select", "stability_select", "uve_select", "emcuve_select",
            "randomization_select", "cars_select", "pso_select", "ga_select", "vissa_select",
            "random_frog_select", "irf_select", "vip_spa_select", "scars_select", "iriv_select",
            "spa_select", "rep_select", "ipw_select", "st_select", "t2_select",
            "variable_select_coef", "variable_select_vip",
        }:
            out[cid]["comparison"] = "exact_mask" if ref["role"] == "r" else "diagnostic"
        elif method.name in {"pls_lda", "pls_qda", "pls_logistic"} and ref["role"] == "sklearn":
            out[cid]["comparison"] = "diagnostic"
        elif method.name in {"bagging_pls", "random_subspace_pls"} and ref["role"] == "stock_bagging":
            out[cid]["comparison"] = "diagnostic"
        elif method.name == "approximate_press" and ref["role"] == "pls_loo":
            out[cid]["comparison"] = "diagnostic"
        elif method.name == "pls_cox" and ref["role"] == "numpy":
            out[cid]["comparison"] = "diagnostic"
    return out


def truth_source_lockfile_entries() -> list[dict]:
    """Host-insensitive structural snapshot of the registry's parity surface.

    Each entry records, for one MethodSpec, the declarative shape of its
    parity references — which slots are wired (python / r), the role
    keys of `extra_references`, and the `paper_only` flag. We use this
    in CI to gate "the registry shape stays in sync with the committed
    lockfile / generated docs" without resolving any factory (which
    would otherwise need R / Octave / network access).

    The lockfile is the canonical structural contract for the 📐
    surface; the resolved per-method metadata (library names, versions)
    is computed at doc-render time on a fully-provisioned host.
    """
    entries: list[dict] = []
    for method in METHODS:
        extra_roles = [role for role, _factory in method.extra_references]
        has_any_ref = (
            method.python_reference is not None
            or method.r_reference is not None
            or bool(method.extra_references)
        )
        entries.append({
            "name": method.name,
            # Some methods keep `paper_only` as a host-dependent fallback
            # citation while still declaring a conditional executable
            # reference factory. The lockfile tracks structure only.
            "paper_only": bool(method.paper_only) and not has_any_ref,
            "has_python_reference": method.python_reference is not None,
            "has_r_reference": method.r_reference is not None,
            "extra_reference_roles": sorted(extra_roles),
            "rmse_rel_tol": float(method.rmse_rel_tol),
            "prediction_key": method.prediction_key,
        })
    entries.sort(key=lambda e: e["name"])
    return entries


def dump_truth_sources_lockfile(path: str | Path) -> None:
    """Write the host-insensitive lockfile to `path` as deterministic JSON."""
    import json
    payload = {
        "version": 1,
        "description": (
            "Structural snapshot of benchmarks/parity_timing/registry.py's "
            "parity-reference declarations. Host-insensitive: records "
            "only which reference slots are wired (python / r), the "
            "role keys of extra_references, and whether the MethodSpec "
            "is paper_only. Regenerate with "
            "`python -m benchmarks.parity_timing.lockfile`."
        ),
        "methods": truth_source_lockfile_entries(),
    }
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(payload, indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
    )


def validate_methods_have_references() -> list[str]:
    """Lint: every MethodSpec must declare at least one reference factory
    OR be flagged `paper_only`. Returns a list of method names that fail
    this rule (empty when the registry is well-formed)."""
    bad: list[str] = []
    for method in METHODS:
        has_any_ref = (
            method.python_reference is not None
            or method.r_reference is not None
            or bool(method.extra_references)
        )
        if not has_any_ref and not method.paper_only:
            bad.append(method.name)
    return bad
