# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Independent third-party classifiers of the four-method classifier submatrix.

Each profile runs an installed package in its own language on the dataset of an archived classifier case, through the
same Python SDK graph as the binding and the live reference (three stratified folds, then a refit on the calibration
rows and the held-out classification), and returns the case's declared observation field.

* scikit-learn (PLS-LDA, PLS-logistic, PLS-QDA): a *composition* of public estimators, because scikit-learn has no
  SIMPLS and no PLS classifier. The call chain is ``PLSRegression -> <discriminant head>`` and is written into the recipe.
  The mapping is fixed before any archived measurement from the numerical scope of the Methods profiles:

  - ``scale=False`` and one-hot targets: centered, unscaled SIMPLS latent space.
  - ``PLSRegression`` always runs NIPALS and stops when the *squared* change of the X weights is below ``tol``, so a
    weight accuracy of about 1e-12 needs ``tol = 1e-24``. The default 1e-6 only gives weights accurate to 1e-3.
  - LDA: ``solver="svd"``, empirical priors, no shrinkage = pooled within-class covariance with divisor ``n - K``, the
    moment ``MASS::lda`` discriminant; ``decision_function`` is the log posterior up to a sample constant.
  - QDA: ``reg_param=0``, per-class covariance with divisor ``n_k - 1``; ``predict_proba`` is the posterior.
  - Logistic: the Methods profile penalizes the slopes of the non-baseline classes with 1e-4 on unit-norm SIMPLS
    scores and leaves intercepts free. scikit-learn's multinomial ``LogisticRegression`` has the same unpenalized
    intercepts, so ``C = 1 / 1e-4`` and the scores are scaled to unit norm columns (the ``pls::simpls.fit`` scale; the
    penalty is not scale invariant). Decision scores are expressed relative to class zero, as in Methods.

  What the mapping cannot match is stated in the row: for more than one component NIPALS deflates differently from
  SIMPLS when the response has several columns (PLS2), and scikit-learn's multinomial penalty acts on all K classes
  symmetrically while Methods fixes a baseline class.
* R ``spls`` (sparse PLS-DA): the stock ``spls::splsda(x, y, K, eta, kappa = 0.5, classifier = "lda", scale.x = TRUE)``
  run by Rscript, its own LDA classification of the sparse latent scores. The same R process also evaluates the stock
  ``predict.spls`` of the fit's own sparse PLS model on the dummy responses with a class argmax: the Methods
  classification rule on the stock sparse latent space. That second label vector is recorded in the run receipt as
  attribution evidence of the observed difference. It is never the archived answer.

Equivalence profiles (``equivalent=True``) are the strongest stock-package chains that match the Methods formulation
of each classifier, with every stage labelled by language, package, version and call:

* PLS-LDA and PLS-QDA: stock R ``pls::simpls.fit`` (the SIMPLS latent space of the Methods profile) followed by the same
  scikit-learn heads. The chain crosses languages (R then Python), so the row is a hybrid.
* PLS-logistic: scikit-learn has no baseline-class penalized multinomial. Stock R ``mgcv::gam(family = multinom)``
  fits exactly that objective (class 0 baseline, free intercepts, ridge on the slopes only) on the ``pls::simpls.fit``
  scores: ``scalePenalty = FALSE`` keeps the penalty matrices the identity (otherwise ``mgcv`` rescales them by the data)
  and ``epsilon = 1e-14`` removes the solver tolerance. The score equations of the returned coefficients are recomputed
  in Python as a convergence check.
* Sparse PLS-DA: stock ``spls::spls`` with the standardization of ``splsda`` and the Methods rule (class of the largest
  fitted dummy response) instead of ``splsda``'s own ``MASS::lda`` stage.

A profile without ``equivalent`` is a declared composition whose numerical difference from the Methods formulation is
named in ``differences``. It is shown as an external warning, numeric row kept, only when ``confirmed_by`` siblings of
the same scope reproduce the canonical output (``classification_library_evidence``).
"""

from __future__ import annotations

import copy
import hashlib
import json
import platform
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from benchmarks.parity_timing.registry import (
    R_ENV,
    RSCRIPT,
    SparsePlsDaRReference,
)

SLOPE_PENALTY = 1e-4
# Squared change of the NIPALS X weights: 1e-24 ~ weights converged to 1e-12.
NIPALS_TOLERANCE = 1e-24
NIPALS_MAX_ITER = 100_000
LOGISTIC_TOLERANCE = 1e-12
LOGISTIC_MAX_ITER = 1000
KAPPA = 0.5

LDA = "models.classification.pls_lda"
LOGISTIC = "models.classification.pls_logistic"
QDA = "models.classification.pls_qda"
SPARSE = "models.sparse.sparse_pls_da"

EVIDENCE_PROFILE = "python-sdk-classification-v1"
PLS_CALL = ("sklearn.cross_decomposition.PLSRegression(n_components=k, scale=False, "
            f"max_iter={NIPALS_MAX_ITER}, tol={NIPALS_TOLERANCE:g}).fit(X, one_hot).transform")


@dataclass(frozen=True)
class Stage:
    """One stage of a third-party chain: the language, package and call that computes it."""

    language: str
    package: str
    call: str


@dataclass(frozen=True)
class Profile:
    """One third-party comparator of a classifier method: its identity, call chain and declared differences."""

    method: str
    package: str
    language: str
    slug: str
    call: str
    differences: tuple[str, ...]
    identity: tuple[str, ...]
    stages: tuple[Stage, ...] = ()
    equivalent: bool = False
    confirmed_by: tuple[str, ...] = ()
    cause: str = ""
    label: str = ""
    sklearn_version: str = ""

    @property
    def run_id(self) -> str:
        return f"python-third-party-{self.slug}"

    def case_id(self, scenario: str) -> str:
        """The id of the sealed case that holds this profile's run (declared comparators keep their original id)."""
        return f"{scenario}-third-party-{self.slug}" if self.stages else f"{scenario}-third-party"

    @property
    def archive_label(self) -> str:
        """The link text of the sealed archive; two rows of one package stay distinguishable in a case's link list."""
        return f"{self.label or self.package} SDK archive"

    @property
    def hybrid(self) -> bool:
        return len({stage.language for stage in self.stages}) > 1

    @property
    def kinds(self) -> tuple[str, ...]:
        """The comparisons recorded in the run's receipt."""
        base = ("third_party_vs_pipeline", "third_party_vs_reference")
        return base + ("third_party_vs_cpp_reference",) if self.equivalent else base


NIPALS_DIFFERENCE = (
    "scikit-learn PLSRegression is NIPALS PLS2: for more than one component its deflation of the one-hot "
    "response differs from SIMPLS, so the latent spaces are different spaces"
)
PENALTY_DIFFERENCE = (
    "scikit-learn's multinomial penalty acts on the coefficients of all K classes symmetrically, while Methods "
    "penalizes the K-1 non-baseline classes against a baseline class"
)
STOCK_LDA_DIFFERENCE = (
    "stock splsda classifies the sparse latent scores with MASS::lda, while Methods sparse PLS-DA takes the class "
    "of the largest dummy-response regression score of its sparse SIMPLS fit"
)
LDA_CALL = (
    f"{PLS_CALL} -> sklearn.discriminant_analysis.LinearDiscriminantAnalysis(solver='svd').fit(T, labels)"
    ".decision_function(T_eval)"
)
QDA_CALL = (
    f"{PLS_CALL} -> sklearn.discriminant_analysis.QuadraticDiscriminantAnalysis(reg_param=0.0).fit(T, labels)"
    ".predict_proba(T_eval)"
)
LOGISTIC_CALL = (
    f"{PLS_CALL} -> unit-norm score columns -> sklearn.linear_model.LogisticRegression("
    f"C={1 / SLOPE_PENALTY:g}, solver='newton-cg', tol={LOGISTIC_TOLERANCE:g}, max_iter={LOGISTIC_MAX_ITER})"
    ".fit(T, labels).decision_function(T_eval) - decision_function[:, 0]"
)
SPARSE_CALL = (
    "spls::splsda(x, y, K=n_components, eta=sparsity_lambda, kappa=0.5, classifier='lda', scale.x=TRUE)"
    " -> predict(fit, newx)"
)
SIMPLS_CALL = "pls::simpls.fit(X, one_hot, ncomp=k, center=TRUE)$scores, (X_eval - Xmeans) %*% $projection"
SIMPLS_STAGE = Stage("R", "pls", SIMPLS_CALL)
LDA_HEAD = "sklearn.discriminant_analysis.LinearDiscriminantAnalysis(solver='svd').fit(T, labels).decision_function(T_eval)"
QDA_HEAD = "sklearn.discriminant_analysis.QuadraticDiscriminantAnalysis(reg_param=0.0).fit(T, labels).predict_proba(T_eval)"
MGCV_FORMULAS = "list(y ~ s(t1, bs='re') + ... + s(tk, bs='re'), ~ s(t1, bs='re') + ... + s(tk, bs='re'))"
MGCV_CALL = (
    f"mgcv::gam({MGCV_FORMULAS}, family=multinom(K=n_classes-1), sp=rep({SLOPE_PENALTY:g}, k*(n_classes-1)), "
    "control=gam.control(scalePenalty=FALSE, epsilon=1e-14, maxit=500)); predict(type='link') with a zero baseline column"
)
SPLS_CALL = (
    "spls::spls(x_scaled, one_hot, K=n_components, eta=sparsity_lambda, kappa=0.5, select='simpls', scale.x=FALSE, "
    "scale.y=FALSE) -> predict(fit, newx_scaled) -> class of the largest fitted dummy response; "
    "x_scaled = (x - colMeans) / sqrt(colSums((x - colMeans)^2) / (n - 1)) as in spls::splsda"
)
SCIKIT_IDENTITY = ("scikit-learn", "numpy", "scipy")
HYBRID_IDENTITY = ("R", "pls", "scikit-learn", "numpy", "scipy")
LATENT_CAUSE = (
    "the same scikit-learn head fitted on stock R pls::simpls.fit scores reproduces the canonical output within the "
    "tolerance, so the difference is scikit-learn's NIPALS PLS2 deflation: a different latent space for more than "
    "one component"
)
LOGISTIC_CAUSE = (
    "stock R mgcv::gam(family=multinom) with a baseline class, free intercepts and the slope penalty reproduces the "
    "canonical output on stock R pls::simpls.fit scores, so the scikit-learn composition differs by its class-symmetric "
    "penalty on all K coefficient vectors and, for more than one component, by its NIPALS latent space"
)
SPLSDA_CAUSE = (
    "stock R spls::spls with the Methods class rule reproduces the canonical labels, so the difference is the "
    "MASS::lda classifier stage of spls::splsda"
)

HYBRID_LDA = "r-pls-scikit-learn"
SKLEARN_POPULATION = "r-pls-scikit-learn-population"
MGCV_LOGISTIC = "r-pls-mgcv"
SPLS_ARGMAX = "r-spls-argmax"


def discriminant_profiles(method: str, stock_call: str, head: str, population: str, moment: str) -> tuple[Profile, ...]:
    stages = (SIMPLS_STAGE, Stage("Python", "scikit-learn", head))
    covariance_difference = (f"scikit-learn 1.9.1 divides the scatter by {population} in the SVD solver. "
                             f"The tested MASS moment profile and scikit-learn 1.4.2 divide by {moment}.")
    return (
        Profile(method, "scikit-learn", "Python", "scikit-learn", stock_call, (NIPALS_DIFFERENCE,), SCIKIT_IDENTITY,
                confirmed_by=(HYBRID_LDA,), cause=LATENT_CAUSE, sklearn_version="1.4.2"),
        Profile(method, "scikit-learn", "Python", HYBRID_LDA, f"{SIMPLS_CALL} -> {head}", (), HYBRID_IDENTITY,
                stages, equivalent=True, label="R pls to scikit-learn", sklearn_version="1.4.2"),
        Profile(method, "scikit-learn", "Python", SKLEARN_POPULATION, f"{SIMPLS_CALL} -> {head}",
                (covariance_difference,), HYBRID_IDENTITY, stages, confirmed_by=(HYBRID_LDA,),
                cause=covariance_difference, label="R pls to scikit-learn (population covariance)", sklearn_version="1.9.1"),
    )


PROFILES = {
    LDA: discriminant_profiles(LDA, LDA_CALL, LDA_HEAD, "n", "n - K"),
    QDA: discriminant_profiles(QDA, QDA_CALL, QDA_HEAD, "n_k", "n_k - 1"),
    LOGISTIC: (
        Profile(LOGISTIC, "scikit-learn", "Python", "scikit-learn", LOGISTIC_CALL,
                (NIPALS_DIFFERENCE, PENALTY_DIFFERENCE), SCIKIT_IDENTITY, confirmed_by=(MGCV_LOGISTIC,),
                cause=LOGISTIC_CAUSE),
        Profile(LOGISTIC, "mgcv", "R", MGCV_LOGISTIC, f"{SIMPLS_CALL} -> {MGCV_CALL}", (), ("R", "pls", "mgcv"),
                (SIMPLS_STAGE, Stage("R", "mgcv", MGCV_CALL)), equivalent=True, label="R pls to mgcv"),
    ),
    SPARSE: (
        Profile(SPARSE, "spls", "R", "spls", SPARSE_CALL, (STOCK_LDA_DIFFERENCE,), ("R", "spls", "MASS"),
                confirmed_by=(SPLS_ARGMAX,), cause=SPLSDA_CAUSE),
        Profile(SPARSE, "spls", "R", SPLS_ARGMAX, SPLS_CALL, (), ("R", "spls"),
                (Stage("R", "spls", SPLS_CALL),), equivalent=True, label="spls with the Methods class rule"),
    ),
}
# A run id is shared by methods that use the same package chain, so a run is identified by its method and run id.
PROFILES_BY_RUN = {(method, profile.run_id): profile for method, profiles in PROFILES.items() for profile in profiles}


def declared_tolerance(case: dict) -> float:
    """Use the declared tolerance for per-class fields and compare labels exactly."""
    return max((row["atol"] for row in case["classOutputs"] if "atol" in row), default=0.0)


def cpp_archive(root: Path, method: str, case: dict) -> Path:
    """Locate the staged C++ operand inside its own case directory."""
    folder = root / method / case["id"]
    if operand := case.get("cppReference") or case.get("cppNative"):
        path = root / operand["archive"]
    else:
        path = folder / "native-cpp" / "cpp-sdk-reference.n4a"
    if not path.resolve().is_relative_to(folder.resolve()) or path.suffix != ".n4a":
        raise ValueError(f"{method}/{case['id']}: invalid C++ operand path")
    return path


def declared_profile(method: str) -> Profile:
    """The declared composition of a method (the first profile), the one whose difference is named."""
    return PROFILES[method][0]


def _one_hot(labels: np.ndarray, n_classes: int) -> np.ndarray:
    return np.eye(n_classes, dtype=np.float64)[np.asarray(labels, dtype=np.int64)]


class SklearnPlsHead:
    """``PLSRegression`` latent scores of one-hot classes followed by one scikit-learn discriminant head.

    ``fit(X, Y, y_labels=...)`` and ``predict(X)`` follow the registry reference adapters, so the Python SDK graph
    treats this exactly as it treats the live references. ``predict`` returns the declared per-class field.
    """

    def __init__(self, method: str, n_components: int, n_classes: int) -> None:
        if method not in (LDA, QDA, LOGISTIC):
            raise ValueError(f"{method}: no scikit-learn composition")
        self.method = method
        self._k = int(n_components)
        self._n_classes = int(n_classes)

    def fit(self, X, Y, *, y_labels, **_):
        from sklearn.cross_decomposition import PLSRegression
        from sklearn.discriminant_analysis import (
            LinearDiscriminantAnalysis,
            QuadraticDiscriminantAnalysis,
        )
        from sklearn.linear_model import LogisticRegression

        x = np.asarray(X, dtype=np.float64)
        labels = np.asarray(y_labels, dtype=np.int64).reshape(-1)
        self._pls = PLSRegression(n_components=self._k, scale=False, max_iter=NIPALS_MAX_ITER, tol=NIPALS_TOLERANCE)
        self._pls.fit(x, _one_hot(labels, self._n_classes))
        scores = self._pls.transform(x)
        self._unit = np.ones(scores.shape[1])
        if self.method == LOGISTIC:
            self._unit = np.sqrt(np.sum(scores * scores, axis=0))
            scores = scores / self._unit
            # The default penalty is L2 with an unpenalized intercept.
            self._head = LogisticRegression(C=1.0 / SLOPE_PENALTY, solver="newton-cg", tol=LOGISTIC_TOLERANCE,
                                            max_iter=LOGISTIC_MAX_ITER)
        elif self.method == LDA:
            self._head = LinearDiscriminantAnalysis(solver="svd")
        else:
            self._head = QuadraticDiscriminantAnalysis(reg_param=0.0)
        self._head.fit(scores, labels)
        if list(self._head.classes_) != list(range(self._n_classes)):
            raise ValueError(f"{self.method}: scikit-learn did not see every class code")
        if self.method == LOGISTIC and int(np.max(self._head.n_iter_)) >= LOGISTIC_MAX_ITER:
            raise RuntimeError("scikit-learn LogisticRegression did not converge")

    def predict(self, X):
        scores = self._pls.transform(np.asarray(X, dtype=np.float64)) / self._unit
        if self.method == QDA:
            return np.asarray(self._head.predict_proba(scores), dtype=np.float64)
        decision = np.asarray(self._head.decision_function(scores), dtype=np.float64)
        return decision - decision[:, :1] if self.method == LOGISTIC else decision


def _splsda_script(x_path, labels_path, xp_path, pred_path, receipt_path, k, eta, n_classes) -> str:
    return f"""
suppressPackageStartupMessages(library(spls))
X <- as.matrix(read.csv('{x_path}', header=FALSE))
labels <- as.integer(scan('{labels_path}', quiet=TRUE))
Xn <- as.matrix(read.csv('{xp_path}', header=FALSE))
fit <- splsda(X, labels, K={k}, eta={eta!r}, kappa={KAPPA!r}, classifier='lda', scale.x=TRUE)
pred <- predict(fit, Xn)
n_classes <- {n_classes}
columns <- match(as.character(pred), as.character(seq_len(n_classes) - 1L))
if (anyNA(columns)) stop('splsda produced an unknown class label')
oh <- matrix(0, nrow=length(pred), ncol=n_classes)
oh[cbind(seq_along(pred), columns)] <- 1
write.table(oh, file='{pred_path}', sep=',', row.names=FALSE, col.names=FALSE)
# The same stock fit, queried with the Methods classification rule: class of the largest dummy-response fit.
newx <- scale(Xn, fit$meanx, fit$normx)
dummy <- predict(fit$spls.fit, newx=newx)
argmax <- max.col(dummy, ties.method='first') - 1L
receipt <- list(
  R=paste(R.version$major, R.version$minor, sep='.'),
  spls=packageDescription('spls')$Version, MASS=packageDescription('MASS')$Version,
  call=sprintf('spls::splsda(K=%d, eta=%s, kappa=%s, classifier="lda", scale.x=TRUE)', {k}L, format({eta!r}, digits=15), format({KAPPA!r}, digits=15)),
  active_variables=as.integer(length(fit$A)), lda_labels=as.integer(as.character(pred)),
  spls_argmax_labels=as.integer(argmax))
writeLines(jsonlite::toJSON(receipt, auto_unbox=TRUE, digits=NA), '{receipt_path}')
"""


class StockSplsda(SparsePlsDaRReference):
    """Stock ``spls::splsda`` through Rscript, with the receipt of the process that computed the labels.

    Subclasses the registry adapter (data transfer and one-hot return are unchanged) and only replaces its R script:
    the fitted call is the same stock ``splsda``, and the process additionally writes its package versions, call and
    the labels of the stock LDA rule and of the argmax rule on the stock sparse PLS fit.
    """

    def __init__(self, n_components: int, sparsity_lambda: float, n_classes: int) -> None:
        super().__init__(n_components, sparsity_lambda, n_classes)
        self.receipt: dict | None = None

    def fit(self, X, Y, *, y_labels, **kwargs):
        self._train = np.asarray(X, dtype=np.float64).copy()
        super().fit(X, Y, y_labels=y_labels, **kwargs)

    @property
    def training_rows(self) -> np.ndarray:
        return self._train

    def predict(self, X):
        x_eval = np.asarray(X, dtype=np.float64)
        with tempfile.TemporaryDirectory(prefix="n4m_splsda_") as work:
            tmp = Path(work)
            paths = {name: tmp / name for name in ("X.csv", "X_predict.csv", "predictions.csv", "labels.csv",
                                                   "receipt.json", "script.R")}
            np.savetxt(paths["X.csv"], self._X, delimiter=",")
            np.savetxt(paths["X_predict.csv"], x_eval, delimiter=",")
            np.savetxt(paths["labels.csv"], self._labels, fmt="%d")
            paths["script.R"].write_text(_splsda_script(
                paths["X.csv"], paths["labels.csv"], paths["X_predict.csv"], paths["predictions.csv"],
                paths["receipt.json"], self._k, self._eta, self._n_classes), encoding="utf-8")
            done = subprocess.run([RSCRIPT, "--vanilla", str(paths["script.R"])], capture_output=True, text=True,
                                  env=R_ENV, timeout=900, check=False)
            if done.returncode != 0:
                raise RuntimeError(f"spls::splsda failed (rc={done.returncode}): {done.stderr.strip()[-500:]}")
            predictions = np.loadtxt(paths["predictions.csv"], delimiter=",", ndmin=2)
            self.receipt = json.loads(paths["receipt.json"].read_text(encoding="utf-8"))
            self.receipt["evaluated_rows"] = x_eval.shape[0]
        return predictions


R_PRELUDE = """
rd <- function(name, nr, nc) {
  v <- readBin(file.path('@WORK@', paste0(name, '.bin')), 'double', n = nr * nc, endian = 'little')
  matrix(v, nrow = nr, ncol = nc, byrow = TRUE)
}
wr <- function(m, name) {
  con <- file(file.path('@WORK@', paste0(name, '.bin')), 'wb')
  writeBin(as.double(t(as.matrix(m))), con, endian = 'little')
  close(con)
}
versions <- function(...) {
  packages <- c(...)
  out <- list(R = paste(R.version$major, R.version$minor, sep = '.'))
  for (package in packages) out[[package]] <- packageDescription(package)$Version
  out
}
"""

# Residual limits that guard the convergence of the independent fit. They are not result tolerances: the output
# difference to the canonical result is always measured and judged at the declared tolerance of the field.
# KKT_LIMIT binds the fit whose outputs are archived (the full-calibration refit). The cross-validation fits of the SDK
# graph produce no archived output and mgcv's solver stalls near 1e-9 on near-separable folds (measured on 2/3 subsets of
# both scopes: 7.7e-9 worst), so any fit only has to stay far from a failed solve (KKT_GROSS).
KKT_LIMIT = 1e-11
KKT_GROSS = 1e-6
DESIGN_LIMIT = 1e-12
LINK_LIMIT = 1e-12


def run_r(body: str, arrays: dict[str, np.ndarray], shapes: dict[str, tuple[int, ...]], tokens: dict) -> tuple[dict, dict]:
    """Run an R script on binary64 little-endian inputs, return its binary64 outputs and its JSON receipt."""
    with tempfile.TemporaryDirectory(prefix="n4m_r_third_party_") as work:
        folder = Path(work)
        for name, array in arrays.items():
            np.ascontiguousarray(array, dtype="<f8").tofile(folder / f"{name}.bin")
        script = (R_PRELUDE + body).replace("@WORK@", str(folder))
        for key, value in tokens.items():
            script = script.replace(f"@{key}@", str(value))
        (folder / "script.R").write_text(script, encoding="utf-8")
        done = subprocess.run([RSCRIPT, "--vanilla", str(folder / "script.R")], capture_output=True, text=True,
                              env=R_ENV, timeout=1800, check=False)
        if done.returncode != 0:
            raise RuntimeError(f"R third-party stage failed (rc={done.returncode}): {done.stderr.strip()[-600:]}")
        receipt = json.loads((folder / "receipt.json").read_text(encoding="utf-8"))
        outputs = {name: np.fromfile(folder / f"{name}.bin", dtype="<f8").reshape(shape)
                   for name, shape in shapes.items()}
    return outputs, receipt


# stock pls::simpls.fit of the one-hot response: the SIMPLS latent space of the Methods profiles (centered, unscaled);
# the scores of the held-out rows are the centered rows times the fit's own projection.
SIMPLS_R = """
suppressPackageStartupMessages(library(pls))
X <- rd('X', @N@, @P@); XE <- rd('XE', @NE@, @P@)
y <- as.integer(rd('y', @N@, 1)[, 1])
Y <- diag(@KCLASSES@)[y + 1L, , drop = FALSE]
simpls <- simpls.fit(X, Y, ncomp = @K@, center = TRUE, stripped = FALSE)
T <- unclass(simpls$scores)[, 1:@K@, drop = FALSE]
TE <- sweep(XE, 2, simpls$Xmeans) %*% simpls$projection[, 1:@K@, drop = FALSE]
"""
SIMPLS_RECEIPT = "simpls_call = 'pls::simpls.fit(X, one_hot, ncomp=@K@, center=TRUE, stripped=FALSE)'"

PLS_SCORES_R = SIMPLS_R + """
wr(T, 'T'); wr(TE, 'TE')
receipt <- c(versions('pls'), list(@RECEIPT@))
writeLines(jsonlite::toJSON(receipt, auto_unbox = TRUE, digits = NA), file.path('@WORK@', 'receipt.json'))
"""

# Baseline-class multinomial, free intercepts, ridge on the slopes only: mgcv's general multinomial family with random
# effect smooths of the scores. sp is the Methods penalty (mgcv minimizes -2 loglik + sp b'Sb with S the identity of the
# slopes), scalePenalty = FALSE keeps S the identity, epsilon = 1e-14 removes the default solver tolerance.
MGCV_R = SIMPLS_R + """
suppressPackageStartupMessages(library(mgcv))
terms <- paste0('t', 1:@K@)
df <- data.frame(y = y)
dfe <- data.frame(row.names = seq_len(@NE@))
for (j in 1:@K@) { df[[terms[j]]] <- T[, j]; dfe[[terms[j]]] <- TE[, j] }
smooths <- paste0("s(", terms, ", bs = 're')", collapse = ' + ')
forms <- c(list(as.formula(paste('y ~', smooths))), rep(list(as.formula(paste('~', smooths))), @KCLASSES@ - 2))
fit <- gam(forms, family = multinom(K = @KCLASSES@ - 1), data = df, sp = rep(@PENALTY@, @K@ * (@KCLASSES@ - 1)),
           control = gam.control(scalePenalty = FALSE, epsilon = 1e-14, maxit = @MAXIT@))
Xp <- predict(fit, type = 'lpmatrix')
lpi <- attr(Xp, 'lpi')
beta <- t(sapply(lpi, function(ix) coef(fit)[ix]))
design <- max(sapply(seq_along(lpi), function(c) max(abs(Xp[, lpi[[c]], drop = FALSE] - cbind(1, T)))))
link <- predict(fit, newdata = dfe, type = 'link')
wr(T, 'T'); wr(TE, 'TE'); wr(beta, 'beta'); wr(link, 'link')
receipt <- c(versions('pls', 'mgcv'), list(@RECEIPT@, iterations = as.integer(fit$iter), design_residual = design))
writeLines(jsonlite::toJSON(receipt, auto_unbox = TRUE, digits = NA), file.path('@WORK@', 'receipt.json'))
"""

# stock spls::spls with the preprocessing of spls::splsda (center, scale by the n-1 standard deviation, full indicator
# response), returning its fitted dummy responses of the held-out rows; the class is the largest response.
SPLS_R = """
suppressPackageStartupMessages(library(spls))
X <- rd('X', @N@, @P@); XE <- rd('XE', @NE@, @P@)
y <- as.integer(rd('y', @N@, 1)[, 1])
eta <- rd('eta', 1, 1)[1, 1]
Y <- diag(@KCLASSES@)[y + 1L, , drop = FALSE]
n <- nrow(X)
meanx <- colMeans(X)
Xc <- sweep(X, 2, meanx)
normx <- sqrt(colSums(Xc^2) / (n - 1))
if (any(normx < .Machine$double.eps)) stop('Some of the columns of the predictor matrix have zero variance.')
Xs <- sweep(Xc, 2, normx, '/')
fit <- spls(Xs, Y, eta = eta, K = @K@, kappa = 0.5, select = 'simpls', scale.x = FALSE, scale.y = FALSE, trace = FALSE)
XEs <- sweep(sweep(XE, 2, meanx), 2, normx, '/')
fitted <- predict(fit, newx = XEs)
wr(fitted, 'fitted')
receipt <- c(versions('spls'), list(K = @K@, eta = sprintf('%.17g', eta), active_variables = length(fit$A),
                                     active_set = I(as.integer(fit$A))))
writeLines(jsonlite::toJSON(receipt, auto_unbox = TRUE, digits = NA), file.path('@WORK@', 'receipt.json'))
"""


class _RAdapter:
    """Common state of the adapters that run a stock R stage at query time (data stay in the process, nothing is shared)."""

    method: str

    def __init__(self, method: str, n_components: int, n_classes: int) -> None:
        self.method = method
        self._k = int(n_components)
        self._n_classes = int(n_classes)
        self.training_rows: np.ndarray | None = None
        self.receipt: dict | None = None

    def fit(self, X, Y, *, y_labels, **_):
        self.training_rows = np.asarray(X, dtype=np.float64).copy()
        self._labels = np.asarray(y_labels, dtype=np.int64).reshape(-1)
        if sorted(set(self._labels.tolist())) != list(range(self._n_classes)):
            raise ValueError(f"{self.method}: every class code must be present in a fit")

    def _r_inputs(self, x_eval: np.ndarray) -> tuple[dict, dict]:
        arrays = {"X": self.training_rows, "XE": x_eval, "y": self._labels.astype(np.float64).reshape(-1, 1)}
        tokens = {"N": self.training_rows.shape[0], "P": self.training_rows.shape[1], "NE": x_eval.shape[0],
                  "K": self._k, "KCLASSES": self._n_classes}
        return arrays, tokens

    def _scores(self, x_eval: np.ndarray):
        arrays, tokens = self._r_inputs(x_eval)
        n, ne, k = tokens["N"], tokens["NE"], self._k
        return run_r(PLS_SCORES_R, arrays, {"T": (n, k), "TE": (ne, k)},
                     {**tokens, "RECEIPT": SIMPLS_RECEIPT.replace("@K@", str(k))})


class RPlsSklearnHead(_RAdapter):
    """Stock R ``pls::simpls.fit`` scores followed by a stock scikit-learn discriminant head (a language hybrid)."""

    def __init__(self, method: str, n_components: int, n_classes: int) -> None:
        if method not in (LDA, QDA):
            raise ValueError(f"{method}: no R pls -> scikit-learn head chain")
        super().__init__(method, n_components, n_classes)

    def predict(self, X):
        from sklearn.discriminant_analysis import (
            LinearDiscriminantAnalysis,
            QuadraticDiscriminantAnalysis,
        )

        x_eval = np.asarray(X, dtype=np.float64)
        outputs, receipt = self._scores(x_eval)
        head = (LinearDiscriminantAnalysis(solver="svd") if self.method == LDA
                else QuadraticDiscriminantAnalysis(reg_param=0.0))
        head.fit(outputs["T"], self._labels)
        if list(head.classes_) != list(range(self._n_classes)):
            raise ValueError(f"{self.method}: scikit-learn did not see every class code")
        self.receipt = {**receipt, "evaluated_rows": x_eval.shape[0]}
        scores = outputs["TE"]
        if self.method == QDA:
            return np.asarray(head.predict_proba(scores), dtype=np.float64)
        return np.asarray(head.decision_function(scores), dtype=np.float64)


def _baseline_score_residuals(scores: np.ndarray, labels: np.ndarray, beta: np.ndarray) -> float:
    """Largest component of the gradient of the Methods objective at the returned coefficients.

    The objective is sum(-log p) + penalty / 2 * |slopes|^2 over the non-baseline classes with class 0 as baseline and
    free intercepts, i.e. the score equations ``[1, T]' (p_c - 1[y = c]) + penalty * [0, slopes_c] = 0``.
    """
    design = np.column_stack([np.ones(len(scores)), scores])
    eta = design @ beta.T
    full = np.column_stack([np.zeros(len(scores)), eta])
    full -= full.max(axis=1, keepdims=True)
    probabilities = np.exp(full)
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    residual = 0.0
    for c in range(1, beta.shape[0] + 1):
        gradient = design.T @ (probabilities[:, c] - (labels == c)) + SLOPE_PENALTY * np.concatenate([[0.0], beta[c - 1, 1:]])
        residual = max(residual, float(np.max(np.abs(gradient))))
    return residual


class RPlsMgcvBaseline(_RAdapter):
    """Stock R ``pls::simpls.fit`` scores and a baseline-class penalized multinomial from stock R ``mgcv``."""

    MAXIT = 500

    def __init__(self, method: str, n_components: int, n_classes: int) -> None:
        if method != LOGISTIC:
            raise ValueError(f"{method}: no R pls -> mgcv chain")
        if n_classes < 3:
            raise ValueError("mgcv multinom needs at least three classes")
        super().__init__(method, n_components, n_classes)

    def predict(self, X):
        x_eval = np.asarray(X, dtype=np.float64)
        arrays, tokens = self._r_inputs(x_eval)
        n, ne, k, classes = tokens["N"], tokens["NE"], self._k, self._n_classes
        outputs, receipt = run_r(
            MGCV_R, arrays,
            {"T": (n, k), "TE": (ne, k), "beta": (classes - 1, k + 1), "link": (ne, classes - 1)},
            {**tokens, "PENALTY": repr(SLOPE_PENALTY), "MAXIT": self.MAXIT,
             "RECEIPT": SIMPLS_RECEIPT.replace("@K@", str(k))})
        beta, link = outputs["beta"], outputs["link"]
        kkt = _baseline_score_residuals(outputs["T"], self._labels, beta)
        recomputed = float(np.max(np.abs(np.column_stack([np.ones(ne), outputs["TE"]]) @ beta.T - link)))
        if not (receipt["iterations"] < self.MAXIT and kkt <= KKT_GROSS and receipt["design_residual"] <= DESIGN_LIMIT
                                            and recomputed <= LINK_LIMIT):
            raise RuntimeError(f"mgcv multinomial fit not converged: kkt={kkt:g} design={receipt['design_residual']:g} "
                               f"link={recomputed:g}")
        self.receipt = {**receipt, "kkt_residual": kkt, "link_recompute_residual": recomputed,
                        "evaluated_rows": ne}
        # Decision scores relative to the baseline class 0, as the Methods profile reports them.
        return np.column_stack([np.zeros(ne), link])

    def assert_converged(self) -> None:
        """The fit whose outputs are archived must satisfy the score equations to ``KKT_LIMIT``."""
        residual = (self.receipt or {}).get("kkt_residual")
        if residual is None or not residual <= KKT_LIMIT:
            raise RuntimeError(f"the archived mgcv fit's score equations hold only to {residual}, limit {KKT_LIMIT:g}")


class RSplsArgmax(_RAdapter):
    """Stock R ``spls::spls`` sparse PLS of the indicator response; the class is the largest fitted response."""

    def __init__(self, method: str, n_components: int, n_classes: int, sparsity_lambda: float) -> None:
        if method != SPARSE:
            raise ValueError(f"{method}: no R spls chain")
        if n_classes < 3:
            raise ValueError("spls::splsda codes two classes as one response column; this chain needs three or more")
        super().__init__(method, n_components, n_classes)
        self._eta = float(sparsity_lambda)

    def predict(self, X):
        x_eval = np.asarray(X, dtype=np.float64)
        arrays, tokens = self._r_inputs(x_eval)
        arrays["eta"] = np.array([[self._eta]])
        outputs, receipt = run_r(SPLS_R, arrays, {"fitted": (tokens["NE"], self._n_classes)}, tokens)
        self.receipt = {**receipt, "evaluated_rows": x_eval.shape[0]}
        # The fitted dummy responses are returned; the SDK graph takes the class of the largest one (first on ties).
        return outputs["fitted"]


def build_adapter(profile: Profile, n_classes: int, params: dict):
    """The estimator one profile runs in the SDK graph for one fit."""
    k = params["n_components"]
    if profile.slug == "spls":
        return StockSplsda(k, params["sparsity_lambda"], n_classes)
    if profile.slug == SPLS_ARGMAX:
        return RSplsArgmax(profile.method, k, n_classes, params["sparsity_lambda"])
    if profile.slug == MGCV_LOGISTIC:
        return RPlsMgcvBaseline(profile.method, k, n_classes)
    if profile.slug in (HYBRID_LDA, SKLEARN_POPULATION):
        return RPlsSklearnHead(profile.method, k, n_classes)
    return SklearnPlsHead(profile.method, k, n_classes)


def runs_r(profile: Profile) -> bool:
    """Whether any stage of the profile is computed by an R process (and so leaves an R receipt)."""
    return profile.language == "R" or any(stage.language == "R" for stage in profile.stages)


class Recorder:
    """Factory of the adapters one SDK run builds, keeping the one fitted on the full calibration rows.

    The SDK clones the estimator for every fold and for the refit. ``final`` is the adapter that was fitted on exactly
    the archived calibration rows and queried on the archived held-out rows, i.e. the one whose outputs are archived.
    """

    def __init__(self, profile: Profile, fit_rows: np.ndarray, evaluate_rows: np.ndarray) -> None:
        self.profile = profile
        self.fit_rows = np.asarray(fit_rows, dtype=np.float64)
        self.evaluate_rows = np.asarray(evaluate_rows, dtype=np.float64)
        self.created: list = []

    def __call__(self, n_classes: int, **params):
        adapter = build_adapter(self.profile, n_classes, params)
        self.created.append(adapter)
        return adapter

    def final(self):
        """The adapter of the full-calibration refit and its held-out receipt (R) or None (scikit-learn)."""
        matches = [adapter for adapter in self.created
                   if getattr(adapter, "training_rows", None) is not None
                   and adapter.training_rows.shape == self.fit_rows.shape
                   and np.array_equal(adapter.training_rows, self.fit_rows)
                   and (adapter.receipt or {}).get("evaluated_rows") == len(self.evaluate_rows)]
        if runs_r(self.profile) and not matches:
            raise ValueError(f"no {self.profile.run_id} R fit on the full calibration rows and held-out rows was recorded")
        final = matches[-1] if matches else None
        if hasattr(final, "assert_converged"):
            final.assert_converged()
        return final


def python_identity() -> dict:
    """Versions of the scikit-learn composition's own libraries, read from the running interpreter."""
    import numpy
    import scipy
    import sklearn

    return {"scikit-learn": sklearn.__version__, "numpy": numpy.__version__, "scipy": scipy.__version__,
            "Python": platform.python_version()}


def identity_of(profile: Profile, receipt: dict | None) -> dict:
    """The language, package and library versions of a profile's chain, each read from the process that ran it."""
    python = python_identity()
    found = {}
    for key in profile.identity:
        if key in python:
            found[key] = python[key]
        else:
            found[key] = (receipt or {}).get(key)
    if profile.sklearn_version and found["scikit-learn"] != profile.sklearn_version:
        raise ValueError(f"{profile.run_id} requires scikit-learn {profile.sklearn_version}, found {found['scikit-learn']}")
    return found


SIMPLS_CALL_TEXT = "pls::simpls.fit(X, one_hot, ncomp={k}, center=TRUE, stripped=FALSE)"
OBSERVATION_KEYS = {
    "scikit-learn": {"call"},
    "spls": {"call", "active_variables", "lda_labels", "spls_argmax_labels"},
    HYBRID_LDA: {"call", "simpls_call"},
    SKLEARN_POPULATION: {"call", "simpls_call"},
    MGCV_LOGISTIC: {"call", "simpls_call", "iterations", "design_residual", "kkt_residual", "link_recompute_residual"},
    SPLS_ARGMAX: {"call", "K", "eta", "active_variables", "active_set"},
}


def observation_of(profile: Profile, receipt: dict | None) -> dict:
    """What the chain's own process recorded beside the archived outputs (a subset of its receipt, by profile)."""
    keys = OBSERVATION_KEYS[profile.slug]
    if profile.slug == "spls":
        return {key: receipt[key] for key in keys}
    found = {"call": profile.call}
    found.update({key: (receipt or {})[key] for key in keys - {"call"}})
    return found


def classification_library_recipe(portable_recipe: dict, profile: Profile) -> dict:
    """The portable recipe with only its tested classifier node replaced by the third-party operand."""
    recipe = copy.deepcopy(portable_recipe)
    _, step = recipe["pipeline"]
    if recipe["profile"] != EVIDENCE_PROFILE or step["id"] != "test" or step["operand"] != "binding":
        raise ValueError("unexpected portable classification recipe")
    external = {"package": profile.package, "language": profile.language, "differences": list(profile.differences)}
    if profile.stages:
        external["stages"] = [{"language": stage.language, "package": stage.package, "call": stage.call}
                              for stage in profile.stages]
    recipe["pipeline"][1] = {
        "id": "test", "kind": "classifier", "method": step["method"], "operator": profile.call,
        "params": step["params"], "operand": "third_party", "observation": step["observation"],
        "external": external,
    }
    return recipe


def outputs_sha256(outputs: list[dict]) -> str:
    """Digest of archived output blocks, to prove a direct run produced the same values bit for bit.

    The identities and class labels are hashed as canonical JSON and every per-class field as its binary64
    little-endian bytes, so the digest does not depend on how a reader writes an integral float (``0`` or ``0.0``).
    """
    digest = hashlib.sha256()
    for block in outputs:
        header = {"name": block["name"], "sample_ids": block["sample_ids"], "classes": block["classes"]}
        digest.update(json.dumps(header, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8"))
        if block["name"] == "prediction_labels":
            digest.update(json.dumps(block["values"], separators=(",", ":"), allow_nan=False).encode("utf-8"))
        else:
            digest.update(np.asarray(block["values"], dtype="<f8").tobytes())
    return digest.hexdigest()


PROBABILITIES = "prediction_probabilities"


def inverse_link_probabilities(scores: dict) -> dict:
    """The multinomial inverse link of a block of link scores: softmax over the classes (the baseline column is zero).

    This is the formula the binding applies to its own decision scores (the two agree bit for bit on the archived
    binding outputs) and the response of ``mgcv``'s multinomial family.
    """
    values = np.asarray(scores["values"], dtype=np.float64)
    exponentials = np.exp(values - values.max(axis=1, keepdims=True))
    return {"name": PROBABILITIES, "sample_ids": scores["sample_ids"], "classes": scores["classes"],
            "values": (exponentials / exponentials.sum(axis=1, keepdims=True)).tolist()}


def match_output_fields(blocks: list[dict], wanted: list[str]) -> list[dict]:
    """The blocks of a PLS-logistic chain with the output fields of the archive it is compared with.

    The chain returns the labels and its declared link scores. When the archives of the case also carry class
    probabilities, those are the inverse link of the same scores, so that both sides expose the same fields.
    """
    names = [block["name"] for block in blocks]
    if wanted == names:
        return blocks
    if wanted == [*names, PROBABILITIES] and "decision_scores" in names:
        return [*blocks, inverse_link_probabilities(blocks[names.index("decision_scores")])]
    raise ValueError(f"the chain returns {names}, the compared archive {wanted}")


def direct_blocks(
    profile: Profile, inputs: dict, params: dict, declared: str, *, expected_versions: dict | None = None
) -> list[dict]:
    """Run a profile's chain once on the archived calibration and held-out rows, outside the SDK graph.

    The blocks are built as the SDK graph builds them: labels are the class of the largest output (first on ties) and
    the declared per-class field is the chain's output.
    """
    classes = inputs["classes"]
    labels = np.asarray(inputs["fit"]["y"], dtype=np.int64)
    n_classes = len(classes)
    adapter = build_adapter(profile, n_classes, params)
    adapter.fit(np.asarray(inputs["fit"]["x"], dtype=np.float64), _one_hot(labels, n_classes), y_labels=labels)
    values = np.asarray(adapter.predict(np.asarray(inputs["evaluate"]["x"], dtype=np.float64)), dtype=np.float64)
    if expected_versions is not None:
        versions = identity_of(profile, getattr(adapter, "receipt", None))
        if versions != expected_versions:
            raise ValueError(f"{profile.run_id} used {versions}. The selected reference used {expected_versions}.")
    if hasattr(adapter, "assert_converged"):
        adapter.assert_converged()
    ids = inputs["evaluate"]["sample_ids"]
    blocks = [{"name": "prediction_labels", "sample_ids": ids, "classes": classes,
               "values": [classes[code] for code in np.argmax(values, axis=1)]}]
    if declared != "prediction_labels":
        blocks.append({"name": declared, "sample_ids": ids, "classes": classes, "values": values.tolist()})
    return blocks


def splsda_call(params: dict) -> str:
    """The call string the R process records for the stock splsda of a recipe's parameters."""
    return (f'spls::splsda(K={params["n_components"]}, eta={float(params["sparsity_lambda"])!r}, kappa={KAPPA!r}, '
            'classifier="lda", scale.x=TRUE)')
