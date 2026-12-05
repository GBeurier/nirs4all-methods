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
"""

from __future__ import annotations

import copy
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
class Profile:
    """One third-party comparator of a classifier method: its identity, call chain and declared differences."""

    method: str
    package: str
    language: str
    slug: str
    call: str
    differences: tuple[str, ...]

    @property
    def run_id(self) -> str:
        return f"python-third-party-{self.slug}"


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

PROFILES = {
    LDA: Profile(LDA, "scikit-learn", "Python", "scikit-learn", LDA_CALL, (NIPALS_DIFFERENCE,)),
    QDA: Profile(QDA, "scikit-learn", "Python", "scikit-learn", QDA_CALL, (NIPALS_DIFFERENCE,)),
    LOGISTIC: Profile(LOGISTIC, "scikit-learn", "Python", "scikit-learn", LOGISTIC_CALL,
                      (NIPALS_DIFFERENCE, PENALTY_DIFFERENCE)),
    SPARSE: Profile(SPARSE, "spls", "R", "spls", SPARSE_CALL, (STOCK_LDA_DIFFERENCE,)),
}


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
        if self.profile.method == SPARSE:
            adapter = StockSplsda(params["n_components"], params["sparsity_lambda"], n_classes)
        else:
            adapter = SklearnPlsHead(self.profile.method, params["n_components"], n_classes)
        self.created.append(adapter)
        return adapter

    def final(self):
        """The adapter of the full-calibration refit and its held-out receipt (R) or None (scikit-learn)."""
        matches = [adapter for adapter in self.created
                   if getattr(adapter, "training_rows", None) is not None
                   and adapter.training_rows.shape == self.fit_rows.shape
                   and np.array_equal(adapter.training_rows, self.fit_rows)
                   and (adapter.receipt or {}).get("evaluated_rows") == len(self.evaluate_rows)]
        if self.profile.method == SPARSE and not matches:
            raise ValueError("no stock splsda fit on the full calibration rows and held-out rows was recorded")
        return matches[-1] if matches else None


def python_identity() -> dict:
    """Versions of the scikit-learn composition's own libraries, read from the running interpreter."""
    import numpy
    import scipy
    import sklearn

    return {"scikit-learn": sklearn.__version__, "numpy": numpy.__version__, "scipy": scipy.__version__,
            "Python": platform.python_version()}


def third_party_recipe(portable_recipe: dict, profile: Profile) -> dict:
    """The portable recipe with only its tested classifier node replaced by the third-party operand."""
    recipe = copy.deepcopy(portable_recipe)
    _, step = recipe["pipeline"]
    if recipe["profile"] != EVIDENCE_PROFILE or step["id"] != "test" or step["operand"] != "binding":
        raise ValueError("unexpected portable classification recipe")
    recipe["pipeline"][1] = {
        "id": "test", "kind": "classifier", "method": step["method"], "operator": profile.call,
        "params": step["params"], "operand": "third_party", "observation": step["observation"],
        "external": {"package": profile.package, "language": profile.language,
                     "differences": list(profile.differences)},
    }
    return recipe


def splsda_call(params: dict) -> str:
    """The call string the R process records for the stock splsda of a recipe's parameters."""
    return (f'spls::splsda(K={params["n_components"]}, eta={float(params["sparsity_lambda"])!r}, kappa={KAPPA!r}, '
            'classifier="lda", scale.x=TRUE)')
