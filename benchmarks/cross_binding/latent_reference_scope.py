# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Identify PLS qualification programs that adapt an independent library primitive.

The MIR-PLS, fused sparse PLS and kernel PLS twin scopes differ from their base scope in the reference
(``scripts/sdk_release_matrix.py``, the analysis-scope gate): the base scope's reference is the portable n4m C++
implementation and the matched scope's reference is an R program written in the harness
(``benchmarks/parity_timing/registry.py``). The sealed recipe names that program by its adapter class
(``r_reference.MIRPLS``, ``r_reference.FusedSparsePLS``, ``kernlab_pls_reference.KernelPLS``) and the staged row names the
R function it calls (``pls::simpls.fit``, ``kernelMatrix + plsr``). Neither is the scientific identity of the operation.

What each R program is, read from its source and measured on the archived inputs:

* ``MIRPLS``: ``pls::simpls.fit`` fits X on Y. The regularized right pseudoinverse that turns that map into a predictor of
  Y (ridge 1e-6) is R code of the harness. ``pls::simpls.fit`` alone predicts 5 to 27 % differently.
* ``FusedSparsePLS``: ``pls::simpls.fit`` fits Y on X. The one-group soft threshold and the four neighbour-averaging
  passes are R code of the harness. ``pls::simpls.fit`` alone predicts 17 to 57 % differently.
* ``KernelPLS``: ``kernlab::kernelMatrix`` and ``pls::plsr(method = "simpls")``. The centring of the training and cross
  Gram matrices, the unit RBF diagonal and the single-component rule for an identity Gram matrix are R code of the
  harness. The estimator is SIMPLS with the centred Gram matrix as the design, which is what Methods computes (for one
  response every ``plsr`` algorithm gives the same fit; for several responses the default ``kernelpls`` does not). It is not the Rosipal and
  Trejo (2001) algorithm, which the independent R implementation ``bigPLSR::pls_fit(algorithm = "rkhs")`` computes and
  which predicts 14 to 40 % differently on every scope whose Gram matrix is not saturated
  (``benchmarks/cross_binding/kernel_pls_controls.py`` reproduces both estimators).

Group-sparse PLS calls ``pls::simpls.fit`` and applies block soft thresholding to its regression coefficients in the
qualification program. The stock ``sgPLS::gPLS`` estimator instead selects groups in each component loading.

These R comparisons use *adapted primitives*. The canonical reference stays the portable n4m C++ implementation in
both execution modes. A third-party implementation
replaces it only when it is a whole implementation of the same estimator with the same settings and a controlled random
stream and both modes qualify it. ``CANDIDATES`` records every implementation considered and why none qualifies.

The row of an adapted primitive keeps its measurement. It states what it is (``implementationScope``, ``adaptedPolicy`` and the
note) and says that it cannot replace the canonical reference (``canonicalEligible: false``, read by
``docs/_extras/comparison_reference.py``). It carries no ``externalWarning``: that flag publishes a measured divergence from
the canonical reference, and these rows measure none (the standalone C++ operation agrees with each R program to 3e-15), so
a passing comparison stays a passing, uncoloured row with its observed delta. Whether an implementation may be the canonical
reference (a whole implementation of the same estimator) and what a comparison measured are two different facts, and neither
decides the other. A genuinely different estimator, as ``bigPLSR`` is for kernel PLS, is documented as a separate scoped
observation on the method page; no standalone result is promoted to a row of the SDK table. A numeric tolerance, an output or
a recipe is never changed here.

A row is marked when its sealed recipe names the declared adapter of the method. For kernel PLS, a sealed run with all
three R runtime versions names kernlab as the table's library and records the companion pls call and version. Older
archives keep the identity they recorded. Measurements and tolerances stay as recorded.
"""

import re
from dataclasses import dataclass

from benchmarks.cross_binding.selector_library_evidence import (
    ADAPTED_PRIMITIVE,
    WHOLE_METHOD,
)

CANONICAL = "the portable n4m C++ implementation"
GROUP_SPARSE = "models.sparse.group_sparse_pls"


@dataclass(frozen=True)
class Candidate:
    """An implementation considered as the canonical reference of a method."""

    package: str
    version: str
    callable: str
    language: str
    scope: str
    same_estimator: bool
    verdict: str

    @property
    def eligible(self):
        """A whole implementation of the same estimator. Settings and random stream are checked on the scenarios."""
        return self.scope == WHOLE_METHOD and self.same_estimator


@dataclass(frozen=True)
class LatentScope:
    method: str
    adapter: str
    statement: str


CANDIDATES = {
    GROUP_SPARSE: (
        Candidate("pls", "2.8.5", "pls::simpls.fit", "R", ADAPTED_PRIMITIVE, True,
                  "It supplies the SIMPLS fit. Block soft thresholding of the final coefficients is harness code."),
        Candidate("sgPLS", "1.8.1", "sgPLS::gPLS", "R", WHOLE_METHOD, False,
                  "It selects groups in each component loading before computing regression coefficients."),
    ),
    "models.multiblock.mir_pls": (
        Candidate("pls", "2.8.5", "pls::simpls.fit", "R", ADAPTED_PRIMITIVE, False,
                  "It fits only the reverse SIMPLS map; the regularized inversion is harness code."),
    ),
    "models.sparse.fused_sparse_pls": (
        Candidate("pls", "2.8.5", "pls::simpls.fit", "R", ADAPTED_PRIMITIVE, False,
                  "It fits only the SIMPLS coefficients; the soft threshold and the smoothing passes are harness code."),
        Candidate("penalized", "0.9-53", "penalized::penalized", "R", WHOLE_METHOD, False,
                  "A fused-lasso penalized regression minimizes an L1 plus total-variation objective on the "
                  "predictors; the Methods operation is four fixed neighbour-averaging passes after a PLS fit."),
    ),
    "models.pls.kernel": (
        Candidate("kernlab and pls", "0.9.33 / 2.8.5", "kernelMatrix + plsr", "R", ADAPTED_PRIMITIVE, True,
                  "Two primitives; the Gram centring and the saturation rule are harness code."),
        Candidate("bigPLSR", "0.7.2", "bigPLSR::pls_fit(algorithm = \"rkhs\")", "R", WHOLE_METHOD, False,
                  "A whole implementation of Rosipal and Trejo (2001). Methods computes ordinary PLS on the centred "
                  "Gram design, a different estimator that agrees on the saturated Gram case."),
    ),
}

SCOPES = {
    GROUP_SPARSE: LatentScope(
        GROUP_SPARSE, "r_reference.GroupSparsePLS",
        "Since Methods 1.7.0 the role is the gPLS of Liquet et al. (2016) and this policy calls sgPLS::gPLS with "
        "predict.gPLS (keepX from keep_groups). Earlier scopes measured pls::simpls.fit followed by block soft "
        "thresholding of its coefficients, which remains the ABI 1.0 group_sparse_pls_fit."),
    "models.multiblock.mir_pls": LatentScope(
        "models.multiblock.mir_pls", "r_reference.MIRPLS",
        "pls::simpls.fit is the fit primitive inside the Methods qualification policy r_reference.MIRPLS: it fits X on Y, "
        "and the regularized right pseudoinverse (relative ridge 1e-6) that turns that map into a predictor of Y is R code of the "
        "harness. This row is an adapted primitive, not a raw R implementation of MIR-PLS, and no independent "
        "implementation of the operation is installed in the qualification runtimes."),
    "models.sparse.fused_sparse_pls": LatentScope(
        "models.sparse.fused_sparse_pls", "r_reference.FusedSparsePLS",
        "pls::simpls.fit is the fit primitive inside the Methods qualification policy r_reference.FusedSparsePLS: the "
        "one-group coefficient soft threshold and the four fixed neighbour-averaging passes are R code of the harness. "
        "This row is an adapted primitive, not a raw R implementation of fused sparse PLS and not a fused-lasso solver, "
        "and no independent implementation of the operation is installed in the qualification runtimes."),
    "models.pls.kernel": LatentScope(
        "models.pls.kernel", "kernlab_pls_reference.KernelPLS",
        "kernlab::kernelMatrix and pls::plsr are the primitives inside the Methods qualification policy "
        "kernlab_pls_reference.KernelPLS: the centring of the training and cross Gram matrices and the single-component "
        "rule for an identity Gram matrix are R code of the harness. The policy fits SIMPLS (plsr method = \"simpls\") "
        "with the centred Gram matrix as the design, the estimator Methods computes. It is not the Rosipal and Trejo (2001) algorithm, which "
        "the independent R implementation bigPLSR::pls_fit(algorithm = \"rkhs\") computes; the kernel PLS method page "
        "records that difference as a separate observation."),
}


def candidates(method):
    return CANDIDATES.get(method, ())


def qualified_candidates(method):
    """The implementations that could replace the canonical C++ reference. None does today."""
    return tuple(candidate for candidate in candidates(method) if candidate.eligible)


def adapter_node(method, recipe):
    """The learner node of a Python-hosted recipe when it is the declared R program of the method, else None."""
    scope = SCOPES.get(method)
    if scope is None or recipe.get("language") != "Python":
        return None
    nodes = [node for node in recipe.get("pipeline", ()) if node.get("id") == "learner"]
    node = nodes[0] if len(nodes) == 1 else None
    return node if node is not None and node.get("operator") == scope.adapter else None


def expose_latent_reference(row, method, recipe=None, runtime=None):
    """Mark the R program behind a latent reference row as an adapted primitive that cannot be the canonical reference.

    The row stays a measured comparison: its check, delta and version are untouched and it gets no external warning.
    """
    if recipe is None:
        direct_adapter = (method == GROUP_SPARSE and row.get("name") == "pls" and row.get("language") == "R"
                          and (row.get("symbol") or "").startswith("pls::simpls.fit"))
    else:
        direct_adapter = adapter_node(method, recipe) is not None
    if not direct_adapter:
        return row
    scope = SCOPES[method]
    row.update(implementationScope=ADAPTED_PRIMITIVE, adaptedPolicy=scope.adapter, canonicalEligible=False)
    versions = (runtime or {}).get("r_kernel_reference")
    if method == "models.pls.kernel" and isinstance(versions, dict) and all(
        isinstance(versions.get(package), str) and re.fullmatch(r"\d+(?:[.-]\d+)+", versions[package])
        for package in ("r", "kernlab", "pls")
    ):
        row.update(name="kernlab", symbol="kernlab::kernelMatrix + pls::plsr", version=versions["kernlab"])
        details = f"R {versions['r']}, kernlab {versions['kernlab']} and pls {versions['pls']}."
        if details not in (row.get("note") or ""):
            row["note"] = " ".join(filter(None, (row.get("note"), details)))
    statement = (f"{scope.statement} The canonical reference is {CANONICAL} in both execution modes; this row is a measured "
                 f"comparison with an adapted program and cannot replace it.")
    if statement not in (row.get("note") or ""):
        row["note"] = ". ".join(filter(None, (row.get("note"), statement)))
    return row
