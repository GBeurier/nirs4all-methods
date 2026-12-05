# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Say what the R reference of MIR-PLS, fused sparse PLS and kernel PLS is, and which implementation is canonical.

These three operations are the only matched twin scopes that differ from their base scope in the reference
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
* ``KernelPLS``: ``kernlab::kernelMatrix`` and ``pls::plsr``. The centring of the training and cross Gram matrices, the
  unit RBF diagonal and the single-component rule for an identity Gram matrix are R code of the harness. The estimator is
  ordinary PLS with the centred Gram matrix as the design, which is what Methods computes. It is not the Rosipal and
  Trejo (2001) algorithm, which the independent R implementation ``bigPLSR::pls_fit(algorithm = "rkhs")`` computes and
  which predicts 14 to 40 % differently on every scope whose Gram matrix is not saturated
  (``benchmarks/cross_binding/kernel_pls_controls.py`` reproduces both estimators).

So each of the three R rows is an *adapted primitive*, never a raw R implementation of the operation. The canonical
reference of all three stays the portable n4m C++ implementation in both execution modes. A third-party implementation
replaces it only when it is a whole implementation of the same estimator with the same settings and a controlled random
stream and both modes qualify it. ``CANDIDATES`` records every implementation considered and why none qualifies. The row of
an adapted primitive keeps its measurement and gains an external warning; a numeric tolerance, an output or a recipe is
never changed here.

The identity is published only when the archive proves it: the recipe is the declared adapter of the method, the run is the
legacy engine entered through ``nirs4all.run`` from a clean SDK checkout, and the receipt records R and every package the
program calls as version strings. A row that names the adapter without that proof is refused.
"""

from dataclasses import dataclass

from benchmarks.cross_binding.selector_library_evidence import (
    ADAPTED_PRIMITIVE,
    WHOLE_METHOD,
)

ROUTE = {"engine": "legacy", "entrypoint": "nirs4all.run", "sdk": "nirs4all"}
ROUTE_CODE = "nirs4all.explicit_legacy_engine"
CANONICAL = "the portable n4m C++ implementation"


class LatentReferenceError(ValueError):
    """A row claims the R program of a latent model without the archive that proves it."""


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
    runtime_key: str
    packages: tuple
    statement: str


CANDIDATES = {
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
                  "Gram design, a different estimator that agrees only for a saturated Gram matrix."),
    ),
}

SCOPES = {
    "models.multiblock.mir_pls": LatentScope(
        "models.multiblock.mir_pls", "r_reference.MIRPLS", "r_latent_reference", ("pls",),
        "pls::simpls.fit is the fit primitive inside the Methods qualification policy r_reference.MIRPLS: it fits X on Y, "
        "and the regularized right pseudoinverse (ridge 1e-6) that turns that map into a predictor of Y is R code of the "
        "harness. This row is an adapted primitive, not a raw R implementation of MIR-PLS, and no independent "
        "implementation of the operation is installed in the qualification runtimes."),
    "models.sparse.fused_sparse_pls": LatentScope(
        "models.sparse.fused_sparse_pls", "r_reference.FusedSparsePLS", "r_latent_reference", ("pls",),
        "pls::simpls.fit is the fit primitive inside the Methods qualification policy r_reference.FusedSparsePLS: the "
        "one-group coefficient soft threshold and the four fixed neighbour-averaging passes are R code of the harness. "
        "This row is an adapted primitive, not a raw R implementation of fused sparse PLS and not a fused-lasso solver, "
        "and no independent implementation of the operation is installed in the qualification runtimes."),
    "models.pls.kernel": LatentScope(
        "models.pls.kernel", "kernlab_pls_reference.KernelPLS", "r_kernel_reference", ("kernlab", "pls"),
        "kernlab::kernelMatrix and pls::plsr are the primitives inside the Methods qualification policy "
        "kernlab_pls_reference.KernelPLS: the centring of the training and cross Gram matrices and the single-component "
        "rule for an identity Gram matrix are R code of the harness. The policy fits ordinary PLS with the centred Gram "
        "matrix as the design, the estimator Methods computes. It is not the Rosipal and Trejo (2001) algorithm, which "
        "the independent R implementation bigPLSR::pls_fit(algorithm = \"rkhs\") computes and which predicts "
        "differently when the Gram matrix is not saturated."),
}


def candidates(method):
    return CANDIDATES.get(method, ())


def qualified_candidates(method):
    """The implementations that could replace the canonical C++ reference. None does today."""
    return tuple(candidate for candidate in candidates(method) if candidate.eligible)


def _adapter_node(recipe, scope):
    nodes = [node for node in recipe.get("pipeline", ()) if node.get("id") == "learner"]
    node = nodes[0] if len(nodes) == 1 else None
    return node if node is not None and node.get("operator") == scope.adapter else None


def refusal(method, recipe, runtime):
    """Why the R program of this archive is not proven, or None when it is."""
    scope = SCOPES.get(method)
    if scope is None:
        return f"{method} has no declared R latent reference"
    if recipe.get("language") != "Python" or _adapter_node(recipe, scope) is None:
        return f"the recipe is not the Python-hosted {scope.adapter} learner"
    if any(runtime.get(key) != value for key, value in ROUTE.items()) or (
        (runtime.get("engine_receipt") or {}).get("code") != ROUTE_CODE
    ):
        return "the run is not the legacy engine entered through nirs4all.run on the explicit legacy route"
    if runtime.get("sdk_source_dirty") is not False:
        return "the SDK checkout is not recorded as clean"
    versions = runtime.get(scope.runtime_key)
    expected = {"r", *scope.packages}
    if not isinstance(versions, dict) or not expected <= set(versions) or any(
        not isinstance(versions[name], str) or not versions[name] for name in expected
    ):
        return f"the receipt {scope.runtime_key} does not record R and {', '.join(scope.packages)} as version strings"
    return None


def expose_latent_reference(row, method, recipe, runtime):
    """Mark the R program behind a latent reference row as an adapted primitive. Refuse a row the archive does not prove."""
    scope = SCOPES.get(method)
    if scope is None or recipe.get("language") != "Python" or _adapter_node(recipe, scope) is None:
        return row
    why = refusal(method, recipe, runtime)
    if why is not None:
        raise LatentReferenceError(f"{method}: reference row {(row.get('name'), row.get('version'))} claims {scope.adapter} but {why}")
    row.update(implementationScope=ADAPTED_PRIMITIVE, adaptedPolicy=scope.adapter, externalWarning=True)
    statement = f"{scope.statement} The canonical reference is {CANONICAL} in both execution modes."
    if statement not in (row.get("note") or ""):
        row["note"] = ". ".join(filter(None, (row.get("note"), statement)))
    return row
