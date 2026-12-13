# `mixed_effects` — n4m.component_analysis.mixed_effects

_Namespace_: **`n4m.component_analysis`** · _Fully-qualified_: `n4m.component_analysis.mixed_effects` · _Catalog id_: `model_selection.mixed_effects`

## API surface

**C ABI (ABI 2):** [`n4m_mixed_effects_options_init_v1`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/mixed_effects.h#L63) · [`n4m_mixed_effects_backend_available_v1`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/mixed_effects.h#L64) · [`n4m_mixed_effects_fit_v1`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/mixed_effects.h#L96). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):** `from n4m.component_analysis import mixed_effects`

**Signature:** [`mixed_effects(X: ArrayLike, y: ArrayLike, groups: ArrayLike, **options: Any)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/component_analysis.py#L115)

**R (source-verified):** [`mixed_effects(x, y, groups, reml = NULL, max_evaluations = NULL, tolerance = NULL, rank_tolerance = NULL, boundary_tolerance = NULL)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/mixed_effects.R).

The source signature has additional required inputs, so no example call is fabricated.

**MATLAB / Octave (source-verified):** [`mixed_effects(x, y, groups, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/mixed_effects.m).

The source signature has additional required inputs, so no example call is fabricated.

### Parameters

| Name | Type | Default |
|---|---|---|
| `X` | `ArrayLike` | `required` |
| `y` | `ArrayLike` | `required` |
| `groups` | `ArrayLike` | `required` |
| `options` | `Any` | `required` |

## Explanations

### Bibliographic source

Bates, D., Maechler, M., Bolker, B., Walker, S. (2015). Fitting Linear Mixed-Effects Models
Using lme4. Journal of Statistical Software 67(1), 1-48.
[DOI](https://doi.org/10.18637/jss.v067.i01).

### Mathematical principle

Fit y=X beta+sum_j Z_j b_j+epsilon with independent zero-mean Gaussian random intercepts b_j and IID residual. ML/REML profile the fixed effects and residual scale (the objective is the ML deviance or the REML criterion, and the reported log likelihood is minus half of it) while the pinned native TrustBQ optimizer searches nonnegative relative covariance parameters under an explicit evaluation bound. A COBYLA refinement uses the remaining evaluations and applies `tolerance` to relative changes in the objective and parameters. Beta and conditional plug-in covariance preserve the caller's complete X order; variance components preserve group order, residual first. SVD checks fixed rank. A covariance trace Gram in the residual space orthogonal to X rejects structurally confounded variance directions without allocating an n-by-n covariance matrix.

For fixed design $X$ and group indicator designs $Z_g$, model $y=X\beta+\sum_g Z_g u_g+e$. The independent random intercepts $u_g$ and independent residual $e$ have fitted Gaussian variance components.

### Appropriate uses

Estimate fixed effects while allowing grouped spectral observations to share a random intercept.

Use for pooled comparisons when experiments supply a defensible fixed-effect design and grouping of repeated validation blocks. Weakly identified variance components can make the fitted effects sensitive to the design.

### Limits and validation

The four crossed and nested primary cases stayed within their optimizer warning, with maximum
absolute difference 4.006965e-7. The one-intercept ML and REML lme4 secondary was equivalent
at the optimum under a 2.38e-7 absolute warning, gated by score norms at most 8.3e-7 and
likelihood difference at most 3e-14. Tightened statsmodels BFGS reached the same optimum
within the warning on all four crossed and nested designs. Its largest absolute errors were
3.04e-7 for variance, 5.47e-8 for reconstructed plug-in GLS covariance and 6.51e-8 for its
standard errors, with likelihood difference at most 9.09e-12. The archived L-BFGS configuration stops further
from the optimum. See the <a href="../divergence-register.html#model_selection.mixed_effects">mixed-effects optimizer divergences</a> and [optimizer
comparison](../parity/mixed_effects_optimizer.md).

### Implementation

Use the optional native mixed-effects backend with an explicit fixed design and one integer
ID column per random-intercept term. [Native
implementation](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/mixed_effects.h).

The [C options structure](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/mixed_effects.h#L33-L41)
exposes five fit controls.

- `reml` chooses REML (1, the default) or ML (0).
- `max_evaluations` limits optimizer evaluations (1–100000, default 1000).
- `tolerance` sets the relative objective tolerance (default `1e-8`).
- `rank_tolerance` sets the relative singular-value cutoff for the fixed design (default `1e-10`).
- `boundary_tolerance` sets the random-to-residual variance ratio cutoff (default `1e-8`).

The primary is R `lme4::lmer` 2.0.1 in R 4.3.3, using BOBYQA. In n4m, supply the same fixed
design and crossed or nested random-intercept group columns and match ML or REML. The primary
comparison uses n4m `tolerance=1e-10` and `max_evaluations=3000` with R `maxfun=1e6`. The
reference computes conditional plug-in fixed-effect covariance by independent generalized
least squares.

For the one-intercept lme4 secondary, use the same fixed design and one group column, match
ML or REML, and use n4m `tolerance=1e-15` and `max_evaluations=100000`. The lme4 BOBYQA
settings are `rhobeg=0.2`, `rhoend=1e-12` and `maxfun=1e7`. For secondary statsmodels 0.15.0
`MixedLM` with `VCSpec`, match the primary n4m settings and use BFGS with `gtol=2e-9` and
`maxiter=3000` in statsmodels. The reference reconstructs plug-in GLS covariance
$(X^\top V^{-1}X)^{-1}$ from the fitted residual and random-intercept variances.
Native fits require a library built with the optional mixeff-rs backend.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/backends/mixeff/src/lib.rs; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/backends/mixeff/Cargo.lock; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/mixed_effects.h; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_mixed_effects.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/tests/test_mixed_effects.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/parity/fixtures/mixed_effects_reference_v1.json; https://github.com/GBeurier/nirs4all-methods/blob/main/parity/generate_mixed_effects_reference.py; https://github.com/GBeurier/nirs4all-methods/blob/main/docs/MIXED_EFFECTS.md

## Catalog note

Fit Gaussian random-intercept models with an explicit fixed design and crossed or nested group
intercepts by ML or REML using the optional mixeff-rs backend. The primary is lme4 2.0.1 with
BOBYQA and independent conditional GLS covariance. One-intercept lme4 and crossed or nested
statsmodels 0.15.0 with tightened BFGS are equivalent at the optimum under the registered
warning bounds and score and likelihood checks. The statsmodels comparison reconstructs
plug-in GLS covariance using the fitted variance components. The direct C API exposes
reml, max_evaluations, tolerance, rank_tolerance and boundary_tolerance.


_See also_: [methods index](index.md).