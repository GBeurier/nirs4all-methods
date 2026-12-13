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

The four direct package comparisons meet the common budget for fixed effects and
log likelihood. Variances, covariance and standard errors exceed it in every case.
Their maximum absolute differences are 4.01e-7, 6.66e-8 and 9.38e-8. The direct
one-intercept measurements are documented separately in the discrepancy register.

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

The primary calls R lme4 2.0.1 with the BOBYQA optimizer in R 4.3.3. Supply the same
fixed design, the same crossed or nested group columns, and match ML or REML. The
comparison uses n4m `tolerance=1e-10` and `max_evaluations=3000` with R `maxfun=1e6`.
The adapter reads the covariance from `vcov` and standard errors from `summary`.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/backends/mixeff/src/lib.rs; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/backends/mixeff/Cargo.lock; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/mixed_effects.h; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_mixed_effects.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/tests/test_mixed_effects.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/parity/fixtures/mixed_effects_reference_v1.json; https://github.com/GBeurier/nirs4all-methods/blob/main/parity/generate_mixed_effects_reference.py; https://github.com/GBeurier/nirs4all-methods/blob/main/docs/MIXED_EFFECTS.md

## Qualification

Primary reference: R lme4 lmer (bobyqa), vcov and summary 2.0.1.
96-row crossed and nested two-intercept designs with three fixed effects, for ML and REML. Map reml to REML, use lme4 BOBYQA maxfun=1e6 and native tolerance=1e-10, max_evaluations=3000.

[Package source or manual](https://rdrr.io/cran/lme4/man/vcov.merMod.html)

- Secondary: lme4::lmer 2.0.1 (`known-divergence`). The one-intercept comparison uses lmer with its separate convergence configuration and reports vcov on that fit.

Fixed effects, residual and ordered random-effect variances, stock vcov, coefficient standard errors and log likelihood.

Four strict failures. Variance maximum absolute 4.01e-7 and relative 1.35e-6; covariance 6.66e-8 and 5.28e-7; standard errors 9.38e-8 and 2.64e-7. Fixed effects and log likelihood pass the common budget.
`bindings/python/tests/test_catalog_optional_analysis.py:test_mixed_effects_live_lme4`

## Catalog note

Fits Gaussian random-intercept models with an explicit fixed design and crossed or nested group intercepts via the optional mixeff-rs backend. 96-row crossed and nested two-intercept designs with three fixed effects, for ML and REML. Map reml to REML, use lme4 BOBYQA maxfun=1e6 and native tolerance=1e-10, max_evaluations=3000. Four strict failures. Variance maximum absolute 4.01e-7 and relative 1.35e-6; covariance 6.66e-8 and 5.28e-7; standard errors 9.38e-8 and 2.64e-7. Fixed effects and log likelihood pass the common budget.


_See also_: [methods index](index.md).