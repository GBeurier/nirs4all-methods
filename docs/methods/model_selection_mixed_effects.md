# `mixed_effects` — n4m.component_analysis.mixed_effects

_Namespace_: **`n4m.component_analysis`** · _Fully-qualified_: `n4m.component_analysis.mixed_effects` · _Catalog id_: `model_selection.mixed_effects`

## API surface

**C ABI (ABI 2):** [`n4m_mixed_effects_options_init_v1`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/mixed_effects.h#L63) · [`n4m_mixed_effects_backend_available_v1`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/mixed_effects.h#L64) · [`n4m_mixed_effects_fit_v1`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/mixed_effects.h#L96). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`mixed_effects(X: ArrayLike, y: ArrayLike, groups: ArrayLike, **options: Any)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/component_analysis.py#L115).

```python
from n4m.component_analysis import mixed_effects

result = mixed_effects(X, y, groups)
```

Enable the mixed-effects backend. Include any intercept in the design matrix X. Give each row a response y and a group code.

**R (source-verified):** [`mixed_effects(x, y, groups, reml = NULL, max_evaluations = NULL, tolerance = NULL, rank_tolerance = NULL, boundary_tolerance = NULL)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/mixed_effects.R).

```r
library(n4m)
result <- mixed_effects(design, observations, groups)
```

Use a build with mixed effects enabled. Supply the fixed-effect design, observations and a matrix of group IDs with matching rows.

**MATLAB / Octave (source-verified):** [`n4m.mixed_effects(x, y, groups, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/mixed_effects.m).

```matlab
addpath('bindings/matlab');
result = n4m.mixed_effects(design, observations, groups);
```

Use a build with mixed effects enabled. Supply the fixed-effect design, observations and a matrix of group IDs with matching rows.

**JavaScript / WASM (source-verified):** [`mixedEffects(X, y, groups)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/componentAnalysis.ts).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const result = n4m.mixedEffects(X, y, groups);
```

Use matrices with rows, cols and a row-major Float64Array named data. Enable the mixed-effects backend. Include any intercept in the design matrix X. Give each row a response y and a group code. Use a BigInt64Array for the data in the groups matrix.

**Rust (source-verified):** [`n4m::component_analysis::mixed_effects`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/component_analysis.rs).

```rust
use n4m::component_analysis::mixed_effects;
let result = mixed_effects(
    x, y, &groups, 1,
    &n4m::component_analysis::MixedEffectsOptions::new()?,
)?;
```

Enable the mixed-effects backend. Use MatrixRef views for the design x including any intercept and the response y. Supply one integer group code per row for a random intercept.

### Parameters

This table gives the parameters of the Python function `mixed_effects`.

| Name | Type | Default |
|------|------|---------|
| `X` | `ArrayLike` | `required` |
| `y` | `ArrayLike` | `required` |
| `groups` | `ArrayLike` | `required` |
| `**options` | `Any` | `—` |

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

Fixed effects and log likelihood pass the strict budget on all four fixtures.
Variances, covariance and standard errors give bounded equivalent-at-optimum warnings,
with maximum absolute differences of 4.01e-7, 6.66e-8 and 9.38e-8. Both optimizers give
positive variance estimates. The maximum variance score infinity norms are 9.66e-5
for native and 8.99e-5 for lme4. The maximum log-likelihood difference is 9.74e-12.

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
comparison uses n4m `tolerance=1e-10` and `max_evaluations=3000`. R minqa 1.2.8
BOBYQA uses `maxfun=1e6`, `npt=4`, `rhobeg=min(0.95, 0.2*max(abs(theta_start)))`
and `rhoend=1e-6*rhobeg`.
The adapter reads the covariance from `vcov` and standard errors from `summary`.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/backends/mixeff/src/lib.rs; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/backends/mixeff/Cargo.lock; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/mixed_effects.h; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_mixed_effects.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/tests/test_mixed_effects.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/parity/fixtures/mixed_effects_reference_v1.json; https://github.com/GBeurier/nirs4all-methods/blob/main/parity/generate_mixed_effects_reference.py; https://github.com/GBeurier/nirs4all-methods/blob/main/docs/MIXED_EFFECTS.md

## Qualification

Primary reference: R lme4 lmer (bobyqa), vcov and summary 2.0.1.
Four 96-row crossed and nested interior designs and four reflectance designs with three fixed effects for ML and REML. The nested reflectance fits have zero child variance. Native uses TrustBQ, COBYLA and local Newton refinement (tolerance=1e-10, max_evaluations=3000). lme4 uses minqa 1.2.8 BOBYQA (maxfun=1e6, npt=4, rhobeg=min(0.95, 0.2*max(abs(theta_start))), rhoend=1e-6*rhobeg).

[Package source or manual](https://rdrr.io/cran/lme4/man/vcov.merMod.html)

- Secondary: lme4::lmer 2.0.1 (`known-divergence`). The one-intercept comparison uses lmer with its separate convergence configuration and reports vcov on that fit.

Fixed effects, residual and ordered random-effect variances, stock vcov, coefficient standard errors and log likelihood.

Four equivalent-at-optimum warnings at the unchanged strict budget. Fixed effects and log likelihood pass. Warnings require variance score infinity norm at most 1e-4 on both arms and log-likelihood difference at most 1e-11. Absolute field bounds are 4.02e-7 (variances), 6.67e-8 (covariance), and 9.39e-8 (standard errors).
`bindings/python/tests/test_catalog_optional_analysis.py:test_mixed_effects_live_lme4`

## Catalog note

Fits Gaussian random-intercept models with an explicit fixed design and crossed or nested group intercepts via the optional mixeff-rs backend. The primary produces bounded equivalent-at-optimum warnings for the variance and uncertainty fields on the four qualified interior ML and REML fixtures.


_See also_: [methods index](index.md).