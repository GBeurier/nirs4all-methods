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

Bates, Mächler, Bolker and Walker (2015), *Fitting Linear Mixed-Effects Models Using lme4*, Journal of Statistical Software 67(1), 1–48, https://doi.org/10.18637/jss.v067.i01 (the profiled ML and REML criteria over the relative covariance factor, which the engine follows). Engine: mixeff-rs 1.0.0-rc.5, a Rust implementation of that penalized-least-squares formulation (MIT, https://github.com/bbuchsbaum/mixeff-rs/tree/696e5e74623301280142e73cbb6bf7f2650647d7; no paper of its own was found, so the pinned repository is cited). Reference implementations: R `lme4::lmer` 2.0.1 with the `bobyqa` optimizer, cited above; statsmodels 0.15.0 `MixedLM`, Seabold & Perktold (2010), *Statsmodels: Econometric and Statistical Modeling with Python*, Proceedings of the 9th Python in Science Conference, 92–96, https://doi.org/10.25080/Majora-92bf1922-011.

### Mathematical principle

Fit y=X beta+sum_j Z_j b_j+epsilon with independent zero-mean Gaussian random intercepts b_j and IID residual. ML/REML profile the fixed effects and residual scale (the objective is the ML deviance or the REML criterion, and the reported log likelihood is minus half of it) while the pinned native TrustBQ optimizer searches nonnegative relative covariance parameters under an explicit evaluation bound. A COBYLA refinement uses the remaining evaluations and applies `tolerance` to relative changes in the objective and parameters. Beta and conditional plug-in covariance preserve the caller's complete X order; variance components preserve group order, residual first. SVD checks fixed rank. A covariance trace Gram in the residual space orthogonal to X rejects structurally confounded variance directions without allocating an n-by-n covariance matrix.

### Appropriate uses

Conditionally adjusted descriptive model/preprocessing parameter contrasts when the host supplies a defensible fixed design, metric scale, dataset and actual evaluation-block grouping. Crossed/nested intercept factors are supported; nested IDs must include parent context. Candidate comparisons require explicit reference coding and are not a universal causal component ranking.

### Limits and validation

Only Gaussian identity-link random-intercept LMMs are exposed. The caller adds any intercept and all contrasts. Rank-deficient, constant/perfectly explained, variance-confounded and nonconverged fits withhold all estimates with typed diagnostics. Fitted zero-variance boundaries remain flagged. Optimizer termination is not model adequacy. Conditional SEs omit variance-parameter uncertainty; no p-values, confidence intervals or Satterthwaite degrees of freedom are supplied. REML log likelihood is restricted and cannot support ordinary fixed-design ML comparisons. Hosts own matching, scale normalization and independence assumptions; repeated folds do not become independent groups merely through identifier encoding. Fixed resource caps are part of the contract.

Reference implementations and parity. Primary: statsmodels 0.15.0 `MixedLM` with variance-component specifications and NumPy generalized least squares (composed primitives, deterministic, not the engine's own code); the reference lane measured no new cell against it. Secondary: R `lme4::lmer(y ~ 0 + x1 + x2 + x3 + (1 | group))` 2.0.1 with `bobyqa` (`rhoend` 1e-12), known-divergence. On 55 rows in 10 unbalanced groups, REML and ML, with the native `tolerance` 1e-15 and 1e5 evaluations, the variance components differ by 8.4e-8 (REML) and 5.9e-8 (ML) relative, the fixed effects by 7.7e-10, the conditional standard errors by 4.0e-8 and the covariance by 8.1e-8 relative, while the log likelihood agrees to 3.9e-16. These gaps are outside the budget |native − reference| ≤ 1e-12 + 1e-10 |reference| of the reference lane and inside the tolerances of the catalog profiles (fixed effects rtol 1e-5, variances rtol 5e-5): both optimizers stop near a flat optimum of the profiled criterion. No decision is pending for this method. The native fit needs the optional Rust backend, which the default `build/dev-release` library omits; the adapter uses `build/analysis-all/cpp/src/libn4m.so` (override `N4M_MIXEFF_LIB`) and skips when it is absent. Reproduce with `python -m benchmarks.cross_binding.model_references.run --library build/dev-release/cpp/src/libn4m.so --out <dir> --only model_selection.mixed_effects`.

### Implementation

Direct binding `n4m.component_analysis.mixed_effects` over `n4m_mixed_effects_fit_v1` (options: `reml` default 1, `max_evaluations` default 1000, `tolerance` default 1e-8, `rank_tolerance` default 1e-10, `boundary_tolerance` default 1e-8). Optional statically linked MIT mixeff-rs=1.0.0-rc.5 with defaults disabled, no NLopt/R/Python/formula-string runtime. Programmatic AST contains only explicit numeric fixed columns and intercept-only random terms. Stable caller-buffer C ABI preserves feature-off BACKEND_UNAVAILABLE behavior, technical-error atomicity and caught Rust panic/C++ exception boundaries. Real native checks include analytic balanced ML/REML variance/covariance targets, independent lme4 crossed/nested fixtures, rank and variance-identifiability counterexamples, genuine boundary, budget exhaustion, repeated fits, arbitrary supported strides and output ownership. Actual optimized native/WASM/package size qualification belongs to aggregate gates, not to a successful standalone archive build.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/backends/mixeff/src/lib.rs; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/backends/mixeff/Cargo.lock; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/mixed_effects.h; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_mixed_effects.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/tests/test_mixed_effects.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/parity/fixtures/mixed_effects_reference_v1.json; https://github.com/GBeurier/nirs4all-methods/blob/main/parity/generate_mixed_effects_reference.py; https://github.com/GBeurier/nirs4all-methods/blob/main/docs/MIXED_EFFECTS.md

## Catalog note

Gaussian random-intercept linear mixed model with an explicit fixed design and crossed or nested group intercepts, fitted by ML or REML with the pinned static mixeff-rs 1.0.0-rc.5 engine (penalized-least-squares formulation of lme4, no NLopt); rank, identifiability, optimizer and boundary diagnostics; conditional plug-in SE only. Optional compile-time backend, explicit unavailable state. The primary reference is statsmodels 0.15.0 MixedLM with NumPy generalized least squares (composed primitives); lme4 2.0.1 is a known-divergence secondary, with variance components 8.4e-8 (REML) and 5.9e-8 (ML) relative apart on 55 rows in 10 unbalanced groups because both optimizers stop near a flat optimum.


_See also_: [methods index](index.md).