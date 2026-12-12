# `one_way_reml` — n4m.stats.variance_components.one_way_reml

_Namespace_: **`n4m.stats.variance_components`** · _Fully-qualified_: `n4m.stats.variance_components.one_way_reml` · _Catalog id_: `diagnostics.variance_components`

## API surface

**C ABI (ABI 2):** [`n4m_stats_variance_components_intervals`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/metrics.h#L744) · [`n4m_stats_variance_components_reml`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/metrics.h#L715). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):** `from n4m.metrics.diagnostics import variance_components`

**Signature:** [`variance_components(x: ArrayLike, groups: ArrayLike, *, valid_mask: ArrayLike | None = None)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/metrics/diagnostics.py#L659)

**R (source-verified):** [`variance_components(x, groups, clusters = NULL, valid_mask = NULL, confidence = 0.95, bootstrap_draws = 0L, seed = 0)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/diagnostic_statistics.R).

The source signature has additional required inputs, so no example call is fabricated.

**MATLAB / Octave (source-verified):** [`variance_components(x, groups, clusters, valid_mask, confidence, bootstrap_draws, seed)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/variance_components.m).

The source signature has additional required inputs, so no example call is fabricated.

### Parameters

| Name | Type | Default |
|---|---|---|
| `x` | `ArrayLike` | `required` |
| `groups` | `ArrayLike` | `required` |
| `valid_mask` | `ArrayLike \| None` | `None` |

## Explanations

### Bibliographic source

Patterson & Thompson (1971), *Recovery of inter-block information when block sizes are unequal*, Biometrika 58(3), 545–554, https://doi.org/10.1093/biomet/58.3.545 (the restricted likelihood); Harville (1977), *Maximum Likelihood Approaches to Variance Component Estimation and to Related Problems*, Journal of the American Statistical Association 72(358), 320–338, https://doi.org/10.1080/01621459.1977.10480998 (the score equations); Searle (1971), *Linear Models*, Wiley, New York (ISBN 0471769509), to which the exact balanced ICC interval is attributed in the ABI header (the book has no DOI and the section was not verified).

Reference implementations: R `lme4::lmer` 2.0.1, Bates, Mächler, Bolker & Walker (2015), *Fitting Linear Mixed-Effects Models Using lme4*, Journal of Statistical Software 67(1), https://doi.org/10.18637/jss.v067.i01; statsmodels 0.15.0 `MixedLM`, Seabold & Perktold (2010), *Statsmodels: Econometric and Statistical Modeling with Python*, Proceedings of the 9th Python in Science Conference, 92–96, https://doi.org/10.25080/Majora-92bf1922-011; SciPy `chi2.ppf` and `f.ppf`, Virtanen et al. (2020), *SciPy 1.0: fundamental algorithms for scientific computing in Python*, Nature Methods 17(3), 261–272, https://doi.org/10.1038/s41592-019-0686-2; R `stats::qchisq` and balanced one-way ANOVA, R Core Team (2024), *R: A Language and Environment for Statistical Computing*, https://www.R-project.org/ (R 4.3.3).

### Mathematical principle

For $x_{ij}=\mu+u_i+e_{ij}$ with $u_i\sim N(0,\sigma_b^2)$ and $e_{ij}\sim N(0,\sigma_w^2)$, REML maximises the restricted likelihood. With $\gamma=\sigma_b^2/\sigma_w^2$ and $a_i=\gamma+1/r_i$, $\sigma_w^2$ profiles out as $(SSW+Q(\gamma))/(N-1)$, $Q$ the $1/a_i$-weighted sum of squares of the group means. The one-dimensional criterion is gridded on $\gamma$ and its derivative bisected; $\gamma=0$ is kept when the derivative there is non-negative. ICC(1) is $\sigma_b^2/(\sigma_b^2+\sigma_w^2)$. Intervals: $\sqrt{SSW/\chi^2}$ on $N-g$ degrees of freedom for the within SD; for balanced groups, $F_L=F/F_{1-\alpha/2}(g-1,N-g)$, $F_U=F\,F_{1-\alpha/2}(N-g,g-1)$ and $(F_*-1)/(F_*+r-1)$; otherwise percentiles of a cluster bootstrap.

### Appropriate uses

Repeatability of spectral bands from technical replicates when samples carry unequal numbers of acquisitions, including unreplicated samples.

### Limits and validation

The model assumes normal, homoscedastic within-group errors and independent groups; the chi-square interval of the within SD needs only the first two. The balanced exact interval is not truncated to [0, 1]. Bootstrap percentiles are unreliable with few resampling units; replicates without within-group degrees of freedom are counted as invalid. Boundary estimates ($\sigma_b^2=0$ or $\sigma_w^2=0$) are flagged per feature. Measured percentile coverage at 95 % nominal is 0.86-0.94 for 20 to 60 groups (`parity/generators/variance_components_coverage.py`); the intervals are exploratory. With K distinct group sizes the score has the sign of a polynomial of degree at most 4K-3, so balanced designs are unimodal; for unbalanced designs a likelihood maximum lying inside one grid cell (1/8 decade of gamma) can be missed. Supported domain: nonzero |x| in [2^-256, 2^256] with spread <= 2^32; outside it the call is refused.

Reference implementations and parity. Primary: NumPy one-way balanced REML with `scipy.stats.chi2.ppf` for the intervals (composed primitives, deterministic, not a published package; the reference lane measured no new cell against it). Secondaries: base R balanced one-way ANOVA with `stats::qchisq` (R 4.3.3), equivalent (campaign record); R `lme4::lmer(x ~ 1 + (1 | group), REML = TRUE)` 2.0.1 with `bobyqa` (`rhoend` 1e-12), known-divergence. On a balanced 8 x 5 design and an unbalanced 10-group design the between-group variance differs from lme4 by up to 6.0e-10 relative (3.4e-9 absolute), the within-group variance by 1.3e-10 and the ICC by 2.4e-10 relative, outside the budget |native − reference| ≤ 1e-12 + 1e-10 |reference|. The native estimate equals the closed-form balanced REML to about 5e-16 and the restricted log-likelihoods agree to 1e-15, so the difference is lme4's numerical optimizer stopping about 1e-9 from the optimum of a flat criterion. No decision is pending for this method. Reproduce with `python -m benchmarks.cross_binding.model_references.run --library build/dev-release/cpp/src/libn4m.so --out <dir> --only diagnostics.variance_components`.

### Implementation

The ABI-2 symbols `n4m_stats_variance_components_reml` and `n4m_stats_variance_components_intervals` (`n4m/metrics.h`, since ABI 2.20.0) are implemented in `cpp/src/c_api/c_api_variance_components.cpp` and `cpp/src/core/variance_components.cpp`, with chi-square and F quantiles in `cpp/src/core/common/distributions.cpp`. The generic procedure `diagnostics.variance_components` (Python `n4m.roles.VarianceComponents`) takes the group identifiers as input, an optional `valid_mask` and `within_sd_confidence` (default 0, meaning no interval); the Python function is `n4m.metrics.diagnostics.variance_components`. Bootstrap draws follow `numpy.random.default_rng(seed).integers`. `cpp/tests/test_variance_components.cpp` pins dense-REML, statsmodels 0.15.0 and SciPy 1.18.1 references. JS/WASM wraps them as `statsVarianceComponentsReml` and `statsVarianceComponentsIntervals`.

### Sources and provenance

https://doi.org/10.1093/biomet/58.3.545; https://doi.org/10.1080/01621459.1977.10480998; https://doi.org/10.18637/jss.v067.i01; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/variance_components.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/tests/test_variance_components.cpp

## Catalog note

One-way random-effects variance components per feature: REML profile over the between-to-within variance ratio for balanced and unbalanced groups with explicit boundary and convergence status, exact chi-square interval of the within-group SD, exact F interval of the balanced ICC(1,1) (Searle), and seeded cluster-bootstrap percentile intervals (NumPy-parity PCG64 draws). The primary reference is the NumPy one-way balanced REML closed form with SciPy chi-square quantiles (composed primitives; the native method equals it to about 5e-16); base R balanced ANOVA with qchisq is an equivalent secondary, and lme4 2.0.1 is a known-divergence secondary because its bobyqa optimum stops up to 6e-10 relative from the exact REML optimum (log-likelihood within 1.4e-14). Dense REML score-equation, statsmodels 0.15.0 MixedLM, closed-form and SciPy quantile checks are pinned in cpp/tests/test_variance_components.cpp; JS/WASM wrappers in bindings/js/src/preflightDiagnostics.ts.


_See also_: [methods index](index.md).