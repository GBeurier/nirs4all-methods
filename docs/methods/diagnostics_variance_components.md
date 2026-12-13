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

Patterson, H. D., Thompson, R. (1971). Recovery of inter-block information when block sizes
are unequal. Biometrika 58(3), 545-554. [DOI](https://doi.org/10.1093/biomet/58.3.545).

Harville, D. A. (1977). Maximum Likelihood Approaches to Variance Component Estimation and to
Related Problems. Journal of the American Statistical Association 72(358), 320-338.
[DOI](https://doi.org/10.1080/01621459.1977.10480998).

Shrout, P. E. and Fleiss, J. L. (1979). Intraclass correlations: uses in assessing rater
reliability. Psychological Bulletin 86(2), 420–428.
[DOI](https://doi.org/10.1037/0033-2909.86.2.420).

### Mathematical principle

For $x_{ij}=\mu+u_i+e_{ij}$ with $u_i\sim N(0,\sigma_b^2)$ and $e_{ij}\sim N(0,\sigma_w^2)$, REML maximises the restricted likelihood. With $\gamma=\sigma_b^2/\sigma_w^2$ and $a_i=\gamma+1/r_i$, $\sigma_w^2$ profiles out as $(SSW+Q(\gamma))/(N-1)$, $Q$ the $1/a_i$-weighted sum of squares of the group means. The solver searches a grid in $\gamma$ and bisects brackets where the derivative changes from negative to positive. A nonnegative derivative at zero makes $\gamma=0$ a boundary candidate. An interior candidate can yield a smaller criterion and a higher restricted likelihood. ICC(1) is $\sigma_b^2/(\sigma_b^2+\sigma_w^2)$. Intervals: $\sqrt{SSW/\chi^2}$ on $N-g$ degrees of freedom for the within SD; for balanced groups, $F_L=F/F_{1-\alpha/2}(g-1,N-g)$, $F_U=F\,F_{1-\alpha/2}(N-g,g-1)$ and $(F_*-1)/(F_*+r-1)$; otherwise percentiles of a cluster bootstrap.

For replicate $j$ of group $i$, model $x_{ij}=\mu+u_i+e_{ij}$ with independent group effects of variance $\sigma_b^2$ and within-group errors of variance $\sigma_w^2$. Use restricted maximum likelihood for the two variance components.

### Appropriate uses

Estimate repeatability and between-specimen spectral variation from technical replicates.

Use for technical replicates with identifiable between-group and within-group variation. The
model assumes independent groups and normally distributed, homoscedastic within-group errors.
Boundary estimates are flagged. The balanced exact ICC interval can extend below zero.
Bootstrap percentiles can be unstable with few resampling units. With unbalanced groups the
finite ratio grid can miss an interior optimum within one grid cell. The supported nonzero
absolute observations lie in $[2^{-256},2^{256}]$ with magnitude spread at most $2^{32}$.

### Limits and validation

The two lme4 fixtures are
equivalent at the optimum within a 3.42e-9 absolute warning. Both dense variance-score
infinity norms were at most 1.7e-9 and the restricted log-likelihood difference was at most
1.5e-14. The measured maximum absolute and relative differences were 3.416e-9 and 6.048e-10.
<a href="../divergence-register.html#variance-components-lme4-optimizer">One-way REML optimizer comparison</a>. Measured
bootstrap percentile coverage at 95% nominal was 0.86 to 0.94 for 20 to 60 groups, so these
bands are exploratory. In the native unbalanced regression fixture, the derivative at zero is
about 24.31 and the winning interior ratio is about 2.80032.

### Implementation

The procedure exposes point estimates and the within-group SD interval. The direct C interval
API also accepts cluster IDs, an interval confidence level, a bootstrap count and a seed, and
returns the number of valid replicates. [Native
implementation](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_variance_components.cpp).

VCA qualifies the balanced interior REML profile using a one-way ANOVA estimate.
Supply balanced groups with all observations eligible and set `within_sd_confidence=0.95`
for the two-sided within-group SD interval.

To compare with R lme4 2.0.1 `lmer(x ~ 1 + (1 | group), REML=TRUE)`, use the same eligible
values and group labels in the ordinary one-way n4m REML calculation. Set `rhobeg=0.2`,
`rhoend=1e-12` and `maxfun=1e7` in lme4's BOBYQA controls. The native procedure exposes no
optimizer compatibility switch. The lme4 profile qualifies point estimates on the tested
balanced and unbalanced designs.

### Sources and provenance

https://doi.org/10.1093/biomet/58.3.545; https://doi.org/10.1080/01621459.1977.10480998; https://doi.org/10.18637/jss.v067.i01; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/variance_components.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/tests/test_variance_components.cpp

## Qualification

Primary reference: VCA::anovaVCA and VCAinference 1.5.2.
Use one-way balanced groups with a positive between-group estimate. Match 95% two-sided residual SD intervals. Compare the ANOVA estimates on the balanced interior REML domain.

[Package source or manual](https://github.com/cran/VCA/blob/1.5.2/R/anova.R)

- Secondary: lme4::lmer  (`known-divergence`). lmer optimizes the profiled REML objective numerically with the selected bobyqa settings.

Between- and within-group variance, ICC and the lower and upper within-group SD limits.

3 CLI fixtures passed (maximum absolute difference 4.948e-13, maximum relative difference 6.467e-12 for nonzero reference terms). Elementwise budget 1e-12 + 1e-10 × |reference|.
`benchmarks/cross_binding/tests/test_published_diagnostics.py:test_published_diagnostic`


## Catalog note

Fit one-way random-effects REML per feature, with explicit boundary and convergence status.
A nonnegative derivative at zero makes zero a boundary candidate. An interior ratio may
still yield a higher restricted likelihood.
Return chi-square within-group standard deviation intervals, balanced exact F ICC intervals and
cluster-bootstrap percentile intervals where requested. VCA qualifies the balanced interior profile. lme4 2.0.1 BOBYQA is
equivalent at the optimum on two REML fixtures under the declared 3.42e-9 absolute warning,
gated by score and likelihood checks.


_See also_: [methods index](index.md).