# `one_way_reml` — n4m.stats.variance_components.one_way_reml

_Namespace_: **`n4m.stats.variance_components`** · _Fully-qualified_: `n4m.stats.variance_components.one_way_reml` · _Catalog id_: `diagnostics.variance_components`

## API surface

**C ABI:** [`n4m_stats_variance_components_intervals`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/metrics.h#L748) · [`n4m_stats_variance_components_reml`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/metrics.h#L719). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`VarianceComponents(*, valid_mask=(), within_sd_confidence=None)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L3586).

```python
from n4m.roles import VarianceComponents

result = VarianceComponents().run(X, groups=groups)
```

Use one sample per row. Give each row an integer group code.

**R (source-verified):** [`n4m_variance_components(valid_mask = c(), within_sd_confidence = NULL)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1165).

```r
library(n4m)
spec <- n4m_variance_components()
result <- n4m_run(spec, X, groups = groups)
```

Use one row per sample and one column per feature. Give a group ID for each row.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
aux = struct('groups', groups);
result = n4m.procedure('diagnostics.variance_components', X, struct(), [], [], aux);
```

Use one row per sample and one column per feature. Give a group ID for each row.

**JavaScript / WASM (source-verified):** [`VarianceComponents.run(X, undefined, { groups })`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L3800).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const result = new n4m.VarianceComponents().run(X, undefined, { groups });
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row. Give each row an integer group code.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, run_procedure};

let ctx = Context::new()?;
let id = "diagnostics.variance_components";
let inputs = FitInputs::new(x).groups(&groups);
let result = run_procedure(&ctx, id, None, &inputs)?;
let icc = result.double_matrix("icc")?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. Use one integer group code per row.

**Python function:** [`variance_components(x: ArrayLike, groups: ArrayLike, *, valid_mask: ArrayLike | None = None)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/metrics/diagnostics.py#L662). Import it with `from n4m.metrics.diagnostics import variance_components`. It has the parameters of this signature and not those of the table.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `valid_mask` | `int_array` | `[]` | Eligibility mask marking values that contribute to spectral statistics. Minimum `0`. Maximum `1`. |
| `within_sd_confidence` | `double` (optional) | `0.0` | Confidence level for the interval around the within-specimen standard deviation, or zero to omit it. Minimum `0.0`. Maximum `1.0`. |

A parameter that a call leaves unset (`None` in Python, `NULL` in R) takes the default of this table.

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

With few groups, treat percentile intervals as exploratory. In simulations with 20 to 60 groups, nominal 95% bootstrap intervals covered the true value in 86% to 94% of runs.

### Implementation

For ICC intervals and cluster bootstrap resampling, call `n4m.metrics.diagnostics.variance_component_intervals`. The role offers an interval only for the within-group standard deviation.

For balanced groups with positive variance estimates, the ANOVA and REML estimators share an optimum. See the qualification results for comparisons with VCA 1.5.2 and lme4 2.0.1.

### Sources and provenance

https://doi.org/10.1093/biomet/58.3.545; https://doi.org/10.1080/01621459.1977.10480998; https://doi.org/10.18637/jss.v067.i01; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/variance_components.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/tests/test_variance_components.cpp

## Qualification

Primary reference: VCA::remlVCA 1.5.2.
Balanced one-way random-intercept profiles with positive between- and within-group estimates (6x4x3, 8x7x9 and 13x3x5), matching 95% residual SD limits from VCAinference.

[Package source or manual](https://rdrr.io/cran/VCA/man/remlVCA.html)

- Secondary: lme4::lmer 2.0.1 (`known-divergence`). lmer optimizes the profiled REML objective numerically with the selected bobyqa settings.

Between- and within-group variance, ICC and 95% residual SD limits from VCAinference.

0/3 strict passes and 3/3 equivalent-at-optimum warnings at the unchanged elementwise budget of atol 1e-12 + rtol 1e-10. Maximum absolute 3.12516e-5, relative 4.86364e-7, variance score infinity norm 1.64101e-4 and log-likelihood difference 4.63630e-13.
`benchmarks/cross_binding/tests/test_published_diagnostics.py:test_published_diagnostic`

## Catalog note

Fit one-way random-effects REML per feature, with explicit boundary and convergence status.
A nonnegative derivative at zero makes zero a boundary candidate. An interior ratio may
still yield a higher restricted likelihood.
The role offers chi-square intervals for the within-group standard deviation.
Use variance_component_intervals for exact balanced ICC intervals or cluster bootstrap intervals.


_See also_: [methods index](index.md).