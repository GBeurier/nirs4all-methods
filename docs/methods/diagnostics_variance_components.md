# `one_way_reml` — n4m.stats.variance_components.one_way_reml

_Namespace_: **`n4m.stats.variance_components`** · _Fully-qualified_: `n4m.stats.variance_components.one_way_reml` · _Catalog id_: `diagnostics.variance_components`

## API surface

**C ABI (ABI 2):** [`n4m_stats_variance_components_intervals`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/metrics.h#L744) · [`n4m_stats_variance_components_reml`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/metrics.h#L715). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`VarianceComponents(*, valid_mask=(), within_sd_confidence=None)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L3471).

```python
from n4m.roles import VarianceComponents

result = VarianceComponents().run(X, groups=groups)
```

Use one sample per row. Give each row an integer group code.

**R (source-verified):** [`n4m_variance_components(valid_mask = c(), within_sd_confidence = NULL)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1135).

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

**JavaScript / WASM (source-verified):** [`VarianceComponents.run(X, undefined, { groups })`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L3719).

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

**Python function:** [`variance_components(x: ArrayLike, groups: ArrayLike, *, valid_mask: ArrayLike | None = None)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/metrics/diagnostics.py#L659). Import it with `from n4m.metrics.diagnostics import variance_components`. It has the parameters of this signature and not those of the table.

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

The primary records zero strict passes and three equivalent-at-optimum warnings.
The published diagnostic verdict retains each strict field result. A warning requires
positive variance estimates on both fits and the convergence checks on every band.
Both variance score infinity norms must stay within 1.65e-4 and the
restricted log-likelihood difference within 4.7e-13. Observed maxima are 8.04e-13 for
the native score, 1.64101e-4 for the VCA score and 4.63630e-13 for the log-likelihood
difference. The field-specific absolute bounds are 3.13e-5 for between variance,
1.68e-9 for within variance, 2.06e-9 for ICC and 5.92e-9 and 1.03e-8 for the lower
and upper residual SD endpoints. These checks cover the three named balanced interior
fixtures. <a href="../divergence-register.html#variance-components-vca-reml-optimizer">VCA optimizer comparison</a>.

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

VCA 1.5.2 `remlVCA` uses BOBYQA through lme4 2.0.1 and minqa 1.2.8. Its interface
exposes no optimizer tolerance. All eight combinations of `VarVC`, `quiet` and
`order.data` gave identical point estimates on the 17 bands. The primary uses
`VarVC=TRUE`, `quiet=FALSE`, `order.data=TRUE` and 95% residual SD limits from
`VCAinference`. BOBYQA takes lme4's data-dependent starting theta, npt=3, maxfun=10000,
rhobeg=min(0.95, 0.2 abs(theta_start)) and rhoend=1e-6 rhobeg.

With equal group sizes $r$ and an interior solution, the within and between contrast
variances are $\sigma_w^2$ and $\sigma_w^2+r\sigma_b^2$. The corresponding mean squares
maximize the restricted likelihood independently, so the VCA 1.5.2 `anovaVCA` secondary
estimates the same optimum. It passes all three balanced fixtures at the strict budget,
with maximum absolute and relative differences of 4.948e-13 and 6.467e-12.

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
Return chi-square within-group standard deviation intervals, balanced exact F ICC intervals and
cluster-bootstrap percentile intervals where requested. VCA REML is equivalent at the optimum on three
balanced interior fixtures under declared field bounds and per-band score and likelihood checks.
VCA ANOVA agrees at the strict budget on those fixtures. The tuned lme4 2.0.1 BOBYQA secondary
has its own two-fixture optimum warning.


_See also_: [methods index](index.md).