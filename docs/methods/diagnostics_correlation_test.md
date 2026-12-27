# `correlation_test` — n4m.metrics.statistics.correlation_test

_Namespace_: **`n4m.metrics.statistics`** · _Fully-qualified_: `n4m.metrics.statistics.correlation_test` · _Catalog id_: `diagnostics.correlation_test`

## API surface

**C ABI (ABI 2):** [`n4m_stats_correlation_exact`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/metrics.h#L513) · [`n4m_stats_correlation_test`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/metrics.h#L488). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`CorrelationTest(*, method='pearson', n_permutations=999, seed=None)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L2801).

```python
from n4m.roles import CorrelationTest

result = CorrelationTest().run(values, y)
```

Use two columns of paired measurements, values and y.

**R (source-verified):** [`n4m_correlation_test(method = "pearson", n_permutations = 999L, seed = NULL)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L983).

```r
library(n4m)
spec <- n4m_correlation_test()
result <- n4m_run(spec, values, y = y)
```

Put one measurement in the single column of values and the paired one in y.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
result = n4m.procedure('diagnostics.correlation_test', values, struct(), [], y);
```

Put one measurement in the single column of values and the paired one in y.

**JavaScript / WASM (source-verified):** [`CorrelationTest.run(values, y)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L2959).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const result = new n4m.CorrelationTest().run(values, y);
```

Use matrices with rows, cols and a row-major Float64Array named data. Use two columns of paired measurements, values and y.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, run_procedure};

let ctx = Context::new()?;
let id = "diagnostics.correlation_test";
let inputs = FitInputs::new(x).y(y);
let result = run_procedure(&ctx, id, None, &inputs)?;
let coefficient = result.scalar("coefficient")?;
let p_value = result.scalar("p_value")?;
```

Represent matrices with n4m::MatrixRef. x contains one column of measured values. y holds the corresponding measured responses.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `method` | `enum` | `"pearson"` | Use Pearson correlation on values for linear association or on average ranks for monotone association. Values are `pearson`, `spearman`. |
| `n_permutations` | `int` | `999` | Number of Monte Carlo permutations used to test the association under exchangeability. Minimum `0`. Maximum `1000000`. |
| `seed` | `int` (optional) | `0` | Seed that makes random draws reproducible. Minimum `0`. |

A parameter that a call leaves unset (`None` in Python, `NULL` in R) takes the default of this table.

## Explanations

### Bibliographic source

Pearson (1895), *Note on regression and inheritance in the case of two parents*, Proceedings of the Royal Society of London 58, 240–242, https://doi.org/10.1098/rspl.1895.0041; Spearman (1904), *The proof and measurement of association between two things*, American Journal of Psychology 15(1), 72–101, https://doi.org/10.2307/1412159; Phipson & Smyth (2010), *Permutation P-values Should Never Be Zero*, Statistical Applications in Genetics and Molecular Biology 9(1), https://doi.org/10.2202/1544-6115.1585.

### Mathematical principle

Pearson $r=\sum_i(x_i-\bar x)(y_i-\bar y)/\sqrt{\sum_i(x_i-\bar x)^2\sum_i(y_i-\bar y)^2}$. Spearman $\rho$ is Pearson's $r$ on average ranks (tied values share the mean of their ranks). The two-sided Monte Carlo test permutes $y$ over all units with $B$ seeded draws and reports $(1+b)/(1+B)$, where $b$ counts permuted $|r|\ge|r_{obs}|-\sqrt{\epsilon}$. The log10 bound $\min(n!/\prod m_x!,\,n!/\prod m_y!)$ limits the distinct outcomes.

### Appropriate uses

Testing a monotone or linear association between a continuous covariate (for example a measurement temperature) and a continuous target over exchangeable units, as in the Preflight metadata-target association protocol.

### Limits and validation

The test assumes exchangeable units and permutes $y$ as one unrestricted block; restricted or residual permutations need another protocol. The p-value resolution is bounded by $1/(B+1)$ and by the number of distinct outcomes. A constant vector gives NaN and runs no permutation. Work above 250 million operations returns `N4M_ERR_UNSUPPORTED`. Correlation is not causation.

### Implementation

The ABI-2 symbols `n4m_stats_correlation_test` and `n4m_stats_correlation_exact` (exhaustive enumeration of distinct arrangements: exact p-value and minimal attainable p-value) in `n4m/metrics.h` are implemented in `cpp/src/c_api/c_api_preflight.cpp` and wrapped in JS/WASM by `statsCorrelationTest` and `statsCorrelationExact`. Centering uses an exact power-of-two scaling and a shifted origin, so $r$ is translation invariant. Draws reuse the PCG64 engine seeded like `numpy.random.default_rng`. SciPy `pearsonr`/`spearmanr` coefficients and NumPy permutation counts are pinned in `cpp/tests/test_preflight.cpp`.

### Sources and provenance

https://doi.org/10.1098/rspl.1895.0041; https://doi.org/10.2307/1412159; https://doi.org/10.2202/1544-6115.1585; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_preflight.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/tests/test_preflight.cpp

## Qualification

Primary reference: scipy.stats.pearsonr/spearmanr statistic and permutation_test exact |r| tail 1.11.4.
Partial output: coefficient for method=pearson and spearman (average ranks, ties included). For n4m_stats_correlation_exact, the exact p-value and maximum statistic against permutation_test((x,), |r(x, y)|, permutation_type='pairings', n_resamples=inf, alternative='greater'). The seeded Monte Carlo p-value has no published counterpart with the same draws; SciPy's own two-sided permutation p-value doubles the smaller tail (register correlation-test-scipy-two-sided-doubling).

The coefficient is zero for orthogonal centered vectors. All 19 randomized assignments meet the inclusive absolute-tail cutoff.

Exact discrete results and the declared floating-point budget.
`bindings/python/tests/test_s17b_analytic_witnesses.py:test_zero_correlation_uses_inclusive_absolute_tail`

## Catalog note

Pearson or Spearman (average-rank) correlation of paired vectors with a seeded two-sided Monte Carlo permutation p-value (1+b)/(1+B), PCG64 draws equal to numpy.random.default_rng(seed).permutation(n); SciPy pearsonr/spearmanr parity; n4m_stats_correlation_exact enumerates the distinct arrangements for the exact p-value and the minimal attainable p-value.


_See also_: [methods index](index.md).