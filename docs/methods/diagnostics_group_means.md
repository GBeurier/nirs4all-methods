# `group_means` — n4m.stats.group_means

_Namespace_: **`n4m.stats`** · _Fully-qualified_: `n4m.stats.group_means` · _Catalog id_: `diagnostics.group_means`

## API surface

**C ABI (ABI 2):** [`n4m_stats_group_means`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/metrics.h#L834). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`GroupMeans()`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L2882).

```python
from n4m.roles import GroupMeans

result = GroupMeans().run(X, groups=groups)
```

Use one sample per row. Give each row an integer group code.

**R (source-verified):** [`n4m_group_means()`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1005).

```r
library(n4m)
spec <- n4m_group_means()
result <- n4m_run(spec, X, groups = groups)
```

Use one row per sample and one column per feature. Give a group ID for each row.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
aux = struct('groups', groups);
result = n4m.procedure('diagnostics.group_means', X, struct(), [], [], aux);
```

Use one row per sample and one column per feature. Give a group ID for each row.

**JavaScript / WASM (source-verified):** [`GroupMeans.run(X, undefined, { groups })`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L3040).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const result = new n4m.GroupMeans().run(X, undefined, { groups });
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row. Give each row an integer group code.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, run_procedure};

let ctx = Context::new()?;
let id = "diagnostics.group_means";
let inputs = FitInputs::new(x).groups(&groups);
let result = run_procedure(&ctx, id, None, &inputs)?;
let means = result.double_matrix("means")?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. Use one integer group code per row.

### Parameters

This operation has no declared tuning parameters.

## Explanations

### Bibliographic source

Arithmetic mean of replicate measurements, summed with the error-free TwoSum transformation of Møller (1965), *Quasi double-precision in floating point addition*, BIT 5, 37–50, https://doi.org/10.1007/BF01975722.

### Mathematical principle

For each group $g$ and column $j$ the kernel returns $\bar x_{gj}=\frac1{n_g}\sum_{i:g(i)=g}x_{ij}$, with equal weight per row. The sum is a double-double (TwoSum) accumulation divided once by $n_g$ with a fused remainder: relative error of order $n\varepsilon$ for same-sign values, absolute error of order $n\varepsilon\max|x|$ otherwise.

### Appropriate uses

Aggregating homogeneous technical repeats of one physical sample (same instrument and campaign) into one row before fitting or validation, so repeats never weigh as independent samples.

### Limits and validation

Declared numerical domain: finite values and every nonzero $|x|$ in $[2^{-256}, 2^{256}]$ (a summary, so no spread limit); outside it the kernel returns `N4M_ERR_UNSUPPORTED`. Every group needs at least one row; nonfinite values are refused (no mask). The mean is not a robust location estimate and does not reconcile repeats from different contexts.

### Implementation

The ABI-2 symbol `n4m_stats_group_means` in `n4m/metrics.h` is implemented in `cpp/src/c_api/c_api_preflight.cpp` and wrapped in JS/WASM by `statsGroupMeans`. `cpp/tests/test_group_means.cpp` checks exact dyadic means, a $2^{52}$ offset, scale sweeps, both sides of the domain boundaries and refusals.

### Sources and provenance

https://doi.org/10.1007/BF01975722; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_preflight.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/tests/test_group_means.cpp

## Qualification

Primary reference: pandas GroupBy.agg 2.2.3.
Finite rows with dense declared group IDs. Supply ordered categorical keys and use the built-in mean and size aggregations.

[Package source or manual](https://pandas.pydata.org/pandas-docs/version/2.2/reference/api/pandas.core.groupby.DataFrameGroupBy.agg.html)

Per-group column means and row counts.

3 CLI fixtures passed (maximum absolute difference 0.0004883, maximum relative difference 4.463e-16 for nonzero reference terms). Elementwise budget 1e-12 + 1e-10 × |reference|.
`benchmarks/cross_binding/tests/test_published_diagnostics.py:test_published_diagnostic`

## Catalog note

Equal-weight per-group column means (double-double sums divided once), used to aggregate homogeneous technical repeats before fitting. Declared numerical domain (nonzero |x| in [2^-256, 2^256]; summary, no spread limit), refused outside. Exact dyadic, sweep and boundary checks in cpp/tests/test_group_means.cpp.


_See also_: [methods index](index.md).