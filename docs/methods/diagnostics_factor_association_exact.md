# `factor_association_exact` — n4m.metrics.statistics.factor_association_exact

_Namespace_: **`n4m.metrics.statistics`** · _Fully-qualified_: `n4m.metrics.statistics.factor_association_exact` · _Catalog id_: `diagnostics.factor_association_exact`

## API surface

**C ABI:** [`n4m_stats_factor_association_exact`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/metrics.h#L510). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`FactorAssociationExact(*, categorical=False, max_arrangements=1000000)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L2854).

```python
from n4m.roles import FactorAssociationExact

result = FactorAssociationExact().run(X, y, labels=labels)
```

Use one sample per row. The role requires X only for the row count. Pass any matrix with one row per sample. Use integer codes for categorical y. Put the corresponding measured responses in y. Assign an integer label to each row.

**R (source-verified):** [`n4m_factor_association_exact(categorical = FALSE, max_arrangements = 1000000L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1009).

```r
library(n4m)
spec <- n4m_factor_association_exact()
result <- n4m_run(spec, X, y = y, labels = labels)
```

Use one row per sample and one column per feature. Match the response to the sample rows. Provide integer labels for each sample. Use a small sample for exact enumeration.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
aux = struct('labels', labels);
result = n4m.procedure('diagnostics.factor_association_exact', X, struct(), [], y, aux);
```

Use one row per sample and one column per feature. Match the response to the sample rows. Provide integer labels for each sample. Use a small sample for exact enumeration.

**JavaScript / WASM (source-verified):** [`FactorAssociationExact.run(X, y, { labels })`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L3011).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const result = new n4m.FactorAssociationExact().run(X, y, { labels });
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row. The role requires X only for the row count. Pass any matrix with one row per sample. Use integer codes for categorical y. Put the corresponding measured responses in y. Assign an integer label to each row.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, run_procedure};

let ctx = Context::new()?;
let id = "diagnostics.factor_association_exact";
let inputs = FitInputs::new(x).y(y).labels(&labels);
let result = run_procedure(&ctx, id, None, &inputs)?;
let p_value = result.scalar("p_value")?;
```

Represent matrices with n4m::MatrixRef. Use a small set of matched observations whose distinct permutations fit the enumeration budget. y holds the corresponding measured responses. Use one integer label per row.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `categorical` | `bool` | `false` | Use whole-number codes in y for a categorical target and compute Cramér’s $V^2$. A numerical target uses $\eta^2$. |
| `max_arrangements` | `int` | `1000000` | Maximum number of permutations considered feasible for exact enumeration. Minimum `1`. Maximum `10000000`. |

## Explanations

### Bibliographic source

No single canonical paper; exhaustive permutation tests follow Fisher (1935), *The Design of Experiments*, Oliver & Boyd, and Good (2005), *Permutation, Parametric, and Bootstrap Tests of Hypotheses*, Springer, https://doi.org/10.1007/b138696.

### Mathematical principle

Under uniform permutation of the target over $n$ exchangeable units, each distinct arrangement of a multiset with multiplicities $m_k$ has probability $1/N$, $N=n!/\prod_k m_k!$. The kernel enumerates the side (factor levels or target values) with the smaller $N$ and evaluates eta² or Cramér's V² on each arrangement. It returns $N$, the exact p-value $\#\{T\ge T_{obs}-\sqrt{\epsilon}\}/N$, the minimal attainable exact p-value $\#\{T\ge T_{max}-\sqrt{\epsilon}\}/N$ and $T_{max}$.

### Appropriate uses

The role requires X only for the row count. Pass any matrix with one row per sample. Supply factor codes in `labels` and the response in `y`. Categorical responses require integer codes.

### Limits and validation

Exhaustive enumeration is limited to $N\le 10^7$ and to 250 million operations; larger spaces return `N4M_ERR_UNSUPPORTED`. Exchangeability of the units is assumed, as one unrestricted block.

### Implementation

The ABI-2 symbol `n4m_stats_factor_association_exact` in `n4m/metrics.h` is implemented in `cpp/src/c_api/c_api_preflight.cpp` with the same input contract as `n4m_preflight_factor_association`, and wrapped in JS/WASM by `statsFactorAssociationExact`. Brute-force SciPy/NumPy reference fractions are pinned in `cpp/tests/test_preflight.cpp`.

### Sources and provenance

https://doi.org/10.1007/b138696; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_preflight.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/tests/test_preflight.cpp

## Qualification

The primary reference uses scipy.stats.permutation_test + scipy.stats.f_oneway (composed stock primitives).
Exact upper-tail probability over 252 balanced allocations.

The six balanced allocations give p=p_min=1/3 and maximum eta²=4/5 or V²=1.

Exact discrete results and the declared floating-point budget.
`bindings/python/tests/test_catalog_cluster_statistics.py:test_exact_factor_association_checks_known_permutation_spaces`

## Catalog note

Exact permutation distribution of the factor-target association statistic (eta^2 or Cramer's V^2) by enumerating the distinct arrangements of the smaller side: exact p-value, minimal attainable exact p-value and maximum statistic.


_See also_: [methods index](index.md).