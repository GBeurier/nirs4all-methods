# `adjusted_rand_index` — n4m.metrics.clustering.adjusted_rand_index

_Namespace_: **`n4m.metrics.clustering`** · _Fully-qualified_: `n4m.metrics.clustering.adjusted_rand_index` · _Catalog id_: `diagnostics.adjusted_rand_index`

## API surface

**C ABI:** [`n4m_preflight_adjusted_rand_index`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/metrics.h#L243). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`AdjustedRandIndex(*, trivial_partition='undefined')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L2699).

```python
from n4m.roles import AdjustedRandIndex

result = AdjustedRandIndex().run(X, labels=labels, groups=groups)
```

Use one sample per row. The role requires X only for the row count. Pass any matrix with one row per sample. Assign an integer label to each row. Give each row an integer group code.

**R (source-verified):** [`n4m_adjusted_rand_index(trivial_partition = "undefined")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L975).

```r
library(n4m)
spec <- n4m_adjusted_rand_index()
result <- n4m_run(spec, X, labels = labels, groups = groups)
```

Use one row per sample and one column per feature. Provide integer labels for each sample. Give a group ID for each row.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
aux = struct('labels', labels, 'groups', groups);
result = n4m.procedure('diagnostics.adjusted_rand_index', X, struct(), [], [], aux);
```

Use one row per sample and one column per feature. Provide integer labels for each sample. Give a group ID for each row.

**JavaScript / WASM (source-verified):** [`AdjustedRandIndex.run(X, undefined, { labels, groups })`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L2829).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const result = new n4m.AdjustedRandIndex().run(X, undefined, { labels, groups });
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row. The role requires X only for the row count. Pass any matrix with one row per sample. Assign an integer label to each row. Give each row an integer group code.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, run_procedure};

let ctx = Context::new()?;
let id = "diagnostics.adjusted_rand_index";
let inputs = FitInputs::new(x).labels(&labels).groups(&groups);
let result = run_procedure(&ctx, id, None, &inputs)?;
let ari = result.scalar("ari")?;
```

Represent matrices with n4m::MatrixRef. Use integer labels and groups for the two partitions, aligned with the rows of x.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `trivial_partition` | `enum` | `"undefined"` | Result convention when a degenerate pair of partitions leaves the chance-corrected denominator undefined. Values are `undefined`, `perfect_match`. |

## Explanations

### Bibliographic source

Hubert & Arabie (1985), *Comparing partitions*, Journal of Classification 2, 193–218, https://doi.org/10.1007/BF01908075.

### Mathematical principle

From the contingency table $n_{ij}$ of two labelings with row sums $a_i$ and column sums $b_j$, $ARI=(\sum_{ij}\binom{n_{ij}}{2}-E)/(\tfrac12[\sum_i\binom{a_i}{2}+\sum_j\binom{b_j}{2}]-E)$, with $E=\sum_i\binom{a_i}{2}\sum_j\binom{b_j}{2}/\binom{n}{2}$. It is computed from pair-confusion counts, as scikit-learn `adjusted_rand_score`.

### Appropriate uses

The role requires X only for the row count. Pass any matrix with one row per sample. Measuring the agreement of two clusterings of the same rows, for example HDBSCAN partitions on subsamples when assessing cluster stability.

### Limits and validation

Every label value, including -1, is an ordinary class: callers must filter noise first. The result is NaN for fewer than two rows or for identical trivial partitions (one class or all singletons). The generic role's `trivial_partition='perfect_match'` option uses the scikit-learn 1.9.1 convention of returning 1.0. All matched comparisons are exact. ARI can be negative. The R numeric interface accepts integer labels from −2⁵³ to 2⁵³. The binding agrees with C++ inside that range and rejects labels outside it before computing ARI. The C ABI accepts the full signed 64-bit range.

### Implementation

The ABI-2 symbol `n4m_preflight_adjusted_rand_index` in `n4m/metrics.h` is implemented in `cpp/src/c_api/c_api_preflight.cpp` and wrapped in JS/WASM by `preflightAdjustedRandIndex`. scikit-learn 1.9.1 reference values are pinned in `cpp/tests/test_hdbscan.cpp`.

### Sources and provenance

https://doi.org/10.1007/BF01908075; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_preflight.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/tests/test_hdbscan.cpp

## Catalog note

Hubert-Arabie adjusted Rand index for int64 labels, computed using exact pair counts before division. Identical single-cluster and all-singleton partitions have a zero adjusted denominator. The native default returns NaN for these or fewer than two observations; trivial_partition=perfect_match uses the scikit-learn convention of returning 1. The dedicated C entry point uses the native convention.


_See also_: [methods index](index.md).