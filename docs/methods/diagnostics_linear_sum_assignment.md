# `linear_sum_assignment` — n4m.optimize.linear_sum_assignment

_Namespace_: **`n4m.optimize`** · _Fully-qualified_: `n4m.optimize.linear_sum_assignment` · _Catalog id_: `diagnostics.linear_sum_assignment`

## API surface

**C ABI:** [`n4m_linear_sum_assignment`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/metrics.h#L285). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`LinearSumAssignment(*, maximize=False)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L2940).

```python
from n4m.roles import LinearSumAssignment

result = LinearSumAssignment().run(costs)
```

Each cell gives the cost of pairing its row and column.

**R (source-verified):** [`n4m_linear_sum_assignment(maximize = FALSE)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1041).

```r
library(n4m)
spec <- n4m_linear_sum_assignment()
result <- n4m_run(spec, costs)
```

Use the cost of each possible pairing as a matrix entry.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
result = n4m.procedure('diagnostics.linear_sum_assignment', costs);
```

Use the cost of each possible pairing as a matrix entry.

**JavaScript / WASM (source-verified):** [`LinearSumAssignment.run(costs)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L3117).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const result = new n4m.LinearSumAssignment().run(costs);
```

Use matrices with rows, cols and a row-major Float64Array named data. Each cell gives the cost of pairing its row and column.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, run_procedure};

let ctx = Context::new()?;
let id = "diagnostics.linear_sum_assignment";
let inputs = FitInputs::new(x);
let result = run_procedure(&ctx, id, None, &inputs)?;
let row_ind = result.int64_vector("row_ind")?;
let col_ind = result.int64_vector("col_ind")?;
```

Represent matrices with n4m::MatrixRef. x is the rectangular matrix of pairing costs.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `maximize` | `bool` | `false` | Select the maximum-scoring instead of minimum-cost set of pairs. |

## Explanations

### Bibliographic source

Crouse (2016), *On implementing 2D rectangular assignment algorithms*, IEEE Transactions on Aerospace and Electronic Systems 52(4), 1679–1696, https://doi.org/10.1109/TAES.2016.140952; Kuhn (1955), *The Hungarian method for the assignment problem*, Naval Research Logistics Quarterly 2, 83–97, https://doi.org/10.1002/nav.3800020109.

### Mathematical principle

For a cost matrix $C$ with $r$ rows and $c$ columns, the kernel finds a one-to-one assignment of $\min(r,c)$ row/column pairs that minimizes (or maximizes) $\sum C_{i,\sigma(i)}$, by successive shortest augmenting paths with dual variables. A $+\infty$ cost forbids a pair.

### Appropriate uses

Matching clusters across partitions by maximum total Jaccard overlap, and other one-to-one assignment problems.

### Limits and validation

Inside the declared numerical domain (nonzero |cost| in [2^-256, 2^256], spread at most 2^32; other inputs are refused) duals and path costs are exact 192-bit fixed-point integers, so the result is an exact optimum even where SciPy's double arithmetic loses small differences next to large costs. Among optimal assignments, the returned one follows SciPy's tie order (columns scanned from last to first, unassigned columns first on equal reduced cost), so equal-cost solutions are reproducible but arbitrary. NaN and $-\infty$ costs are invalid; a matrix without a feasible assignment returns `N4M_ERR_NUMERICAL_FAILURE`. Cost is $O(rc\min(r,c))$ exact-arithmetic operations. A matrix that needs more than 256 MiB is refused.

### Implementation

The ABI-2 symbol `n4m_linear_sum_assignment` in `n4m/metrics.h` is a port of SciPy 1.18.1 `scipy.optimize.linear_sum_assignment` (BSD-3-Clause) in `cpp/src/core/optimization/_vendored/rectangular_lsap.cpp`, wrapped in JS/WASM by `linearSumAssignment`. `parity/fixtures/cluster_matching_null_v1.json` pins SciPy assignments on square, wide, tall, tied, forbidden and maximized matrices, checked exactly by `cpp/tests/test_cluster_matching_null.cpp`.

### Sources and provenance

https://doi.org/10.1109/TAES.2016.140952; https://doi.org/10.1002/nav.3800020109; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/optimization/_vendored/rectangular_lsap.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/parity/fixtures/cluster_matching_null_v1.json

## Catalog note

Rectangular linear sum assignment ported from SciPy 1.18.1 scipy.optimize.linear_sum_assignment (Crouse shortest augmenting path, BSD-3-Clause, cpp/src/core/optimization/_vendored), with SciPy tie order and exact 192-bit fixed-point duals, so the result is an exact optimum; rule-13 numerical domain. Reference gate: parity/generators/cluster_matching_null_v1.py -> parity/fixtures/cluster_matching_null_v1.json, cpp/tests/test_cluster_matching_null.cpp.


_See also_: [methods index](index.md).