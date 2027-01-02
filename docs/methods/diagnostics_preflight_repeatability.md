# `repeatability` — n4m.metrics.preflight.repeatability

_Namespace_: **`n4m.metrics.preflight`** · _Fully-qualified_: `n4m.metrics.preflight.repeatability` · _Catalog id_: `diagnostics.preflight_repeatability`

## API surface

**C ABI:** [`n4m_preflight_repeatability_compute`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/metrics.h#L121). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`PreflightRepeatability(*, valid_mask=())`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L3434).

```python
from n4m.roles import PreflightRepeatability

result = PreflightRepeatability().run(X, groups=groups)
```

Use one sample per row. Give each row an integer group code.

**R (source-verified):** [`n4m_preflight_repeatability(valid_mask = c())`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1131).

```r
library(n4m)
spec <- n4m_preflight_repeatability()
result <- n4m_run(spec, X, groups = groups)
```

Use one row per sample and one column per feature. Give a group ID for each row.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
aux = struct('groups', groups);
result = n4m.procedure('diagnostics.preflight_repeatability', X, struct(), [], [], aux);
```

Use one row per sample and one column per feature. Give a group ID for each row.

**JavaScript / WASM (source-verified):** [`PreflightRepeatability.run(X, undefined, { groups })`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L3606).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const result = new n4m.PreflightRepeatability().run(X, undefined, { groups });
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row. Give each row an integer group code.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, run_procedure};

let ctx = Context::new()?;
let id = "diagnostics.preflight_repeatability";
let inputs = FitInputs::new(x).groups(&groups);
let result = run_procedure(&ctx, id, None, &inputs)?;
let icc = result.double_matrix("icc")?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. Use one integer group code per row.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `valid_mask` | `int_array` | `[]` | Row-major cell indicators selecting usable measurements. Minimum `0`. Maximum `1`. |

## Explanations

### Bibliographic source

Shrout and Fleiss (1979), Intraclass correlations. https://doi.org/10.1037/0033-2909.86.2.420

### Mathematical principle

Pool within-group squared deviations using the residual degrees of freedom and report the intraclass correlation for balanced complete groups. For $r$ repeats and between and within mean squares $B,W$, the intraclass correlation is $(B-W)/(B+(r-1)W)$.

### Appropriate uses

Assess repeated acquisitions at each wavelength before averaging replicates.

### Limits and validation

For balanced complete groups the one-way intraclass correlation is ICC(1,1). Unbalanced groups give a missing ICC (NaN, status 2). Use `diagnostics.variance_components` for unbalanced designs.

### Implementation

The generic procedure calls the same native kernel as the dedicated Preflight operation. Measure within-sample scatter separately from variability between physical samples.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_preflight.cpp

## Qualification

The primary reference uses NumPy within-group sum of squares and pooled standard deviation (composed stock primitives).
Balanced triplicates, pooled standard deviation and ICC.

Identical replicates with distinct group means give pooled within-group SD zero and ICC one. This checks the repeatability component of the preflight protocol.

Exact discrete results and the declared floating-point budget.
`bindings/python/tests/test_s17b_analytic_witnesses.py:test_identical_replicates_have_unit_icc`

## Catalog note

Generic procedure for n4m_preflight_repeatability_compute.


_See also_: [methods index](index.md).