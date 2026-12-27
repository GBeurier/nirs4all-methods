# `split_systematic_circular` — Systematic circular sampling over sorted targets

_Group_: **Splitters** · _C ABI_: `n4m_model_selection_systematic_circular_*`

## Description

Systematic circular split over sorted or ordered targets.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `test_size` | `double` | `0.25` | Fraction of observations assigned to the held-out partition. Minimum `0.0`. Maximum `1.0`. |
| `seed` | `int` (optional) | `0` | Seed that makes random draws reproducible. Minimum `0`. |

A parameter that a call leaves unset (`None` in Python, `NULL` in R) takes the default of this table.

## API and bindings

**C ABI (ABI 2):** [`n4m_model_selection_systematic_circular_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/model_selection.h#L162) · [`n4m_model_selection_systematic_circular_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/model_selection.h#L164) · [`n4m_model_selection_systematic_circular_split`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/model_selection.h#L166). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`SystematicCircular(*, test_size=0.25, seed=None)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L9318).

```python
from n4m.roles import SystematicCircular

folds = list(SystematicCircular().split(X, y))
```

Use one sample per row. Put the corresponding measured responses in y.

**R (source-verified):** [`n4m_systematic_circular(test_size = 0.25, seed = NULL)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L2165).

```r
library(n4m)
spec <- n4m_systematic_circular()
folds <- n4m_split(spec, X, y = y)
```

Use one row per sample and one column per feature. Match the response to the sample rows.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
result = n4m.procedure('splitters.systematic_circular', X, struct(), [], y);
folds = result.folds;  % Add 1 to train and test indices before indexing X.
```

Use one row per sample and one column per feature. Match the response to the sample rows.

**JavaScript / WASM (source-verified):** [`SystematicCircular.split(X, y)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L10060).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const folds = new n4m.SystematicCircular().split(X, y);
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row. Put the corresponding measured responses in y.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, run_procedure};

let ctx = Context::new()?;
let id = "splitters.systematic_circular";
let inputs = FitInputs::new(x).y(y);
let result = run_procedure(&ctx, id, None, &inputs)?;
let folds = result.folds()?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. y holds the corresponding measured responses.

## Explanations

### Bibliographic source

No canonical paper defines this exact rotate-and-systematically-sample implementation. It is an internal systematic sampling heuristic whose seeded offset and rounding rules are source-defined.

### Mathematical principle

Sort sample indices by y, draw a seeded circular offset, rotate that order, and choose `n_train` positions at approximately equal spacing $step=n/n_{train}$ using rounded $step\,i$. The remaining rotated positions form the test set. Both returned index arrays retain their order from the rotated sequence.

### Appropriate uses

Spreading calibration samples across the ordered response range without bin boundaries.

### Limits and validation

It uses y and therefore is inappropriate for a blind final test. Periodic ordering and rounding can create structure; ties are resolved by sorting behavior, and multicolumn y is rejected. The current Python binding requires y as `(n_samples, 1)` because its generic 1-D promotion creates the wrong orientation.

### Implementation

Python role API `n4m.model_selection.splitters.SystematicCircular`; binding class `SystematicCircularSplitter`; ABI 2 family `n4m_model_selection_systematic_circular_{create,split,destroy}`.

The ABI-2 implementation is the `n4m_model_selection_systematic_circular_*` lifecycle in libn4m.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/splitters/systematic_circular.h

## Qualification

No published implementation verified.


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)