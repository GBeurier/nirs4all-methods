# `normalize_loss` — n4m.component_analysis.normalize_loss

_Namespace_: **`n4m.component_analysis`** · _Fully-qualified_: `n4m.component_analysis.normalize_loss` · _Catalog id_: `model_selection.normalize_loss`

## API surface

**C ABI (ABI 2):** [`n4m_component_normalize_loss_v1`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/component_analysis.h#L11). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`NormalizeLoss()`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L3745).

```python
from n4m.roles import NormalizeLoss

result = NormalizeLoss().run(losses, baseline)
```

Match each loss to a positive baseline loss in the same row.

**R (source-verified):** [`n4m_normalize_loss()`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1165).

```r
library(n4m)
spec <- n4m_normalize_loss()
result <- n4m_run(spec, losses, y = baseline)
```

Pair each loss with its positive baseline loss.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
result = n4m.procedure('model_selection.normalize_loss', losses, struct(), [], baseline);
```

Pair each loss with its positive baseline loss.

**JavaScript / WASM (source-verified):** [`NormalizeLoss.run(losses, baseline)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L4001).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const result = new n4m.NormalizeLoss().run(losses, baseline);
```

Use matrices with rows, cols and a row-major Float64Array named data. Match each loss to a positive baseline loss in the same row.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, run_procedure};

let ctx = Context::new()?;
let id = "model_selection.normalize_loss";
let inputs = FitInputs::new(x).y(y);
let result = run_procedure(&ctx, id, None, &inputs)?;
let loss_ratios = result.double_matrix("loss_ratios")?;
```

Represent matrices with n4m::MatrixRef. Use one loss column in x and matched positive baseline losses in y.

**Python function:** [`normalize_loss(values: ArrayLike, baselines: ArrayLike)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/component_analysis.py#L97). Import it with `from n4m.component_analysis import normalize_loss`. It has the parameters of this signature and not those of the table.

### Parameters

This operation has no declared tuning parameters.

## Explanations

### Bibliographic source

The relative-baseline scale is defined by the native protocol at https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/component_analysis.h; this arithmetic utility does not claim a new statistical estimator.

### Mathematical principle

For finite nonnegative loss L and finite strictly positive baseline B, return L/B. Zero loss is valid; zero baseline and overflowing ratios are refused.

### Appropriate uses

Place losses with dataset-dependent units on a dimensionless relative-baseline scale before a separately specified component analysis.

### Limits and validation

Matching, baseline selection and dependence assumptions are host responsibilities. Ratios do not remove baseline uncertainty or establish comparable difficulty, causal effects or independent repeated folds.

### Implementation

ABI 2.22 computes ratios natively into a temporary buffer and commits all outputs only after validation. Python and JS/WASM translate buffers without calculating ratios. Input/output aliases are supported; errors leave outputs unchanged.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_component_analysis.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/component_analysis.h; https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/tests/test_component_analysis.py

## Qualification

The primary reference uses numpy.divide (positive loss baseline) (composed stock primitives).

## Catalog note

Finite nonnegative loss divided by a finite strictly-positive matched baseline. Native calculation, atomic output, no inferred matching or uncertainty. The generic procedure accepts one loss column in X and one baseline column in y. It returns loss_ratios in sample order. An invalid loss, baseline or quotient returns an explicit refusal.


_See also_: [methods index](index.md).