# `aug_random_x_op` — Independent random elementwise arithmetic

_Group_: **Augmentation** · _C ABI_: `n4m_augmentation_random_x_op_*`

## Description

Random element-wise multiply/add/subtract operation.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `op_kind` | `enum` | `"multiply"` | Add, subtract, or multiply intensities by the sampled operand. Values are `multiply`, `add`, `subtract`. |
| `operator_range_min` | `double` | `0.97` | Lower bound on amplitudes or gains drawn for the perturbation. |
| `operator_range_max` | `double` | `1.03` | Upper bound on amplitudes or gains drawn for the perturbation. |
| `seed` | `int` (optional) | `0` | Seed that makes random draws reproducible. Minimum `0`. |
| `arithmetic` | `enum` | `"float64"` | The float64 profile retains double precision. The float32 profile rounds both operands and the clipped output to binary32. Values are `float64`, `float32`. |

A parameter that a call leaves unset (`None` in Python, `NULL` in R) takes the default of this table.

## API and bindings

**C ABI (ABI 2):** [`n4m_augmentation_random_x_op_apply`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/mixup.h#L54) · [`n4m_augmentation_random_x_op_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/mixup.h#L48) · [`n4m_augmentation_random_x_op_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/mixup.h#L57). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`RandomXOp(*, op_kind='multiply', operator_range_min=0.97, operator_range_max=1.03, seed=None, arithmetic='float64')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L1887).

```python
from n4m.roles import RandomXOp

X_aug = RandomXOp().augment(X_train)
```

Use one sample per row.

**R (source-verified):** [`n4m_random_x_op(op_kind = "multiply", operator_range_min = 0.97, operator_range_max = 1.03, seed = NULL, arithmetic = "float64")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L795).

```r
library(n4m)
spec <- n4m_random_x_op()
augmented <- n4m_augment(spec, X_train)
```

Use training spectra only.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
result = n4m.procedure('augmentation.random.random_x_op', X_train);
```

Use training spectra only.

**JavaScript / WASM (source-verified):** [`RandomXOp.augment(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L1928).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const X_aug = new n4m.RandomXOp().augment(X_train);
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, run_procedure};

let ctx = Context::new()?;
let id = "augmentation.random.random_x_op";
let inputs = FitInputs::new(x);
let result = run_procedure(&ctx, id, None, &inputs)?;
let augmented = result.double_matrix("X")?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row.

## Explanations

### Bibliographic source

No canonical paper defines this operator. It is a deliberately simple internal perturbation baseline; the native source is the algorithmic specification.

### Mathematical principle

Draw one operand $u_{ij}\sim U(r_{min},r_{max})$ per cell and apply the selected `op_kind`: $X'_{ij}=X_{ij}u_{ij}$, $X_{ij}+u_{ij}$, or $X_{ij}-u_{ij}$. Results are clipped to the finite float32 range. The default uses binary64 arithmetic. `arithmetic=float32` quantizes both operands and the clipped result to binary32 and carries the result in the role's F64 output.

### Appropriate uses

A generic sensitivity baseline for small unstructured amplitude perturbations.

### Limits and validation

Independent per-channel operands usually lack spectroscopic smoothness. Float32 clipping is a parity behavior, not an instrument saturation model.

### Implementation

Use `n4m.roles.RandomXOp` in Python or `n4m_random_x_op` in R to select `arithmetic`. The Python `RandomXOperation` wrapper uses the fixed-signature C ABI.

The ABI-2 implementation is the `n4m_augmentation_random_x_op_*` lifecycle in libn4m.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/augmentation/random/random_x_op.h

## Qualification

Primary reference: imgaug.augmenters.AddElementwise 0.4.0.
imgaug AddElementwise 0.4.0 with continuous Uniform on finite float32 images in NumPy 1.26.4. Replay captured binary32 operands with equal native bounds per cell, op_kind=add and arithmetic=float32.

Both profiles agree exactly at elementwise atol 1e-12 + rtol 1e-10 using direct role output.
`benchmarks/cross_binding/tests/test_published_spectral_augmentation.py:test_random_x_op`


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)