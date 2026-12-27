# `aug_linear_drift` — Random affine baseline drift

_Group_: **Augmentation** · _C ABI_: `n4m_augmentation_linear_drift_*`

## Description

Add random offset and linear slope drift.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `offset_min` | `double` | `-0.05` | Smallest additive offset drawn for an entire spectrum. |
| `offset_max` | `double` | `0.05` | Largest additive offset drawn for an entire spectrum. |
| `slope_min` | `double` | `-0.01` | Lowest tilt per channel used in generating additive linear drift. |
| `slope_max` | `double` | `0.01` | Highest tilt per channel used in generating additive linear drift. |
| `seed` | `int` (optional) | `0` | Seed that makes random draws reproducible. Minimum `0`. |
| `distribution` | `enum` | `"uniform"` | Law of the random draws. The parameters of the other law are not used. Values are `uniform`, `normal`. |
| `offset_mean` | `double` | `0.0` | Mean of the normal offsets. |
| `offset_std` | `double` | `0.025` | Standard deviation of the normal offsets. Minimum `0.0`. |
| `slope_mean` | `double` | `0.0` | Mean of the normal slopes. |
| `slope_std` | `double` | `0.005` | Standard deviation of the normal slopes. Minimum `0.0`. |

A parameter that a call leaves unset (`None` in Python, `NULL` in R) takes the default of this table.

## API and bindings

**C ABI (ABI 2):** [`n4m_augmentation_linear_drift_apply`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/drift.h#L21) · [`n4m_augmentation_linear_drift_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/drift.h#L15) · [`n4m_augmentation_linear_drift_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/drift.h#L20). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`LinearDrift(*, offset_min=-0.05, offset_max=0.05, slope_min=-0.01, slope_max=0.01, seed=None, distribution='uniform', offset_mean=0, offset_std=0.025, slope_mean=0, slope_std=0.005)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L1341).

```python
from n4m.roles import LinearDrift

X_aug = LinearDrift().augment(X_train)
```

Use one sample per row.

**R (source-verified):** [`n4m_linear_drift(offset_min = -0.05, offset_max = 0.05, slope_min = -0.01, slope_max = 0.01, seed = NULL, distribution = "uniform", offset_mean = 0.0, offset_std = 0.025, slope_mean = 0.0, slope_std = 0.005)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L713).

```r
library(n4m)
spec <- n4m_linear_drift()
augmented <- n4m_augment(spec, X_train)
```

Use training spectra only.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
result = n4m.procedure('augmentation.drift.linear_drift', X_train);
```

Use training spectra only.

**JavaScript / WASM (source-verified):** [`LinearDrift.augment(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L1338).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const X_aug = new n4m.LinearDrift().augment(X_train);
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, run_procedure};

let ctx = Context::new()?;
let id = "augmentation.drift.linear_drift";
let inputs = FitInputs::new(x);
let result = run_procedure(&ctx, id, None, &inputs)?;
let augmented = result.double_matrix("X")?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row.

## Explanations

### Bibliographic source

No unique paper defines this augmenter. Additive offset and slope perturbation is a spectroscopy augmentation pattern used by Bjerrum et al. (2017), arXiv:1710.01927 (https://arxiv.org/abs/1710.01927).

### Mathematical principle

For spectrum $i$, draw $a_i\sim U(a_{min},a_{max})$ and $b_i\sim U(b_{min},b_{max})$, then set $X'_{ij}=X_{ij}+a_i+b_i(j-\bar j)$. Centering the implicit channel index makes `offset_*` the drift at the spectral midpoint and `slope_*` the per-index gradient. With `distribution=normal`, $a_i$ and $b_i$ are normal with the means and standard deviations of the `_mean` and `_std` parameters.

### Appropriate uses

Robustness to baseline displacement and linear tilt between acquisitions.

### Limits and validation

The ABI uses channel index, not physical wavelength. Consequently the same slope parameter has a different physical meaning after resampling or cropping.

### Implementation

Python role API `n4m.augmentation.drift.LinearBaselineDrift`; ABI 2 family `n4m_augmentation_linear_drift_{create,apply,destroy}`.

The ABI-2 implementation is the `n4m_augmentation_linear_drift_*` lifecycle in libn4m.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/augmentation/drift/linear_drift.h; https://arxiv.org/abs/1710.01927

## Qualification

Primary reference: chemotools.augmentation.ScatterShift 0.0.0+c7a53094c3.
Order 1, gain one, symmetric polynomial coefficients with common scale s, at least two channels. Replay each row's offset and slope using equal lower and upper bounds. Convert the normalized slope by 2/(p-1).

- Secondary: numpy.random.Generator normal offsets and slopes, and a centered line 2.4.6 (`equivalent-on-domain`). distribution=normal with the same PCG64 seed and a wavelength axis.

2 cases, maximum absolute 4.44e-16 and relative 6.74e-15.
`benchmarks/cross_binding/tests/test_published_spectral_augmentation.py:test_scatter_shift`


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)