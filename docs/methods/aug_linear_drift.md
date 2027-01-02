# `aug_linear_drift` — Random affine baseline drift

_Group_: **Augmentation** · _C ABI_: `n4m_augmentation_linear_drift_*`

## Description

Test sensitivity to additive offset and linear baseline tilt across the channel grid.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `offset_min` | `double` | `-0.05` | Smallest additive offset drawn for an entire spectrum. |
| `offset_max` | `double` | `0.05` | Largest additive offset drawn for an entire spectrum. |
| `slope_min` | `double` | `-0.01` | Lower slope bound per axis unit or per channel. |
| `slope_max` | `double` | `0.01` | Upper slope bound per axis unit or per channel. |
| `seed` | `int` (optional) | `0` | Seed that makes random draws reproducible. Minimum `0`. |
| `distribution` | `enum` | `"uniform"` | Law of the random draws. The parameters of the other law are not used. Values are `uniform`, `normal`. |
| `offset_mean` | `double` | `0.0` | Mean of the normal offsets. |
| `offset_std` | `double` | `0.025` | Standard deviation of the normal offsets. Minimum `0.0`. |
| `slope_mean` | `double` | `0.0` | Mean of the normal slopes. |
| `slope_std` | `double` | `0.005` | Standard deviation of the normal slopes. Minimum `0.0`. |

A parameter that a call leaves unset (`None` in Python, `NULL` in R) takes the default of this table.

## API and bindings

**C ABI:** [`n4m_augmentation_linear_drift_apply`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/drift.h#L21) · [`n4m_augmentation_linear_drift_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/drift.h#L15) · [`n4m_augmentation_linear_drift_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/drift.h#L20). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`LinearDrift(*, offset_min=-0.05, offset_max=0.05, slope_min=-0.01, slope_max=0.01, seed=None, distribution='uniform', offset_mean=0, offset_std=0.025, slope_mean=0, slope_std=0.005)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L1335).

```python
from n4m.roles import LinearDrift

X_aug = LinearDrift().augment(X_train)
```

Use one sample per row.

**R (source-verified):** [`n4m_linear_drift(offset_min = -0.05, offset_max = 0.05, slope_min = -0.01, slope_max = 0.01, seed = NULL, distribution = "uniform", offset_mean = 0.0, offset_std = 0.025, slope_mean = 0.0, slope_std = 0.005)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L735).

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

**JavaScript / WASM (source-verified):** [`LinearDrift.augment(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L1332).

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

Each row receives a random offset and slope. The default draws are independent and uniform. For normal draws specify their means and standard deviations.

For axis coordinate $u_j$ or channel index $j$ if no axis is given, return $x_j+a+b(u_j-\bar u)$. The offset $a$ applies at the mean coordinate. The slope $b$ is in intensity units per axis unit or per channel.

### Appropriate uses

Test sensitivity to additive offset and linear baseline tilt across the channel grid.

### Limits and validation

Choose slope limits for the span of the axis. With uniform defaults, the standard deviation of the tilt at either end is about 2.0 intensity units for 700 channels or 4.0 for evenly spaced wavelengths from 1100 to 2500 nm.

### Implementation

The calculation is implemented in `cpp/src/core/augmentation/drift/linear_drift.c`.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/augmentation/drift/linear_drift.h; https://arxiv.org/abs/1710.01927

## Qualification

Comparison with [chemotools.augmentation.ScatterShift 0.0.0+c7a53094c3](https://github.com/paucablop/chemotools/blob/c7a53094c3b4ec789e3e4985c5bea95870426298/chemotools/augmentation/_scatter_shift.py).

The comparison uses at least two channels, unit gain and equal symmetric bounds for the offset and slope. The slope on the normalized axis is multiplied by $2/(p-1)$ for a spectrum of width $p$.

`benchmarks/cross_binding/tests/test_published_spectral_augmentation.py:test_scatter_shift`


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)