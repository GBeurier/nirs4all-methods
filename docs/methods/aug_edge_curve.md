# `aug_edge_curve` — Smooth detector-edge curvature

_Group_: **Augmentation** · _C ABI_: `n4m_augmentation_edge_curvature_*`

## Description

Simulate smooth baseline curvature concentrated near the ends of the wavelength range.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `curvature_strength` | `double` | `0.02` | Amplitude multiplier for the simulated edge curvature. Minimum `0.0`. |
| `curvature_type` | `enum` | `"random"` | Shape of edge baseline variation, including random choice of shape. Values are `random`, `smile`, `frown`, `asymmetric`. |
| `asymmetry` | `double` | `0.0` | Difference in curvature magnitude between the low and high wavelength ends. |
| `edge_focus` | `double` | `0.7` | Increases the power that concentrates curvature near the boundaries. |
| `seed` | `int` (optional) | `0` | Seed that makes random draws reproducible. Minimum `0`. |

A parameter that a call leaves unset (`None` in Python, `NULL` in R) takes the default of this table.

## API and bindings

**C ABI:** [`n4m_augmentation_edge_curvature_apply`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/instrument.h#L90) · [`n4m_augmentation_edge_curvature_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/instrument.h#L83) · [`n4m_augmentation_edge_curvature_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/instrument.h#L95). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`EdgeCurvature(*, curvature_strength=0.02, curvature_type='random', asymmetry=0, edge_focus=0.7, seed=None)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L1538).

```python
from n4m.roles import EdgeCurvature

X_aug = EdgeCurvature().augment(X_train, axis=axis)
```

Use one sample per row. List wavelengths in column order.

**R (source-verified):** [`n4m_edge_curvature(curvature_strength = 0.02, curvature_type = "random", asymmetry = 0.0, edge_focus = 0.7, seed = NULL)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L757).

```r
library(n4m)
spec <- n4m_edge_curvature()
augmented <- n4m_augment(spec, X_train, axis = wavelengths)
```

Use training spectra only. Supply increasing wavelengths in nm.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
aux = struct('axis', wavelengths);
result = n4m.procedure('augmentation.edge_artifacts.edge_curvature', X_train, struct(), [], [], aux);
```

Use training spectra only. Supply increasing wavelengths in nm.

**JavaScript / WASM (source-verified):** [`EdgeCurvature.augment(X_train, axis)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L1523).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const X_aug = new n4m.EdgeCurvature().augment(X_train, axis);
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row. List wavelengths in column order.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, run_procedure};

let ctx = Context::new()?;
let id = "augmentation.edge_artifacts.edge_curvature";
let inputs = FitInputs::new(x).axis(&wavelengths);
let result = run_procedure(&ctx, id, None, &inputs)?;
let augmented = result.double_matrix("X")?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. Give wavelengths in nm in column order.

## Explanations

### Bibliographic source

No canonical paper defines the smile/frown/asymmetric templates. They are internal edge-response heuristics with formulas fixed by the native source.

### Mathematical principle

Normalize the wavelength span to [0, 1]. Choose a smile, a frown or an asymmetric curve. Only the asymmetric curve uses `asymmetry`. Its sign is random.

Map wavelength to $u=(\lambda-\lambda_{\min})/(\lambda_{\max}-\lambda_{\min})$. Let $q=2+2f$ for focus $f$ and $a$ be curvature strength. Smile and frown add $\pm2a|u-0.5|^q$. Asymmetric curvature chooses a sign and multiplies $a|u-0.5|^q$ by $1+h$ on the left and $1-h$ on the right, with uniform jitter from −0.2 to 0.2 added to the asymmetry $h$ clipped to $[-1,1]$. A common factor $1+0.1Z$, $Z\sim N(0,1)$, scales the row perturbation.

### Appropriate uses

Simulate smooth baseline curvature concentrated near the ends of the wavelength range.

### Limits and validation

Supply a finite axis in increasing or decreasing order. At the default focus and strength a smile adds about 0.0038 intensity units at each end before random scaling.

### Implementation

The calculation is implemented in `cpp/src/core/augmentation/edge_artifacts/edge_curvature.c`. No published implementation was verified for this procedure.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/augmentation/edge_artifacts/edge_curvature.h


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)