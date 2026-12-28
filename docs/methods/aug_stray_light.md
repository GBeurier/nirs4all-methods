# `aug_stray_light` — Stray-light distortion in transmittance space

_Group_: **Augmentation** · _C ABI_: `n4m_augmentation_stray_light_*`

## Description

Stray-light edge artifact.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `stray_light_fraction` | `double` | `0.001` | Proportion of background optical signal before amplification at the edges. Minimum `0.0`. |
| `edge_enhancement` | `double` | `2.0` | Multiplier governing the extra stray light near the axis boundaries. |
| `edge_width` | `double` | `0.1` | Fraction of channels at each end where stray light is enhanced. Minimum `0.0`. Maximum `0.5`. |
| `include_peak_truncation` | `bool` | `true` | Further compress bands whose input absorbance exceeds the peak threshold. |
| `seed` | `int` (optional) | `0` | Seed that makes random draws reproducible. Minimum `0`. |

A parameter that a call leaves unset (`None` in Python, `NULL` in R) takes the default of this table.

## API and bindings

**C ABI (ABI 2):** [`n4m_augmentation_stray_light_apply`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/instrument.h#L73) · [`n4m_augmentation_stray_light_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/instrument.h#L66) · [`n4m_augmentation_stray_light_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/instrument.h#L78). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`StrayLight(*, stray_light_fraction=0.001, edge_enhancement=2, edge_width=0.1, include_peak_truncation=True, seed=None)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L1583).

```python
from n4m.roles import StrayLight

X_aug = StrayLight().augment(X_train)
```

Use one sample per row.

**R (source-verified):** [`n4m_stray_light(stray_light_fraction = 0.001, edge_enhancement = 2.0, edge_width = 0.1, include_peak_truncation = TRUE, seed = NULL)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L753).

```r
library(n4m)
spec <- n4m_stray_light()
augmented <- n4m_augment(spec, X_train)
```

Use training spectra only.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
result = n4m.procedure('augmentation.edge_artifacts.stray_light', X_train);
```

Use training spectra only.

**JavaScript / WASM (source-verified):** [`StrayLight.augment(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L1565).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const X_aug = new n4m.StrayLight().augment(X_train);
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, run_procedure};

let ctx = Context::new()?;
let id = "augmentation.edge_artifacts.stray_light";
let inputs = FitInputs::new(x);
let result = run_procedure(&ctx, id, None, &inputs)?;
let augmented = result.double_matrix("X")?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row.

## Explanations

### Bibliographic source

No canonical publication defines this edge-enhanced profile. The physical mixing equation is standard, while its wavelength profile and optional truncation are source-defined.

### Mathematical principle

Convert absorbance $A$ to transmittance $T=10^{-A}$, form an edge-enhanced stray fraction $s(\lambda)$, compute $T_{obs}=(T+s)/(1+s)$, and return $A'=-\log_{10}T_{obs}$. `edge_width` and `edge_enhancement` shape $s$; optional peak truncation models loss of high absorbance.

### Appropriate uses

Testing nonlinear absorbance compression caused by out-of-band or internal stray light.

### Limits and validation

Input is assumed to be base-10 absorbance. Applying the formula directly to reflectance, transmittance, derivatives, or standardized data is not physically meaningful.

### Implementation

Python role API `n4m.augmentation.instrument.StrayLightAugmenter`; ABI 2 family `n4m_augmentation_stray_light_{create,apply,destroy}`.

The ABI-2 implementation is the `n4m_augmentation_stray_light_*` lifecycle in libn4m.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/augmentation/edge_artifacts/stray_light.h

## Qualification

No published implementation verified.


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)