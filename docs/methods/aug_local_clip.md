# `aug_local_clip` — Random local 90th-percentile clipping

_Group_: **Augmentation** · _C ABI_: `n4m_augmentation_local_clip_*`

## Description

Simulate localized detector saturation by clipping the highest intensities within random bands.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_regions` | `int` | `1` | Number of affected regions drawn per spectrum. Minimum `0`. |
| `width_lo` | `int` | `5` | Lower sampled width in channels. Minimum `1`. |
| `width_hi` | `int` | `15` | Exclusive upper sampled width in channels. Minimum `1`. |
| `seed` | `int` (optional) | `0` | Seed that makes random draws reproducible. Minimum `0`. |

A parameter that a call leaves unset (`None` in Python, `NULL` in R) takes the default of this table.

## API and bindings

**C ABI:** [`n4m_augmentation_local_clip_apply`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/spectral.h#L88) · [`n4m_augmentation_local_clip_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/spectral.h#L83) · [`n4m_augmentation_local_clip_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/spectral.h#L91). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`LocalClip(*, n_regions=1, width_lo=5, width_hi=15, seed=None)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L2394).

```python
from n4m.roles import LocalClip

X_aug = LocalClip().augment(X_train)
```

Use one sample per row.

**R (source-verified):** [`n4m_local_clip(n_regions = 1L, width_lo = 5L, width_hi = 15L, seed = NULL)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L901).

```r
library(n4m)
spec <- n4m_local_clip()
augmented <- n4m_augment(spec, X_train)
```

Use training spectra only.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
result = n4m.procedure('augmentation.spectral.local_clip', X_train);
```

Use training spectra only.

**JavaScript / WASM (source-verified):** [`LocalClip.augment(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L2466).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const X_aug = new n4m.LocalClip().augment(X_train);
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, run_procedure};

let ctx = Context::new()?;
let id = "augmentation.spectral.local_clip";
let inputs = FitInputs::new(x);
let result = run_procedure(&ctx, id, None, &inputs)?;
let augmented = result.double_matrix("X")?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row.

## Explanations

### Bibliographic source

No canonical paper specifies this saturation heuristic. Its fixed 90th-percentile rule is defined by the native implementation.

### Mathematical principle

Compute the linearly interpolated 90th percentile inside each region and cap values above it. This applies to negative intensities too.

For centre $c$, width $w$ and $p$ channels, set $l=c-\lfloor w/2\rfloor$. Use $[\max(0,l),\min(p,l+w))$. Odd widths keep all $w$ channels away from the edges. Cap each value at the 90th percentile of the clipped region. A single-channel region is unchanged.

### Appropriate uses

Simulate localized detector saturation by clipping the highest intensities within random bands.

### Limits and validation

Use to probe calibration sensitivity to local saturation. The cutoff follows the intensities in the chosen region, so it is a stress test of truncation rather than a fixed detector limit.

### Implementation

The calculation is implemented in `cpp/src/core/augmentation/spectral/local_clip.c`. No published implementation was verified for this procedure.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/augmentation/spectral/local_clip.h


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)