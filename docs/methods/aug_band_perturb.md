# `aug_band_perturb` — Local band gain-and-offset perturbation

_Group_: **Augmentation** · _C ABI_: `n4m_augmentation_band_perturb_*`

## Description

Model sensitivity and baseline changes affecting a limited wavelength region.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_bands` | `int` | `3` | Number of contiguous wavelength regions eligible for the spectral perturbation. Minimum `0`. |
| `bw_lo` | `int` | `5` | Minimum sampled perturbation width in channels. Minimum `1`. |
| `bw_hi` | `int` | `15` | Exclusive upper width in channels. It must exceed bw_lo. Minimum `1`. |
| `gain_lo` | `double` | `0.9` | Lower edge of the range of multiplicative gains. |
| `gain_hi` | `double` | `1.1` | Upper edge of the range of multiplicative gains. |
| `offset_lo` | `double` | `-0.01` | Lower edge of the range of additive offsets. |
| `offset_hi` | `double` | `0.01` | Upper bound on the additive intensity shift of a selected band. |
| `seed` | `int` (optional) | `0` | Seed that makes random draws reproducible. Minimum `0`. |
| `variation_scope` | `enum` | `"sample"` | Draw independently per spectrum or share one random realization across the batch. Values are `sample`, `batch`. |

A parameter that a call leaves unset (`None` in Python, `NULL` in R) takes the default of this table.

## API and bindings

**C ABI:** [`n4m_augmentation_band_perturb_apply`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/spectral.h#L26) · [`n4m_augmentation_band_perturb_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/spectral.h#L19) · [`n4m_augmentation_band_perturb_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/spectral.h#L29). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`BandPerturb(*, n_bands=3, bw_lo=5, bw_hi=15, gain_lo=0.9, gain_hi=1.1, offset_lo=-0.01, offset_hi=0.01, seed=None, variation_scope='sample')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L2295).

```python
from n4m.roles import BandPerturb

X_aug = BandPerturb().augment(X_train)
```

Use one sample per row.

**R (source-verified):** [`n4m_band_perturb(n_bands = 3L, bw_lo = 5L, bw_hi = 15L, gain_lo = 0.9, gain_hi = 1.1, offset_lo = -0.01, offset_hi = 0.01, seed = NULL, variation_scope = "sample")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L881).

```r
library(n4m)
spec <- n4m_band_perturb()
augmented <- n4m_augment(spec, X_train)
```

Use training spectra only.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
result = n4m.procedure('augmentation.spectral.band_perturb', X_train);
```

Use training spectra only.

**JavaScript / WASM (source-verified):** [`BandPerturb.augment(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L2365).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const X_aug = new n4m.BandPerturb().augment(X_train);
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, run_procedure};

let ctx = Context::new()?;
let id = "augmentation.spectral.band_perturb";
let inputs = FitInputs::new(x);
let result = run_procedure(&ctx, id, None, &inputs)?;
let augmented = result.double_matrix("X")?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row.

## Explanations

### Bibliographic source

No canonical paper specifies this bandwise affine perturbation. It is a native spectral corruption heuristic related to offset/gain augmentation.

### Mathematical principle

Apply an affine perturbation independently in each drawn wavelength band.

For centre $c$, width $w$ and $p$ channels, set $l=c-\lfloor w/2\rfloor$. Use $[\max(0,l),\min(p,l+w))$. Odd widths keep all $w$ channels away from the edges. Draw the gain $g$ and offset $a$ uniformly from their respective ranges. Update each intensity in the band to $gx+a$.

### Appropriate uses

Model sensitivity and baseline changes affecting a limited wavelength region.

### Limits and validation

Overlapping bands compound in draw order. With `variation_scope="batch"`, every spectrum receives the same bands, gains and offsets.

### Implementation

The calculation is implemented in `cpp/src/core/augmentation/spectral/band_perturb.c`. No published implementation was verified for this procedure.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/augmentation/spectral/band_perturb.h


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)