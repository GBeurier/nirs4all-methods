# `aug_band_mask` — Random contiguous-band masking

_Group_: **Augmentation** · _C ABI_: `n4m_augmentation_band_mask_*`

## Description

Simulate loss of contiguous wavelength regions to test sensitivity to missing bands.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_bands_lo` | `int` | `1` | Lower bound on the number of masked bands per row. Minimum `0`. |
| `n_bands_hi` | `int` | `3` | Inclusive upper bound on the number of masked bands per row. Minimum `0`. |
| `bw_lo` | `int` | `5` | Lower sampled band width in channels. Minimum `1`. |
| `bw_hi` | `int` | `15` | Exclusive upper width in channels. It must exceed bw_lo. Minimum `1`. |
| `mode` | `enum` | `"zero"` | Replacement value for channels in a masked interval. Values are `zero`, `interp`. |
| `seed` | `int` (optional) | `0` | Seed that makes random draws reproducible. Minimum `0`. |

A parameter that a call leaves unset (`None` in Python, `NULL` in R) takes the default of this table.

## API and bindings

**C ABI:** [`n4m_augmentation_band_mask_apply`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/spectral.h#L37) · [`n4m_augmentation_band_mask_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/spectral.h#L31) · [`n4m_augmentation_band_mask_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/spectral.h#L40). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`BandMask(*, n_bands_lo=1, n_bands_hi=3, bw_lo=5, bw_hi=15, mode='zero', seed=None)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L2258).

```python
from n4m.roles import BandMask

X_aug = BandMask().augment(X_train)
```

Use one sample per row.

**R (source-verified):** [`n4m_band_mask(n_bands_lo = 1L, n_bands_hi = 3L, bw_lo = 5L, bw_hi = 15L, mode = "zero", seed = NULL)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L877).

```r
library(n4m)
spec <- n4m_band_mask()
augmented <- n4m_augment(spec, X_train)
```

Use training spectra only.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
result = n4m.procedure('augmentation.spectral.band_mask', X_train);
```

Use training spectra only.

**JavaScript / WASM (source-verified):** [`BandMask.augment(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L2320).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const X_aug = new n4m.BandMask().augment(X_train);
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, run_procedure};

let ctx = Context::new()?;
let id = "augmentation.spectral.band_mask";
let inputs = FitInputs::new(x);
let result = run_procedure(&ctx, id, None, &inputs)?;
let augmented = result.double_matrix("X")?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row.

## Explanations

### Bibliographic source

No single spectroscopy paper defines this operator. It is analogous to structured feature dropout, with exact band sampling defined by the native source.

### Mathematical principle

For each spectrum draw a count from `n_bands_lo` through `n_bands_hi` inclusive. Draw centres and integer widths from `bw_lo` up to but excluding `bw_hi`. Replace each band by zeros or linear interpolation.

For centre $c$, width $w$ and $p$ channels, set $l=c-\lfloor w/2\rfloor$. Use $[\max(0,l),\min(p,l+w))$. Odd widths keep all $w$ channels away from the edges.

### Appropriate uses

Simulate loss of contiguous wavelength regions to test sensitivity to missing bands.

### Limits and validation

Testing whether a model survives missing or corrupted contiguous wavelength regions.

Zero is not a neutral absorbance for every representation, while interpolation can create unrealistically straight segments. Edge clipping and band overlap mean realized masked width may be below the requested sum.

### Implementation

The calculation is implemented in `cpp/src/core/augmentation/spectral/band_mask.c`. No published implementation was verified for this procedure.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/augmentation/spectral/band_mask.h


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)