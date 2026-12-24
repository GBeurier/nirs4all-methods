# `aug_channel_dropout` — Independent spectral-channel dropout

_Group_: **Augmentation** · _C ABI_: `n4m_augmentation_channel_dropout_*`

## Description

Randomly drop individual wavelength channels.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `dropout_prob` | `double` | `0.05` | Probability that an individual channel is replaced. Minimum `0.0`. Maximum `1.0`. |
| `mode` | `enum` | `"zero"` | Replace dropped channels by zero or by interpolation between retained neighbours. Values are `zero`, `interp`. |
| `seed` | `int` (optional) | `0` | Seed that makes random draws reproducible. Minimum `0`. |

A parameter that a call leaves unset (`None` in Python, `NULL` in R) takes the default of this table.

## API and bindings

**C ABI (ABI 2):** [`n4m_augmentation_channel_dropout_apply`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/spectral.h#L47) · [`n4m_augmentation_channel_dropout_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/spectral.h#L42) · [`n4m_augmentation_channel_dropout_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/spectral.h#L50). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`ChannelDropout(*, dropout_prob=0.05, mode='zero', seed=None)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L2262).

```python
from n4m.roles import ChannelDropout

X_aug = ChannelDropout().augment(X_train)
```

Use one sample per row.

**R (source-verified):** [`n4m_channel_dropout(dropout_prob = 0.05, mode = "zero", seed = NULL)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L853).

```r
library(n4m)
spec <- n4m_channel_dropout()
augmented <- n4m_augment(spec, X_train)
```

Use training spectra only.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
result = n4m.procedure('augmentation.spectral.channel_dropout', X_train);
```

Use training spectra only.

**JavaScript / WASM (source-verified):** [`ChannelDropout.augment(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L2331).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const X_aug = new n4m.ChannelDropout().augment(X_train);
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, run_procedure};

let ctx = Context::new()?;
let id = "augmentation.spectral.channel_dropout";
let inputs = FitInputs::new(x);
let result = run_procedure(&ctx, id, None, &inputs)?;
let augmented = result.double_matrix("X")?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row.

## Explanations

### Bibliographic source

No canonical NIR publication defines this cellwise dropout. The exact mask and replacement rules are implementation-defined.

### Mathematical principle

Each cell is marked independently with probability `dropout_prob`. Marked values are either set to zero or linearly interpolated from surviving channel indices in that row. The latter uses endpoint values beyond the first or last survivor.

### Appropriate uses

Simulating sporadic dead pixels/channels and discouraging reliance on single wavelengths.

### Limits and validation

Real sensor failures are often persistent or contiguous rather than IID. If too few channels survive, interpolation becomes poorly informative; zero mode is representation-dependent.

### Implementation

Python role API `n4m.augmentation.spectral.ChannelDropout`; ABI 2 family `n4m_augmentation_channel_dropout_{create,apply,destroy}`.

The ABI-2 implementation is the `n4m_augmentation_channel_dropout_*` lifecycle in libn4m.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/augmentation/spectral/channel_dropout.h

## Qualification

Primary reference: albumentations.PixelDropout 2.0.8.
Zero replacement on two-dimensional uint8 image values mapped losslessly to float64, p=1, drop_value=0, shared PCG64 seed. Native linear interpolation has no matching PixelDropout mode.

3 cases, exact spectra and masks.
`benchmarks/cross_binding/tests/test_published_spectral_augmentation.py:test_channel_dropout`


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)