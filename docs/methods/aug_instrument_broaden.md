# `aug_instrument_broaden` — Gaussian instrumental broadening from FWHM

_Group_: **Augmentation** · _C ABI_: `n4m_augmentation_instrument_broaden_*`

## Description

Instrumental spectral broadening via Gaussian convolution.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `fwhm` | `double` | `5.0` | Fixed full width at half maximum in wavelength units. Minimum `0.0`. |
| `use_fwhm_range` | `bool` | `false` | Draw a broadening width from a range instead of using the fixed FWHM. |
| `fwhm_low` | `double` | `3.0` | Lower bound on sampled full width at half maximum in wavelength units. Minimum `0.0`. |
| `fwhm_high` | `double` | `8.0` | Upper bound on drawn full width at half maximum in wavelength units. Minimum `0.0`. |
| `variation_scope` | `enum` | `"sample"` | Draw a separate perturbation for each spectrum or share it across the batch. Values are `sample`, `batch`. |
| `seed` | `int` (optional) | `0` | Seed that makes random draws reproducible. Minimum `0`. |

A parameter that a call leaves unset (`None` in Python, `NULL` in R) takes the default of this table.

## API and bindings

**C ABI (ABI 2):** [`n4m_augmentation_instrument_broaden_apply`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/scattering.h#L90) · [`n4m_augmentation_instrument_broaden_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/scattering.h#L83) · [`n4m_augmentation_instrument_broaden_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/scattering.h#L93). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`InstrumentBroaden(*, fwhm=5, use_fwhm_range=False, fwhm_low=3, fwhm_high=8, variation_scope='sample', seed=None)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L2147).

```python
from n4m.roles import InstrumentBroaden

X_aug = InstrumentBroaden().augment(X_train)
```

Use one sample per row.

**R (source-verified):** [`n4m_instrument_broaden(fwhm = 5.0, use_fwhm_range = FALSE, fwhm_low = 3.0, fwhm_high = 8.0, variation_scope = "sample", seed = NULL)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L841).

```r
library(n4m)
spec <- n4m_instrument_broaden()
augmented <- n4m_augment(spec, X_train)
```

Use training spectra only.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
result = n4m.procedure('augmentation.scattering.instrument_broaden', X_train);
```

Use training spectra only.

**JavaScript / WASM (source-verified):** [`InstrumentBroaden.augment(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L2194).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const X_aug = new n4m.InstrumentBroaden().augment(X_train);
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, run_procedure};

let ctx = Context::new()?;
let id = "augmentation.scattering.instrument_broaden";
let inputs = FitInputs::new(x);
let result = run_procedure(&ctx, id, None, &inputs)?;
let augmented = result.double_matrix("X")?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row.

## Explanations

### Bibliographic source

No single paper defines this implementation; Gaussian line-spread convolution is a standard instrumental-resolution model, with exact kernel construction specified in source.

### Mathematical principle

Convert full width at half maximum to channel standard deviation as $\sigma_p=\mathrm{FWHM}/[2\sqrt{2\ln2}\,\Delta\lambda]$, where $\Delta\lambda$ is the median wavelength step (or 1 without wavelengths), and Gaussian-convolve each row. A fixed FWHM or uniform range may be used per row or batch.

### Appropriate uses

Testing transfer across instruments with different spectral resolution.

### Limits and validation

The line-spread function is assumed Gaussian and stationary. Irregular wavelength grids are summarized by one median step, and broadening cannot sharpen a low-resolution spectrum.

### Implementation

Python role API `n4m.augmentation.scattering.InstrumentalBroadeningAugmenter`; ABI 2 family `n4m_augmentation_instrument_broaden_{create,apply,destroy}`.

The ABI-2 implementation is the `n4m_augmentation_instrument_broaden_*` lifecycle in libn4m.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/augmentation/scattering/instrument_broaden.h

## Qualification

Primary reference: scipy.ndimage.gaussian_filter1d 1.17.1.
Fixed FWHM on a regular unit or 1.5-unit grid. Sigma is FWHM / (spacing * 2 * sqrt(2*log(2))). Use reflect padding and four-sigma truncation.

3 cases, maximum absolute 4.44e-16 and relative 1.87e-13.
`benchmarks/cross_binding/tests/test_published_spectral_augmentation.py:test_instrument_broaden`


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)