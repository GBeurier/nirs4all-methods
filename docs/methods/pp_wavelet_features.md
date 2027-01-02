# `pp_wavelet_features` — Multilevel wavelet summary features

_Group_: **Augmentation** · _C ABI_: `n4m_transform_wavelet_features_*`

## Description

Describe each spectrum by compact statistics of its features at several scales.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `family` | `enum` | `"haar"` | Filter family. The db2 filter is the four-tap Daubechies wavelet with two vanishing moments. Values are `haar`, `db4`, `sym4`, `coif1`, `db2`. |
| `mode` | `enum` | `"periodization"` | Boundary extension. Reflect mirrors about the endpoint sample while symmetric repeats it. Values are `periodization`, `symmetric`, `zero`, `reflect`. |
| `max_level` | `int` | `3` | Maximum number of wavelet decomposition stages to retain, subject to filter and data width. Minimum `1`. |
| `entropy` | `enum` | `"energy"` | Entropy is emitted for every band. Choose normalized-energy entropy or ten-bin histogram entropy. Values are `energy`, `histogram`. |
| `n_coeffs_per_level` | `int` | `0` | Append this many signed coefficients by decreasing magnitude to each band summary. Zero padding fills short bands. Minimum `0`. |

## API and bindings

**C ABI:** [`n4m_transform_wavelet_features_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/wavelet.h#L80) · [`n4m_transform_wavelet_features_create_ex`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/wavelet.h#L85) · [`n4m_transform_wavelet_features_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/wavelet.h#L91) · [`n4m_transform_wavelet_features_output_cols`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/wavelet.h#L93) · [`n4m_transform_wavelet_features_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/wavelet.h#L96). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`WaveletFeatures(*, family='haar', mode='periodization', max_level=3, entropy='energy', n_coeffs_per_level=0)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L7785).

```python
from n4m.roles import WaveletFeatures

model = WaveletFeatures()
model.fit(X_train)
transformed = model.transform(X_new)
```

Use one sample per row. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_wavelet_features(family = "haar", mode = "periodization", max_level = 3L, entropy = "energy", n_coeffs_per_level = 0L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1961).

```r
library(n4m)
spec <- n4m_wavelet_features()
fit <- n4m_estimator_fit(spec, X_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'preprocessing.wavelets.wavelet_features');
model = n4m.RolePipeline({step});
model.fit(X_train, []);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order.

**JavaScript / WASM (source-verified):** [`WaveletFeatures.fit(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L8452).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.WaveletFeatures();
let transformed;
try {
  model.fit(X_train);
  transformed = model.transform(X_new);
} finally {
  model.dispose();
}
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row. Keep the same columns for new samples in X_new.

**Rust (source-verified):** [`n4m::roles::Estimator::new`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{Estimator, FitInputs};

let ctx = Context::new()?;
let id = "preprocessing.wavelets.wavelet_features";
let inputs = FitInputs::new(x);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. Keep the same column order for new samples in x_new.

## Explanations

### Bibliographic source

No single canonical paper defines this exact four-statistic descriptor. It uses the multiresolution analysis of Mallat (1989), https://doi.org/10.1109/34.192463, with implementation-specific summaries.

### Mathematical principle

For $L$ decomposition levels, each of the $L+1$ bands contributes its mean, population standard deviation, energy $\sum_i c_i^2$ and entropy. Append the `n_coeffs_per_level` signed coefficients of largest magnitude, padding with zeros if needed. The output width is $(4+\mathrm{n\_coeffs\_per\_level})(L+1)$.

### Appropriate uses

Producing compact, fixed-size multiscale descriptors for classification or regression.

### Limits and validation

Band summaries discard coefficient position and sign structure beyond the mean. Entropy definitions are implementation-specific and depend on family, mode, and feasible decomposition depth.

### Implementation

The approximation band comes first, followed by detail bands from coarse to fine.

### Sources and provenance

https://doi.org/10.1109/34.192463; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/wavelets/wavelet_features.c

## Qualification

Comparison with pywt.wavedec+scipy.stats.entropy.


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)