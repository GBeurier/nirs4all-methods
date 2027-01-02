# `pp_wavelet_denoise` — Multilevel wavelet VisuShrink denoising

_Group_: **Augmentation** · _C ABI_: `n4m_transform_wavelet_denoise_*`

## Description

Suppress fine-scale noise while reconstructing the spectrum on its original grid.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `family` | `enum` | `"db4"` | Choose haar, db1–db38, sym2–sym20, coif1–coif17, any discrete bior or rbio pair, or dmey. All 106 banks use [PyWavelets](https://pywavelets.readthedocs.io/en/latest/ref/wavelets.html) coefficients under its MIT license. The discrete Meyer approximation has a small reconstruction error even without thresholding. Values are `haar`, `db4`, `sym4`, `coif1`, `db2`, `bior1.1`, `bior1.3`, `bior1.5`, `bior2.2`, `bior2.4`, `bior2.6`, `bior2.8`, `bior3.1`, `bior3.3`, `bior3.5`, `bior3.7`, `bior3.9`, `bior4.4`, `bior5.5`, `bior6.8`, `coif2`, `coif3`, `coif4`, `coif5`, `coif6`, `coif7`, `coif8`, `coif9`, `coif10`, `coif11`, `coif12`, `coif13`, `coif14`, `coif15`, `coif16`, `coif17`, `db1`, `db3`, `db5`, `db6`, `db7`, `db8`, `db9`, `db10`, `db11`, `db12`, `db13`, `db14`, `db15`, `db16`, `db17`, `db18`, `db19`, `db20`, `db21`, `db22`, `db23`, `db24`, `db25`, `db26`, `db27`, `db28`, `db29`, `db30`, `db31`, `db32`, `db33`, `db34`, `db35`, `db36`, `db37`, `db38`, `dmey`, `rbio1.1`, `rbio1.3`, `rbio1.5`, `rbio2.2`, `rbio2.4`, `rbio2.6`, `rbio2.8`, `rbio3.1`, `rbio3.3`, `rbio3.5`, `rbio3.7`, `rbio3.9`, `rbio4.4`, `rbio5.5`, `rbio6.8`, `sym2`, `sym3`, `sym5`, `sym6`, `sym7`, `sym8`, `sym9`, `sym10`, `sym11`, `sym12`, `sym13`, `sym14`, `sym15`, `sym16`, `sym17`, `sym18`, `sym19`, `sym20`. |
| `mode` | `enum` | `"periodization"` | Boundary extension. Reflect mirrors about the endpoint sample while symmetric repeats it. Values are `periodization`, `symmetric`, `zero`, `reflect`. |
| `level` | `int` | `3` | Number of decomposition stages, subject to the available input width and filter length. Minimum `0`. |
| `threshold_mode` | `enum` | `"soft"` | Softly shrink detail coefficients toward zero or apply a hard cutoff. Values are `soft`, `hard`. |
| `noise_estimator` | `enum` | `"median"` | Estimate noise from the finest details using an absolute-magnitude or standard-deviation statistic. Values are `median`, `std`. |
| `mad_divisor` | `double` | `0.6745` | Divide the median absolute detail by 0.6745 by default or by the Gaussian upper quartile used by scikit-image. Minimum `1e-300`. |
| `exclude_zero_details` | `bool` | `false` | Exclude zero coefficients from the median noise estimate. An empty set gives zero noise by default. With `preset="skimage"` and soft thresholding it gives NaN. |
| `preset` | `enum` | `"none"` | `preset="skimage"` sets `mode=symmetric`, `mad_divisor=0.6744897501960817` and `exclude_zero_details=true` (scikit-image 0.25.2). Values are `none`, `skimage`. |

### Presets

`preset="<id>"` applies the values below. Fixed values are the package's conventions; an explicit other value is refused. Defaults are package argument defaults that an explicit value overrides. An explicit value equal to the catalog default counts as unset under a preset; use `preset="none"` to run with explicit options only.

| Preset | Reference | Fixed | Defaults |
|---|---|---|---|
| `skimage` | scikit-image 0.25.2 denoise_wavelet (VisuShrink, symmetric extension) | `mode=symmetric`, `mad_divisor=0.6744897501960817`, `exclude_zero_details=true` | — |

## API and bindings

**C ABI:** [`n4m_transform_wavelet_denoise_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/wavelet.h#L168) · [`n4m_transform_wavelet_denoise_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/wavelet.h#L175) · [`n4m_transform_wavelet_denoise_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/wavelet.h#L177). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`WaveletDenoise(*, family='db4', mode='periodization', level=3, threshold_mode='soft', noise_estimator='median', mad_divisor=0.6745, exclude_zero_details=False, preset='none')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L8070).

```python
from n4m.roles import WaveletDenoise

model = WaveletDenoise()
model.fit(X_train)
transformed = model.transform(X_new)
```

Use one sample per row. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_wavelet_denoise(family = "db4", mode = "periodization", level = 3L, threshold_mode = "soft", noise_estimator = "median", mad_divisor = 0.6745, exclude_zero_details = FALSE, preset = "none")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1995).

```r
library(n4m)
spec <- n4m_wavelet_denoise()
fit <- n4m_estimator_fit(spec, X_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'preprocessing.wavelets.wavelet_denoise');
model = n4m.RolePipeline({step});
model.fit(X_train, []);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order.

**JavaScript / WASM (source-verified):** [`WaveletDenoise.fit(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L8617).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.WaveletDenoise();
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
let id = "preprocessing.wavelets.wavelet_denoise";
let inputs = FitInputs::new(x);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. Keep the same column order for new samples in x_new.

## Explanations

### Bibliographic source

Donoho & Johnstone (1994), *Ideal spatial adaptation by wavelet shrinkage*, Biometrika 81, 425–455, https://doi.org/10.1093/biomet/81.3.425.

### Mathematical principle

Estimate noise from the finest details using their median absolute magnitude divided by `mad_divisor` or their population standard deviation. Apply the threshold $\hat\sigma\sqrt{2\log p}$ to each detail band of a spectrum with $p$ channels. Reconstruct the spectrum after hard or soft thresholding.

### Appropriate uses

Removing approximately independent high-frequency noise while retaining multiscale spectral structure.

### Limits and validation

Thresholding can suppress weak bands. With `preset="skimage"` and soft thresholding, a constant spectrum gives NaN if all finest details are exactly zero. Nonzero rounding residuals can change this result. The default preserves flat rows.

### Implementation

The `skimage` preset follows scikit-image 0.25.2. It uses symmetric extension, excludes zero details and divides their median absolute magnitude by 0.6744897501960817.

### Sources and provenance

https://doi.org/10.1093/biomet/81.3.425; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/wavelets/wavelet_denoise.c

## Qualification

Comparison with [skimage.restoration.denoise_wavelet 0.25.2](https://scikit-image.org/docs/0.25.x/api/skimage.restoration.html#skimage.restoration.denoise_wavelet).

Use `preset="skimage"` with a feasible decomposition level and soft thresholding for this comparison.


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)