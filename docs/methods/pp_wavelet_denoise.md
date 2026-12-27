# `pp_wavelet_denoise` — Multilevel wavelet VisuShrink denoising

_Group_: **Augmentation** · _C ABI_: `n4m_transform_wavelet_denoise_*`

## Description

Multi-level DWT VisuShrink denoising.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `family` | `enum` | `"db4"` | Filter family. The db2 filter is the four-tap Daubechies wavelet with two vanishing moments. Values are `haar`, `db4`, `sym4`, `coif1`, `db2`. |
| `mode` | `enum` | `"periodization"` | Boundary extension. Reflect mirrors about the endpoint sample while symmetric repeats it. Values are `periodization`, `symmetric`, `zero`, `reflect`. |
| `level` | `int` | `3` | Number of decomposition stages, subject to the available input width and filter length. Minimum `0`. |
| `threshold_mode` | `enum` | `"soft"` | Softly shrink detail coefficients toward zero or apply a hard cutoff. Values are `soft`, `hard`. |
| `noise_estimator` | `enum` | `"median"` | Estimate noise from the finest details using an absolute-magnitude or standard-deviation statistic. Values are `median`, `std`. |
| `mad_divisor` | `double` | `0.6745` | Divide the median absolute detail by 0.6745 by default or by the Gaussian upper quartile used by scikit-image. Minimum `1e-300`. |
| `exclude_zero_details` | `bool` | `false` | Include zeros by default. Exclude them for scikit-image, using zero noise if the set is empty. |
| `preset` | `enum` | `"none"` | `preset="skimage"` sets `mode=symmetric`, `mad_divisor=0.6744897501960817` and `exclude_zero_details=true` (scikit-image 0.25.2). Values are `none`, `skimage`. |

### Presets

`preset="<id>"` applies the values below. Fixed values are the package's conventions; an explicit other value is refused. Defaults are package argument defaults that an explicit value overrides. An explicit value equal to the catalog default counts as unset under a preset; use `preset="none"` to run with explicit options only.

| Preset | Reference | Fixed | Defaults |
|---|---|---|---|
| `skimage` | scikit-image 0.25.2 denoise_wavelet (VisuShrink, symmetric extension) | `mode=symmetric`, `mad_divisor=0.6744897501960817`, `exclude_zero_details=true`, `empty_median=nan` | — |

## API and bindings

**C ABI (ABI 2):** [`n4m_transform_wavelet_denoise_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/wavelet.h#L67) · [`n4m_transform_wavelet_denoise_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/wavelet.h#L74) · [`n4m_transform_wavelet_denoise_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/wavelet.h#L76). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`WaveletDenoise(*, family='db4', mode='periodization', level=3, threshold_mode='soft', noise_estimator='median', mad_divisor=0.6745, exclude_zero_details=False, preset='none')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L7494).

```python
from n4m.roles import WaveletDenoise

model = WaveletDenoise()
model.fit(X_train)
transformed = model.transform(X_new)
```

Use one sample per row. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_wavelet_denoise(family = "db4", mode = "periodization", level = 3L, threshold_mode = "soft", noise_estimator = "median", mad_divisor = 0.6745, exclude_zero_details = FALSE, preset = "none")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1911).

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

**JavaScript / WASM (source-verified):** [`WaveletDenoise.fit(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L8202).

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

Each row is decomposed to the requested feasible level. Noise scale is estimated from the finest detail by MAD/0.6745 or population standard deviation; the universal threshold $\sigma\sqrt{2\log p}$ is applied by hard or soft shrinkage to every detail band before inverse reconstruction.

### Appropriate uses

Removing approximately independent high-frequency noise while retaining multiscale spectral structure.

### Limits and validation

Universal thresholding can oversmooth weak bands, assumes a noise model, and is shift-sensitive. Results depend on family, level, boundary mode, estimator, and hard/soft choice.

### Implementation

`n4m.transform.wavelet.WaveletDenoise` calls `n4m_transform_wavelet_denoise_*`; the threshold and reconstruction pipeline is in `wavelet_denoise.c`.

The ABI-2 implementation is the `n4m_transform_wavelet_denoise_*` lifecycle in libn4m.

### Sources and provenance

https://doi.org/10.1093/biomet/81.3.425; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/wavelets/wavelet_denoise.c

## Qualification

Primary reference: skimage.restoration.denoise_wavelet 0.25.2.
One-dimensional VisuShrink with symmetric extension, an explicit feasible level and a finite noise estimate.

[Package source or manual](https://scikit-image.org/docs/0.25.x/api/skimage.restoration.html#skimage.restoration.denoise_wavelet)

preset=skimage; method=VisuShrink; level=wavelet_levels; family=wavelet; matched threshold mode. 12/12 portable CLI cells within atol 1e-12 + rtol 1e-10. Maximum absolute 7.10543e-15 and relative 5.44398e-16.

- Secondary: wden R2026b (`unqualified`). Universal soft threshold with the finest detail noise estimate. Measurement gap on the S24 host because MATLAB R2026b with Wavelet Toolbox is unavailable.
  No live numerical comparison recorded.

Three spectral widths, Haar, db4, sym4 and coif1, two decomposition levels and soft thresholding.
All denoised samples, including odd widths.

12/12 portable CLI cells within atol 1e-12 + rtol 1e-10. Maximum absolute 7.10543e-15 and relative 5.44398e-16.
`benchmarks/cross_binding/tests/test_s17a_published.py:test_published_profile`


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)