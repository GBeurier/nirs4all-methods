# `pp_cow_align` — Correlation optimized warping (COW)

_Group_: **Signal transforms** · _C ABI_: `n4m_transform_cow_align_*`

## Description

Align corresponding spectral bands while preserving continuity across adjacent segments.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `reference` | `double_array` | `[]` | Spectrum defining the alignment target. An empty reference uses the calibration mean. |
| `interval_size` | `int` | `32` | Number of channel intervals per segment. With positive slack, use more than `max_shift + 2` and fewer than the number of channels. With zero slack, any positive size is valid. |
| `max_shift` | `int` | `5` | Slack $s$ in the length of each segment. Boundary $i$ of $N$ segments may move by up to $s\min(i,N-i)$ channels. Minimum `0`. |

## API and bindings

**C ABI:** [`n4m_transform_cow_align_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/alignment.h#L50) · [`n4m_transform_cow_align_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/alignment.h#L53) · [`n4m_transform_cow_align_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/alignment.h#L54) · [`n4m_transform_cow_align_is_fitted`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/alignment.h#L59) · [`n4m_transform_cow_align_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/alignment.h#L56). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`CorrelationOptimizedWarping(*, reference=(), interval_size=32, max_shift=5)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L5722).

```python
from n4m.roles import CorrelationOptimizedWarping

model = CorrelationOptimizedWarping()
model.fit(X_train)
transformed = model.transform(X_new)
```

Use one sample per row. The default interval spans 32 channel spacings. Supply at least 33 channels. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_cow_align(reference = c(), interval_size = 32L, max_shift = 5L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1521).

```r
library(n4m)
spec <- n4m_cow_align(interval_size = 5, max_shift = 2)
fit <- n4m_estimator_fit(spec, X_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'preprocessing.alignment.cow_align');
step.params = struct('interval_size', 5, 'max_shift', 2);
model = n4m.RolePipeline({step});
model.fit(X_train, []);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order.

**JavaScript / WASM (source-verified):** [`CorrelationOptimizedWarping.fit(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L6143).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.CorrelationOptimizedWarping();
let transformed;
try {
  model.fit(X_train);
  transformed = model.transform(X_new);
} finally {
  model.dispose();
}
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row. The default interval spans 32 channel spacings. Supply at least 33 channels. Keep the same columns for new samples in X_new.

**Rust (source-verified):** [`n4m::roles::Estimator::new`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{Estimator, FitInputs, Params};

let ctx = Context::new()?;
let id = "preprocessing.alignment.cow_align";
let inputs = FitInputs::new(x);
let mut params = Params::new(&ctx, id)?;
params.set_int("interval_size", 5)?;
params.set_int("max_shift", 2)?;
let mut model = Estimator::new(&ctx, id, Some(&params))?;
model.fit(&ctx, &inputs)?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. Keep the same column order for new samples in x_new.

## Explanations

### Bibliographic source

Nielsen, N.-P. V., Carstensen, J. M. & Smedsgaard, J. (1998), *Aligning of single and multiple wavelength chromatographic profiles for chemometric data analysis using correlation optimised warping*, Journal of Chromatography A 805(1–2), 17–35, https://doi.org/10.1016/S0021-9673(98)00021-1. Tomasi, G., van den Berg, F. & Andersson, C. (2004), *Correlation optimized warping and dynamic time warping as preprocessing methods for chromatographic data*, Journal of Chemometrics 18(5), 231–241, https://doi.org/10.1002/cem.859, describe the authors' MATLAB implementation (cow.m) that this method follows.

### Mathematical principle

With n channels and `interval_size` w, the reference is cut into N = ⌊(n − 1)/w⌋ segments of w intervals (w + 1 points) that share their boundary points; the remainder joins the last segment. The first and last boundaries are fixed, and boundary i may move within `max_shift`·min(i, N − i) channels of its reference position. A sample segment ending at a candidate boundary has L + k intervals, k = −`max_shift` … `max_shift`, where L is the reference segment length; it is linearly interpolated to L + 1 points and scored by its Pearson correlation with the reference segment (0 when undefined). A dynamic program maximises the summed correlation over the boundary path (the first maximum, i.e. the shortest candidate segment, wins a tie), and each warped sample segment is linearly interpolated back onto its reference segment.

### Appropriate uses

Correcting local axis displacement while preserving a common output grid, for example aligning chromatographic or spectral profiles before multivariate calibration.

### Limits and validation

With positive slack a spectrum needs at least `interval_size + 1` channels. The segment length must exceed `max_shift + 2`. Zero slack returns the input unchanged. Interpolation can smooth narrow peaks.

### Implementation

Adjacent segments share an endpoint. This corresponds to `Seg = interval_size + 1` and `Slack = max_shift` in cow.m (WarpingTB, 2007-08-21).

### Sources and provenance

https://doi.org/10.1016/S0021-9673(98)00021-1; https://doi.org/10.1002/cem.859; https://sid.erda.dk/share_redirect/B83t79Rsim/WarpingTB.zip; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_advanced.cpp


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)