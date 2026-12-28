# `pp_cow_align` — Correlation optimized warping (COW)

_Group_: **Signal transforms** · _C ABI_: `n4m_transform_cow_align_*`

## Description

Segment-wise correlation optimized warping approximation.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `reference` | `double_array` | `[]` | Spectrum defining the alignment target. An empty reference uses the calibration mean. |
| `interval_size` | `int` | `32` | Nominal number of channels in one wavelength alignment region. Minimum `1`. |
| `max_shift` | `int` | `5` | Slack $s$ in the length of each segment. Boundary $i$ of $N$ segments may move by up to $s\min(i,N-i)$ channels. Minimum `0`. |

## API and bindings

**C ABI (ABI 2):** [`n4m_transform_cow_align_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/alignment.h#L50) · [`n4m_transform_cow_align_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/alignment.h#L53) · [`n4m_transform_cow_align_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/alignment.h#L54) · [`n4m_transform_cow_align_is_fitted`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/alignment.h#L59) · [`n4m_transform_cow_align_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/alignment.h#L56). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`CorrelationOptimizedWarping(*, reference=(), interval_size=32, max_shift=5)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L5679).

```python
from n4m.roles import CorrelationOptimizedWarping

model = CorrelationOptimizedWarping()
model.fit(X_train)
transformed = model.transform(X_new)
```

Use one sample per row. The default interval spans 32 channels. Keep the same columns for new samples in X_new.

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

**JavaScript / WASM (source-verified):** [`CorrelationOptimizedWarping.fit(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L6128).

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

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row. The default interval spans 32 channels. Keep the same columns for new samples in X_new.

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

The slack is `max_shift` and the correlation power is 1; cow.m's band constraint, equal-segment option and per-segment lengths are not offered. As in cow.m, a segment of w + 1 points longer than the spectrum and a slack with w ≤ `max_shift` + 2 are refused (`max_shift` = 0 returns the input unchanged). Piecewise linear interpolation can smooth narrow peaks, and a poor reference can induce an incorrect path. Methods releases before 1.7.0 used disjoint segments with independent ends and a global-shift fallback, and differ from this definition.

### Implementation

`n4m.transform.alignment.CorrelationOptimizedWarping` and the generic role use `n4m_transform_cow_align_*`; the dynamic program is in `cpp/src/c_api/c_api_advanced.cpp`. Primary reference: the authors' cow.m (WarpingTB, 2007-08-21) under GNU Octave 10.3, Seg = w + 1, Slack = `max_shift`, Options [0 1 0 0 0]; agreement within 3e-15 (worst budget ratio 1.3e-4) on Gaussian-peak spectra of 50 to 200 channels (w 7 to 40, slack 1 to 8) and on unstructured rows. Secondary: the exhaustive enumeration of every admissible cow.m warping with NumPy interpolation and Pearson correlation (equivalent).

The ABI-2 implementation is the `n4m_transform_cow_align_*` lifecycle in libn4m.

### Sources and provenance

https://doi.org/10.1016/S0021-9673(98)00021-1; https://doi.org/10.1002/cem.859; https://sid.erda.dk/share_redirect/B83t79Rsim/WarpingTB.zip; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_advanced.cpp


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)