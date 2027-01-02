# `pp_dtw_align` — Dynamic time warping spectral alignment

_Group_: **Signal transforms** · _C ABI_: `n4m_transform_dtw_align_*`

## Description

Align related spectra by allowing a monotone path between their channel indices.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `reference` | `double_array` | `[]` | Spectrum defining the alignment target. An empty reference uses the calibration mean. |

## API and bindings

**C ABI:** [`n4m_transform_dtw_align_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/alignment.h#L38) · [`n4m_transform_dtw_align_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/alignment.h#L41) · [`n4m_transform_dtw_align_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/alignment.h#L42) · [`n4m_transform_dtw_align_is_fitted`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/alignment.h#L47) · [`n4m_transform_dtw_align_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/alignment.h#L44). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`DynamicTimeWarpingAlignment(*, reference=())`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L5900).

```python
from n4m.roles import DynamicTimeWarpingAlignment

model = DynamicTimeWarpingAlignment()
model.fit(X_train)
transformed = model.transform(X_new)
```

Use one sample per row. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_dtw_align(reference = c())`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1555).

```r
library(n4m)
spec <- n4m_dtw_align()
fit <- n4m_estimator_fit(spec, X_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'preprocessing.alignment.dtw_align');
model = n4m.RolePipeline({step});
model.fit(X_train, []);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order.

**JavaScript / WASM (source-verified):** [`DynamicTimeWarpingAlignment.fit(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L6307).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.DynamicTimeWarpingAlignment();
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
let id = "preprocessing.alignment.dtw_align";
let inputs = FitInputs::new(x);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. Keep the same column order for new samples in x_new.

## Explanations

### Bibliographic source

Sakoe & Chiba (1978), *Dynamic programming algorithm optimization for spoken word recognition*, IEEE Transactions on Acoustics, Speech, and Signal Processing 26(1), 43–49, https://doi.org/10.1109/TASSP.1978.1163055.

### Mathematical principle

With reference $r$ and a row $x$ of the same length, the cumulative cost is $D(i,j)=|r_i-x_j|+\min(D(i-1,j),D(i,j-1),D(i-1,j-1))$ over the full grid, with unit step weights and no band constraint (the `symmetric1` step pattern of the R dtw package). The warping path is traced back from the last pair of channels, preferring the diagonal step on ties, then the reference step, then the row step. Each reference index receives the mean of the row values the path maps to it, so the output has the reference's length.

### Appropriate uses

Aligning spectra with nonlinear local wavelength shifts that cannot be represented by one global offset.

### Limits and validation

Unconstrained DTW can align unrelated bands and is quadratic in spectrum length. Amplitude differences affect the path, and the result depends on the reference. The reference and the rows must have the same number of channels. Exact ties between equal-cost paths are resolved by the order above. The published comparison uses unique paths.

### Implementation

Fit stores the supplied reference or the mean calibration spectrum. Each new spectrum has its own warping path.

### Sources and provenance

https://doi.org/10.1109/TASSP.1978.1163055; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_advanced.cpp

## Qualification

Comparison with [dtaidistance.dtw.warp 2.4.0](https://dtaidistance.readthedocs.io/en/latest/modules/dtw.html).

Equal-length scalar spectra, unconstrained unit steps, absolute local distance and a unique optimum.


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)