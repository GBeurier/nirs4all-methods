# `pp_wavelet` — Single-level discrete wavelet coefficient transform

_Group_: **Augmentation** · _C ABI_: `n4m_transform_wavelet_*`

## Description

Separate coarse absorption structure from finer variations in a spectrum.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `family` | `enum` | `"haar"` | Choose haar, db1–db38, sym2–sym20, coif1–coif17, any discrete bior or rbio pair, or dmey. All 106 banks use [PyWavelets](https://pywavelets.readthedocs.io/en/latest/ref/wavelets.html) coefficients under its MIT license. The discrete Meyer approximation has a small reconstruction error even without thresholding. Values are `haar`, `db4`, `sym4`, `coif1`, `db2`, `bior1.1`, `bior1.3`, `bior1.5`, `bior2.2`, `bior2.4`, `bior2.6`, `bior2.8`, `bior3.1`, `bior3.3`, `bior3.5`, `bior3.7`, `bior3.9`, `bior4.4`, `bior5.5`, `bior6.8`, `coif2`, `coif3`, `coif4`, `coif5`, `coif6`, `coif7`, `coif8`, `coif9`, `coif10`, `coif11`, `coif12`, `coif13`, `coif14`, `coif15`, `coif16`, `coif17`, `db1`, `db3`, `db5`, `db6`, `db7`, `db8`, `db9`, `db10`, `db11`, `db12`, `db13`, `db14`, `db15`, `db16`, `db17`, `db18`, `db19`, `db20`, `db21`, `db22`, `db23`, `db24`, `db25`, `db26`, `db27`, `db28`, `db29`, `db30`, `db31`, `db32`, `db33`, `db34`, `db35`, `db36`, `db37`, `db38`, `dmey`, `rbio1.1`, `rbio1.3`, `rbio1.5`, `rbio2.2`, `rbio2.4`, `rbio2.6`, `rbio2.8`, `rbio3.1`, `rbio3.3`, `rbio3.5`, `rbio3.7`, `rbio3.9`, `rbio4.4`, `rbio5.5`, `rbio6.8`, `sym2`, `sym3`, `sym5`, `sym6`, `sym7`, `sym8`, `sym9`, `sym10`, `sym11`, `sym12`, `sym13`, `sym14`, `sym15`, `sym16`, `sym17`, `sym18`, `sym19`, `sym20`. |
| `mode` | `enum` | `"periodization"` | Boundary extension. Reflect mirrors about the endpoint sample while symmetric repeats it. Values are `periodization`, `symmetric`, `zero`, `reflect`. |

## API and bindings

**C ABI:** [`n4m_transform_wavelet_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/wavelet.h#L149) · [`n4m_transform_wavelet_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/wavelet.h#L152) · [`n4m_transform_wavelet_output_cols`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/wavelet.h#L153) · [`n4m_transform_wavelet_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/wavelet.h#L156). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`Wavelet(*, family='haar', mode='periodization')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L7772).

```python
from n4m.roles import Wavelet

model = Wavelet()
model.fit(X_train)
transformed = model.transform(X_new)
```

Use one sample per row. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_wavelet(family = "haar", mode = "periodization")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1957).

```r
library(n4m)
spec <- n4m_wavelet()
fit <- n4m_estimator_fit(spec, X_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'preprocessing.wavelets.wavelet');
model = n4m.RolePipeline({step});
model.fit(X_train, []);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order.

**JavaScript / WASM (source-verified):** [`Wavelet.fit(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L8437).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.Wavelet();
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
let id = "preprocessing.wavelets.wavelet";
let inputs = FitInputs::new(x);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. Keep the same column order for new samples in x_new.

## Explanations

### Bibliographic source

Mallat (1989), *A theory for multiresolution signal decomposition: the wavelet representation*, IEEE TPAMI 11, 674–693, https://doi.org/10.1109/34.192463.

### Mathematical principle

A one-level analysis filter bank convolves each spectrum with the selected wavelet's low-pass and high-pass filters and downsamples by two. Approximation coefficients are concatenated with detail coefficients; the configured extension mode determines edge samples.

### Appropriate uses

Separating coarse spectral shape from fine-scale detail or supplying wavelet-domain features to a model.

### Limits and validation

The coefficients are shift-sensitive and their length/order depend on wavelet family, boundary mode, and input width. They are not on the original wavelength grid.

### Implementation

Filter each row independently. The output contains the approximation band first and the detail band second.

### Sources and provenance

https://doi.org/10.1109/34.192463; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/wavelets/wavelet.c; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/common/wavelet_kernels.c


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)