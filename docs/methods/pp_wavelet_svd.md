# `pp_wavelet_svd` — Truncated SVD of multilevel wavelet coefficients

_Group_: **Augmentation** · _C ABI_: `n4m_transform_wavelet_svd_*`

## Description

Reduce multiscale spectral features to a small set of singular-vector coordinates.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `family` | `enum` | `"haar"` | Choose haar, db1–db38, sym2–sym20, coif1–coif17, any discrete bior or rbio pair, or dmey. All 106 banks use [PyWavelets](https://pywavelets.readthedocs.io/en/latest/ref/wavelets.html) coefficients under its MIT license. The discrete Meyer approximation has a small reconstruction error even without thresholding. Values are `haar`, `db4`, `sym4`, `coif1`, `db2`, `bior1.1`, `bior1.3`, `bior1.5`, `bior2.2`, `bior2.4`, `bior2.6`, `bior2.8`, `bior3.1`, `bior3.3`, `bior3.5`, `bior3.7`, `bior3.9`, `bior4.4`, `bior5.5`, `bior6.8`, `coif2`, `coif3`, `coif4`, `coif5`, `coif6`, `coif7`, `coif8`, `coif9`, `coif10`, `coif11`, `coif12`, `coif13`, `coif14`, `coif15`, `coif16`, `coif17`, `db1`, `db3`, `db5`, `db6`, `db7`, `db8`, `db9`, `db10`, `db11`, `db12`, `db13`, `db14`, `db15`, `db16`, `db17`, `db18`, `db19`, `db20`, `db21`, `db22`, `db23`, `db24`, `db25`, `db26`, `db27`, `db28`, `db29`, `db30`, `db31`, `db32`, `db33`, `db34`, `db35`, `db36`, `db37`, `db38`, `dmey`, `rbio1.1`, `rbio1.3`, `rbio1.5`, `rbio2.2`, `rbio2.4`, `rbio2.6`, `rbio2.8`, `rbio3.1`, `rbio3.3`, `rbio3.5`, `rbio3.7`, `rbio3.9`, `rbio4.4`, `rbio5.5`, `rbio6.8`, `sym2`, `sym3`, `sym5`, `sym6`, `sym7`, `sym8`, `sym9`, `sym10`, `sym11`, `sym12`, `sym13`, `sym14`, `sym15`, `sym16`, `sym17`, `sym18`, `sym19`, `sym20`. |
| `mode` | `enum` | `"periodization"` | Boundary extension. Reflect mirrors about the endpoint sample while symmetric repeats it. Values are `periodization`, `symmetric`, `zero`, `reflect`. |
| `max_level` | `int` | `2` | Maximum number of wavelet decomposition stages to retain, subject to filter and data width. Minimum `0`. |
| `n_components` | `double` | `5.0` | At least 1 selects a count, rounded down and capped at the smaller matrix dimension. Values strictly between 0 and 1 select a fraction of the sum of squared singular values. Zero is invalid. With `per_level=True` use a positive integer. |
| `per_level` | `bool` | `false` | Fit each band separately. Each count is capped at the smaller of the band width and the number of training rows. |

## API and bindings

**C ABI:** [`n4m_transform_wavelet_svd_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/wavelet.h#L219) · [`n4m_transform_wavelet_svd_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/wavelet.h#L225) · [`n4m_transform_wavelet_svd_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/wavelet.h#L227) · [`n4m_transform_wavelet_svd_is_fitted`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/wavelet.h#L232) · [`n4m_transform_wavelet_svd_output_cols`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/wavelet.h#L234) · [`n4m_transform_wavelet_svd_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/wavelet.h#L229). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`WaveletSVD(*, family='haar', mode='periodization', max_level=2, n_components=5, per_level=False)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L8530).

```python
from n4m.roles import WaveletSVD

model = WaveletSVD()
model.fit(X_train)
transformed = model.transform(X_new)
```

Use one sample per row. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_wavelet_svd(family = "haar", mode = "periodization", max_level = 2L, n_components = 5.0, per_level = FALSE)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L2013).

```r
library(n4m)
spec <- n4m_wavelet_svd()
fit <- n4m_estimator_fit(spec, X_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'preprocessing.wavelets.wavelet_svd');
model = n4m.RolePipeline({step});
model.fit(X_train, []);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order.

**JavaScript / WASM (source-verified):** [`WaveletSVD.fit(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L8731).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.WaveletSVD();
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
let id = "preprocessing.wavelets.wavelet_svd";
let inputs = FitInputs::new(x);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. Keep the same column order for new samples in x_new.

## Explanations

### Bibliographic source

No unique paper defines this composite. It combines Mallat's DWT (https://doi.org/10.1109/34.192463) with Eckart–Young low-rank approximation (https://doi.org/10.1007/BF02288367).

### Mathematical principle

Rows are mapped to packed multilevel DWT coefficients and compact SVD is fitted without the explicit centering used by WaveletPCA. The operator keeps an integer rank or the smallest rank reaching the requested singular-value energy fraction and emits right-singular-vector scores.

### Appropriate uses

Low-rank multiscale features when retaining the coefficient-matrix mean direction is intentional.

### Limits and validation

Uncentered SVD can spend its first direction on mean offset. The learned basis is training-dependent, shift-sensitive through the DWT, and output rank may vary for a fraction threshold.

### Implementation

By default fit the packed coefficient matrix. With `per_level=True`, fit each band separately and concatenate the scores. Each band retains at most its width or the number of training rows, whichever is smaller.

### Sources and provenance

https://doi.org/10.1109/34.192463; https://doi.org/10.1007/BF02288367; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/wavelets/wavelet_svd.c

## Qualification

Comparison with pywt.wavedec+sklearn.decomposition.


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)