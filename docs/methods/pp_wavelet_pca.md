# `pp_wavelet_pca` — PCA of multilevel wavelet coefficients

_Group_: **Augmentation** · _C ABI_: `n4m_transform_wavelet_pca_*`

## Description

Compress multiscale wavelet coefficients into scores representing their dominant centred variation.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `family` | `enum` | `"haar"` | Choose haar, db1–db38, sym2–sym20, coif1–coif17, any discrete bior or rbio pair, or dmey. All 106 banks use [PyWavelets](https://pywavelets.readthedocs.io/en/latest/ref/wavelets.html) coefficients under its MIT license. The discrete Meyer approximation has a small reconstruction error even without thresholding. Values are `haar`, `db4`, `sym4`, `coif1`, `db2`, `bior1.1`, `bior1.3`, `bior1.5`, `bior2.2`, `bior2.4`, `bior2.6`, `bior2.8`, `bior3.1`, `bior3.3`, `bior3.5`, `bior3.7`, `bior3.9`, `bior4.4`, `bior5.5`, `bior6.8`, `coif2`, `coif3`, `coif4`, `coif5`, `coif6`, `coif7`, `coif8`, `coif9`, `coif10`, `coif11`, `coif12`, `coif13`, `coif14`, `coif15`, `coif16`, `coif17`, `db1`, `db3`, `db5`, `db6`, `db7`, `db8`, `db9`, `db10`, `db11`, `db12`, `db13`, `db14`, `db15`, `db16`, `db17`, `db18`, `db19`, `db20`, `db21`, `db22`, `db23`, `db24`, `db25`, `db26`, `db27`, `db28`, `db29`, `db30`, `db31`, `db32`, `db33`, `db34`, `db35`, `db36`, `db37`, `db38`, `dmey`, `rbio1.1`, `rbio1.3`, `rbio1.5`, `rbio2.2`, `rbio2.4`, `rbio2.6`, `rbio2.8`, `rbio3.1`, `rbio3.3`, `rbio3.5`, `rbio3.7`, `rbio3.9`, `rbio4.4`, `rbio5.5`, `rbio6.8`, `sym2`, `sym3`, `sym5`, `sym6`, `sym7`, `sym8`, `sym9`, `sym10`, `sym11`, `sym12`, `sym13`, `sym14`, `sym15`, `sym16`, `sym17`, `sym18`, `sym19`, `sym20`. |
| `mode` | `enum` | `"periodization"` | Boundary extension. Reflect mirrors about the endpoint sample while symmetric repeats it. Values are `periodization`, `symmetric`, `zero`, `reflect`. |
| `max_level` | `int` | `2` | Maximum number of wavelet decomposition stages to retain, subject to filter and data width. Minimum `0`. |
| `n_components` | `double` | `5.0` | At least 1 selects a count, rounded down and capped at the smaller matrix dimension. Values strictly between 0 and 1 select a fraction of the variance. Zero is invalid. With `per_level=True` use a positive integer. |
| `per_level` | `bool` | `false` | Fit each band separately. Each count is capped at the smaller of the band width and the number of training rows minus one. |
| `whiten` | `bool` | `false` | Rescale scores by the inverse training sample standard deviation. Unresolved directions are refused. |

## API and bindings

**C ABI:** [`n4m_transform_wavelet_pca_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/wavelet.h#L201) · [`n4m_transform_wavelet_pca_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/wavelet.h#L207) · [`n4m_transform_wavelet_pca_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/wavelet.h#L209) · [`n4m_transform_wavelet_pca_is_fitted`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/wavelet.h#L214) · [`n4m_transform_wavelet_pca_output_cols`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/wavelet.h#L216) · [`n4m_transform_wavelet_pca_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/wavelet.h#L211). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`WaveletPCA(*, family='haar', mode='periodization', max_level=2, n_components=5, per_level=False, whiten=False)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L8220).

```python
from n4m.roles import WaveletPCA

model = WaveletPCA()
model.fit(X_train)
transformed = model.transform(X_new)
```

Use one sample per row. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_wavelet_pca(family = "haar", mode = "periodization", max_level = 2L, n_components = 5.0, per_level = FALSE, whiten = FALSE)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1975).

```r
library(n4m)
spec <- n4m_wavelet_pca()
fit <- n4m_estimator_fit(spec, X_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'preprocessing.wavelets.wavelet_pca');
model = n4m.RolePipeline({step});
model.fit(X_train, []);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order.

**JavaScript / WASM (source-verified):** [`WaveletPCA.fit(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L8553).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.WaveletPCA();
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
let id = "preprocessing.wavelets.wavelet_pca";
let inputs = FitInputs::new(x);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. Keep the same column order for new samples in x_new.

## Explanations

### Bibliographic source

No unique paper defines this composite. It combines Mallat's DWT (https://doi.org/10.1109/34.192463) with Pearson PCA (https://doi.org/10.1080/14786440109462720).

### Mathematical principle

Each row's multilevel DWT coefficients are packed into one vector. Fit centers that coefficient matrix, performs compact SVD, and retains an integer component count or the smallest count reaching the requested explained-variance fraction; transform projects centered coefficients onto those loadings.

### Appropriate uses

Joint multiscale denoising and dimensionality reduction when raw wavelet coefficients are too numerous for the downstream model.

### Limits and validation

Both DWT and PCA are scale/shift sensitive; interpretation mixes bands and fitting is training-dependent. A variance threshold can yield changing output dimension across folds.

### Implementation

By default fit the packed coefficient matrix. With `per_level=True`, fit each band separately and concatenate the scores. Each band retains at most its width or the number of training rows minus one, whichever is smaller.

### Sources and provenance

https://doi.org/10.1109/34.192463; https://doi.org/10.1080/14786440109462720; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/wavelets/wavelet_pca.c

## Qualification

Comparison with pywt.wavedec+sklearn.decomposition.


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)