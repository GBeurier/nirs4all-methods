# `pp_wavelet_svd` — Truncated SVD of multilevel wavelet coefficients

_Group_: **Augmentation** · _C ABI_: `n4m_transform_wavelet_svd_*`

## Description

DWT coefficient projection through SVD scores.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `family` | `enum` | `"haar"` | Filter family. The db2 filter is the four-tap Daubechies wavelet with two vanishing moments. Values are `haar`, `db4`, `sym4`, `coif1`, `db2`. |
| `mode` | `enum` | `"periodization"` | Boundary extension. Reflect mirrors about the endpoint sample while symmetric repeats it. Values are `periodization`, `symmetric`, `zero`, `reflect`. |
| `max_level` | `int` | `2` | Maximum number of wavelet decomposition stages to retain, subject to filter and data width. Minimum `0`. |
| `n_components` | `double` | `5.0` | Number of latent components extracted (k). Minimum `0.0`. |
| `per_level` | `bool` | `false` | Fit separate decompositions to approximation and detail bands in wavedec order. n_components is then a positive integer rank per band. |

## API and bindings

**C ABI (ABI 2):** [`n4m_transform_wavelet_svd_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/wavelet.h#L118) · [`n4m_transform_wavelet_svd_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/wavelet.h#L124) · [`n4m_transform_wavelet_svd_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/wavelet.h#L126) · [`n4m_transform_wavelet_svd_is_fitted`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/wavelet.h#L131) · [`n4m_transform_wavelet_svd_output_cols`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/wavelet.h#L133) · [`n4m_transform_wavelet_svd_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/wavelet.h#L128). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`WaveletSVD(*, family='haar', mode='periodization', max_level=2, n_components=5, per_level=False)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L7764).

```python
from n4m.roles import WaveletSVD

model = WaveletSVD()
model.fit(X_train)
transformed = model.transform(X_new)
```

Use one sample per row. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_wavelet_svd(family = "haar", mode = "periodization", max_level = 2L, n_components = 5.0, per_level = FALSE)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1953).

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

**JavaScript / WASM (source-verified):** [`WaveletSVD.fit(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L8437).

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

`n4m.transform.wavelet.WaveletSVD` calls `n4m_transform_wavelet_svd_*`; coefficient packing and uncentered SVD are in `wavelet_svd.c`.

The ABI-2 implementation is the `n4m_transform_wavelet_svd_*` lifecycle in libn4m.

### Sources and provenance

https://doi.org/10.1109/34.192463; https://doi.org/10.1007/BF02288367; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/wavelets/wavelet_svd.c

## Qualification

The primary reference uses pywt.wavedec+sklearn.decomposition (composed stock primitives).

An orthonormal nonredundant transform preserves the uncentered sample Gram matrix and singular values.
The complete analytic invariant of the fixture.

Compare to the stated analytic result within the tolerance asserted by the witness.
`bindings/python/tests/test_s17a_analytic_witnesses.py:test_orthonormal_wavelet_decomposition_preserves_the_sample_gram`


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)