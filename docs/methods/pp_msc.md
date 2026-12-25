# `pp_msc` — Multiplicative scatter correction (MSC)

_Group_: **Preprocessing** · _C ABI_: `n4m_transform_msc_*`

## Description

Multiplicative Scatter Correction.

## Parameters

This operation has no declared tuning parameters.

## API and bindings

**C ABI (ABI 2):** [`n4m_transform_msc_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L90) · [`n4m_transform_msc_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L91) · [`n4m_transform_msc_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L92) · [`n4m_transform_msc_get_reference`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L109) · [`n4m_transform_msc_inverse_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L97) · [`n4m_transform_msc_is_fitted`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L101) · [`n4m_transform_msc_reference_size`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L107) · [`n4m_transform_msc_set_reference`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L111) · [`n4m_transform_msc_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L94). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`MSC()`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L6638).

```python
from n4m.roles import MSC

model = MSC()
model.fit(X_train)
transformed = model.transform(X_new)
```

Use one sample per row. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_msc()`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1743).

```r
library(n4m)
spec <- n4m_msc()
fit <- n4m_estimator_fit(spec, X_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'preprocessing.scatter.msc');
model = n4m.RolePipeline({step});
model.fit(X_train, []);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order.

**JavaScript / WASM (source-verified):** [`MSC.fit(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L7292).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.MSC();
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
let id = "preprocessing.scatter.msc";
let inputs = FitInputs::new(x);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. Keep the same column order for new samples in x_new.

## Explanations

### Bibliographic source

Geladi, MacDougall & Martens (1985), *Linearization and Scatter-Correction for Near-Infrared Reflectance Spectra of Meat*, Applied Spectroscopy 39(3), 491–500, https://doi.org/10.1366/0003702854248656.

### Mathematical principle

Fit stores the training mean reference $r$. Each row is fit as $x_i=a_i+b_i r+e_i$ by ordinary least squares and corrected to $(x_i-a_i)/b_i$, removing row-wise additive and multiplicative scatter.

### Appropriate uses

Diffuse-reflectance calibration where particle size or path length mainly changes offset and scale.

### Limits and validation

MSC assumes a linear relation to a representative reference and becomes unstable when the fitted slope is near zero; n4m refuses a row with a numerically zero slope. Training-reference estimation must stay within folds, and chemical variation correlated with scatter can be altered. The primary reference, R `prospectr::msc` (0.2.8) with `ref_spectrum` set to the calibration mean, has a documented precision limit: its compiled `get_msc_coeff` regresses each row on the reference and R then subtracts the offset and divides by the slope, so under a large calibration offset (+500 on a reference with standard deviation 0.19, condition number about 1.4e6) it differs from a centred two-pass least-squares solve and from a QR solve by 6.1e-8, where n4m differs by 2.3e-13 and 8.1e-11. That offset case is outside the agreement domain below, and the tolerance is not widened for it.

### Implementation

`n4m.transform.scatter.MSC` uses `n4m_transform_msc_*`; reference fitting and row-wise OLS correction are in `preprocessing/scatter/msc.c`. Primary reference: R `prospectr::msc` (prospectr 0.2.8, A. Stevens and L. Ramirez-Lopez, established package) with the calibration mean as reference spectrum: max abs difference 6.5e-12 (worst budget ratio 0.047, atol 1e-12 + rtol 1e-10) on the three campaign scenarios. Secondary references: R `pls::msc` (pls 2.8-5, K. H. Liland, B.-H. Mevik and R. Wehrens), `equivalent` (7.8e-12, ratio 0.057); NumPy mean with SciPy `lstsq` (LAPACK `gelsd`, the former primary), `equivalent`. Parity tests: `benchmarks/cross_binding/tests/test_published_references_scatter.py::test_msc_matches_prospectr_msc`, `benchmarks/cross_binding/tests/test_published_references_scatter.py::test_msc_matches_pls_msc` and `bindings/python/tests/test_catalog_preprocessing_references.py`.

The ABI-2 implementation is the `n4m_transform_msc_*` lifecycle in libn4m.

### Sources and provenance

https://doi.org/10.1366/0003702854248656; https://CRAN.R-project.org/package=prospectr; https://CRAN.R-project.org/package=pls; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/scatter/msc.c


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)