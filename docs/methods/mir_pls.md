# `mir_pls` — MIR-PLS inverse-regression variant

_Group_: **Multi-block / cross-modal** · _Registry tolerance_: `1e-10`
 · **Original Methods operation**

## Description

MIR-PLS — Inverse-regression PLS (§13)

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_components` | `int` | `2` | Number of latent components extracted (k). Minimum `1`. |

## Explanations

### Bibliographic source

Implementation-specific inverse-regression construction; no canonical paper is claimed.

### Mathematical principle

This routine fits a SIMPLS mapping from Y to X and then converts that map into a predictor from X to Y with the regularized right pseudoinverse $\mathbf A^T(\mathbf G+10^{-6}\operatorname{diag}\mathbf G)^{-1}$ with $\mathbf G=\mathbf A\mathbf A^T$. The name does not denote a fixed mid-infrared absorbance transform or OSC procedure.

### Appropriate uses

Experimental inverse-regression calibration in which a SIMPLS map from Y to X is algebraically inverted.

### Limits and validation

This is an implementation-specific regularized pseudoinverse, not a standard mid-infrared preprocessing method or canonical MIR-PLS algorithm.

### Implementation

The regularizer is $10^{-6}$ of each diagonal term, so the unit of the spectra or of a target has no effect. With fewer components than targets it is $10^{-6}$ of the mean diagonal, and the relative units of the targets count. Treat this as a compact library-specific variant and validate it directly rather than attributing properties of unrelated MIR or OSC algorithms.

### Sources and provenance

Current implementation: [cpp/src/core/extra_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/extra_pls.cpp).

## Qualification

original (no external reference). No published implementation of this reverse PLS and regularized inverse profile was verified. The one-component calibration checks the slope 2 / (4 * (1 + 1e-6)) on separate queries in bindings/python/tests/test_catalog_analytic_profiles.py::test_mir_pls_inverts_one_dimensional_calibration_with_regularization.

Four scalar training pairs and separate evaluation inputs, with one component.
Closed-form regularized inverse slope 2/(4*(1+1e-6)) around the calibration means.

The native witness checks the stated analytic or limiting prediction through the public binding.
`bindings/python/tests/test_catalog_analytic_profiles.py:test_mir_pls_inverts_one_dimensional_calibration_with_regularization`


### API and bindings

**C ABI (ABI 2):** [`n4m_estimators_mir_pls_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimators/multiblock.h#L128). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`MIRPLS(*, n_components=2)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L4287).

```python
from n4m.roles import MIRPLS

model = MIRPLS()
model.fit(X_train, y_train)
predictions = model.predict(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_mir_pls(n_components = 2L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1273).

```r
library(n4m)
spec <- n4m_mir_pls()
fit <- n4m_estimator_fit(spec, X_train, y = y_train)
predictions <- predict(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'models.multiblock.mir_pls');
model = n4m.RolePipeline({step});
model.fit(X_train, y_train);
predictions = model.predict(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**JavaScript / WASM (source-verified):** [`MIRPLS.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L4644).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.MIRPLS();
let predictions;
try {
  model.fit(X_train, y_train);
  predictions = model.predict(X_new);
} finally {
  model.dispose();
}
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**Rust (source-verified):** [`n4m::roles::Estimator::new`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{Estimator, FitInputs};

let ctx = Context::new()?;
let id = "models.multiblock.mir_pls";
let inputs = FitInputs::new(x).y(y);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let predictions = model.predict(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. y holds the corresponding measured responses. Keep the same column order for new samples in x_new.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- **Original Methods operation**. The qualification protocol below records its analytic tests.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)