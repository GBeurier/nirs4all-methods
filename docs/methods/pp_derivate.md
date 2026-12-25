# `pp_derivate` — Order-$d$ finite-difference derivative

_Group_: **Preprocessing** · _C ABI_: `n4m_transform_derivative_*`

## Description

Finite-difference derivative along the wavelength axis.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `order` | `int` | `1` | Number of times the finite difference operation is applied. Minimum `1`. |
| `delta` | `double` | `1.0` | Spacing between adjacent spectral channels in axis units. |

## API and bindings

**C ABI (ABI 2):** [`n4m_transform_derivative_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/smoothing.h#L35) · [`n4m_transform_derivative_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/smoothing.h#L37) · [`n4m_transform_derivative_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/smoothing.h#L38) · [`n4m_transform_derivative_output_cols`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/smoothing.h#L30) · [`n4m_transform_derivative_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/smoothing.h#L40). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`Derivate(*, order=1, delta=1)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L5843).

```python
from n4m.roles import Derivate

model = Derivate()
model.fit(X_train)
transformed = model.transform(X_new)
```

Use one sample per row. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_derivate(order = 1L, delta = 1.0)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1561).

```r
library(n4m)
spec <- n4m_derivate()
fit <- n4m_estimator_fit(spec, X_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'preprocessing.derivatives.derivate');
model = n4m.RolePipeline({step});
model.fit(X_train, []);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order.

**JavaScript / WASM (source-verified):** [`Derivate.fit(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L6364).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.Derivate();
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
let id = "preprocessing.derivatives.derivate";
let inputs = FitInputs::new(x);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. Keep the same column order for new samples in x_new.

## Explanations

### Bibliographic source

No unique canonical paper: this is repeated forward finite differencing. For the spectroscopic rationale see Norris & Williams (1984), *Optimization of mathematical treatments of raw near-infrared signal*.

### Mathematical principle

The operator applies $d$ successive first differences along wavelength and divides by `delta` at each pass, reducing the output width by `order`. A first difference removes constant offsets; a second also suppresses linear trends.

### Appropriate uses

Emphasizing slopes or narrow bands when a reduced-width difference representation is acceptable.

### Limits and validation

Differencing amplifies high-frequency noise, shortens the feature axis, and assumes uniform spacing represented by `delta`. It is distinct from the shape-preserving gradient operators.

### Implementation

`n4m.transform.smoothing.Derivate` calls `n4m_transform_derivative_*`; repeated difference kernels are in `preprocessing/derivatives/derivate.c`.

The ABI-2 implementation is the `n4m_transform_derivative_*` lifecycle in libn4m.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/derivatives/derivate.c

## Qualification

Primary reference: numpy.diff (unit spacing) 1.26.4.
Unit spacing only. Orders one, two and four on three spectral widths.

[Package source or manual](https://numpy.org/doc/1.26/reference/generated/numpy.diff.html)

n=order; axis=1; delta=1. 9/9 portable CLI cells passed exactly. Nonunit physical spacing is checked analytically.

- Secondary: Octave diff 10.3.0 (`equivalent-on-domain`). Positive spectra on a uniform grid, row-wise operation.

- Secondary: base::diff 4.3.3 (`equivalent-on-domain`). Positive spectra on a uniform grid, row-wise operation.

Unit spacing only. Orders one, two and four on three spectral widths.
Entire output matrix.

9/9 portable CLI cells within atol 1e-12 + rtol 1e-10. Maximum absolute 0 and relative 0.
`benchmarks/cross_binding/tests/test_s17a_published.py:test_published_profile`

Sample 3x² + 5x + 7 every 0.25 units and use order two.
A constant value of six at every retained channel.

Exact binary64 output.
`bindings/python/tests/test_s17a_analytic_witnesses.py:test_derivate_nonunit_spacing_quadratic`


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)