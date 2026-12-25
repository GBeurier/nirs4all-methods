# `pp_second_derivative` — Shape-preserving second numerical derivative

_Group_: **Preprocessing** · _C ABI_: `n4m_transform_second_derivative_*`

## Description

Two passes of ``np.gradient`` (shape-preserving).

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `delta` | `double` | `1.0` | Spacing between adjacent spectral channels in axis units. |
| `edge_order` | `int` | `2` | Accuracy order for the one-sided differences at the spectral endpoints. Minimum `1`. Maximum `2`. |

## API and bindings

**C ABI (ABI 2):** [`n4m_transform_second_derivative_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/smoothing.h#L111) · [`n4m_transform_second_derivative_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/smoothing.h#L113) · [`n4m_transform_second_derivative_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/smoothing.h#L115). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`SecondDerivative(*, delta=1, edge_order=2)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L6139).

```python
from n4m.roles import SecondDerivative

model = SecondDerivative()
model.fit(X_train)
transformed = model.transform(X_new)
```

Use one sample per row. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_second_derivative(delta = 1.0, edge_order = 2L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1609).

```r
library(n4m)
spec <- n4m_second_derivative()
fit <- n4m_estimator_fit(spec, X_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'preprocessing.derivatives.second_derivative');
model = n4m.RolePipeline({step});
model.fit(X_train, []);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order.

**JavaScript / WASM (source-verified):** [`SecondDerivative.fit(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L6647).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.SecondDerivative();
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
let id = "preprocessing.derivatives.second_derivative";
let inputs = FitInputs::new(x);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. Keep the same column order for new samples in x_new.

## Explanations

### Bibliographic source

No unique paper defines two `numpy.gradient` passes; the spectroscopic derivative rationale follows Norris & Williams (1984), while the numerical reference is https://numpy.org/doc/stable/reference/generated/numpy.gradient.html.

### Mathematical principle

The implementation applies the shape-preserving first-gradient stencil twice along each row, using `delta` and the requested boundary `edge_order` at both passes. It approximates $d^2x/d\lambda^2$ without dropping edge columns.

### Appropriate uses

Suppressing constant and linear backgrounds and resolving overlapping absorption bands.

### Limits and validation

Second differentiation strongly amplifies high-frequency noise and assumes a uniform grid. Boundary estimates compound one-sided errors and smoothing is usually needed.

### Implementation

`n4m.transform.smoothing.SecondDerivative` calls `n4m_transform_second_derivative_*`; both gradient passes are in `preprocessing/derivatives/second_derivative.c`.

The ABI-2 implementation is the `n4m_transform_second_derivative_*` lifecycle in libn4m.

### Sources and provenance

https://numpy.org/doc/stable/reference/generated/numpy.gradient.html; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/derivatives/second_derivative.c

## Qualification

Primary reference: prospectr::gapDer(m=2, w=1, s=1) 0.2.8.
Partial output: the interior columns 2..p-3 (zero-based), where both gradient passes are central differences, for any delta and edge_order. gapDer(X, m=2, w=1, s=1, delta.wav=delta) applies the filter (1, 0, -2, 0, 1)/4 divided by delta^2. The two edge columns per side follow the edge_order rule of the repeated gradient and are outside this reference.

For a quadratic with order-two edges and uniform spacing, every second derivative equals twice the quadratic coefficient.
The complete analytic invariant of the fixture.

Compare to the stated analytic result within the tolerance asserted by the witness.
`bindings/python/tests/test_s17a_analytic_witnesses.py:test_second_derivative_is_exact_for_a_quadratic_with_order_two_edges`


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)