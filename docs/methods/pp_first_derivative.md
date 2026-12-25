# `pp_first_derivative` — Shape-preserving first numerical derivative

_Group_: **Preprocessing** · _C ABI_: `n4m_transform_first_derivative_*`

## Description

``np.gradient(X, delta, axis=1, edge_order=...)`` (shape-preserving).

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `delta` | `double` | `1.0` | Spacing between adjacent spectral channels in axis units. |
| `edge_order` | `int` | `2` | Accuracy order for the one-sided differences at the spectral endpoints. Minimum `1`. Maximum `2`. |

## API and bindings

**C ABI (ABI 2):** [`n4m_transform_first_derivative_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/smoothing.h#L96) · [`n4m_transform_first_derivative_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/smoothing.h#L98) · [`n4m_transform_first_derivative_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/smoothing.h#L100). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`FirstDerivative(*, delta=1, edge_order=2)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L5862).

```python
from n4m.roles import FirstDerivative

model = FirstDerivative()
model.fit(X_train)
transformed = model.transform(X_new)
```

Use one sample per row. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_first_derivative(delta = 1.0, edge_order = 2L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1567).

```r
library(n4m)
spec <- n4m_first_derivative()
fit <- n4m_estimator_fit(spec, X_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'preprocessing.derivatives.first_derivative');
model = n4m.RolePipeline({step});
model.fit(X_train, []);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order.

**JavaScript / WASM (source-verified):** [`FirstDerivative.fit(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L6391).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.FirstDerivative();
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
let id = "preprocessing.derivatives.first_derivative";
let inputs = FitInputs::new(x);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. Keep the same column order for new samples in x_new.

## Explanations

### Bibliographic source

No unique paper defines `numpy.gradient`; the spectroscopic use of derivatives is discussed by Norris & Williams (1984), *Optimization of mathematical treatments of raw near-infrared signal*.

### Mathematical principle

The operator reproduces a first `numpy.gradient` pass along each row: centered differences inside and one-sided formulas of edge order one or two at boundaries, all divided by `delta`. Output shape equals input shape.

### Appropriate uses

Suppressing constant offsets and sharpening overlapping bands when retaining the original number of channels is useful.

### Limits and validation

It amplifies noise and assumes uniform channel spacing. Boundary samples use different stencils, and `edge_order=2` needs enough wavelengths.

### Implementation

`n4m.transform.smoothing.FirstDerivative` wraps `n4m_transform_first_derivative_*`; stencils are in `preprocessing/derivatives/first_derivative.c`.

The ABI-2 implementation is the `n4m_transform_first_derivative_*` lifecycle in libn4m.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/derivatives/first_derivative.c; https://numpy.org/doc/stable/reference/generated/numpy.gradient.html

## Qualification

Primary reference: numpy.gradient 1.26.4.
Both boundary orders on cubic and impulse spectra at three widths.

[Package source or manual](https://numpy.org/doc/1.26/reference/generated/numpy.gradient.html)

Pass delta, axis=1 and matching edge_order. 6/6 portable CLI cells within atol 1e-12 + rtol 1e-10. Maximum absolute 2.60902e-15 and relative 6.42248e-14.

- Secondary: Octave gradient 10.3.0 (`equivalent-on-domain`). Positive spectra on a uniform grid, row-wise operation.

Both boundary orders on cubic and impulse spectra at three widths.
Entire output matrix.

6/6 portable CLI cells within atol 1e-12 + rtol 1e-10. Maximum absolute 2.60902e-15 and relative 6.42248e-14.
`benchmarks/cross_binding/tests/test_s17a_published.py:test_published_profile`


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)