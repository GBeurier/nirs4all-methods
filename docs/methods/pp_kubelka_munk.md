# `pp_kubelka_munk` — Kubelka–Munk remission transform

_Group_: **Preprocessing** · _C ABI_: `n4m_transform_kubelka_munk_*`

## Description

KM = (1 - R)^2 / (2 R), with R guarded by epsilon.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `is_percent` | `bool` | `false` | Interpret the supplied or returned reflectance according to the percentage convention for this conversion. |
| `epsilon` | `double` | `1e-10` | Positive fractional reflectance offset used for clipping near the physical bounds. Minimum `0.0`. |

## API and bindings

**C ABI (ABI 2):** [`n4m_transform_kubelka_munk_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/signal_conversion.h#L55) · [`n4m_transform_kubelka_munk_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/signal_conversion.h#L57) · [`n4m_transform_kubelka_munk_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/signal_conversion.h#L59). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`KubelkaMunk(*, is_percent=False, epsilon=1e-10)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L7140).

```python
from n4m.roles import KubelkaMunk

model = KubelkaMunk()
model.fit(X_train)
transformed = model.transform(X_new)
```

Use one sample per row. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_kubelka_munk(is_percent = FALSE, epsilon = 1e-10)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1835).

```r
library(n4m)
spec <- n4m_kubelka_munk()
fit <- n4m_estimator_fit(spec, X_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'preprocessing.signal_conversion.kubelka_munk');
model = n4m.RolePipeline({step});
model.fit(X_train, []);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order.

**JavaScript / WASM (source-verified):** [`KubelkaMunk.fit(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L7794).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.KubelkaMunk();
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
let id = "preprocessing.signal_conversion.kubelka_munk";
let inputs = FitInputs::new(x);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. Keep the same column order for new samples in x_new.

## Explanations

### Bibliographic source

Kubelka & Munk (1931), *Ein Beitrag zur Optik der Farbanstriche*, Zeitschrift für Technische Physik 12, 593–601; English translation: https://doi.org/10.1002/col.5080010404.

### Mathematical principle

Fractional reflectance $R$ is converted element-wise to the infinite-layer remission function $F(R)=(1-R)^2/(2R)$. Percent input is divided by 100 first and the denominator is guarded by `epsilon`.

### Appropriate uses

Linearizing diffuse-reflectance measurements of optically thick scattering samples under the Kubelka–Munk assumptions.

### Limits and validation

The two-flux, infinite-thickness, homogeneous-sample assumptions often fail. Values near zero explode, and specular reflection or finite thickness invalidates the physical interpretation.

### Implementation

`n4m.transform.signal_conversion.KubelkaMunk` wraps `n4m_transform_kubelka_munk_*`; the guarded formula is in `signal_conversion/kubelka_munk.c`. External-reference parity (project 1.5.2, parity/spectral_conversions): mdatools `prep.ref2km` within 4e-14 absolute. The SSE2 (x86-64) path evaluates the equivalent 0.5/R - 1 + 0.5R, whose relative error grows as R approaches 1 (about 3e-12 near F = 1e-4; absolute error stays below 1e-14), while other targets such as WASM evaluate the literal form. The qualification also runs the stock `mdatools::prep.ref2km` in both modes (the R SDK on each scope's exact dataset, and a standalone stock R call next to the native probe). It has no `epsilon` form, so the declared epsilon is applied as the named physical-domain step `epsilon_clip` (reflectance clipped to $[\epsilon,1-\epsilon]$) before the unchanged stock call, the same adapter file in both modes, while the n4m role receives the raw input and the epsilon. The raw stock default on a scope whose epsilon clips stays a separate, failing external-behaviour variant.

The ABI-2 implementation is the `n4m_transform_kubelka_munk_*` lifecycle in libn4m.

### Sources and provenance

https://doi.org/10.1002/col.5080010404; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/signal_conversion/kubelka_munk.c

## Qualification

Primary reference: mdatools::prep.ref2km 0.16.0.
Strictly positive fractional reflectance above the native clip level.

[Package source or manual](https://github.com/cran/mdatools/blob/0.16.0/R/prep.R)

Input units declare is_percent; send fractional reflectance to prep.ref2km. 6/6 portable CLI cells within atol 1e-12 + rtol 1e-10. Maximum absolute 1.13687e-13 and relative 6.38649e-16.

Three archived scales with fractional and percentage presentations of the same spectra.
Every transformed K/S ratio.

6/6 portable CLI cells within atol 1e-12 + rtol 1e-10. Maximum absolute 1.13687e-13 and relative 6.38649e-16.
`benchmarks/cross_binding/tests/test_s17a_published.py:test_published_profile`


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)