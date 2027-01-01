# `pp_kubelka_munk` — Kubelka–Munk remission transform

_Group_: **Preprocessing** · _C ABI_: `n4m_transform_kubelka_munk_*`

## Description

Express diffuse reflectance as the Kubelka–Munk absorption-to-scattering function.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `is_percent` | `bool` | `false` | Interpret the supplied or returned reflectance according to the percentage convention for this conversion. |
| `epsilon` | `double` | `1e-10` | Clipping distance from 0 and 1 in fractional units. Must be strictly between 0 and 0.5. |

## API and bindings

**C ABI:** [`n4m_transform_kubelka_munk_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/signal_conversion.h#L55) · [`n4m_transform_kubelka_munk_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/signal_conversion.h#L57) · [`n4m_transform_kubelka_munk_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/signal_conversion.h#L59). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`KubelkaMunk(*, is_percent=False, epsilon=1e-10)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L7254).

```python
from n4m.roles import KubelkaMunk

model = KubelkaMunk()
model.fit(X_train)
transformed = model.transform(X_new)
```

Use one sample per row. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_kubelka_munk(is_percent = FALSE, epsilon = 1e-10)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1851).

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

**JavaScript / WASM (source-verified):** [`KubelkaMunk.fit(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L7894).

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

Kubelka & Munk (1931), *Ein Beitrag zur Optik der Farbanstriche*, Zeitschrift für Technische Physik 12, 593–601; English translation: https://www.graphics.cornell.edu/~westin/pubs/kubelka.pdf.

### Mathematical principle

Divide percentage inputs by 100. Clip fractional reflectance $R$ to $[\epsilon,1-\epsilon]$, then compute $F=(1-R)^2/(2R)$. With the default $\epsilon=10^{-10}$ a negative reflectance gives about $5\times10^9$ and a value above 1 gives nearly zero.

### Appropriate uses

Linearizing diffuse-reflectance measurements of optically thick scattering samples under the Kubelka–Munk assumptions.

### Limits and validation

Check reflectances before conversion. Clipping is silent. The two-flux model assumes an optically thick, homogeneous sample.

### Implementation

Clipping both ends means the inverse cannot recover out-of-range intensities.

### Sources and provenance

https://www.graphics.cornell.edu/~westin/pubs/kubelka.pdf; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/signal_conversion/kubelka_munk.c

## Qualification

Comparison with [mdatools::prep.ref2km 0.16.0](https://github.com/cran/mdatools/blob/0.16.0/R/prep.R).

The comparison used positive fractional reflectance within the clipping limits.


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)