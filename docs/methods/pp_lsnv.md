# `pp_lsnv` — Local standard normal variate (LSNV)

_Group_: **Preprocessing** · _C ABI_: `n4m_transform_local_snv_*`

## Description

Remove shift and amplitude variation that changes gradually along a spectrum.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `window` | `int` | `11` | Odd number of channels, at least 3. |
| `pad_mode` | `enum` | `"reflect"` | Boundary extension rule for windows reaching beyond the measured axis. Values are `reflect`, `edge`, `constant`. |
| `constant_value` | `double` | `0.0` | Intensity used outside the axis with constant padding. |
| `window_edges` | `enum` | `"pad"` | Use `pad` (the default) to extend the window, or `truncate` to use only measured channels as in PSNV. Values are `pad`, `truncate`. |
| `ddof` | `int` | `0` | Subtract from the actual window length in the variance divisor. Must be less than `window // 2 + 1`. Minimum `0`. |
| `preset` | `enum` | `"none"` | `preset="psnv"` sets `window_edges=truncate`, `ddof=1` (PSNV 0.1.0, R `psnv` with `method="simple"` and Octave `psnv.m`). Values are `none`, `psnv`. |

### Presets

`preset="<id>"` applies the values below. Fixed values are the package's conventions; an explicit other value is refused. Defaults are package argument defaults that an explicit value overrides. An explicit value equal to the catalog default counts as unset under a preset; use `preset="none"` to run with explicit options only.

| Preset | Reference | Fixed | Defaults |
|---|---|---|---|
| `psnv` | PSNV::psnv (R, method simple) and psnv.m (Octave) | `window_edges=truncate`, `ddof=1` | — |

## API and bindings

**C ABI:** [`n4m_transform_local_snv_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L40) · [`n4m_transform_local_snv_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L43) · [`n4m_transform_local_snv_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L44). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`LSNV(*, window=11, pad_mode='reflect', constant_value=0, window_edges='pad', ddof=0, preset='none')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L6908).

```python
from n4m.roles import LSNV

model = LSNV()
model.fit(X_train)
transformed = model.transform(X_new)
```

Use one sample per row. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_local_snv(window = 11L, pad_mode = "reflect", constant_value = 0.0, window_edges = "pad", ddof = 0L, preset = "none")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1793).

```r
library(n4m)
spec <- n4m_local_snv()
fit <- n4m_estimator_fit(spec, X_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'preprocessing.scatter.local_snv');
model = n4m.RolePipeline({step});
model.fit(X_train, []);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order.

**JavaScript / WASM (source-verified):** [`LSNV.fit(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L7539).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.LSNV();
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
let id = "preprocessing.scatter.local_snv";
let inputs = FitInputs::new(x);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. Keep the same column order for new samples in x_new.

## Explanations

### Bibliographic source

No single canonical paper defines this sliding-window variant. It locally applies the SNV concept of Barnes, Dhanoa & Lister (1989), https://doi.org/10.1366/0003702894202201.

### Mathematical principle

Subtract the local mean from the centre intensity and divide by the local standard deviation. A constant window returns zero by default and NaN with `preset="psnv"`, as in R PSNV 0.1.0. For a window of `m` values, divide the sum of squared deviations from its mean by `m - ddof` before taking the square root.

### Appropriate uses

Removing wavelength-dependent local offset and scale variation that one global SNV cannot represent.

### Limits and validation

It can suppress broad chemical bands and amplify noise where local variance is small. Window width and padding materially affect the output, especially near edges.

### Implementation

Pad the edges by default. The `psnv` preset truncates the window at each end and uses the sample standard deviation.

### Sources and provenance

https://doi.org/10.1366/0003702894202201; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/scatter/local_snv.c

## Qualification

Comparison with [PSNV::psnv 0.1.0](https://github.com/dalcannon/PSNV-project/blob/fdb0a0847f46b8e02da1f629a661fdcf73cb2fdc/R/R/psnv.R).

Use `preset="psnv"` for truncated windows and the sample standard deviation.


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)