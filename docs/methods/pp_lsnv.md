# `pp_lsnv` — Local standard normal variate (LSNV)

_Group_: **Preprocessing** · _C ABI_: `n4m_transform_local_snv_*`

## Description

Sliding-window (local) SNV.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `window` | `int` | `11` | Width of the padded moving window used to estimate local mean and dispersion. Minimum `3`. |
| `pad_mode` | `enum` | `"reflect"` | Boundary extension rule for windows reaching beyond the measured axis. Values are `reflect`, `edge`, `constant`. |
| `constant_value` | `double` | `0.0` | Intensity used outside the axis with constant padding. |
| `window_edges` | `enum` | `"pad"` | Use `pad` (the default) to extend the window, or `truncate` to use only measured channels as in PSNV. Values are `pad`, `truncate`. |
| `ddof` | `int` | `0` | Subtract this value from the window count in the variance divisor. The default `0` uses population variance, and `1` uses sample variance as in PSNV. Minimum `0`. |
| `preset` | `enum` | `"none"` | `preset="psnv"` sets `window_edges=truncate`, `ddof=1` (PSNV 0.1.0, R `psnv` with `method="simple"` and Octave `psnv.m`). Values are `none`, `psnv`. |

### Presets

`preset="<id>"` applies the values below. Fixed values are the package's conventions; an explicit other value is refused. Defaults are package argument defaults that an explicit value overrides. An explicit value equal to the catalog default counts as unset under a preset; use `preset="none"` to run with explicit options only.

| Preset | Reference | Fixed | Defaults |
|---|---|---|---|
| `psnv` | PSNV::psnv (R, method simple) and psnv.m (Octave) | `window_edges=truncate`, `ddof=1`, `zero_spread=nan` | — |

## API and bindings

**C ABI (ABI 2):** [`n4m_transform_local_snv_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L40) · [`n4m_transform_local_snv_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L43) · [`n4m_transform_local_snv_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L44). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`LSNV(*, window=11, pad_mode='reflect', constant_value=0, window_edges='pad', ddof=0, preset='none')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L6507).

```python
from n4m.roles import LSNV

model = LSNV()
model.fit(X_train)
transformed = model.transform(X_new)
```

Use one sample per row. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_local_snv(window = 11L, pad_mode = "reflect", constant_value = 0.0, window_edges = "pad", ddof = 0L, preset = "none")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1723).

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

**JavaScript / WASM (source-verified):** [`LSNV.fit(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L7160).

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

For each wavelength, LSNV computes the mean and standard deviation in a centered window of the same spectrum and standardizes the center sample. The population variance is evaluated with centered differences. A constant window produces zero. Reflect, edge, or constant padding supplies the boundary values.

### Appropriate uses

Removing wavelength-dependent local offset and scale variation that one global SNV cannot represent.

### Limits and validation

It can suppress broad chemical bands and amplify noise where local variance is small. Window width and padding materially affect the output, especially near edges.

### Implementation

`n4m.transform.scatter.LSNV` calls `n4m_transform_local_snv_*`; rolling statistics and padding modes are implemented in `preprocessing/scatter/local_snv.c`.

The ABI-2 implementation is the `n4m_transform_local_snv_*` lifecycle in libn4m.

### Sources and provenance

https://doi.org/10.1366/0003702894202201; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/scatter/local_snv.c

## Qualification

Primary reference: PSNV::psnv 0.1.0.
Odd moving windows with truncated edges and sample standard deviation.

[Package source or manual](https://github.com/dalcannon/PSNV-project/blob/fdb0a0847f46b8e02da1f629a661fdcf73cb2fdc/R/R/psnv.R)

Use preset=psnv for PSNV::psnv with method=simple. 9/9 portable CLI cells within atol 1e-12 + rtol 1e-10. Maximum absolute 1.0103e-14 and relative 3.41171e-13.

- Secondary: PSNV psnv fdb0a0847f46b8e02da1f629a661fdcf73cb2fdc (`equivalent-on-domain`). Compare Methods with `preset=psnv` against the authors' MATLAB routine in GNU Octave 10.3.0 using the same window width.
  9/9 portable CLI cells within atol 1e-12 + rtol 1e-10. Maximum absolute 1.07969e-14 and relative 1.39493e-12.

Three campaign spectral widths, including uneven segments for the nonoverlapping operations.
All transformed held-out channels, including edge windows.

9/9 portable CLI cells within atol 1e-12 + rtol 1e-10. Maximum absolute 1.0103e-14 and relative 3.41171e-13.
`benchmarks/cross_binding/tests/test_s17a_published.py:test_published_profile`


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)