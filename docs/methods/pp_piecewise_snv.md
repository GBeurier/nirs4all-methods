# `pp_piecewise_snv` — Piecewise standard normal variate

_Group_: **Signal transforms** · _C ABI_: `n4m_transform_piecewise_snv_*`

## Description

Apply SNV independently inside fixed wavelength intervals.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `window_size` | `int` | `32` | Number of consecutive channels per disjoint segment. The last segment may be shorter. Minimum `1`. |
| `ddof` | `int` | `0` | Adjustment to the variance divisor within each segment. Minimum `0`. |
| `eps` | `double` | `1e-12` | Small positive floor guarding correction in near-degenerate spectra or windows. Minimum `0.0`. |
| `segments` | `int` | `0` | Number of package-style intervals with at most one channel of difference in their lengths. Zero uses the native window size. Minimum `0`. |
| `preset` | `enum` | `"none"` | `preset="psnv"` sets `ddof=1`, `eps=0.0` (PSNV toolbox `lsnv.m`, disjoint segments, revision fdb0a0847f46b8e02da1f629a661fdcf73cb2fdc). Values are `none`, `psnv`. |

### Presets

`preset="<id>"` applies the values below. Fixed values are the package's conventions; an explicit other value is refused. Defaults are package argument defaults that an explicit value overrides. An explicit value equal to the catalog default counts as unset under a preset; use `preset="none"` to run with explicit options only.

| Preset | Reference | Fixed | Defaults |
|---|---|---|---|
| `psnv` | PSNV toolbox lsnv.m (disjoint segments) | `ddof=1`, `eps=0.0` | — |

## API and bindings

**C ABI (ABI 2):** [`n4m_transform_piecewise_snv_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L278) · [`n4m_transform_piecewise_snv_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L281) · [`n4m_transform_piecewise_snv_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L282) · [`n4m_transform_piecewise_snv_is_fitted`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L287) · [`n4m_transform_piecewise_snv_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L284). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`PiecewiseSNV(*, window_size=32, ddof=0, eps=1e-12, segments=0, preset='none')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L6913).

```python
from n4m.roles import PiecewiseSNV

model = PiecewiseSNV()
model.fit(X_train)
transformed = model.transform(X_new)
```

Use one sample per row. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_piecewise_snv(window_size = 32L, ddof = 0L, eps = 1e-12, segments = 0L, preset = "none")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1797).

```r
library(n4m)
spec <- n4m_piecewise_snv()
fit <- n4m_estimator_fit(spec, X_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'preprocessing.scatter.piecewise_snv');
model = n4m.RolePipeline({step});
model.fit(X_train, []);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order.

**JavaScript / WASM (source-verified):** [`PiecewiseSNV.fit(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L7576).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.PiecewiseSNV();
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
let id = "preprocessing.scatter.piecewise_snv";
let inputs = FitInputs::new(x);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. Keep the same column order for new samples in x_new.

## Explanations

### Bibliographic source

No single paper canonically defines this interval variant. It applies the SNV normalization of Barnes, Dhanoa & Lister (1989), https://doi.org/10.1366/0003702894202201, independently by interval.

### Mathematical principle

The axis is partitioned into non-overlapping windows of `window_size`. Within each window, each row is centered by its local mean and divided by its local standard deviation using `ddof`, with variance floored by `eps`.

### Appropriate uses

Removing region-dependent scatter while preserving separation between spectral regions better than a single global SNV statistic.

### Limits and validation

Window boundaries can cause jumps, and low-variance or narrow intervals amplify noise. Local normalization may erase broad analyte differences between regions.

### Implementation

`n4m.transform.scatter.PiecewiseSNV` calls `n4m_transform_piecewise_snv_*`; the exact interval and variance rules are in `cpp/src/c_api/c_api_advanced.cpp`.

The ABI-2 implementation is the `n4m_transform_piecewise_snv_*` lifecycle in libn4m.

### Sources and provenance

https://doi.org/10.1366/0003702894202201; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_advanced.cpp

## Qualification

Primary reference: PSNV::lsnv 0.1.0.
Nonoverlapping balanced segments with sample standard deviation. The widths 48, 63 and 96 use 3, 4 and 3 segments, respectively.

[Package source or manual](https://github.com/dalcannon/PSNV-project/blob/fdb0a0847f46b8e02da1f629a661fdcf73cb2fdc/R/R/lsnv.R)

Use preset=psnv with 3, 4 and 3 segments for widths 48, 63 and 96, respectively. 3/3 portable CLI cells within atol 1e-12 + rtol 1e-10. Maximum absolute 1.33227e-15 and relative 9.68686e-14.

- Secondary: PSNV lsnv fdb0a0847f46b8e02da1f629a661fdcf73cb2fdc (`equivalent-on-domain`). Compare Methods with `preset=psnv` against the authors' MATLAB implementation in GNU Octave 10.3.0. The widths 48, 63 and 96 use 3, 4 and 3 segments, respectively.
  3/3 portable CLI cells within atol 1e-12 + rtol 1e-10. Maximum absolute 0 and relative 0.

The widths 48, 63 and 96 use 3, 4 and 3 segments, respectively. Uneven segment sizes are retained.
All transformed held-out channels, including edge windows.

3/3 portable CLI cells within atol 1e-12 + rtol 1e-10. Maximum absolute 1.33227e-15 and relative 9.68686e-14.
`benchmarks/cross_binding/tests/test_s17a_published.py:test_published_profile`


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)