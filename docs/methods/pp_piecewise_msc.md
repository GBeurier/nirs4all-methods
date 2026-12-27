# `pp_piecewise_msc` — Piecewise multiplicative scatter correction

_Group_: **Signal transforms** · _C ABI_: `n4m_transform_piecewise_msc_*`

## Description

Apply MSC independently inside fixed wavelength intervals.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `window_size` | `int` | `32` | Number of channels in each disjoint regression block. Minimum `1`. |
| `reference` | `double_array` | `[]` | Spectrum against which the local additive and multiplicative scatter are estimated. |
| `eps` | `double` | `1e-12` | Small positive floor guarding correction in near-degenerate spectra or windows. Minimum `0.0`. |
| `segments` | `int` | `0` | Number of package-style intervals with at most one channel of difference in their lengths. Zero uses the native window size. Minimum `0`. |

## API and bindings

**C ABI (ABI 2):** [`n4m_transform_piecewise_msc_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L292) · [`n4m_transform_piecewise_msc_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L295) · [`n4m_transform_piecewise_msc_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L297) · [`n4m_transform_piecewise_msc_is_fitted`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L302) · [`n4m_transform_piecewise_msc_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L299). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`PiecewiseMSC(*, window_size=32, reference=(), eps=1e-12, segments=0)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L6817).

```python
from n4m.roles import PiecewiseMSC

model = PiecewiseMSC()
model.fit(X_train)
transformed = model.transform(X_new)
```

Use one sample per row. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_piecewise_msc(window_size = 32L, reference = c(), eps = 1e-12, segments = 0L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1775).

```r
library(n4m)
spec <- n4m_piecewise_msc()
fit <- n4m_estimator_fit(spec, X_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'preprocessing.scatter.piecewise_msc');
model = n4m.RolePipeline({step});
model.fit(X_train, []);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order.

**JavaScript / WASM (source-verified):** [`PiecewiseMSC.fit(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L7456).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.PiecewiseMSC();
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
let id = "preprocessing.scatter.piecewise_msc";
let inputs = FitInputs::new(x);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. Keep the same column order for new samples in x_new.

## Explanations

### Bibliographic source

No single paper canonically defines this fixed-window variant. It applies the MSC model of Geladi, MacDougall & Martens (1985), https://doi.org/10.1366/0003702854248656, independently by interval.

### Mathematical principle

The wavelength axis is partitioned into non-overlapping windows. Within each window and row, local intercept and slope are estimated against the corresponding reference segment, and every value in that window is corrected by $(x-a)/b$.

### Appropriate uses

Scatter correction when gain and offset differ between broad spectral regions.

### Limits and validation

Independent windows can create discontinuities and short or flat segments make slopes unstable. The reference is training-dependent and the method can remove regional chemical amplitude differences.

### Implementation

`n4m.transform.scatter.PiecewiseMSC` wraps `n4m_transform_piecewise_msc_*`; reference fitting and segment OLS are in `cpp/src/c_api/c_api_advanced.cpp`.

The ABI-2 implementation is the `n4m_transform_piecewise_msc_*` lifecycle in libn4m.

### Sources and provenance

https://doi.org/10.1366/0003702854248656; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_advanced.cpp

## Qualification

Primary reference: PSNV::lmsc 0.1.0.
Balanced nonoverlapping segments with a supplied calibration reference and nonsingular local scatter fits. The widths 48, 63 and 96 use 3, 4 and 3 segments, respectively.

[Package source or manual](https://github.com/dalcannon/PSNV-project/blob/fdb0a0847f46b8e02da1f629a661fdcf73cb2fdc/R/R/lmsc.R)

The widths 48, 63 and 96 use 3, 4 and 3 segments, respectively. 3/3 portable CLI cells within atol 1e-12 + rtol 1e-10. Maximum absolute 1.86517e-13 and relative 6.45096e-13.

- Secondary: PSNV lmsc fdb0a0847f46b8e02da1f629a661fdcf73cb2fdc (`equivalent-on-domain`). The authors' MATLAB implementation runs in GNU Octave 10.3.0. The widths 48, 63 and 96 use 3, 4 and 3 segments, respectively.
  3/3 portable CLI cells within atol 1e-12 + rtol 1e-10. Maximum absolute 9.59233e-14 and relative 1.65548e-12.

The widths 48, 63 and 96 use 3, 4 and 3 segments, respectively. Uneven segment sizes are retained.
All transformed held-out channels, including edge windows.

3/3 portable CLI cells within atol 1e-12 + rtol 1e-10. Maximum absolute 1.86517e-13 and relative 6.45096e-13.
`benchmarks/cross_binding/tests/test_s17a_published.py:test_published_profile`


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)