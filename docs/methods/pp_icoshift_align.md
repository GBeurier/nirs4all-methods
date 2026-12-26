# `pp_icoshift_align` — Interval correlation optimized shifting (icoshift)

_Group_: **Signal transforms** · _C ABI_: `n4m_transform_icoshift_align_*`

## Description

Interval correlation shifting with fixed-size intervals.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `reference` | `double_array` | `[]` | Spectrum defining the alignment target. An empty reference uses the calibration mean. |
| `interval_size` | `int` | `32` | Nominal number of channels in one wavelength alignment region. Minimum `1`. |
| `max_shift` | `int` | `5` | Maximum searched displacement from the original channel positions. Minimum `0`. |
| `tail_mode` | `enum` | `"align"` | With `align`, align all intervals. With `keep_last`, copy the final interval unchanged, including when it is full-width. Values are `align`, `keep_last`. |
| `lag_bounds` | `enum` | `"manual"` | With `manual`, each aligned interval of length $L$ must satisfy $L>\mathrm{max\_shift}$. With `half_interval`, use $\lfloor L/2\rfloor$ in each direction and ignore `max_shift` for the search. Values are `manual`, `half_interval`. |
| `preset` | `enum` | `"none"` | The icoshift_octave preset selects magnitude_full_intervals for the tested Octave transforms. Values are `none`, `icoshift_octave`. |

### Presets

`preset="<id>"` applies the values below. Fixed values are the package's conventions; an explicit other value is refused. Defaults are package argument defaults that an explicit value overrides. An explicit value equal to the catalog default counts as unset under a preset; use `preset="none"` to run with explicit options only.

| Preset | Reference | Fixed | Defaults |
|---|---|---|---|
| `icoshift_octave` | icoshift 3.0 with complex inverse FFT under GNU Octave | `correlation_peak=magnitude_full_intervals` | — |

## API and bindings

**C ABI (ABI 2):** [`n4m_transform_icoshift_align_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/alignment.h#L26) · [`n4m_transform_icoshift_align_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/alignment.h#L29) · [`n4m_transform_icoshift_align_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/alignment.h#L31) · [`n4m_transform_icoshift_align_is_fitted`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/alignment.h#L36) · [`n4m_transform_icoshift_align_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/alignment.h#L33). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`IcoshiftAlignment(*, reference=(), interval_size=32, max_shift=5, tail_mode='align', lag_bounds='manual', preset='none')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L5604).

```python
from n4m.roles import IcoshiftAlignment

model = IcoshiftAlignment()
model.fit(X_train)
transformed = model.transform(X_new)
```

Use one sample per row. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_icoshift_align(reference = c(), interval_size = 32L, max_shift = 5L, tail_mode = "align", lag_bounds = "manual", preset = "none")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1509).

```r
library(n4m)
spec <- n4m_icoshift_align()
fit <- n4m_estimator_fit(spec, X_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'preprocessing.alignment.icoshift_align');
model = n4m.RolePipeline({step});
model.fit(X_train, []);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order.

**JavaScript / WASM (source-verified):** [`IcoshiftAlignment.fit(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L6067).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.IcoshiftAlignment();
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
let id = "preprocessing.alignment.icoshift_align";
let inputs = FitInputs::new(x);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. Keep the same column order for new samples in x_new.

## Explanations

### Bibliographic source

Savorani, F., Tomasi, G. & Engelsen, S. B. (2010). icoshift: A versatile tool for the rapid
alignment of 1D NMR spectra. Journal of Magnetic Resonance 202(2), 190-202.
[DOI](https://doi.org/10.1016/j.jmr.2009.11.012).

### Mathematical principle

Compare each interval with its reference by correlation over candidate shifts, then apply the winning shift inside the interval. Replicate interval endpoints when the shifted index falls outside the interval. By default, align every interval with the manual lag bound, including the final interval.

For an interval of length $L$, evaluate the zero-padded cross-product $\sum_j r_j x_{j+k}$
over admissible integer shifts $k$. Terms with shifted indices outside the interval
contribute zero, and the first maximum in ascending shift order wins. For the winning shift,
return $y_j=x_{\min(L-1,\max(0,j+k))}$. A positive $k$ moves spectral content to lower
channel indices.

### Appropriate uses

Align corresponding spectral bands by estimating an integer shift for each wavelength interval.

Use for fast correction of piecewise-constant channel shifts when peak order is stable. Independent intervals can create seams, and weak intervals yield unstable correlations. With manual lag bounds, every interval being aligned must be longer than `max_shift`.

### Limits and validation

The translated peaks, both Laplace inputs and the random walks agree with the Octave profile. Stock pyicoshift 0.0.3 selects the same lags as the default on every non-final interval of all four fixtures. The authors' code has not been run under MATLAB.

### Implementation

The generic transformer stores the provided reference spectrum or the calibration mean and
applies the interval alignment to later spectra. [Native
implementation](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_advanced.cpp).

GNU Octave 10.3.0 can return a complex inverse FFT with tiny imaginary parts. Its maximum then orders correlations by magnitude, so an anticorrelation can win. For real correlations use the signed default. For pyicoshift 0.0.3 use the explicit interval or whole-spectrum profiles in Qualification.

The ABI-2 implementation is the `n4m_transform_icoshift_align_*` lifecycle in libn4m.

### Sources and provenance

https://doi.org/10.1016/j.jmr.2009.11.012; https://sid.erda.dk/share_redirect/ahniduE2Fz/icoshift%203.0.zip; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_advanced.cpp

## Qualification

Primary reference: Authors' icoshift.m 3.0.
Explicit consecutive windows with unique maxima, manual lags and previous-point filling. The icoshift_octave preset scores magnitude on complete windows and signed correlation on a short tail.

[Package source or manual](https://sid.erda.dk/share_redirect/ahniduE2Fz/icoshift%203.0.zip)

All four stock fixtures agree with icoshift 3.0 under GNU Octave 10.3.0. Complex inverse FFT results use magnitude ordering. A real transform can use the signed default. MATLAB was unavailable.

- Secondary: pyicoshift.Icoshift 0.0.3 (`equivalent-on-domain`). For finite spectra with explicit consecutive windows and adjacent filling, use tail_mode=keep_last and lag_bounds=manual with matching integer lags. For whole-spectrum alignment use one interval, tail_mode=align and lag_bounds=half_interval. With one interval, keep_last copies the entire input.

Explicit consecutive windows with unique maxima, manual lags and previous-point filling. The icoshift_octave preset scores magnitude on complete windows and signed correlation on a short tail.
Complete held-out array.

All four stock fixtures agree with icoshift 3.0 under GNU Octave 10.3.0. Complex inverse FFT results use magnitude ordering. A real transform can use the signed default. MATLAB was unavailable. Elementwise atol 1e-12 + rtol 1e-10.
`benchmarks/cross_binding/tests/test_published_references_alignment.py:test_icoshift_matches_the_authors_code`


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)