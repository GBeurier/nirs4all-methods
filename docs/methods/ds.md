# `ds` — Direct Standardisation

_Group_: **Calibration transfer** · _Registry tolerance_: `1e-08`
 · _Parity reference_: **published reference, recorded draws** (chemotools.adaptation.DirectStandardization)

## Description

DS — Direct Standardization (§13)

> **Registry note** — Base R minimum-norm least squares through the origin on all bands.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `fit_intercept` | `bool` | `false` | Center both blocks and restore the target mean after mapping. |
| `n_components` | `int` | `0` | Cap retained singular directions. Zero retains all resolved directions. Minimum `0`. |
| `tol` | `double` | `0.0` | Relative cutoff. Zero uses machine epsilon times the larger source dimension. Minimum `0.0`. |
| `preset` | `enum` | `"none"` | specproc centers both blocks and truncates singular values at a relative tolerance of 1e-8. Values are `none`, `specproc`. |

### Presets

`preset="<id>"` applies the values below. Fixed values are the package's conventions; an explicit other value is refused. Defaults are package argument defaults that an explicit value overrides. An explicit value equal to the catalog default counts as unset under a preset; use `preset="none"` to run with explicit options only.

| Preset | Reference | Fixed | Defaults |
|---|---|---|---|
| `specproc` | specProc DS, centered truncated SVD | `fit_intercept=true` | `tol=1e-8` |

## Explanations

### Bibliographic source

Wang, Y., Veltkamp, D. J. & Kowalski, B. R. (1991). *Multivariate instrument standardisation*. Analytical Chemistry 63(23), 2750–2756. Verified primary link: [https://doi.org/10.1021/ac00023a016](https://doi.org/10.1021/ac00023a016).

### Mathematical principle

Direct Standardisation (DS) learns a **single global transfer matrix** $\mathbf{F}$ that maps secondary-instrument spectra back onto the primary instrument: $\hat{\mathbf{X}}_{\mathrm{primary}} = \mathbf{X}_{\mathrm{secondary}} \mathbf{F}$. The matrix is fit by least squares on a small set of transfer-standard samples measured on both instruments, typically with a Tikhonov ridge for stability.

DS is the simplest member of the calibration-transfer family and works well when the inter-instrument response is approximately linear and stationary — i.e. when instrument differences amount to a constant linear transformation that is invariant across the spectrum. When the transformation varies across wavelength bands (common in dispersive vs FT spectrometers) the global transfer matrix produces band-mixing artefacts and PDS should be used instead.

A canonical workflow: fit DS on $\le 30$ transfer standards, apply $\mathbf{F}$ to all subsequent secondary-instrument spectra, then use a single PLS model fit only on primary data.

### Appropriate uses

Transferring spectra from a secondary instrument to a reference instrument using paired standards.

### Limits and validation

Requires representative paired transfer samples and a stable linear relation between instruments.

### Implementation

`n4m_domain_adaptation_ds_fit` (TransformerMixin in tier 2). Reference: R `chemometrics::stdize`.

### Sources and provenance

Current implementation: [cpp/src/core/extra_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/extra_pls.cpp).

## Qualification

Primary reference: chemotools.adaptation.DirectStandardization c7a53094c3b4ec789e3e4985c5bea95870426298.
Paired finite standards with an uncentered minimum-norm transfer map and the NumPy SVD rank cutoff. The measured designs are full-rank paired standards at widths 4 and 9, with binary32 rounding before native and reference fits.

[Package source or manual](https://github.com/paucablop/chemotools/blob/c7a53094c3b4ec789e3e4985c5bea95870426298/chemotools/adaptation/_direct_standardization.py)

fit_intercept=false (default), tol=0. The secondary-instrument fit rows are X; primary references are X_source. 2/2 portable CLI cells within atol 1e-12 + rtol 1e-10. Maximum absolute 1.59872e-14 and relative 1.60978e-14.

- Secondary: specProc::ds 0.9.0 (`equivalent-on-domain`). Centered paired standards with a resolved truncated singular subspace.
  2/2 portable CLI cells within atol 1e-12 + rtol 1e-10. Maximum absolute 1.42109e-14 and relative 1.00836e-14.

Campaign paired affine calibration with 32 standards at widths 4 and 9.
Full held-out spectra transferred to the primary instrument.

2/2 portable CLI cells within atol 1e-12 + rtol 1e-10. Maximum absolute 1.59872e-14 and relative 1.60978e-14.
`benchmarks/cross_binding/tests/test_s17a_published.py:test_published_profile`


### API and bindings

**C ABI (ABI 2):** [`n4m_domain_adaptation_ds_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L220). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`DS(*, fit_intercept=False, n_components=0, tol=0, preset='none')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L5487).

```python
from n4m.roles import DS

model = DS()
model.fit(X_train, X_target=X_target)
transformed = model.transform(X_new)
```

Use one sample per row. Pair each row of X_target with the same sample in X_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_ds(fit_intercept = FALSE, n_components = 0L, tol = 0.0, preset = "none")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1483).

```r
library(n4m)
spec <- n4m_ds()
fit <- n4m_estimator_fit(spec, X_train, X_target = X_target)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Pair source and target calibration spectra in the same row order.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'models.transfer.ds');
model = n4m.RolePipeline({step});
model.fit(X_train, [], struct('X_target', X_target));
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Pair source and target calibration spectra in the same row order.

**JavaScript / WASM (source-verified):** [`DS.fit(X_train, undefined, { XTarget: X_target })`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L5937).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.DS();
let transformed;
try {
  model.fit(X_train, undefined, { XTarget: X_target });
  transformed = model.transform(X_new);
} finally {
  model.dispose();
}
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row. Pair each row of X_target with the same sample in X_train. Keep the same columns for new samples in X_new.

**Rust (source-verified):** [`n4m::roles::Estimator::new`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{Estimator, FitInputs};

let ctx = Context::new()?;
let id = "models.transfer.ds";
let inputs = FitInputs::new(x).x_target(x_target);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. Pair each row of x_target with the same sample in x. Keep the same column order for new samples in x_new.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **Primary** — chemotools.adaptation.DirectStandardization (Python, established-package): fit_intercept=false (default), tol=0. The secondary-instrument fit rows are X; primary references are X_source. 2/2 portable CLI cells within atol 1e-12 + rtol 1e-10. Maximum absolute 1.59872e-14 and relative 1.60978e-14.. The native and published calls use the same calibration matrix.

- **Secondary** — specProc::ds (R) · `equivalent-on-domain` with `preset=specproc`. Centered paired standards with a resolved truncated singular subspace. 2/2 portable CLI cells within atol 1e-12 + rtol 1e-10. Maximum absolute 1.42109e-14 and relative 1.00836e-14.

- **Parity evidence** — 2/2 portable CLI cells within atol 1e-12 + rtol 1e-10. Maximum absolute 1.59872e-14 and relative 1.60978e-14. `benchmarks/cross_binding/tests/test_s17a_published.py:test_published_profile`; protocol in [selector published references](../parity/selector_published_references.md). Timings and the per-case comparison are in the anchored campaign.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)