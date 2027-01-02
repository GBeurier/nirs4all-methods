# `pp_modpoly` — Modified-polynomial baseline correction (ModPoly)

_Group_: **Baseline correction** · _C ABI_: `n4m_transform_modpoly_*`

## Description

Estimate and subtract a smooth fluorescence background beneath positive spectral peaks.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `polyorder` | `int` | `2` | Polynomial degree used for the smooth background. Minimum `0`. |
| `max_iter` | `int` | `250` | Maximum number of clipping and refitting steps after the initial fit. Minimum `1`. |
| `tol` | `double` | `0.001` | Threshold for the selected spectrum-change or baseline-change stop, or the previous-spectrum paper rule. Original-spectrum paper stopping uses only the count and ignores this tolerance. Minimum `0.0`. |
| `reference_spectrum` | `enum` | `"original"` | Clip against the original intensities or the preceding clipped spectrum. Values are `original`, `previous`. |
| `stop_rule` | `enum` | `"paper"` | Compare peak counts in the original-spectrum paper profile, compare fitted baselines in the previous-spectrum paper profile, or use one of the explicit change rules. Values are `paper`, `spectrum_change`, `baseline_change`. |

## API and bindings

**C ABI:** [`n4m_transform_modpoly_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/baseline.h#L82) · [`n4m_transform_modpoly_create_v2`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/baseline.h#L95) · [`n4m_transform_modpoly_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/baseline.h#L100) · [`n4m_transform_modpoly_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/baseline.h#L101). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`ModPoly(*, polyorder=2, max_iter=250, tol=0.001, reference_spectrum='original', stop_rule='paper')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L6281).

```python
from n4m.roles import ModPoly

model = ModPoly()
model.fit(X_train)
transformed = model.transform(X_new)
```

Use one sample per row. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_modpoly(polyorder = 2L, max_iter = 250L, tol = 0.001, reference_spectrum = "original", stop_rule = "paper")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1635).

```r
library(n4m)
spec <- n4m_modpoly()
fit <- n4m_estimator_fit(spec, X_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'preprocessing.baselines.modpoly');
model = n4m.RolePipeline({step});
model.fit(X_train, []);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order.

**JavaScript / WASM (source-verified):** [`ModPoly.fit(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L6720).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.ModPoly();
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
let id = "preprocessing.baselines.modpoly";
let inputs = FitInputs::new(x);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. Keep the same column order for new samples in x_new.

## Explanations

### Bibliographic source

Lieber & Mahadevan-Jansen (2003), *Automated Method for Subtraction of Fluorescence from Biological Raman Spectra*, Applied Spectroscopy 57(11), 1363–1367, https://doi.org/10.1366/000370203322554518 (the default, `reference_spectrum = "original"`) and Gan, Ruan & Mo (2006), *Baseline correction by improved iterative polynomial fitting with automatic threshold*, Chemometrics and Intelligent Laboratory Systems 82(1–2), 59–65, https://doi.org/10.1016/j.chemolab.2005.08.009 (`reference_spectrum = "previous"`). The improved variant of Zhao, Lui, McLean & Zeng (2007), *Automated Autofluorescence Background Subtraction Algorithm for Biomedical Raman Spectroscopy*, Applied Spectroscopy 61(11), 1225–1232, https://doi.org/10.1366/000370207782597003 is IModPoly.

### Mathematical principle

Scale channel positions to $[-1,1]$. Repeatedly fit a least-squares polynomial to the working spectrum, clipping peak regions between fits. By default compare each polynomial with the original spectrum and count channels where the fitted polynomial exceeds the original intensity. Stop when that count is zero or unchanged.

### Appropriate uses

Subtracting smooth fluorescence from spectra containing mostly positive, relatively narrow peaks.

### Limits and validation

High degrees can cause oscillations near the ends. Negative bands violate the one-sided clipping assumption.

### Implementation

For R baseline 1.3-7 `modpolyfit`, use `reference_spectrum="original"` and `stop_rule="spectrum_change"`. For pybaselines 1.2.1 use `stop_rule="baseline_change"` and choose the same clipping spectrum.

### Sources and provenance

https://doi.org/10.1366/000370203322554518; https://doi.org/10.1016/j.chemolab.2005.08.009; https://CRAN.R-project.org/package=baseline; https://pypi.org/project/pybaselines/; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/baselines/modpoly.c


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)