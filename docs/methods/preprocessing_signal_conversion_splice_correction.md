# `splice_correction` — n4m.transform.signal_conversion.splice_correction

_Namespace_: **`n4m.transform.signal_conversion`** · _Fully-qualified_: `n4m.transform.signal_conversion.splice_correction` · _Catalog id_: `preprocessing.signal_conversion.splice_correction`

## API surface

**C ABI:** no standalone exported symbol is declared for this method.

**Python (source-verified):** [`SpliceCorrection(*, splices=None, reference_segment=1, method='multiplicative', window=0, taper=False, axis_unit=None)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L7278).

```python
from n4m.roles import SpliceCorrection

model = SpliceCorrection(splices=splices)
model.fit(X_train, axis=axis)
transformed = model.transform(X_new)
```

Use one sample per row. Give the detector join positions in the units of the axis. List wavelengths in column order. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_splice_correction(splices = NULL, reference_segment = 1L, method = "multiplicative", window = 0.0, taper = FALSE, axis_unit = NULL)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1869).

```r
library(n4m)
spec <- n4m_splice_correction(splices = splices)
fit <- n4m_estimator_fit(spec, X_train, axis = wavelengths)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Supply increasing wavelengths in nm. Set splices to the detector boundaries in wavelength units.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'preprocessing.signal_conversion.splice_correction');
step.params = struct('splices', splices);
model = n4m.RolePipeline({step});
model.fit(X_train, [], struct('axis', wavelengths));
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Supply increasing wavelengths in nm. Set splices to the detector boundaries in wavelength units.

**JavaScript / WASM (source-verified):** [`SpliceCorrection.fit(X_train, undefined, { axis })`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L7971).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.SpliceCorrection({ splices });
let transformed;
try {
  model.fit(X_train, undefined, { axis });
  transformed = model.transform(X_new);
} finally {
  model.dispose();
}
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row. Give the detector join positions in the units of the axis. List wavelengths in column order. Keep the same columns for new samples in X_new.

**Rust (source-verified):** [`n4m::roles::Estimator::new`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{Estimator, FitInputs, Params};

let ctx = Context::new()?;
let id = "preprocessing.signal_conversion.splice_correction";
let inputs = FitInputs::new(x).axis(&wavelengths);
let mut params = Params::new(&ctx, id)?;
params.set_double_array("splices", &splices)?;
let mut model = Estimator::new(&ctx, id, Some(&params))?;
model.fit(&ctx, &inputs)?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. Supply the detector join positions in splices, in the same units as the axis. Give wavelengths in nm in column order. Keep the same column order for new samples in x_new.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `splices` | `double_array` (required) | `—` | First channel of each detector segment after the initial segment. |
| `reference_segment` | `int` | `1` | Detector segment whose intensity level anchors the splice corrections. Minimum `0`. |
| `method` | `enum` | `"multiplicative"` | Use an additive offset or a multiplicative factor to correct segment mismatches. Values are `multiplicative`, `additive`. |
| `window` | `double` | `0.0` | Width of the local neighbourhood used to estimate the splice correction. Minimum `0.0`. |
| `taper` | `bool` | `false` | Number of channels over which the applied splice correction is tapered. |
| `axis_unit` | `enum` (optional) | `"unspecified"` | Units used to interpret the spectral axis across each detector splice. Values are `unspecified`, `nm`, `um`, `cm-1`. |

A parameter that a call leaves unset (`None` in Python, `NULL` in R) takes the default of this table.

## Explanations

### Bibliographic source

Hueni & Bialek (2017), *Cause, effect, and correction of field spectroradiometer interchannel radiometric steps*, IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing 10(4), 1542–1551, https://doi.org/10.1109/JSTARS.2016.2625043.

### Mathematical principle

The axis is cut into detector segments at `splices` (the first band of each following detector). Segments are corrected outward from `reference_segment`: the mean level of the bands within `window` axis units of the splice on the corrected neighbour's side is matched by the segment's own mean level, by their ratio (multiplicative) or difference (additive); `window` 0 uses the two adjacent bands. With `taper`, the correction decreases linearly with wavelength from full at the splice to none at the far end of the segment.

### Appropriate uses

Removing interchannel steps of multi-detector field spectroradiometers (ASD, Spectral Evolution, SVC) after reflectance is computed from raw spectra.

### Limits and validation

An empirical level match: it does not model the temperature-dependent detector response that causes the steps, and it trusts the reference detector. Vendor software may blend overlapping detectors differently (Spectral Evolution DARWin output differs by up to a few percent reflectance near the splices). A segment whose factor is not finite, and the segments beyond it, are NaN.

### Implementation

The native `preprocessing.signal_conversion.splice_correction` transformer is exposed as SpliceCorrection in Python and JS and as n4m_splice_correction in R; its state is the source axis (project 1.5.2, ABI 2.24.0 unchanged). External-reference parity: identical to specdal `jump_correct` (additive, every reference segment) and within 4e-16 relative of spectrolab `match_sensors` (multiplicative, tapered).

### Sources and provenance

https://doi.org/10.1109/JSTARS.2016.2625043; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/signal_conversion/splice_correction.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/parity/spectral_conversions/generate.py

## Catalog note

Detector splice (jump) correction of multi-detector spectra (ASD, Spectral Evolution, SVC) through the shared n4m_estimator_* role API, available since project 1.5.2 with ABI 2.24.0 unchanged. splices are the first wavelengths of each following detector; segments are corrected outward from reference_segment (0-based), each matched to its corrected neighbour by the ratio (multiplicative) or difference (additive) of the mean levels of the bands within window axis units of the splice on each side (window 0: the two adjacent bands). taper spreads the correction linearly from full at the splice to none at the far end of the segment. Additive with window 0 is the specdal jump_correct convention; multiplicative with taper is spectrolab match_sensors. A segment whose factor is not finite, and those beyond it, are NaN. The fitted state is the source axis. Optional axis_unit (ABI 2.26; nm, um, cm-1; unset means unspecified) declares the calibration unit of the axis fit input; when declared, the fit result publishes it as fit_axis_unit (also after an N4ME import), and when unspecified no unit is published. It does not change the values.


_See also_: [methods index](index.md).