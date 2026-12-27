# `signal_type_detector` — n4m.transform.signal_conversion.signal_type_detector

_Namespace_: **`n4m.transform.signal_conversion`** · _Fully-qualified_: `n4m.transform.signal_conversion.signal_type_detector` · _Catalog id_: `utilities.signal_type_detector`

## API surface

**C ABI (ABI 2):** [`n4m_transform_signal_type_detector`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/signal_conversion.h#L76). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`SignalTypeDetector(*, confidence_threshold=0.7, wavelength_unit='nm', include_reason=False)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L9450).

```python
from n4m.roles import SignalTypeDetector

result = SignalTypeDetector().run(X)
```

Use one sample per row.

**R (source-verified):** [`n4m_signal_type_detector(confidence_threshold = 0.7, wavelength_unit = "nm", include_reason = FALSE)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L2199).

```r
library(n4m)
spec <- n4m_signal_type_detector()
result <- n4m_run(spec, X)
```

Use one row per sample and one column per feature.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
result = n4m.procedure('utilities.signal_type_detector', X);
```

Use one row per sample and one column per feature.

**JavaScript / WASM (source-verified):** [`SignalTypeDetector.run(X)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L10239).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const result = new n4m.SignalTypeDetector().run(X);
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, run_procedure};

let ctx = Context::new()?;
let id = "utilities.signal_type_detector";
let inputs = FitInputs::new(x);
let result = run_procedure(&ctx, id, None, &inputs)?;
let signal_type = result.scalar("signal_type")?;
let confidence = result.scalar("confidence")?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `confidence_threshold` | `double` | `0.7` | Minimal confidence required to assign an inferred signal type. Minimum `0.0`. Maximum `1.0`. |
| `wavelength_unit` | `enum` | `"nm"` | Coordinate unit of the supplied axis. Water-band locations use vacuum wavelengths in nanometres. Values are `nm`, `um`, `cm-1`. |
| `include_reason` | `bool` | `false` | Include the detector explanation in the reason string vector. |

## Explanations

### Bibliographic source

No canonical scientific paper defines these thresholds. This is an n4m compatibility heuristic, and `signal_type_detector.c` is the authoritative specification.

### Mathematical principle

NaN-skipping global min, max, mean, and standard deviation first detect centered, standardized, or derivative-like data and return `UNKNOWN`. Otherwise range/mean rules score absorbance, fractional/percent reflectance, and fractional/percent transmittance. Optional wavelength cues near 1450, 1940, and 2500 nm adjust scores; confidence is the best score divided by the score sum and is thresholded.

### Appropriate uses

Advisory detection of likely raw signal units before choosing absorbance or percentage conversion in an ingestion workflow.

### Limits and validation

Reflectance and transmittance ranges overlap, so classification is inherently ambiguous. Water-band cues assume wavelengths in nm and representative NIR coverage. The enum contains additional types that this heuristic does not currently score.

### Implementation

`n4m.transform.signal_conversion.signal_type_detector` wraps `n4m_transform_signal_type_detector`; all thresholds and the 256-byte reason string are defined in `cpp/src/core/utilities/signal_type_detector.c`.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/utilities/signal_type_detector.c

## Qualification

No published implementation verified. The original scoring protocol has hand-calculated analytic witnesses.

## Catalog note

Estimates absorbance, fractional or percent reflectance, and fractional or percent transmittance from the supplied spectra. Ignores NaN observations. An optional wavelength axis in nanometres adds water-band cues. Confidence below the configured threshold returns an unknown signal type.


_See also_: [methods index](index.md).