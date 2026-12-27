# `aug_detector_rolloff` — Detector sensitivity roll-off artifact

_Group_: **Augmentation** · _C ABI_: `n4m_augmentation_detector_rolloff_*`

## Description

Detector edge roll-off artifact.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `detector_model` | `enum` | `"generic_nir"` | Illustrative detector sensitivity curve and wavelength coverage. Values are `ingaas_standard`, `ingaas_extended`, `pbs`, `silicon_ccd`, `generic_nir`. |
| `effect_strength` | `double` | `1.0` | Scales the detector response falloff and baseline artifact. |
| `noise_amplification` | `double` | `0.02` | Scale of the extra noise as detector sensitivity falls. |
| `include_baseline_distortion` | `bool` | `true` | Add a smooth baseline distortion where detector sensitivity falls. |
| `seed` | `int` (optional) | `0` | Seed that makes random draws reproducible. Minimum `0`. |

A parameter that a call leaves unset (`None` in Python, `NULL` in R) takes the default of this table.

## API and bindings

**C ABI (ABI 2):** [`n4m_augmentation_detector_rolloff_apply`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/instrument.h#L56) · [`n4m_augmentation_detector_rolloff_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/instrument.h#L49) · [`n4m_augmentation_detector_rolloff_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/instrument.h#L61). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`DetectorRolloff(*, detector_model='generic_nir', effect_strength=1, noise_amplification=0.02, include_baseline_distortion=True, seed=None)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L1458).

```python
from n4m.roles import DetectorRolloff

X_aug = DetectorRolloff().augment(X_train, axis=axis)
```

Use one sample per row. List wavelengths in column order.

**R (source-verified):** [`n4m_detector_rolloff(detector_model = "generic_nir", effect_strength = 1.0, noise_amplification = 0.02, include_baseline_distortion = TRUE, seed = NULL)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L731).

```r
library(n4m)
spec <- n4m_detector_rolloff()
augmented <- n4m_augment(spec, X_train, axis = wavelengths)
```

Use training spectra only. Supply increasing wavelengths in nm.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
aux = struct('axis', wavelengths);
result = n4m.procedure('augmentation.edge_artifacts.detector_rolloff', X_train, struct(), [], [], aux);
```

Use training spectra only. Supply increasing wavelengths in nm.

**JavaScript / WASM (source-verified):** [`DetectorRolloff.augment(X_train, axis)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L1451).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const X_aug = new n4m.DetectorRolloff().augment(X_train, axis);
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row. List wavelengths in column order.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, run_procedure};

let ctx = Context::new()?;
let id = "augmentation.edge_artifacts.detector_rolloff";
let inputs = FitInputs::new(x).axis(&wavelengths);
let result = run_procedure(&ctx, id, None, &inputs)?;
let augmented = result.double_matrix("X")?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. Give wavelengths in nm in column order.

## Explanations

### Bibliographic source

No single paper defines the five detector presets in this implementation. They are literature-inspired internal curves; the enum and native source are the auditable specification.

### Mathematical principle

The selected InGaAs, extended InGaAs, PbS, silicon CCD, or generic NIR preset defines an optimal range, roll-off rate, and minimum sensitivity. Falling sensitivity toward the edges amplifies random noise and, when enabled, adds a small baseline distortion; `effect_strength` and `noise_amplification` scale these terms.

### Appropriate uses

Robustness testing near detector range limits or across detector technologies.

### Limits and validation

Presets are not manufacturer response calibrations and require a meaningful wavelength axis. They should not be used to identify a detector or predict its signal-to-noise ratio.

### Implementation

Python role API `n4m.augmentation.instrument.DetectorRollOffAugmenter`; ABI 2 family `n4m_augmentation_detector_rolloff_{create,apply,destroy}`.

The ABI-2 implementation is the `n4m_augmentation_detector_rolloff_*` lifecycle in libn4m.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/augmentation/edge_artifacts/detector_rolloff.h

## Qualification

No published implementation verified.


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)