# `aug_detector_rolloff` — Detector sensitivity roll-off artifact

_Group_: **Augmentation** · _C ABI_: `n4m_augmentation_detector_rolloff_*`

## Description

Simulate the rise in noise and baseline distortion at the limits of a detector's usable range.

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

**C ABI:** [`n4m_augmentation_detector_rolloff_apply`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/instrument.h#L56) · [`n4m_augmentation_detector_rolloff_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/instrument.h#L49) · [`n4m_augmentation_detector_rolloff_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/instrument.h#L61). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`DetectorRolloff(*, detector_model='generic_nir', effect_strength=1, noise_amplification=0.02, include_baseline_distortion=True, seed=None)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L1452).

```python
from n4m.roles import DetectorRolloff

X_aug = DetectorRolloff().augment(X_train, axis=axis)
```

Use one sample per row. List wavelengths in column order.

**R (source-verified):** [`n4m_detector_rolloff(detector_model = "generic_nir", effect_strength = 1.0, noise_amplification = 0.02, include_baseline_distortion = TRUE, seed = NULL)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L743).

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

**JavaScript / WASM (source-verified):** [`DetectorRolloff.augment(X_train, axis)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L1445).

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

Sensitivity controls the added noise and baseline. The signal itself is not multiplied by sensitivity. The optimal range (nm), decay rate (per nm) and minimum sensitivity are 1000–1600, 0.008, 0.30 for standard InGaAs, 1100–2200, 0.005, 0.20 for extended InGaAs, 1000–2800, 0.004, 0.25 for PbS, 400–900, 0.015, 0.10 for silicon and 900–1700, 0.006, 0.35 for generic NIR.

For distance $d$ outside the detector's optimal wavelength interval, sensitivity is $s(d)=s_{\min}+(1-s_{\min})e^{-khd}$, where $k$ is the detector roll-off coefficient and $h$ the effect strength. Sensitivity is one within the interval. Add $\sigma_n[(\operatorname{clip}(s,0.1,1))^{-1}-1]Z$ with $Z\sim N(0,1)$ and noise control $\sigma_n$. If enabled, add a baseline of $0.01h(1-s)$.

### Appropriate uses

Simulate the rise in noise and baseline distortion at the limits of a detector's usable range.

### Limits and validation

Supply finite, strictly increasing wavelengths in nm. Use for illustrative stress tests. The detector constants have no verified experimental source.

### Implementation

The calculation is implemented in `cpp/src/core/augmentation/edge_artifacts/detector_rolloff.c`. No published implementation was verified for this procedure.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/augmentation/edge_artifacts/detector_rolloff.h


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)