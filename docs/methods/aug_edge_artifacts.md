# `aug_edge_artifacts` — Configured pipeline of four edge artifacts

_Group_: **Augmentation** · _C ABI_: `n4m_augmentation_edge_artifacts_*`

## Description

Stress-test spectral calibrations against several detector-edge distortions in a single perturbation.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `detector_roll_off` | `bool` | `true` | Include detector sensitivity loss at the wavelength range extremes. |
| `stray_light` | `bool` | `true` | Include absorbance compression from stray light. |
| `edge_curvature` | `bool` | `true` | Include a smooth background concentrated near the outer channels. |
| `truncated_peaks` | `bool` | `true` | Include tails of peaks centred outside the measured axis. |
| `overall_strength` | `double` | `1.0` | Common strength control for the enabled edge effects. |
| `detector_model` | `enum` | `"generic_nir"` | Illustrative sensitivity profile used by the roll-off stage. Values are `ingaas_standard`, `ingaas_extended`, `pbs`, `silicon_ccd`, `generic_nir`. |
| `seed` | `int` (optional) | `0` | Seed that makes random draws reproducible. Minimum `0`. |

A parameter that a call leaves unset (`None` in Python, `NULL` in R) takes the default of this table.

## API and bindings

**C ABI:** [`n4m_augmentation_edge_artifacts_apply`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/instrument.h#L137) · [`n4m_augmentation_edge_artifacts_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/instrument.h#L131) · [`n4m_augmentation_edge_artifacts_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/instrument.h#L142). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`EdgeArtifacts(*, detector_roll_off=True, stray_light=True, edge_curvature=True, truncated_peaks=True, overall_strength=1, detector_model='generic_nir', seed=None)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L1492).

```python
from n4m.roles import EdgeArtifacts

X_aug = EdgeArtifacts().augment(X_train, axis=axis)
```

Use one sample per row. List wavelengths in column order.

**R (source-verified):** [`n4m_edge_artifacts(detector_roll_off = TRUE, stray_light = TRUE, edge_curvature = TRUE, truncated_peaks = TRUE, overall_strength = 1.0, detector_model = "generic_nir", seed = NULL)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L749).

```r
library(n4m)
spec <- n4m_edge_artifacts()
augmented <- n4m_augment(spec, X_train, axis = wavelengths)
```

Use training spectra only. Supply increasing wavelengths in nm.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
aux = struct('axis', wavelengths);
result = n4m.procedure('augmentation.edge_artifacts.edge_artifacts', X_train, struct(), [], [], aux);
```

Use training spectra only. Supply increasing wavelengths in nm.

**JavaScript / WASM (source-verified):** [`EdgeArtifacts.augment(X_train, axis)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L1485).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const X_aug = new n4m.EdgeArtifacts().augment(X_train, axis);
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row. List wavelengths in column order.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, run_procedure};

let ctx = Context::new()?;
let id = "augmentation.edge_artifacts.edge_artifacts";
let inputs = FitInputs::new(x).axis(&wavelengths);
let result = run_procedure(&ctx, id, None, &inputs)?;
let augmented = result.double_matrix("X")?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. Give wavelengths in nm in column order.

## Explanations

### Bibliographic source

No paper defines this composite. It is an implementation-defined pipeline combining truncated peaks, curvature, stray light, and detector roll-off.

### Mathematical principle

Enabled effects run in the fixed order truncated peaks, edge curvature, stray-light compression, then detector roll-off. Each stage receives the output of the preceding enabled stage.

For stage transforms $T$ (truncated peaks), $S$ (stray light), $C$ (curvature) and $R$ (roll-off), return $R(S(C(T(x))))$ for input spectrum $x$. A disabled stage is the identity.

### Appropriate uses

Stress-test spectral calibrations against several detector-edge distortions in a single perturbation.

### Limits and validation

Supply finite, strictly increasing wavelengths in nm. The detector constants are illustrative. Their experimental basis is unverified. Each edge independently receives a peak with probability 0.3 when peaks are enabled. The separate truncated-peak method uses 0.5 by default.

### Implementation

The calculation is implemented in `cpp/src/c_api/c_api_augmenters_edge_splines_random.cpp`. No published implementation was verified for this procedure.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_augmenters_edge_splines_random.cpp#L426


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)