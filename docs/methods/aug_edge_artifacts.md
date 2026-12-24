# `aug_edge_artifacts` — Configured pipeline of four edge artifacts

_Group_: **Augmentation** · _C ABI_: `n4m_augmentation_edge_artifacts_*`

## Description

Combined edge artifact augmenter.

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

**C ABI (ABI 2):** [`n4m_augmentation_edge_artifacts_apply`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/instrument.h#L137) · [`n4m_augmentation_edge_artifacts_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/instrument.h#L131) · [`n4m_augmentation_edge_artifacts_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/instrument.h#L142). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`EdgeArtifacts(*, detector_roll_off=True, stray_light=True, edge_curvature=True, truncated_peaks=True, overall_strength=1, detector_model='generic_nir', seed=None)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L1462).

```python
from n4m.roles import EdgeArtifacts

X_aug = EdgeArtifacts().augment(X_train, axis=axis)
```

Use one sample per row. List wavelengths in column order.

**R (source-verified):** [`n4m_edge_artifacts(detector_roll_off = TRUE, stray_light = TRUE, edge_curvature = TRUE, truncated_peaks = TRUE, overall_strength = 1.0, detector_model = "generic_nir", seed = NULL)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L721).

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

**JavaScript / WASM (source-verified):** [`EdgeArtifacts.augment(X_train, axis)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L1466).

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

`truncated_peaks`, `edge_curvature`, `stray_light` and `detector_roll_off` enable the four suboperators. Each receives a deterministic child PCG64 stream and source-defined defaults scaled by `overall_strength`. Enabled stages run in this exact order: truncated peaks, edge curvature, stray light, detector roll-off, with every stage consuming the previous stage's output.

### Appropriate uses

Combined stress tests of several boundary artifacts with one reproducible operator.

### Limits and validation

Composition is noncommutative and `overall_strength` scales suboperators differently; it is not a universal scalar severity. Suboperator defaults are fixed rather than individually exposed.

### Implementation

Python role API `n4m.augmentation.instrument.EdgeArtifactsAugmenter`; ABI 2 family `n4m_augmentation_edge_artifacts_{create,apply,destroy}`.

The ABI-2 implementation is the `n4m_augmentation_edge_artifacts_*` lifecycle in libn4m.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_augmenters_edge_splines_random.cpp#L426

## Qualification

No published implementation verified.


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)