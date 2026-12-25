# `aug_spline_smooth` — FITPACK cubic smoothing

_Group_: **Augmentation** · _C ABI_: `n4m_augmentation_spline_smoothing_*`

## Description

Spline smoothing augmenter.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `seed` | `int` (optional) | `0` | Retained for interface compatibility. The fit is deterministic and does not use the seed. Minimum `0`. |
| `preset` | `enum` | `"none"` | The scipy_1_18_1 preset retries the knot search with the full workspace. Values are `none`, `scipy_1_18_1`. |

A parameter that a call leaves unset (`None` in Python, `NULL` in R) takes the default of this table.

### Presets

`preset="<id>"` applies the values below. Fixed values are the package's conventions; an explicit other value is refused. Defaults are package argument defaults that an explicit value overrides. An explicit value equal to the catalog default counts as unset under a preset; use `preset="none"` to run with explicit options only.

| Preset | Reference | Fixed | Defaults |
|---|---|---|---|
| `scipy_1_18_1` | SciPy 1.18.1 UnivariateSpline restarts with a fresh workspace when the initial knot budget fills | `knot_workspace=full_search` | — |

## API and bindings

**C ABI (ABI 2):** [`n4m_augmentation_spline_smoothing_apply`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/splines.h#L17) · [`n4m_augmentation_spline_smoothing_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/splines.h#L14) · [`n4m_augmentation_spline_smoothing_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/splines.h#L20). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`SplineSmoothing(*, seed=None, preset='none')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L2415).

```python
from n4m.roles import SplineSmoothing

X_aug = SplineSmoothing().augment(X_train)
```

Use one sample per row.

**R (source-verified):** [`n4m_spline_smoothing(seed = NULL, preset = "none")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L889).

```r
library(n4m)
spec <- n4m_spline_smoothing()
augmented <- n4m_augment(spec, X_train)
```

Use training spectra only.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
result = n4m.procedure('augmentation.splines.spline_smoothing', X_train);
```

Use training spectra only.

**JavaScript / WASM (source-verified):** [`SplineSmoothing.augment(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L2525).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const X_aug = new n4m.SplineSmoothing().augment(X_train);
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, run_procedure};

let ctx = Context::new()?;
let id = "augmentation.splines.spline_smoothing";
let inputs = FitInputs::new(x);
let result = run_procedure(&ctx, id, None, &inputs)?;
let augmented = result.double_matrix("X")?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row.

## Explanations

### Bibliographic source

Reinsch (1967), *Smoothing by spline functions*, Numerische Mathematik 10, 177–183, DOI 10.1007/BF02162161 (https://doi.org/10.1007/BF02162161), provides the classical smoothing-spline basis; the exact fixed smoothing choice here is implementation-specific.

### Mathematical principle

Fit a cubic smoothing spline independently to each row on the channel grid and evaluate it on that same grid, following `scipy.interpolate.UnivariateSpline(x, y, k=3, s=1/p)` for $p$ channels: FITPACK `curfit` knot selection and smoothing followed by `splev`. The RNG and `seed` are accepted by the common wrapper but unused.

### Appropriate uses

Creating a smoothed view of spectra to reduce high-frequency variation during training.

### Limits and validation

This operator is deterministic and therefore does not enlarge a dataset with multiple draws. A fixed $1/p$ smoothing choice may be inappropriate across data scales. On the 3 × 32 augmentation test fixture, SciPy 1.17.1 and n4m agree. SciPy 1.18.1 chooses different knots on the same input and differs by up to 0.1305. Both fits meet the solver's tolerance around the requested residual sum of squares. SciPy 1.18 ported FITPACK to C. [Test fixture](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/tests/test_catalog_augmentation_references.py) · [SciPy release notes](https://docs.scipy.org/doc/scipy/release/1.18.0-notes.html)

### Implementation

Python role API `n4m.augmentation.splines.SplineSmoothingAugmenter`; ABI 2 family `n4m_augmentation_spline_smoothing_{create,apply,destroy}`.

The ABI-2 implementation is the `n4m_augmentation_spline_smoothing_*` lifecycle in libn4m.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/augmentation/splines/spline_smoothing.h; https://doi.org/10.1007/BF02162161

## Qualification

Primary reference: SciPy UnivariateSpline 1.17.1.
Finite spectra with at least four channels.

atol 1e-12 + rtol 1e-10 elementwise; row indices compare exactly.
`benchmarks/cross_binding/tests/test_stochastic_augmentation_references.py:test_scipy_spline_smoothing`


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)