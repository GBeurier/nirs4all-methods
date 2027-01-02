# `aug_spline_smooth` — FITPACK cubic smoothing

_Group_: **Augmentation** · _C ABI_: `n4m_augmentation_spline_smoothing_*`

## Description

Generate smoother spectra by fitting a cubic smoothing spline along the channel grid.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `seed` | `int` (optional) | `0` | Retained for interface compatibility. The fit is deterministic and does not use the seed. Minimum `0`. |
| `preset` | `enum` | `"none"` | The scipy_1_18_1 preset uses the full knot capacity from the start and keeps the fitted curve even when it misses the residual limit. Values are `none`, `scipy_1_18_1`. |

A parameter that a call leaves unset (`None` in Python, `NULL` in R) takes the default of this table.

### Presets

`preset="<id>"` applies the values below. Fixed values are the package's conventions; an explicit other value is refused. Defaults are package argument defaults that an explicit value overrides. An explicit value equal to the catalog default counts as unset under a preset; use `preset="none"` to run with explicit options only.

| Preset | Reference | Fixed | Defaults |
|---|---|---|---|
| `scipy_1_18_1` | SciPy 1.18.1 UnivariateSpline. Keep the curve even when the residual limit is missed. | — | — |

## API and bindings

**C ABI:** [`n4m_augmentation_spline_smoothing_apply`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/splines.h#L17) · [`n4m_augmentation_spline_smoothing_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/splines.h#L14) · [`n4m_augmentation_spline_smoothing_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/splines.h#L20). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`SplineSmoothing(*, seed=None, preset='none')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L2494).

```python
from n4m.roles import SplineSmoothing

X_aug = SplineSmoothing().augment(X_train)
```

Use one sample per row.

**R (source-verified):** [`n4m_spline_smoothing(seed = NULL, preset = "none")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L933).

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

**JavaScript / WASM (source-verified):** [`SplineSmoothing.augment(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L2594).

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

Fit a cubic smoothing spline to each row using unit weights and channel indices. Copy rows shorter than four channels. By default also return the original row if the fitted curve exceeds the residual limit.

For $p$ channels, the cubic spline $f$ uses the residual sum of squares $R=\sum_{j=0}^{p-1}(x_j-f(j))^2$ with target $s=1/p$. FITPACK accepts a smoothing solution within relative tolerance $10^{-3}$ of $s$. A least-squares cubic polynomial can already satisfy the smoothing bound with $R<s$.

### Appropriate uses

Generate smoother spectra by fitting a cubic smoothing spline along the channel grid.

### Limits and validation

Creating a smoothed view of spectra to reduce high-frequency variation during training.

This operator is deterministic and therefore does not enlarge a dataset with multiple draws.

A fixed $1/p$ smoothing choice may be inappropriate across data scales.

The default accepts the evaluated curve only for $R\leq1.01/p$. Check residuals when using the SciPy preset because a failed smoothing search can produce large deviations.

### Implementation

The calculation is implemented in `cpp/src/core/augmentation/splines/spline_smoothing.c`.

The default comparison uses SciPy 1.17.1 `UnivariateSpline` with cubic degree and smoothing target $1/p$. The separate `scipy_1_18_1` preset retains the curve even if the smoothing search fails.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/augmentation/splines/spline_smoothing.h; https://doi.org/10.1007/BF02162161

## Qualification

Comparison with SciPy UnivariateSpline 1.17.1.

The check uses the default fit on finite spectra with at least four channels.

`benchmarks/cross_binding/tests/test_stochastic_augmentation_references.py:test_scipy_spline_smoothing`


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)