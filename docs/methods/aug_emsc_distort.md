# `aug_emsc_distort` — Random EMSC-like affine and polynomial distortion

_Group_: **Augmentation** · _C ABI_: `n4m_augmentation_emsc_distort_*`

## Description

Stress-test a calibration against linked gain and baseline scatter effects.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `mult_low` | `double` | `0.9` | Minimum allowed multiplicative scatter gain. |
| `mult_high` | `double` | `1.1` | Maximum allowed multiplicative scatter gain. |
| `add_low` | `double` | `-0.05` | Minimum allowed additive scatter offset. |
| `add_high` | `double` | `0.05` | Maximum allowed additive scatter offset. |
| `polynomial_order` | `int` | `2` | Highest degree of the wavelength-dependent additive baseline. Minimum `0`. |
| `polynomial_strength` | `double` | `0.02` | Amplitude scale of the polynomial background. Minimum `0.0`. |
| `correlation` | `double` | `0.3` | Positive values lower the expected offset for gains above the midpoint of the gain interval. |
| `seed` | `int` (optional) | `0` | Seed that makes random draws reproducible. Minimum `0`. |

A parameter that a call leaves unset (`None` in Python, `NULL` in R) takes the default of this table.

## API and bindings

**C ABI:** [`n4m_augmentation_emsc_distort_apply`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/scattering.h#L56) · [`n4m_augmentation_emsc_distort_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/scattering.h#L47) · [`n4m_augmentation_emsc_distort_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/scattering.h#L59). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`EMSCDistort(*, mult_low=0.9, mult_high=1.1, add_low=-0.05, add_high=0.05, polynomial_order=2, polynomial_strength=0.02, correlation=0.3, seed=None)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L2101).

```python
from n4m.roles import EMSCDistort

X_aug = EMSCDistort().augment(X_train, axis=axis)
```

Use one sample per row. List wavelengths in column order.

**R (source-verified):** [`n4m_emsc_distort(mult_low = 0.9, mult_high = 1.1, add_low = -0.05, add_high = 0.05, polynomial_order = 2L, polynomial_strength = 0.02, correlation = 0.3, seed = NULL)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L853).

```r
library(n4m)
spec <- n4m_emsc_distort()
augmented <- n4m_augment(spec, X_train, axis = wavelengths)
```

Use training spectra only. Supply increasing wavelengths in nm.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
aux = struct('axis', wavelengths);
result = n4m.procedure('augmentation.scattering.emsc_distort', X_train, struct(), [], [], aux);
```

Use training spectra only. Supply increasing wavelengths in nm.

**JavaScript / WASM (source-verified):** [`EMSCDistort.augment(X_train, axis)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L2147).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const X_aug = new n4m.EMSCDistort().augment(X_train, axis);
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row. List wavelengths in column order.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, run_procedure};

let ctx = Context::new()?;
let id = "augmentation.scattering.emsc_distort";
let inputs = FitInputs::new(x).axis(&wavelengths);
let result = run_procedure(&ctx, id, None, &inputs)?;
let augmented = result.double_matrix("X")?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. Give wavelengths in nm in column order.

## Explanations

### Bibliographic source

Martens & Stark (1991), *Extended multiplicative signal correction and spectral interference subtraction*, Journal of Pharmaceutical and Biomedical Analysis 9, 625–635, DOI 10.1016/0731-7085(91)80188-F (https://doi.org/10.1016/0731-7085(91)80188-F). This operator generates EMSC-shaped distortions; it does not perform EMSC correction.

### Mathematical principle

Normalize wavelength to $t\in[-1,1]$. Draw clipped multiplicative $b_i$ and an additive $a_i$ whose mean is correlated with the standardized $b_i$ deviation. For orders $k=1..q$, draw $c_{ik}\sim N(0,s^2/k)$ and return $X'_i=a_i+b_iX_i+\sum_k c_{ik}t^k$.

Convert each gain and offset interval into a normal midpoint and a standard deviation equal to one quarter of its span, then clip each draw to its interval. Given the clipped gain $b$, offset midpoint $\mu_a$, offset deviation $\sigma_a$, gain midpoint $\mu_b$, gain deviation $\sigma_b$ and correlation control $\rho$, the conditional offset before clipping has mean $\mu_a-\rho\sigma_a(b-\mu_b)/\sigma_b$ and standard deviation $\sigma_a\sqrt{1-\rho^2}$. The standardized gain deviation is zero when its scale vanishes.

### Appropriate uses

Stress-test a calibration against linked gain and baseline scatter effects.

### Limits and validation

Supply a finite increasing or decreasing wavelength axis spanning a nonzero range. Use for correlated offset and gain changes with a smooth baseline.

### Implementation

The calculation is implemented in `cpp/src/core/augmentation/scattering/emsc_distort.c`. No published implementation was verified for this procedure.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/augmentation/scattering/emsc_distort.h; https://doi.org/10.1016/0731-7085(91)80188-F


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)