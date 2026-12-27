# `aug_poly_drift` — Random polynomial baseline drift

_Group_: **Augmentation** · _C ABI_: `n4m_augmentation_poly_drift_*`

## Description

Add random polynomial baseline drift.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `coeff_min` | `double_array` | `[-0.01, -0.01, -0.01]` | Lower coefficient bound for each term in ascending power order. |
| `coeff_max` | `double_array` | `[0.01, 0.01, 0.01]` | Upper coefficient bound for each term in ascending power order. |
| `seed` | `int` (optional) | `0` | Seed that makes random draws reproducible. Minimum `0`. |
| `distribution` | `enum` | `"uniform"` | Law of the random draws. The parameters of the other law are not used. Values are `uniform`, `normal`. |
| `coeff_mean` | `double_array` | `[]` | Mean of the normal coefficients, one for each degree. Empty means zero. |
| `coeff_std` | `double_array` | `[]` | Standard deviation of the normal coefficients, one for each degree. Its length sets the degree. |

A parameter that a call leaves unset (`None` in Python, `NULL` in R) takes the default of this table.

## API and bindings

**C ABI (ABI 2):** [`n4m_augmentation_poly_drift_apply`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/drift.h#L31) · [`n4m_augmentation_poly_drift_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/drift.h#L25) · [`n4m_augmentation_poly_drift_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/drift.h#L30). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`PolyDrift(*, coeff_min=(-0.01, -0.01, -0.01), coeff_max=(0.01, 0.01, 0.01), seed=None, distribution='uniform', coeff_mean=(), coeff_std=())`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L1421).

```python
from n4m.roles import PolyDrift

X_aug = PolyDrift().augment(X_train)
```

Use one sample per row.

**R (source-verified):** [`n4m_poly_drift(coeff_min = c(-0.01, -0.01, -0.01), coeff_max = c(0.01, 0.01, 0.01), seed = NULL, distribution = "uniform", coeff_mean = c(), coeff_std = c())`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L723).

```r
library(n4m)
spec <- n4m_poly_drift()
augmented <- n4m_augment(spec, X_train)
```

Use training spectra only.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
result = n4m.procedure('augmentation.drift.poly_drift', X_train);
```

Use training spectra only.

**JavaScript / WASM (source-verified):** [`PolyDrift.augment(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L1414).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const X_aug = new n4m.PolyDrift().augment(X_train);
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, run_procedure};

let ctx = Context::new()?;
let id = "augmentation.drift.poly_drift";
let inputs = FitInputs::new(x);
let result = run_procedure(&ctx, id, None, &inputs)?;
let augmented = result.double_matrix("X")?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row.

## Explanations

### Bibliographic source

No canonical publication specifies these random coefficient ranges. The method is a controlled extension of offset/slope spectral augmentation.

### Mathematical principle

Channels are mapped to $t_j\in[-1,1]$. For every order $k=0,\ldots,d$, a coefficient $c_{ik}$ is sampled uniformly between `coeff_min[k]` and `coeff_max[k]`, or from a normal law of mean `coeff_mean[k]` and standard deviation `coeff_std[k]` with `distribution=normal`, and $X'_{ij}=X_{ij}+\sum_{k=0}^{d}c_{ik}t_j^k$. The two arrays have the same length $d+1$, which sets the degree $d$.

### Appropriate uses

Generating smooth, low-frequency baseline shapes beyond an affine tilt.

### Limits and validation

Polynomial drift is a numerical nuisance model rather than a physical scatter model. High degrees can oscillate and extrapolation meaning changes with the number or ordering of channels.

### Implementation

Python role API `n4m.augmentation.drift.PolynomialBaselineDrift`; ABI 2 family `n4m_augmentation_poly_drift_{create,apply,destroy}`.

The ABI-2 implementation is the `n4m_augmentation_poly_drift_*` lifecycle in libn4m.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/augmentation/drift/poly_drift.h

## Qualification

Primary reference: chemotools.augmentation.ScatterShift 0.0.0+c7a53094c3.
Order 3, gain one, all coefficients in one symmetric interval. Replay each row with coeff_min and coeff_max set to its recorded coefficients in increasing-power order.

- Secondary: numpy.random.Generator standard_normal coefficients and numpy.polynomial.polynomial.polyval 2.4.6 (`equivalent-on-domain`). distribution=normal with the same PCG64 seed and a wavelength axis.

2 cases, maximum absolute 2.22e-16 and relative 4.80e-16.
`benchmarks/cross_binding/tests/test_published_spectral_augmentation.py:test_scatter_shift`


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)