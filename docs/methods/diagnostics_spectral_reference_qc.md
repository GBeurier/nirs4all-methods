# `spectral_reference_qc` — n4m.diagnostics.spectral_reference_qc

_Namespace_: **`n4m.diagnostics`** · _Fully-qualified_: `n4m.diagnostics.spectral_reference_qc` · _Catalog id_: `diagnostics.spectral_reference_qc`

## API surface

**C ABI:** no standalone exported symbol is declared for this method.

**Python (source-verified):** [`SpectralReferenceQc(*, valid_mask=(), reference_mode='dataset_mean', reference_valid_mask=())`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L3649).

```python
from n4m.roles import SpectralReferenceQc

result = SpectralReferenceQc().run(X)
```

Use one sample per row.

**R (source-verified):** [`n4m_spectral_reference_qc(valid_mask = c(), reference_mode = "dataset_mean", reference_valid_mask = c())`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1179).

```r
library(n4m)
spec <- n4m_spectral_reference_qc()
result <- n4m_run(spec, X)
```

Use one row per sample and one column per feature.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
result = n4m.procedure('diagnostics.spectral_reference_qc', X);
```

Use one row per sample and one column per feature.

**JavaScript / WASM (source-verified):** [`SpectralReferenceQc.run(X)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L3838).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const result = new n4m.SpectralReferenceQc().run(X);
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, run_procedure};

let ctx = Context::new()?;
let id = "diagnostics.spectral_reference_qc";
let inputs = FitInputs::new(x);
let result = run_procedure(&ctx, id, None, &inputs)?;
let affine_gain_values = result.double_matrix("affine_gain_values")?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `valid_mask` | `int_array` | `[]` | Eligibility mask marking values that contribute to spectral statistics. Minimum `0`. Maximum `1`. |
| `reference_mode` | `enum` | `"dataset_mean"` | Use the dataset mean or a frozen supplied reference spectrum. Values are `dataset_mean`, `supplied`. |
| `reference_valid_mask` | `int_array` | `[]` | Eligibility mask for the values in the reference spectrum. Minimum `0`. Maximum `1`. |

## Explanations

### Bibliographic source

This descriptive protocol fixes the reference, valid coordinates, OLS normalization and finite-output availability explicitly. The least-squares reference definition is documented by NumPy: https://numpy.org/doc/stable/reference/generated/numpy.linalg.lstsq.html.

### Mathematical principle

Compute RMS difference and arccos of the normalized inner product on common valid bands. Regress each spectrum against the reference with an intercept, then report offset, gain and residual RMS with denominator equal to the eligible coordinate count. Median and type-7 p95 summaries, including absolute offset and gain-minus-one, remain native.

### Appropriate uses

Comparing spectra against a dataset mean or a supplied calibration-only frozen reference without silently changing the reference when an evaluation batch changes.

### Limits and validation

With `dataset_mean` each spectrum contributes to its own reference. This can shrink distances appreciably in small sets. Use a supplied reference for small samples. Zero norms make SAM unavailable; a constant reference makes affine coefficients unidentifiable. Pairwise-valid masks differ from column imputation. These distances do not identify a physical cause or calibrated anomaly probability.

### Implementation

One generic native procedure over finite X plus explicit masks; supplied reference uses X_target. Bindings only marshal the existing typed parameters and named result arrays. Independent OLS, RMS/SAM and layout/mask witnesses qualify the calculation.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/estimator/intrinsic_diagnostics.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/tests/test_intrinsic_diagnostics.py; https://github.com/GBeurier/nirs4all-methods/blob/main/docs/intrinsic_diagnostics_contract.v1.json

## Qualification

The primary reference uses NumPy least squares, quantiles and spectral angle (composed stock primitives).

For x=2+3r the fit recovers offset 2, gain 3 and zero residual RMS. The angle of an exact positive multiple along a coordinate axis is zero.

Exact discrete results and the declared floating-point budget.
`bindings/python/tests/test_s17b_analytic_witnesses.py:test_exact_affine_spectral_reference`

## Catalog note

Versioned descriptive protocol with native aggregates and explicit per-row availability; see docs/intrinsic_diagnostics_contract.v1.json.


_See also_: [methods index](index.md).