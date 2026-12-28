# `pca_reference_qc` — n4m.diagnostics.pca_reference_qc

_Namespace_: **`n4m.diagnostics`** · _Fully-qualified_: `n4m.diagnostics.pca_reference_qc` · _Catalog id_: `diagnostics.pca_reference_qc`

## API surface

**C ABI:** no standalone exported symbol is declared for this method.

**Python (source-verified):** [`PCAReferenceQc(*, valid_mask=(), n_components=5)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L3084).

```python
from n4m.roles import PCAReferenceQc

result = PCAReferenceQc().run(X, X_target=X_target)
```

Use one sample per row. Use query spectra in X and frozen calibration spectra in X_target.

**R (source-verified):** [`n4m_pca_reference_qc(valid_mask = c(), n_components = 5L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1053).

```r
library(n4m)
spec <- n4m_pca_reference_qc()
result <- n4m_run(spec, X, X_target = X_target)
```

Use one row per sample and one column per feature. Put test spectra in X and the reference spectra in X_target.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
result = n4m.procedure('diagnostics.pca_reference_qc', X, struct(), X_target);
```

Use one row per sample and one column per feature. Put test spectra in X and the reference spectra in X_target.

**JavaScript / WASM (source-verified):** [`PCAReferenceQc.run(X, undefined, { XTarget: X_target })`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L3275).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const result = new n4m.PCAReferenceQc().run(X, undefined, { XTarget: X_target });
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row. Use query spectra in X and frozen calibration spectra in X_target.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, run_procedure};

let ctx = Context::new()?;
let id = "diagnostics.pca_reference_qc";
let inputs = FitInputs::new(x).x_target(x_target);
let result = run_procedure(&ctx, id, None, &inputs)?;
let pca_t2_values = result.double_matrix("pca_t2_values")?;
let pca_q_values = result.double_matrix("pca_q_values")?;
```

Represent matrices with n4m::MatrixRef. Use query spectra in x and frozen calibration spectra in x_target.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `valid_mask` | `int_array` | `[]` | Eligibility mask marking values that contribute to spectral statistics. Minimum `0`. Maximum `1`. |
| `n_components` | `int` | `5` | Number of latent components extracted (k). Minimum `1`. Maximum `2147483647`. |

## Explanations

### Bibliographic source

Principal-component projection under sample-covariance normalization (ddof1), with a declared numerical resolution. The independent full-SVD oracle is documented at https://numpy.org/doc/stable/reference/generated/numpy.linalg.svd.html.

### Mathematical principle

Fit means and retained loading vectors on X_target only using the existing native exact Gram/Jacobi solver. Project calibration and query rows through that same fitted state. Retained eigenvalues use calibration score sums of squares divided by n_train-1. Q is squared resolved-subspace residual; T2 sums score squares divided by resolved eigenvalues.

### Appropriate uses

Train-only spectral-domain diagnostics on ordinary wide NIRS matrices, with means, loadings, eigenvalues and frozen query projection available independently of exact full moments.

### Limits and validation

No implicit scaling, imputation, confidence limit or causal calibration is provided. Unresolved components do not contribute to Q/T2; zero resolved rank makes T2 unavailable. Exact full-spectrum moments remain explicitly not requested, never replaced by truncated moments. Whole-computation and peak-buffer budgets may refuse a request before allocation.

### Implementation

The new generic procedure reuses FlexiblePCA state and native exact Gram/Jacobi kernels. Its fast randomized estimator default and serialized state remain unchanged. Independent SVD plus four real 390–541 by2151 matrices validate retained geometry and frozen state.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/estimator/intrinsic_diagnostics.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/tests/test_intrinsic_diagnostics.py; https://github.com/GBeurier/nirs4all-methods/blob/main/docs/intrinsic_diagnostics_contract.v1.json

## Qualification

Primary reference: mdatools::pca and predict.pca 0.16.0.
Fit on the reference rows with center=TRUE, scale=FALSE, method=svd and do.round=FALSE. Predict the untouched query rows at the same component count.

[Package source or manual](https://github.com/cran/mdatools/blob/0.16.0/R/pca.R)

Calibration eigenvalues and held-out Q and T². Native availability codes use the Methods protocol.

2 CLI fixtures passed (maximum absolute difference 8.004e-11, maximum relative difference 4.709e-15 for nonzero reference terms). Elementwise budget 1e-12 + 1e-10 × |reference|.
`benchmarks/cross_binding/tests/test_published_diagnostics.py:test_published_diagnostic`

## Catalog note

Versioned descriptive protocol with native aggregates and explicit per-row availability; see docs/intrinsic_diagnostics_contract.v1.json.


_See also_: [methods index](index.md).