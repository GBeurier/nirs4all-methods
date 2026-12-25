# `local_ridge` — n4m.estimators.regression.local.local_ridge

_Namespace_: **`n4m.estimators.regression.local`** · _Fully-qualified_: `n4m.estimators.regression.local.local_ridge` · _Catalog id_: `models.local.local_ridge`

## API surface

**C ABI:** no standalone exported symbol is declared for this method.

**Python (source-verified):** [`LocalRidge(*, k=50, alpha=1, local_weight_beta=1)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L4142).

```python
from n4m.roles import LocalRidge

result = LocalRidge().run(X, y, X_target=X_target)
```

Use one sample per row. Put the corresponding measured responses in y. Use calibration spectra in X and new spectra in X_target.

**R (source-verified):** [`n4m_local_ridge(k = 50L, alpha = 1.0, local_weight_beta = 1.0)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1251).

```r
library(n4m)
spec <- n4m_local_ridge()
result <- n4m_run(spec, X_train, y = y_train, X_target = X_target)
```

Use training spectra and their measured responses. Supply target spectra on the same grid.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
result = n4m.procedure('models.local.local_ridge', X_train, struct(), X_target, y_train);
```

Use training spectra and their measured responses. Supply target spectra on the same grid.

**JavaScript / WASM (source-verified):** [`LocalRidge.run(X, y, { XTarget: X_target })`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L4511).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const result = new n4m.LocalRidge().run(X, y, { XTarget: X_target });
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row. Put the corresponding measured responses in y. Use calibration spectra in X and new spectra in X_target.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, run_procedure};

let ctx = Context::new()?;
let id = "models.local.local_ridge";
let inputs = FitInputs::new(x).y(y).x_target(x_target);
let result = run_procedure(&ctx, id, None, &inputs)?;
let predictions = result.double_matrix("predictions")?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. y holds the corresponding measured responses. Use new samples with the same columns in x_target.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `k` | `int` | `50` | Number of nearest calibration rows, clipped at the training count. Minimum `1`. |
| `alpha` | `double` | `1.0` | Nonnegative ridge penalty shared by local and global fits. Minimum `0.0`. |
| `local_weight_beta` | `double` | `1.0` | Local fraction between zero for global ridge and one for the local model. Minimum `0.0`. Maximum `1.0`. |

## Explanations

### Bibliographic source

Beurier et al. (2026). [Operator-adaptive PLS and Ridge, supplements S7 and S11](https://arxiv.org/abs/2605.13587).

### Mathematical principle

Select the training rows nearest to each query in kernel distance, solve ridge on the corresponding training submatrix and optionally blend with global ridge. The largest inner products with the query do not identify the nearest rows.

### Appropriate uses

Compare locality on training-only partitions. The published local ablation can perform worse than global ridge. Keep an independent evaluation set.

### Limits and validation

Fix the training representation before querying. A distance tie favors the earlier training row.

### Implementation

A fixed candidate returns predictions and the effective neighbor count. The caller owns fold identities, branch training and selection across candidates.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/aom_superblock.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimator.h

## Qualification

The primary reference uses numpy.argsort and numpy.linalg.solve on centered kernel submatrices (composed stock primitives).
Centered linear training and cross kernels with positive ridge penalty and the k nearest rows in kernel distance, without ties at rank k.

- Secondary: scikit-learn KernelRidge on a selected centered Gram matrix 1.9.1 (`equivalent-on-domain`). The k nearest rows in linear kernel distance, positive penalty, training-only means. NearestNeighbors chooses the rows.

## Catalog note

Fixed-candidate local or blended Ridge on a supplied training-fitted representation. The host selects branches, neighbor counts, penalties and blend coefficients by inner validation. The neighbors are the nearest rows. nirs4all-aom 0.10.4 took the largest inner products and is no longer a reference.


_See also_: [methods index](index.md).