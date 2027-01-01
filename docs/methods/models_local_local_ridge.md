# `local_ridge` — n4m.estimators.regression.local.local_ridge

_Namespace_: **`n4m.estimators.regression.local`** · _Fully-qualified_: `n4m.estimators.regression.local.local_ridge` · _Catalog id_: `models.local.local_ridge`

## API surface

**C ABI:** no standalone exported symbol is declared for this method.

**Python (source-verified):** [`LocalRidge(*, k=50, alpha=1, local_weight_beta=1)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L4317).

```python
from n4m.roles import LocalRidge

result = LocalRidge().run(X, y, X_target=X_target)
```

Use one sample per row. Put the corresponding measured responses in y. Use calibration spectra in X and new spectra in X_target.

**R (source-verified):** [`n4m_local_ridge(k = 50L, alpha = 1.0, local_weight_beta = 1.0)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1281).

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

**JavaScript / WASM (source-verified):** [`LocalRidge.run(X, y, { XTarget: X_target })`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L4646).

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

Beurier, G., Reiter, R., Noûs, C., Rouan, L. & Cornet, D. (2026). *Reframing preprocessing selection as model-internal calibration in near-infrared spectroscopy: a large-scale benchmark of operator-adaptive PLS and Ridge models*. [arXiv:2605.13587](https://arxiv.org/abs/2605.13587). See Supplement S7, Tables S11–S14.

### Mathematical principle

Centre X and Y using all training rows. Select the nearest training spectra by increasing squared Euclidean distance, breaking ties by row index. Each local ridge system uses the global means and has no separate local intercept.

With the linear kernel $K$, the squared distance of training row $t$ to query $q$ is $K(q,q)-2K(q,t)+K(t,t)$. For centered training data and index set $I$, solve $C_I=(X_I X_I^\top+\alpha I_k)^{-1}Y_I$. Let $f_I(z)=z X_I^\top C_I$. Predict $\bar Y+\beta f_I(z)+(1-\beta) f_{all}(z)$. The zero-penalty case uses the minimum-norm solution.

### Appropriate uses

Blend query-local and global ridge predictions in one training-fitted representation.

Evaluate a fixed local candidate on independent query spectra. The local variant can perform worse than global ridge. Compare on validation rows before choosing the neighborhood size.

### Limits and validation

Two campaign designs (seven neighbours, penalty 0.8, 18 held-out rows) pass against scikit-learn 1.9.1 NearestNeighbors with KernelRidge and against a NumPy solve of the Gram submatrix, with a maximum absolute difference of 2.3e-16. The binding tests also cover the blend with the global model.

### Implementation

The distance and the regression use the same calibration origin.

Beurier et al. (2026), Supplement S7, Tables S11–S14, report mixed results for local models. Compare with global ridge on held-out data.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/aom_superblock.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimator.h

## Qualification

Comparison with numpy.argsort and numpy.linalg.solve on centered kernel submatrices.

## Catalog note

Neighbour selection uses squared Euclidean distances. Local regression retains the global training means.


_See also_: [methods index](index.md).