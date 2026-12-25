# `sparse_simpls` — Sparse SIMPLS (Chun & Keleş 2010)

_Group_: **Sparse** · _Registry tolerance_: `1e-08`

## Description

Sparse SIMPLS with soft-threshold lambda

> **Registry note** — R `spls` 2.3.2 (Chun & Keles 2010) is the canonical external reference. The in-tree NumPy port `SparseSimplsPythonReference` provides a hermetic alternative when R is unavailable.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_components` | `int` | `2` | Number of latent components extracted (k). Minimum `1`. |
| `sparsity_lambda` | `double` | `0.05` | Fraction of the peak absolute direction magnitude used to define the componentwise threshold before the active-union refit. Minimum `0.0`. |

## Explanations

### Bibliographic source

Chun, H. & Keleş, S. (2010). *Sparse partial least squares regression for simultaneous dimension reduction and variable selection*. Journal of the Royal Statistical Society: Series B 72(1), 3--25. DOI [10.1111/j.1467-9868.2009.00723.x](https://doi.org/10.1111/j.1467-9868.2009.00723.x).

### Mathematical principle

The default sparse path follows the Chun--Keles/R `spls` pattern. At each step a cross-covariance direction Z is soft-thresholded at $\eta\max_j|Z_j|$; nonzero variables are accumulated, ordinary SIMPLS is refitted on that active union, and Y is deflated for the next component. The final model is therefore a SIMPLS refit on the selected columns, not merely a permanently thresholded weight vector.

### Appropriate uses

Joint linear prediction and variable screening when a compact wavelength set is required.

### Limits and validation

The selected set depends on eta and component count; the default Chun--Keles-style path differs from the optional legacy thresholding path.

### Implementation

The standard branch is implemented in `cpp/src/core/model.cpp`. Setting the legacy compatibility switch selects the older per-component absolute-threshold algorithm, so results from the two branches are not interchangeable.

### Sources and provenance

Current implementation: [cpp/src/core/model.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/model.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_estimators_sparse_simpls_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimators/regression.h#L20). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`SparseSIMPLS(*, n_components=2, sparsity_lambda=0.05)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L5096).

```python
from n4m.roles import SparseSIMPLS

model = SparseSIMPLS()
model.fit(X_train, y_train)
predictions = model.predict(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_sparse_simpls(n_components = 2L, sparsity_lambda = 0.05)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1411).

```r
library(n4m)
spec <- n4m_sparse_simpls()
fit <- n4m_estimator_fit(spec, X_train, y = y_train)
predictions <- predict(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'models.sparse.sparse_simpls');
model = n4m.RolePipeline({step});
model.fit(X_train, y_train);
predictions = model.predict(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**JavaScript / WASM (source-verified):** [`SparseSIMPLS.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L5522).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.SparseSIMPLS();
let predictions;
try {
  model.fit(X_train, y_train);
  predictions = model.predict(X_new);
} finally {
  model.dispose();
}
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**Rust (source-verified):** [`n4m::roles::Estimator::new`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{Estimator, FitInputs};

let ctx = Context::new()?;
let id = "models.sparse.sparse_simpls";
let inputs = FitInputs::new(x).y(y);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let predictions = model.predict(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. y holds the corresponding measured responses. Keep the same column order for new samples in x_new.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **`ref.python_chun_keles_spls`** (python · python) — `chun_keles_spls` 1.0 · strict (rmse_rel ≤ 1e-08) — In-tree NumPy port of Chun & Keles 2010 sparse PLS (the default `pls2` / `simpls` configuration of R `spls::spls`). Verified against the R 2.3.2 package on the parity cells.

- 📐 **`ref.r_spls`** (R · r) — `spls` 2.3.2 · strict (rmse_rel ≤ 1e-08) — R `spls` 2.3.2 (Chun & Keles). Predicts via the regression coefficient matrix from sparse-thresholded SIMPLS.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)