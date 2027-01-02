# `bve_select` — BVE — Backward Variable Elimination

_Group_: **Variable selector** · _Registry tolerance_: `0.0`

## Description

Remove wavelengths by VIP while tracking how elimination affects PLS validation error.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_components` | `int` | `10` | Number of latent components extracted (k). Minimum `1`. |
| `ratio` | `double` | `0.75` | Calibration fraction strictly between 0 and 1. Leave at least two test rows. |
| `vip_threshold` | `double` | `1.0` | BVE cutoff used to decide whether low-VIP wavelengths are eligible for elimination. |
| `seed` | `int` | `0` | Seed that makes random draws reproducible. Minimum `0`. |

## Explanations

### Bibliographic source

Mehmood, T., Martens, H., Sæbø, S., Warringer, J. & Snipen, L. (2011). *A partial least squares based algorithm for parsimonious variable selection*. Algorithms for Molecular Biology 6, 27. DOI [https://doi.org/10.1186/1748-7188-6-27](https://doi.org/10.1186/1748-7188-6-27). The VIP backward elimination of this algorithm is R plsVarSel `bve_pls`. Backward variable selection for PLS: Fernández Pierna, J. A., Abbas, O., Baeten, V. & Dardenne, P. (2009). *A Backward Variable Selection method for PLS regression (BVSPLS)*. Analytica Chimica Acta 642(1–2), 89–93. [https://doi.org/10.1016/j.aca.2008.12.002](https://doi.org/10.1016/j.aca.2008.12.002).

### Mathematical principle

One permutation of the rows splits them: the first floor(n · `ratio`) calibrate, the others test.

Each iteration fits kernel PLS on the calibration rows with up to min(`n_components`, variables − 1) components, takes the number of components at the first minimum of the leave-one-out PRESS, refits, and records the test error sqrt(Σ (y_test − ŷ)²) of the current set.

It then removes the variables whose VIP is below `vip_threshold` (the `n_components` smallest VIPs when no more than `n_components` + 1 fall under it) and the calibration columns of zero variance.

The loop stops when no more than `n_components` + 1 variables remain.

At each step, fit at the first minimum of leave-one-out PRESS and score the pre-elimination subset on the test rows. Remove variables below the VIP cutoff, using the requested component count of lowest-VIP variables when too few fall below it, and discard zero-variance calibration columns. The subset returned at the best recorded error is that step's post-elimination subset.

### Appropriate uses

Remove wavelengths by VIP while tracking how elimination affects PLS validation error.

### Limits and validation

Backward elimination of low-VIP variables on one calibration/test split.

One random split decides the stopping point, so the selection varies with the split; correlated variables share VIP and need validation outside the split.

### Implementation

The calculation is implemented in `cpp/src/core/bve_selection.cpp`.

The selection is the set recorded at the first minimum of the test error; as in plsVarSel, the error of an iteration is measured before its removal and the set returned is the one after it.

### Sources and provenance

Current implementation: [cpp/src/core/bve_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/bve_selection.cpp).

## Qualification

Comparison with [plsVarSel::bve_pls 0.10.0](https://cran.r-project.org/package=plsVarSel).

**Compared outputs**  
Selected variables and the per-step VIP elimination path.

`benchmarks/cross_binding/tests/test_qualify_selector_published.py:test_bve_plsvarsel`


### API and bindings

**C ABI:** [`n4m_feature_selection_bve_select_v2`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L339) · [`n4m_feature_selection_bve_select`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L592). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`BVE(*, n_components=10, ratio=0.75, vip_threshold=1, seed=0)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L8746).

```python
from n4m.roles import BVE

model = BVE()
model.fit(X_train, y_train)
selected = model.transform(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_bve(n_components = 10L, ratio = 0.75, vip_threshold = 1.0, seed = 0L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L2025).

```r
library(n4m)
spec <- n4m_bve()
fit <- n4m_estimator_fit(spec, X_train, y = y_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'selection.bve');
model = n4m.RolePipeline({step});
model.fit(X_train, y_train);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**JavaScript / WASM (source-verified):** [`BVE.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L8826).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.BVE();
let selected;
try {
  model.fit(X_train, y_train);
  selected = model.transform(X_new);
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
let id = "selection.bve";
let inputs = FitInputs::new(x).y(y);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let selected = model.selected_indices()?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. y holds the corresponding measured responses. Keep the same column order for new samples in x_new.

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)