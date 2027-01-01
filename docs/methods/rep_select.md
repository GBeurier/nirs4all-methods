# `rep_select` — REP-PLS — Regularized elimination procedure

_Group_: **Variable selector** · _Registry tolerance_: `0.0`

## Description

Retain wavelengths consistently chosen by backward VIP elimination across repeated data splits.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_components` | `int` | `10` | Number of latent components extracted (k). Minimum `1`. |
| `ratio` | `double` | `0.75` | Calibration fraction strictly between zero and one. Leave at least two test rows. |
| `vip_threshold` | `double` | `0.5` | Below-threshold VIP identifies candidates for backward elimination. A small candidate set triggers removal of the lowest-VIP variables. The default 0.5 is that of R `plsVarSel::rep_pls`. |
| `n_repeats` | `int` | `3` | Number of independent calibration and test splits used to estimate selection frequency. Minimum `1`. |
| `seed` | `int` | `0` | Seed that makes random draws reproducible. Minimum `0`. |

## Explanations

### Bibliographic source

Mehmood, T., Martens, H., Sæbø, S., Warringer, J. & Snipen, L. (2011). *A partial least squares based algorithm for parsimonious variable selection*. Algorithms for Molecular Biology 6, 27. DOI [https://doi.org/10.1186/1748-7188-6-27](https://doi.org/10.1186/1748-7188-6-27).

### Mathematical principle

Repeat VIP-based backward variable elimination on randomly split calibration and test data. Each path step removes variables with VIP below the threshold. When this flags at most $A+1$ variables, remove the $A$ lowest-VIP variables instead, where $A$ is the component cap for elimination. Choose one subset per split from its held-out predictions, then aggregate its selected wavelengths by frequency.

With $R$ repetitions and $I_{jr}$ indicating selection of wavelength $j$ in repeat $r$, its frequency is $f_j=R^{-1}\sum_{r=1}^R I_{jr}$. Across $p$ wavelengths, retain $f_j>\bar f+\operatorname{sd}(f)/p$, where $\operatorname{sd}$ is the sample standard deviation.

### Appropriate uses

Retain wavelengths consistently chosen by backward VIP elimination across repeated data splits.

### Limits and validation

Parsimonious selection by repeating VIP backward elimination over random splits and keeping frequently selected variables.

Frequencies depend on the number of repeats and the split ratio; the t-test step choice is heuristic and reuses the test rows.

### Implementation

The calculation is implemented in `cpp/src/core/rep_selection.cpp`.

### Sources and provenance

Current implementation: [cpp/src/core/rep_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/rep_selection.cpp).

## Qualification

Comparison with [plsVarSel::rep_pls 0.10.0](https://cran.r-project.org/package=plsVarSel).

**Compared outputs**  
Selected variables and the selection probabilities.

`benchmarks/cross_binding/tests/test_qualify_selector_published.py:test_rep_plsvarsel`


### API and bindings

**C ABI:** [`n4m_feature_selection_rep_select_v2`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L472) · [`n4m_feature_selection_rep_select`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L614). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`REP(*, n_components=10, ratio=0.75, vip_threshold=0.5, n_repeats=3, seed=0)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L8567).

```python
from n4m.roles import REP

model = REP()
model.fit(X_train, y_train)
selected = model.transform(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_rep(n_components = 10L, ratio = 0.75, vip_threshold = 0.5, n_repeats = 3L, seed = 0L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L2043).

```r
library(n4m)
spec <- n4m_rep()
fit <- n4m_estimator_fit(spec, X_train, y = y_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'selection.rep');
model = n4m.RolePipeline({step});
model.fit(X_train, y_train);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**JavaScript / WASM (source-verified):** [`REP.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L9218).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.REP();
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
let id = "selection.rep";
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