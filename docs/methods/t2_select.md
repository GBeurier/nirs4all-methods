# `t2_select` — Hotelling T² loading selection

_Group_: **Variable selector** · _Registry tolerance_: `0.0`
 · _Parity reference_: **published reference, recorded draws** (plsVarSel::T2_pls)

## Description

Hotelling T2-based PLS selection

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_components` | `int` | `10` | Number of latent components extracted (k). Minimum `1`. |
| `alpha_thresholds` | `double_array` | `[0.2, 0.15, 0.1, 0.05, 0.01]` | Sequence of significance levels (α) defining the T² acceptance regions to sweep. |
| `ratio` | `double` | `0.75` | Calibration fraction used for each candidate split or resampling run. Minimum `0.0`. Maximum `1.0`. |
| `seed` | `int` | `0` | Seed that makes random draws reproducible. Minimum `0`. |

## Explanations

### Bibliographic source

Mehmood, T. (2016). *Hotelling T² based variable selection in partial least squares regression*. Chemometrics and Intelligent Laboratory Systems 154, 23–28. DOI [10.1016/j.chemolab.2016.03.001](https://doi.org/10.1016/j.chemolab.2016.03.001).

### Mathematical principle

The native uses a seeded permutation to define calibration and test rows. T2-based variable screening and validation are compared conditional on that partition.

### Appropriate uses

Screening variables by their contribution to leverage in the implemented PLS weight space.

### Limits and validation

The cutoff uses a Beta quantile with an implementation-specific weight-based statistic, not the archived F-limit/top-k algorithm; min_selected may add variables.

50 cases pass with exact selected sets, maximum absolute 6.38e-16 and relative 4.56e-15 on RMSE.

### Implementation

The native implementation is in `cpp/src/core/t2_selection.cpp`.

### Sources and provenance

Current implementation: [cpp/src/core/t2_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/t2_selection.cpp).

## Qualification

Primary reference: plsVarSel::T2_pls 0.10.0.
Selection conditional on identical, harness-supplied calibration and test sets. The package's internal CV draws are replayed.

[Package source or manual](https://rdrr.io/cran/plsVarSel/man/T2_pls.html)

Selection conditional on identical, harness-supplied calibration and test sets. The package's internal CV draws are replayed.
Minimum-error and minimum-set variable indices and their reported test RMSE.

50 cases pass with exact selected sets, maximum absolute 6.38e-16 and relative 4.56e-15 on RMSE. Elementwise atol 1e-12 + rtol 1e-10.
`benchmarks/cross_binding/tests/test_selector_plsvarsel_published.py:test_plsvarsel_primary`


### API and bindings

**C ABI (ABI 2):** [`n4m_feature_selection_t2_select_v2`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L359) · [`n4m_feature_selection_t2_select`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L779). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`T2(*, n_components=10, alpha_thresholds=(0.2, 0.15, 0.1, 0.05, 0.01), ratio=0.75, seed=0)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L8505).

```python
from n4m.roles import T2

model = T2()
model.fit(X_train, y_train)
selected = model.transform(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_t2(n_components = 10L, alpha_thresholds = c(0.2, 0.15, 0.1, 0.05, 0.01), ratio = 0.75, seed = 0L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L2037).

```r
library(n4m)
spec <- n4m_t2()
fit <- n4m_estimator_fit(spec, X_train, y = y_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'selection.t2');
model = n4m.RolePipeline({step});
model.fit(X_train, y_train);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**JavaScript / WASM (source-verified):** [`T2.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L9256).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.T2();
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
let id = "selection.t2";
let inputs = FitInputs::new(x).y(y);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let selected = model.selected_indices()?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. y holds the corresponding measured responses. Keep the same column order for new samples in x_new.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **Primary** — plsVarSel::T2_pls (R, authors-code): 50 cases pass with exact selected sets, maximum absolute 6.38e-16 and relative 4.56e-15 on RMSE.. Native output compared with the recorded reference draws injected.

- **Parity evidence** — 50 cases pass with exact selected sets, maximum absolute 6.38e-16 and relative 4.56e-15 on RMSE. Elementwise atol 1e-12 + rtol 1e-10. `benchmarks/cross_binding/tests/test_selector_plsvarsel_published.py:test_plsvarsel_primary`; protocol in [selector published references](../parity/selector_published_references.md). Timings and the per-case comparison are in the anchored campaign.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)