# `rep_select` — REP-PLS — Regularized elimination procedure

_Group_: **Variable selector** · _Registry tolerance_: `0.0`
 · _Parity reference_: **published reference, recorded draws** (plsVarSel::rep_pls)

## Description

REP-PLS repeated coefficient pruning

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_components` | `int` | `10` | Number of latent components extracted (k). Minimum `1`. |
| `ratio` | `double` | `0.75` | Calibration fraction used for each candidate split or resampling run. Minimum `0.0`. Maximum `1.0`. |
| `vip_threshold` | `double` | `0.5` | Below-threshold VIP identifies candidates for backward elimination. A small candidate set triggers removal of the lowest-VIP variables. The default 0.5 is that of R `plsVarSel::rep_pls`. |
| `n_repeats` | `int` | `3` | Number of independent calibration and test splits used to estimate selection frequency. Minimum `1`. |
| `seed` | `int` | `0` | Seed that makes random draws reproducible. Minimum `0`. |

## Explanations

### Bibliographic source

Mehmood, T., Martens, H., Sæbø, S., Warringer, J. & Snipen, L. (2011). *A partial least squares based algorithm for parsimonious variable selection*. Algorithms for Molecular Biology 6, 27. Verified primary link: [https://doi.org/10.1186/1748-7188-6-27](https://doi.org/10.1186/1748-7188-6-27).

### Mathematical principle

REP-PLS runs the BVE-PLS VIP elimination path on `n_repeats` independent calibration/test splits. On each split the chosen step starts at the first minimum of the test error and moves to every later step whose test predictions a paired one-sided t test (the minimum's predictions against the later step's) does not separate at p > 0.1; the last such step wins. A variable is kept when its selection frequency over the splits exceeds mean(frequency) + sd(frequency) / p, with p the number of variables.

### Appropriate uses

Parsimonious selection by repeating VIP backward elimination over random splits and keeping frequently selected variables.

### Limits and validation

Frequencies depend on the number of repeats and the split ratio; the t-test step choice is heuristic and reuses the test rows.

### Implementation

`cpp/src/core/rep_selection.cpp`. Primary reference: R plsVarSel 0.10 `rep_pls` (pls 2.8-5); no secondary reference. The direct C function takes `n_components`, `ratio`, `vip_threshold`, `n_repeats` and `seed`. The native result is proven against the primary reference with its recorded random draws injected through the `draws` fit input: the selected variables and the exposed criteria agree within atol 1e-12 + rtol 1e-10 ([selector published references](../parity/selector_published_references.md)).

### Sources and provenance

Current implementation: [cpp/src/core/rep_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/rep_selection.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_feature_selection_rep_select_v2`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L472) · [`n4m_feature_selection_rep_select`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L614). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`REP(*, n_components=10, ratio=0.75, vip_threshold=0.5, n_repeats=3, seed=0)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L8513).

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

**JavaScript / WASM (source-verified):** [`REP.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L9200).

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

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **Primary** — plsVarSel::rep_pls (R, authors-code): R plsVarSel 0.10.0 (Liland, Mehmood, Saebo) on pls 2.8-5: rep_pls (Mehmood et al. 2011), split draws recorded. Native output compared with the recorded reference draws injected.

- **Parity evidence** — Selected variables equal; every compared trace within absolute tolerance 1e-12 plus relative tolerance 1e-10. `benchmarks/cross_binding/tests/test_qualify_selector_published.py:test_rep_plsvarsel`; protocol in [selector published references](../parity/selector_published_references.md). Timings and the per-case comparison are in the anchored campaign.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)