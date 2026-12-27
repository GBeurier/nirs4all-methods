# `shaving_select` — Shaving (recursive elimination)

_Group_: **Variable selector** · _Registry tolerance_: `0.0`
 · _Parity reference_: **published reference, recorded draws** (plsVarSel 0.10.0 shaving)

## Description

Repeated shaving of variables

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_components` | `int` | `10` | Number of latent components extracted (k). Minimum `1`. |
| `method` | `enum` | `"SR"` | Statistics used to rank active wavelengths before removing a fraction. Values are `SR`, `VIP`, `sMC`, `LW`, `RC`. |
| `prop` | `double` | `0.2` | Proportion of active variables proposed for elimination at a shaving step. Minimum `0.0`. Maximum `1.0`. |
| `min_left` | `double` | `2.0` | Smallest number of wavelengths allowed to remain after shaving. Minimum `0.0`. |
| `comp_type` | `enum` | `"CV"` | Rule for choosing the number of latent components during shaving. Values are `CV`, `max`. |
| `n_segments` | `int` | `10` | Number of cross-validation segments used to compare PLS calibrations. Minimum `2`. |
| `seed` | `int` | `0` | Seed that makes random draws reproducible. Minimum `0`. |

## Explanations

### Bibliographic source

Mehmood, T., Liland, K. H., Snipen, L. & Sæbø, S. (2012). *A review of variable selection methods in Partial Least Squares Regression*. Chemometrics and Intelligent Laboratory Systems 118, 62–69. DOI [10.1016/j.chemolab.2012.07.010](https://doi.org/10.1016/j.chemolab.2012.07.010).

Mehmood, T., Sæbø, S. & Liland, K. H. (2020). *Comparison of variable selection methods in partial least squares regression*. Journal of Chemometrics 34(6), e3226. DOI [10.1002/cem.3226](https://doi.org/10.1002/cem.3226).

### Mathematical principle

Repeated shaving of variables, as R plsVarSel `shaving` (Mehmood et al. 2012, 2020). At each step a kernel PLS model is cross-validated, with components chosen by CV or fixed. The variables are ranked by the filter: selectivity ratio on raw X, VIP, |loading weights| or |regression coefficients| (sMC is refused). The max(1, round(prop * left)) lowest are removed until `min_left` remain, a fraction of the columns when below 1. The subset at the last minimum CV RMSE is selected. The direct C signature is (X, Y, n_components, method, prop, min_left, comp_type, n_segments, seed): the seed draws the random CV segments, and the role adapter also takes `fold_ids`.

### Appropriate uses

Backward elimination of low-importance wavelengths to trace a nested sequence of compact PLS models.

### Limits and validation

Removed variables cannot re-enter and correlated importance rankings are unstable; subset choice can overfit CV.

The primary is R plsVarSel 0.10.0 `shaving` (pls 2.8-5), written by the method authors; there is no secondary. All 62 deterministic lane cases match exact supports and traces with the reference's recorded draws injected through the `draws` fit input (atol 1e-12 + rtol 1e-10; maximum absolute 9.99e-16). The ABI 2.28 symbol refuses. See the [published selector protocol](../parity/selector_published_references.md#deterministic-selectors).

### Implementation

The native implementation is in `cpp/src/core/shaving_selection.cpp`.

### Sources and provenance

Current implementation: [cpp/src/core/shaving_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/shaving_selection.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_feature_selection_shaving_select_v2`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L324) · [`n4m_feature_selection_shaving_select`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L768). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`Shaving(*, n_components=10, method='SR', prop=0.2, min_left=2, comp_type='CV', n_segments=10, seed=0)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L8525).

```python
from n4m.roles import Shaving

model = Shaving()
model.fit(X_train, y_train)
selected = model.transform(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_shaving(n_components = 10L, method = "SR", prop = 0.2, min_left = 2.0, comp_type = "CV", n_segments = 10L, seed = 0L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L2039).

```r
library(n4m)
spec <- n4m_shaving()
fit <- n4m_estimator_fit(spec, X_train, y = y_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'selection.shaving');
model = n4m.RolePipeline({step});
model.fit(X_train, y_train);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**JavaScript / WASM (source-verified):** [`Shaving.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L9211).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.Shaving();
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
let id = "selection.shaving";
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

- 📐 **Primary** — plsVarSel 0.10.0 shaving (R, established-package): R plsVarSel 0.10.0 (Liland, Mehmood, Sæbø) on pls 2.8-5, R 4.3.3: shaving, its random cross-validation segments (base::sample) recorded and injected. Native output compared with the recorded reference draws injected.

- **Parity evidence** — Selected variables equal; every compared trace within absolute tolerance 1e-12 plus relative tolerance 1e-10. `benchmarks/cross_binding/tests/test_selector_plsvarsel_published.py:test_plsvarsel_primary`; protocol in [selector published references](../parity/selector_published_references.md). Timings and the per-case comparison are in the anchored campaign.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)