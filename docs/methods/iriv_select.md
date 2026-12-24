# `iriv_select` — IRIV — Iteratively Retaining Informative Variables

_Group_: **Variable selector** · _Registry tolerance_: `0.0`
 · _Parity reference_: **published reference, recorded draws** (libPLS::iriv (stock))

## Description

Iteratively Retains Informative Variables

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_components` | `int` | `10` | Number of latent components extracted (k). Minimum `1`. |
| `n_folds` | `int` | `5` | Number of cross-validation folds used inside the selector. Minimum `2`. |
| `pretreatment` | `enum` | `"center"` | Use raw, centred or autoscaled calibration intensities as available for the selector. Values are `center`, `autoscaling`. |
| `seed` | `int` | `0` | Seed that makes random draws reproducible. Minimum `0`. |
| `preset` | `enum` | `"none"` | Does not change the result. The fit is refused when at most three active variables remain, and libpls_1_95 only changes the text of that error. Values are `none`, `libpls_1_95`. |

### Presets

`preset="<id>"` applies the values below. Fixed values are the package's conventions; an explicit other value is refused. Defaults are package argument defaults that an explicit value overrides. An explicit value equal to the catalog default counts as unset under a preset; use `preset="none"` to run with explicit options only.

| Preset | Reference | Fixed | Defaults |
|---|---|---|---|
| `libpls_1_95` | libPLS 1.95 iriv, impossible binary mask at three or fewer columns | `small_round=infeasible` | — |

## Explanations

### Bibliographic source

Yun, Y. H., Wang, W. T., Tan, M. L., Liang, Y. Z., Li, H. D., Cao, D. S., Lu, H. M. & Xu, Q. S. (2014). *A strategy that iteratively retains informative variables for selecting optimal variable subset in multivariate calibration*. Analytica Chimica Acta 807, 36–43. Verified primary link: [https://doi.org/10.1016/j.aca.2013.11.032](https://doi.org/10.1016/j.aca.2013.11.032).

### Mathematical principle

IRIV classifies each variable into four categories at each iteration: **strongly informative**, **weakly informative**, **uninformative**, **interfering**. The first two are retained, the last two eliminated. Iteration continues until no further interfering variables remain.

Categories are determined by Monte-Carlo subset analysis with a permutation-based reference distribution: each variable's CV-RMSE contribution distribution is compared against the distribution under random subset inclusion. This four-way classification is more nuanced than single-threshold methods and tends to handle correlated predictors well (correlated features can both be 'weakly informative').

### Appropriate uses

Iteratively comparing variable subsets to classify informative and interfering wavelengths.

### Limits and validation

Repeated random subset tests are stochastic and computationally expensive; significance labels depend on the sampled combinations.

### Implementation

`n4m_feature_selection_iriv_select`.

### Sources and provenance

Current implementation: [cpp/src/core/iriv_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/iriv_selection.cpp).

## Qualification

Primary reference: libPLS::iriv (stock) 1.95.
GNU Octave 10.3 statistics ranksum. Replay the package's randperm outputs with matching center or autoscaling pretreatment, component cap and fold count.

[Package source or manual](https://www.libpls.net/)

GNU Octave 10.3 statistics ranksum. Replay the package's randperm outputs with matching center or autoscaling pretreatment, component cap and fold count.
Selected variables, counts retained per round, variable identities and public p-values.

Three cases pass with max absolute and relative difference zero using binary64 round-trip p-value serialization. Elementwise atol 1e-12 + rtol 1e-10.
`benchmarks/cross_binding/tests/test_selector_iriv_published.py:test_iriv_libpls`


### API and bindings

**C ABI (ABI 2):** [`n4m_feature_selection_iriv_select_v2`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L526) · [`n4m_feature_selection_iriv_select`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L538). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`IRIV(*, n_components=10, n_folds=5, pretreatment='center', seed=0, preset='none')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L7964).

```python
from n4m.roles import IRIV

model = IRIV()
model.fit(X_train, y_train)
selected = model.transform(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_iriv(n_components = 10L, n_folds = 5L, pretreatment = "center", seed = 0L, preset = "none")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1957).

```r
library(n4m)
spec <- n4m_iriv()
fit <- n4m_estimator_fit(spec, X_train, y = y_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'selection.iriv');
model = n4m.RolePipeline({step});
model.fit(X_train, y_train);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**JavaScript / WASM (source-verified):** [`IRIV.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L8634).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.IRIV();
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
let id = "selection.iriv";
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

- 📐 **Primary** — libPLS::iriv (stock) (GNU Octave, authors-code): Three cases pass with max absolute and relative difference zero using binary64 round-trip p-value serialization.. Native output compared with the recorded reference draws injected.

- **Parity evidence** — Three cases pass with max absolute and relative difference zero using binary64 round-trip p-value serialization. Elementwise atol 1e-12 + rtol 1e-10. `benchmarks/cross_binding/tests/test_selector_iriv_published.py:test_iriv_libpls`; protocol in [selector published references](../parity/selector_published_references.md). Timings and the per-case comparison are in the anchored campaign.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)