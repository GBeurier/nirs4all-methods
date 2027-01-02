# `vissa_select` — VISSA — Variable Iterative Space-Shrinkage

_Group_: **Variable selector** · _Registry tolerance_: `0.0`

## Description

Search for informative wavelength subsets by progressively reducing the candidate space.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_components` | `int` | `10` | Number of latent components extracted (k). Minimum `1`. |
| `n_folds` | `int` | `5` | Number of cross-validation folds used inside the selector. Minimum `2`. |
| `pretreatment` | `enum` | `"center"` | Center or autoscale the calibration block. Values are `center`, `autoscaling`. |
| `n_submodels` | `int` | `5000` | Masks per step. With the default ratio of 0.05 use at least 40. Minimum `2`. |
| `ratio` | `double` | `0.05` | Fraction in (0, 1] used to update the weights. The default search requires floor(n_submodels × ratio) ≥ 2. |
| `seed` | `int` | `0` | Seed that makes random draws reproducible. Minimum `0`. |
| `procedure` | `enum` | `"nested_shrinking_rounds"` | Use nested shrinking rounds from the 2014 authors’ code of Deng et al. or select the top frequencies. Values are `nested_shrinking_rounds`, `frequency_top_k`. |
| `top_k` | `int` | `0` | Fixed number of wavelengths in the auswahl preset. Zero takes half. Minimum `0`. |
| `max_iter` | `int` | `100` | Maximum rounds of mask reweighting in the auswahl preset. Minimum `1`. |
| `preset` | `enum` | `"none"` | auswahl_0_9 ranks by frequency with autoscaling and 1000 submodels. Values are `none`, `auswahl_0_9`, `auswahl_0_9_center`. |

### Presets

`preset="<id>"` applies the values below. Fixed values are the package's conventions; an explicit other value is refused. Defaults are package argument defaults that an explicit value overrides. An explicit value equal to the catalog default counts as unset under a preset; use `preset="none"` to run with explicit options only.

| Preset | Reference | Fixed | Defaults |
|---|---|---|---|
| `auswahl_0_9` | auswahl 0.9.0 VISSA | `procedure=frequency_top_k` | `pretreatment=autoscaling`, `n_submodels=1000` |
| `auswahl_0_9_center` | Centered PLS, auswahl 0.9.0 VISSA | `procedure=frequency_top_k` | `n_submodels=1000` |

## Explanations

### Bibliographic source

Deng, B.-C., Yun, Y.-H., Liang, Y.-Z. & Yi, L.-Z. (2014). *A novel variable selection approach that iteratively optimizes variable space using weighted binary matrix sampling*. Analyst 139(19), 4836–4845. DOI [https://doi.org/10.1039/C4AN00730A](https://doi.org/10.1039/C4AN00730A).

### Mathematical principle

Use weighted binary sampling with a fixed inclusion count for each variable and independently permute the inclusion columns. Use the best mask from the final inner step to propose the next outer subset. Reject an outer round that does not improve the validation score.

For a binary matrix of candidate masks, independently shuffle each column while preserving its prescribed number of ones. Evaluate the calibration prediction error row by row to update the sampling weights. The auswahl preset sets the next quota for wavelength $j$ to $\lfloor B\overline{m}_j\rfloor$, where $B$ is the number of masks and the mean uses the lowest-error masks. Keep the previous quotas if the mean error stabilizes or the next quotas include too few wavelengths. The largest retained quotas define a fixed-size support.

### Appropriate uses

Search for informative wavelength subsets by progressively reducing the candidate space.

### Limits and validation

Iteratively shrinking the variable space by weighted binary matrix sampling while the RMSECV of the best sub-models improves.

Thousands of sub-models per step make it costly; sampling weights are path-dependent and stochastic, so reported subsets need independent assessment.

The auswahl 0.9.0 comparison covers frequencies and iteration counts in four cases. Two cases have ties at the selection cutoff.

### Implementation

The calculation is implemented in `cpp/src/core/vissa_selection.cpp`.

### Sources and provenance

Current implementation: [cpp/src/core/vissa_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/vissa_selection.cpp).

## Qualification

Comparison with [Deng et al. vissa.m (2014)](https://sourceforge.net/projects/multivariate-analysis/files/VISSA/).

**Compared outputs**  
Selected variables, RMSECV per round, final RMSECV and mean RMSECV per step.

`benchmarks/cross_binding/tests/test_qualify_selector_published.py:test_vissa_authors_code`


### API and bindings

**C ABI:** [`n4m_feature_selection_vissa_select_v2`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L303) · [`n4m_feature_selection_vissa_select`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L686). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`VISSA(*, n_components=10, n_folds=5, pretreatment='center', n_submodels=5000, ratio=0.05, seed=0, procedure='nested_shrinking_rounds', top_k=0, max_iter=100, preset='none')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L9788).

```python
from n4m.roles import VISSA

model = VISSA()
model.fit(X_train, y_train)
selected = model.transform(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_vissa(n_components = 10L, n_folds = 5L, pretreatment = "center", n_submodels = 5000L, ratio = 0.05, seed = 0L, procedure = "nested_shrinking_rounds", top_k = 0L, max_iter = 100L, preset = "none")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L2155).

```r
library(n4m)
spec <- n4m_vissa()
fit <- n4m_estimator_fit(spec, X_train, y = y_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'selection.vissa');
model = n4m.RolePipeline({step});
model.fit(X_train, y_train);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**JavaScript / WASM (source-verified):** [`VISSA.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L10004).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.VISSA();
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
let id = "selection.vissa";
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