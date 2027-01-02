# `variable_select_sr` — Selectivity Ratio

_Group_: **Variable selector** · _Registry tolerance_: `0.0`
 · No package comparison is available for this ranking.

## Description

Rank wavelengths by PLS importance, regression coefficient magnitude or selectivity ratio.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `top_k` | `int` (required) | `—` | Number of features to retain. Minimum `1`. |
| `n_components` | `int` | `2` | Number of latent components extracted (k). Minimum `1`. |
| `rank_method` | `enum` | `"vip"` | Use VIP, largest regression coefficient or selectivity ratio to rank wavelengths. Values are `vip`, `coefficient`, `selectivity_ratio`. |

## Explanations

### Bibliographic source

Mehmood, T., Sæbø, S. & Liland, K. H. (2020). *Comparison of variable selection methods in partial least squares regression*. Journal of Chemometrics 34(6), e3226. DOI [10.1002/cem.3226](https://doi.org/10.1002/cem.3226).

Wold, S., Sjöström, M. & Eriksson, L. (2001). *PLS-regression: a basic tool of chemometrics*. Chemometrics and Intelligent Laboratory Systems 58(2), 109–130. DOI [10.1016/s0169-7439(01)00155-1](https://doi.org/10.1016/s0169-7439(01)00155-1).

Rajalahti, T., Arneberg, R., Berven, F. S., Myhr, K. M., Ulvik, R. J. & Kvalheim, O. M. (2009). *Biomarker discovery in mass spectral profiles by means of selectivity ratio plot*. Chemometrics and Intelligent Laboratory Systems 95(1), 35–48. DOI [10.1016/j.chemolab.2008.08.004](https://doi.org/10.1016/j.chemolab.2008.08.004).

### Mathematical principle

Fit centred, unscaled SIMPLS and select the top-ranked variables. Coefficient ranking uses the largest absolute regression coefficient across responses. Selectivity ratio ranks each variable by explained over residual energy after target projection onto the normalized coefficient direction. VIP combines squared normalized loading weights with explained response energy across components.

For $p$ predictors, PLS weight vectors $w_a$ and response energy $E_a$ explained by component $a$, compute $\mathrm{VIP}_j=\sqrt{p\sum_a E_aw_{ja}^2/\|w_a\|_2^2\,/\sum_a E_a}$. Coefficient ranking uses the largest absolute coefficient across responses. The selectivity ratio compares the energy each response's coefficient direction explains in a wavelength with its residual energy, aggregating across responses.

### Appropriate uses

Rank wavelengths by PLS importance, regression coefficient magnitude or selectivity ratio.

### Limits and validation

Scores depend on the fitted latent model and preprocessing; collinearity can distribute signal over neighbouring bands.

### Implementation

The calculation is implemented in `cpp/src/core/variable_selection.cpp`. No package comparison is available for this ranking.

### Sources and provenance

Current implementation: [cpp/src/core/variable_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/variable_selection.cpp).


### API and bindings

**C ABI:** [`n4m_feature_selection_variable_select_rank`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L81). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`VariableSelect(*, top_k=None, n_components=2, rank_method='vip')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L9863).

```python
from n4m.roles import VariableSelect

model = VariableSelect(top_k=4, rank_method="selectivity_ratio")
model.fit(X_train, y_train)
selected = model.transform(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_variable_select(top_k = NULL, n_components = 2L, rank_method = "vip")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L2175).

```r
library(n4m)
spec <- n4m_variable_select(top_k = 5, rank_method = "selectivity_ratio")
fit <- n4m_estimator_fit(spec, X_train, y = y_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'selection.variable_select');
step.params = struct('top_k', 5, 'rank_method', 'selectivity_ratio');
model = n4m.RolePipeline({step});
model.fit(X_train, y_train);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**JavaScript / WASM (source-verified):** [`VariableSelect.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L10036).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.VariableSelect({ top_k: 4, rank_method: "selectivity_ratio" });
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
use n4m::roles::{Estimator, FitInputs, Params};

let ctx = Context::new()?;
let id = "selection.variable_select";
let inputs = FitInputs::new(x).y(y);
let mut params = Params::new(&ctx, id)?;
params.set_int("top_k", 4)?;
params.set_enum("rank_method", "selectivity_ratio")?;
let mut model = Estimator::new(&ctx, id, Some(&params))?;
model.fit(&ctx, &inputs)?;
let selected = model.selected_indices()?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. y holds the corresponding measured responses. Keep the same column order for new samples in x_new.

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)