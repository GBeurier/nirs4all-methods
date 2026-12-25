# `variable_select_sr` — Selectivity Ratio

_Group_: **Variable selector** · _Registry tolerance_: `0.0`
 · _Parity reference_: **published reference, recorded draws** (auswahl.VIP)

## Description

Selectivity-Ratio top-k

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

Rank features by VIP, coefficient magnitudes or selectivity ratio. The published selector covers VIP. No published implementation verified for the full multi-criterion selector.

### Appropriate uses

Ranking variables by selectivity ratio to favour explained target-related variance over residual variance.

### Limits and validation

Scores depend on the fitted latent model and preprocessing; collinearity can distribute signal over neighbouring bands.

50 cases pass with exact selected sets, maximum absolute 1.39e-13 and relative 1.66e-12 on VIP scores.

### Implementation

The native implementation is in `cpp/src/core/variable_selection.cpp`.

### Sources and provenance

Current implementation: [cpp/src/core/variable_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/variable_selection.cpp).

## Qualification

Primary reference: auswahl.VIP 0.9.0.
VIP ranking, one response, centered unscaled PLS1, matched PLS component count and top_k. Compare support as a set.

[Package source or manual](https://auswahl.readthedocs.io/en/latest/generated/auswahl.VIP.html)

VIP ranking, one response, centered unscaled PLS1, matched PLS component count and top_k. Compare support as a set.
Selected-variable set and direct VIP scores.

50 cases pass with exact selected sets, maximum absolute 1.39e-13 and relative 1.66e-12 on VIP scores. Elementwise atol 1e-12 + rtol 1e-10.
`benchmarks/cross_binding/tests/test_selector_deterministic_published.py:test_deterministic_published_primary`


### API and bindings

**C ABI (ABI 2):** [`n4m_feature_selection_variable_select_rank`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L81). Use the linked public header for the exact signature, configuration, and result handles.

Set `rank_method` to `selectivity_ratio` to get this ranking. The calls below use the default, `vip`.

**Python (source-verified):** [`VariableSelect(*, top_k=None, n_components=2, rank_method='vip')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L8800).

```python
from n4m.roles import VariableSelect

model = VariableSelect(top_k=4)
model.fit(X_train, y_train)
selected = model.transform(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_variable_select(top_k = NULL, n_components = 2L, rank_method = "vip")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L2077).

```r
library(n4m)
spec <- n4m_variable_select(top_k = 5)
fit <- n4m_estimator_fit(spec, X_train, y = y_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'selection.variable_select');
step.params = struct('top_k', 5);
model = n4m.RolePipeline({step});
model.fit(X_train, y_train);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**JavaScript / WASM (source-verified):** [`VariableSelect.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L9535).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.VariableSelect({ top_k: 4 });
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
let mut model = Estimator::new(&ctx, id, Some(&params))?;
model.fit(&ctx, &inputs)?;
let selected = model.selected_indices()?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. y holds the corresponding measured responses. Keep the same column order for new samples in x_new.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **Primary** — auswahl.VIP (Python, established-package): 50 cases pass with exact selected sets, maximum absolute 1.39e-13 and relative 1.66e-12 on VIP scores.. The native and published calls use the same calibration matrix.

- **Parity evidence** — 50 cases pass with exact selected sets, maximum absolute 1.39e-13 and relative 1.66e-12 on VIP scores. Elementwise atol 1e-12 + rtol 1e-10. `benchmarks/cross_binding/tests/test_selector_deterministic_published.py:test_deterministic_published_primary`; protocol in [selector published references](../parity/selector_published_references.md). Timings and the per-case comparison are in the anchored campaign.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)