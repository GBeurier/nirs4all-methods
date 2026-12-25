# `sipls_select` — siPLS — Synergy Interval PLS

_Group_: **Variable selector** · _Registry tolerance_: `0.0`
 · _Parity reference_: **published reference, recorded draws** (iToolbox sipls.m)

## Description

siPLS synergistic interval selection

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_components` | `int` | `2` | Number of latent components extracted (k). Minimum `1`. |
| `interval_width` | `int` | `10` | Width (in variables) of each contiguous spectral interval. Minimum `1`. |
| `combination_size` | `int` | `2` | Number of intervals combined into the synergistic siPLS subset. Minimum `1`. |
| `cv` | `int` | `3` | Number of cross-validation folds used for comparing candidate calibrations. Minimum `2`. |

## Explanations

### Bibliographic source

Munck, L., Pram Nielsen, J., Møller, B., Jacobsen, S., Søndergaard, I., Engelsen, S. B., Nørgaard, L. & Bro, R. (2001). *Exploring the phenotypic expression of a regulatory proteome-altering gene by spectroscopy and chemometrics*. Analytica Chimica Acta 446(1-2), 169–184. DOI [10.1016/S0003-2670(01)01056-X](https://doi.org/10.1016/S0003-2670(01)01056-X).

Nørgaard, L., Saudland, A., Wagner, J., Nielsen, J. P., Munck, L. & Engelsen, S. B. (2000). *Interval Partial Least-Squares Regression (iPLS): A Comparative Chemometric Study with an Example from Near-Infrared Spectroscopy*. Applied Spectroscopy 54(3), 413–419. DOI [10.1366/0003702001949500](https://doi.org/10.1366/0003702001949500).

### Mathematical principle

Enumerate combinations of spectral intervals and choose the combination giving the lowest cross-validation error at its selected PLS component count.

### Appropriate uses

Evaluating combinations of a small number of spectral intervals for interpretable regional models.

### Limits and validation

Combination count grows rapidly and results depend on the initial interval grid and validation split.

50 cases pass for the winning fields and exact support, maximum absolute 1.39e-16 and relative 9.52e-16.

### Implementation

The native implementation is in `cpp/src/core/sipls_selection.cpp`.

### Sources and provenance

Current implementation: [cpp/src/core/sipls_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/sipls_selection.cpp).

## Qualification

Primary reference: iToolbox sipls.m 6ee2d3f0d3277b031c4d26fa2188aa2ad2ca32ba.
One response, explicit interval boundaries and matching CV segments. The tested designs have at least ten candidate combinations.

[Package source or manual](https://github.com/ucph-chemometrics/iToolbox/blob/6ee2d3f0d3277b031c4d26fa2188aa2ad2ca32ba/iToolbox/sipls.m)

One response, explicit interval boundaries and matching CV segments. The tested designs have at least ten candidate combinations.
Selected variables and direct IntComb, minComb, minRMSE and minPLSC fields.

50 cases pass for the winning fields and exact support, maximum absolute 1.39e-16 and relative 9.52e-16. Elementwise atol 1e-12 + rtol 1e-10.
`benchmarks/cross_binding/tests/test_selector_itoolbox_published.py:test_itoolbox_primary`


### API and bindings

**C ABI (ABI 2):** [`n4m_feature_selection_sipls_select`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L460). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`SiPLS(*, n_components=2, interval_width=10, combination_size=2, cv=3)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L8308).

```python
from n4m.roles import SiPLS

model = SiPLS()
model.fit(X_train, y_train)
selected = model.transform(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_sipls(n_components = 2L, interval_width = 10L, combination_size = 2L, cv = 3L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L2007).

```r
library(n4m)
spec <- n4m_sipls()
fit <- n4m_estimator_fit(spec, X_train, y = y_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'selection.sipls');
model = n4m.RolePipeline({step});
model.fit(X_train, y_train);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**JavaScript / WASM (source-verified):** [`SiPLS.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L9029).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.SiPLS();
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
let id = "selection.sipls";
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

- 📐 **Primary** — iToolbox sipls.m (GNU Octave, authors-code): 50 cases pass for the winning fields and exact support, maximum absolute 1.39e-16 and relative 9.52e-16.. The native and published calls use the same calibration matrix.

- **Parity evidence** — 50 cases pass for the winning fields and exact support, maximum absolute 1.39e-16 and relative 9.52e-16. Elementwise atol 1e-12 + rtol 1e-10. `benchmarks/cross_binding/tests/test_selector_itoolbox_published.py:test_itoolbox_primary`; protocol in [selector published references](../parity/selector_published_references.md). Timings and the per-case comparison are in the anchored campaign.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)