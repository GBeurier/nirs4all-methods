# `aom_preprocess` — AOM (Adaptive Operator Mixture) preprocessing bank

_Group_: **Diagnostic** · _Registry tolerance_: `1e-08`
 · **Original Methods operation**

## Description

Produce a single spectral view from a fixed bank of linear preprocessing operators.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `op_kinds` | `int_array` | `[0, 7, 7, 8, 8, 9, 9, 10, 15]` | Linear preprocessing operations available to the calibration search or applied by the selected chain. Minimum `0`. Maximum `18`. |
| `param_offsets` | `int_array` | `[0, 0, 1, 2, 4, 6, 9, 12, 15, 16]` | Boundaries separating the controls for successive preprocessing operations. Minimum `0`. |
| `op_params` | `double_array` | `[1.0, 2.0, 5.0, 2.0, 7.0, 2.0, 7.0, 2.0, 1.0, 11.0, 2.0, 2.0, 5.0, 5.0, 1.0, 1.0]` | Ordered settings for the preprocessing operations in the bank. |
| `gating_mode` | `enum` | `"soft"` | Use the uniformly averaged bank, its first candidate, or an ordered strict-linear composition. Compose publishes the fitted right multiplier as operator_matrix. Values are `hard`, `soft`, `compose`. |
| `input_matrix` | `double_array` | `[]` | Optional square right multiplier in row-major order. Empty denotes identity. It operates before the shift and listed transforms. |
| `fixed_shift` | `int` | `0` | Signed channel shift before the ordered transforms. Positive values shift toward larger indices. Fill uncovered channels with zero. |

## Explanations

### Bibliographic source

Beurier, G., Reiter, R., Noûs, C., Rouan, L. & Cornet, D. (2026). *Reframing preprocessing selection as model-internal calibration in near-infrared spectroscopy: a large-scale benchmark of operator-adaptive PLS and Ridge models*. arXiv:2605.13587. https://arxiv.org/abs/2605.13587 introduces AOM-PLS and POP-PLS.

### Mathematical principle

Use the spectra as supplied, without centring. `gating_mode="soft"` averages all views. `hard` applies the first operator without selection. `compose` applies the optional input matrix, the shift and then the operators in order. SNV, MSC, EMSC, ASLS and OSC depend on the sample, a reference or the response. A single fixed wavelength matrix cannot represent these operations in general.

For an $n$-spectrum matrix $X$ and a bank of $M$ square wavelength operators $A_b$, the first two modes give

$$
X_{\mathrm{soft}}=\frac{1}{M}\sum_{b=1}^{M}XA_b^\top,\qquad
X_{\mathrm{hard}}=XA_1^\top.
$$

### Appropriate uses

Produce a single spectral view from a fixed bank of linear preprocessing operators.

Use to apply a declared linear preprocessing bank to a common wavelength grid. For supervised preprocessing choice, evaluate candidate views in the calibration folds.

### Limits and validation

Savitzky–Golay filters use zeros beyond the spectrum. In the first and last half-window,
smoothing can change the level and derivatives can retain an offset. Remove offsets before
filtering or omit the affected channels afterwards.

### Implementation

See `cpp/src/core/estimator/aom_adapters.cpp`.

### Sources and provenance

Current implementation: [cpp/src/core/estimator/aom_adapters.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/estimator/aom_adapters.cpp).


### API and bindings

**C ABI:** [`n4m_model_selection_aom_preprocessing_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/model_selection.h#L493). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`AOMPreprocessing(*, op_kinds=(0, 7, 7, 8, 8, 9, 9, 10, 15), param_offsets=(0, 0, 1, 2, 4, 6, 9, 12, 15, 16), op_params=(1, 2, 5, 2, 7, 2, 7, 2, 1, 11, 2, 2, 5, 5, 1, 1), gating_mode='soft', input_matrix=(), fixed_shift=0)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L539).

```python
from n4m.roles import AOMPreprocessing

model = AOMPreprocessing()
model.fit(X_train)
transformed = model.transform(X_new)
```

Use one sample per row. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_aom_preprocessing(op_kinds = c(0L, 7L, 7L, 8L, 8L, 9L, 9L, 10L, 15L), param_offsets = c(0L, 0L, 1L, 2L, 4L, 6L, 9L, 12L, 15L, 16L), op_params = c(1.0, 2.0, 5.0, 2.0, 7.0, 2.0, 7.0, 2.0, 1.0, 11.0, 2.0, 2.0, 5.0, 5.0, 1.0, 1.0), gating_mode = "soft", input_matrix = c(), fixed_shift = 0L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L631).

```r
library(n4m)
spec <- n4m_aom_preprocessing()
fit <- n4m_estimator_fit(spec, X_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'aom_pop.aom_preprocessing');
model = n4m.RolePipeline({step});
model.fit(X_train, []);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order.

**JavaScript / WASM (source-verified):** [`AOMPreprocessing.fit(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L537).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.AOMPreprocessing();
let transformed;
try {
  model.fit(X_train);
  transformed = model.transform(X_new);
} finally {
  model.dispose();
}
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row. Keep the same columns for new samples in X_new.

**Rust (source-verified):** [`n4m::roles::Estimator::new`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{Estimator, FitInputs};

let ctx = Context::new()?;
let id = "aom_pop.aom_preprocessing";
let inputs = FitInputs::new(x);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. Keep the same column order for new samples in x_new.

**Python function:** [`aom_preprocess(X, y=None, *, operators=None, gating_mode: str | int = 'soft')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/native.py#L5817). Import it with `from n4m.model_selection.aom_search import aom_preprocess`. It has the parameters of this signature and not those of the table.

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)