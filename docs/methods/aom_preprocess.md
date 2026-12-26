# `aom_preprocess` — AOM (Adaptive Operator Mixture) preprocessing bank

_Group_: **Diagnostic** · _Registry tolerance_: `1e-08`
 · **Original Methods operation**

## Description

AOM preprocessing pipeline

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

Beurier, G., Reiter, R., Noûs, C., Rouan, L. & Cornet, D. (2026). *Reframing preprocessing selection as model-internal calibration in near-infrared spectroscopy: a large-scale benchmark of operator-adaptive PLS and Ridge models*. arXiv:2605.13587. https://arxiv.org/abs/2605.13587 — introduces operator-adaptive PLS (AOM-PLS / POP-PLS) and the bench against 50+ NIRS datasets that the git-pinned oracle `nirs4all.operators.models.sklearn.aom_pls` is calibrated against.

### Mathematical principle

`aom_preprocess` is the **operator-bank primitive** that AOM-PLS and POP-PLS build on. Given the centered spectral matrix $\mathbf{X} \in \mathbb{R}^{n\times p}$ and a finite bank of strict-linear operators $\{\mathbf{A}_b\}_{b=1}^{M} \subset \mathbb{R}^{p\times p}$ — matrices fully determined by the wavelength grid (identity, Savitzky–Golay smooth/derivative, finite difference, polynomial detrending, Norris–Williams, Whittaker; SNV / MSC / EMSC / ASLS / OSC are excluded because they depend on $\mathbf{y}$ or on a reference spectrum) — `aom_preprocess` materializes the $M$ preprocessed views $\mathbf{X}_b = \mathbf{X}\mathbf{A}_b^{\top}$ and gates them.

Two gating modes are supported:

* **soft** ($\texttt{gating\_mode}=1$): equal-weight average

$$\mathbf{X}_{\text{AOM}}^{\text{soft}} \;=\; \frac{1}{M}\sum_{b=1}^{M}\mathbf{X}\mathbf{A}_b^{\top}.$$

* **hard** ($\texttt{gating\_mode}=0$): deterministic first-operator selection,

$$\mathbf{X}_{\text{AOM}}^{\text{hard}} \;=\; \mathbf{X}\mathbf{A}_{1}^{\top}.$$

Both modes preserve the **cross-covariance identity** exploited by the AOM/POP selectors: with $\mathbf{S} = \mathbf{X}^{\top}\mathbf{Y}$ and any $\mathbf{A}_b$ in the bank,

$$\bigl(\mathbf{X}\mathbf{A}_b^{\top}\bigr)^{\top}\mathbf{Y} \;=\; \mathbf{A}_b\,\mathbf{S},$$

so a downstream PLS step can score the whole bank by $M$ cheap $O(pq)$ left actions instead of $M$ full $O(np)$ matrix products. The motivation is that **no single preprocessing is best on all calibrations** — different wavelength regions favour different transforms — and the AOM-PLS / POP-PLS selectors exploit that by picking, respectively, a global operator (one $b^{\star}$ for the whole model) or a per-component operator (one $b_a$ for each latent direction). Predictions on new spectra reuse the absorbed operator(s) through the recovered original-space coefficients — **no preprocessing replay at predict time**.

### Appropriate uses

Automated comparison of candidate spectral preprocessing chains under an explicit validation protocol.

### Limits and validation

Searching many chains increases selection bias; every fitted transform and chain choice must be confined to training folds.

### Implementation

`n4m_model_selection_aom_preprocessing_fit`. This original Methods operation is qualified by analytic transform and gating cases.

### Sources and provenance

Current implementation: [cpp/src/core/aom_preprocessing.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/aom_preprocessing.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_model_selection_aom_preprocessing_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/model_selection.h#L493). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`AOMPreprocessing(*, op_kinds=(0, 7, 7, 8, 8, 9, 9, 10, 15), param_offsets=(0, 0, 1, 2, 4, 6, 9, 12, 15, 16), op_params=(1, 2, 5, 2, 7, 2, 7, 2, 1, 11, 2, 2, 5, 5, 1, 1), gating_mode='soft', input_matrix=(), fixed_shift=0)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L542).

```python
from n4m.roles import AOMPreprocessing

model = AOMPreprocessing()
model.fit(X_train)
transformed = model.transform(X_new)
```

Use one sample per row. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_aom_preprocessing(op_kinds = c(0L, 7L, 7L, 8L, 8L, 9L, 9L, 10L, 15L), param_offsets = c(0L, 0L, 1L, 2L, 4L, 6L, 9L, 12L, 15L, 16L), op_params = c(1.0, 2.0, 5.0, 2.0, 7.0, 2.0, 7.0, 2.0, 1.0, 11.0, 2.0, 2.0, 5.0, 5.0, 1.0, 1.0), gating_mode = "soft", input_matrix = c(), fixed_shift = 0L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L615).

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

**JavaScript / WASM (source-verified):** [`AOMPreprocessing.fit(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L540).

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

**Python function:** [`aom_preprocess(X, y=None, *, operators=None, gating_mode: str | int = 'soft')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/native.py#L5805). Import it with `from n4m.model_selection.aom_search import aom_preprocess`. It has the parameters of this signature and not those of the table.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- **Original Methods operation**. The qualification protocol below records its analytic tests.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)