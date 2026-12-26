# `one_se_rule` — One-SE rule for component selection

_Group_: **Diagnostic** · _Registry tolerance_: `1e-06`
 · [Qualification](#qualification)

## Description

One-SE component selection rule (§10)

> **Registry note** — R `pls::plsr(validation='CV', segment.type='consecutive', method='simpls', scale=FALSE)` + onesigma rule. pls4all's wrapper runs the same consecutive-fold CV with a SIMPLS kernel matching `pls::simpls.fit` bit-for-bit, then feeds the pooled per-component RMSEP into the C-side `n4m_metrics_one_se_rule_compute`. Per-component CV-RMSEP vectors agree to ~1e-12.

### Parameters

This operation has no declared tuning parameters.

## Explanations

### Bibliographic source

Hastie, T., Tibshirani, R. & Friedman, J. (2009). *The Elements of Statistical Learning*, 2nd ed., Springer, §7.10. Verified primary link: [https://doi.org/10.1007/978-0-387-84858-7](https://doi.org/10.1007/978-0-387-84858-7).

### Mathematical principle

Cross-validated RMSE as a function of $k$ is typically U-shaped with a relatively flat minimum. Picking the absolute minimum $k^{\star}$ can over-fit because it exploits sampling noise. The one-SE rule instead picks the **smallest** $k$ whose CV-RMSE is within one standard error of $\mathrm{RMSE}(k^{\star})$.

This yields a more parsimonious model with negligible predictive cost — the smaller-$k$ alternative is indistinguishable from the optimum within the noise of the CV estimate. The rule is non-parametric (no assumption about the CV-RMSE distribution) and is the standard practice in regularised regression (`glmnet`, `pls::pls`).

Inputs: a fold × component RMSE matrix from cross-validation. Output: an integer component count.

### Appropriate uses

Choosing a parsimonious component count whose cross-validation error is statistically indistinguishable from the minimum.

### Limits and validation

The result depends on fold construction and on how the standard error is computed across genuinely independent validation units.

### Implementation

`n4m_metrics_one_se_rule_compute`. Returns an integer.

### Sources and provenance

Current implementation: [cpp/src/core/extra_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/extra_pls.cpp).

## Qualification

Primary reference: caret::oneSE 7.0-1.
Order candidates by increasing complexity. Supply per-candidate means and sample SDs to oneSE with metric=RMSE, maximize=FALSE and num equal to the number of folds.

[Package source or manual](https://github.com/cran/caret/blob/7.0-1/R/selection.R)

Index of the first candidate within one standard error of the minimum mean loss.

2 CLI fixtures passed (maximum absolute difference 0, maximum relative difference 0 for nonzero reference terms). Elementwise budget 1e-12 + 1e-10 × |reference|.
`benchmarks/cross_binding/tests/test_published_diagnostics.py:test_published_diagnostic`


### API and bindings

**C ABI (ABI 2):** [`n4m_metrics_one_se_rule_compute`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/metrics.h#L941). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`ModelSelection()`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L3007).

```python
from n4m.roles import ModelSelection

result = ModelSelection().run(errors)
```

Use validation errors with component counts as rows and folds as columns.

**R (source-verified):** [`n4m_model_selection()`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1029).

```r
library(n4m)
spec <- n4m_model_selection()
result <- n4m_run(spec, rmse)
```

Use one row per component count and one column per fold.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
result = n4m.procedure('diagnostics.model_selection', rmse);
```

Use one row per component count and one column per fold.

**JavaScript / WASM (source-verified):** [`ModelSelection.run(errors)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L3184).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const result = new n4m.ModelSelection().run(errors);
```

Use matrices with rows, cols and a row-major Float64Array named data. Use validation errors with component counts as rows and folds as columns.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, run_procedure};

let ctx = Context::new()?;
let id = "diagnostics.model_selection";
let inputs = FitInputs::new(x);
let result = run_procedure(&ctx, id, None, &inputs)?;
let best_n_components = result.int_vector("best_n_components")?;
let one_se_n_components = result.int_vector("one_se_n_components")?;
```

Represent matrices with n4m::MatrixRef. x contains validation errors with component counts as rows and folds as columns.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- Qualification is declared in the method's qualification section.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)