# `approximate_press` — PRESS by leave-one-out refitting

_Group_: **Diagnostic** · _Registry tolerance_: `1e-10`

## Description

Approximate-PRESS component selection (§29)

> **Registry note** — Strict scalar-response leave-one-out PRESS compared with independent scikit-learn PLS1. R pls SIMPLS is measured as a diagnostic. The explicit approximate_press_legacy option enables the historical training-residual approximation.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `max_components` | `int` | `10` | Highest component count considered in the diagnostic fit. Minimum `1`. |

## Explanations

### Bibliographic source

Allen, D. M. (1974). *The relationship between variable selection and data augmentation and a method for prediction*. Technometrics 16(1), 125–127. Verified primary link: [https://doi.org/10.1080/00401706.1974.10489157](https://doi.org/10.1080/00401706.1974.10489157).

### Mathematical principle

The default path computes prediction residual error sums of squares by leaving out each observation, refitting PLS, and predicting the held-out row for every requested component count. This is direct LOO PRESS rather than a hat-matrix shortcut.

### Appropriate uses

Selecting PLS component count from leave-one-out prediction error on small data sets.

### Limits and validation

The default performs n refits for every component count and is expensive; legacy mode uses a constant k/n inflation, not individual hat diagonals.

### Implementation

Cost scales with n refits per component count. The compatibility-only legacy branch avoids those refits with a constant k/n residual inflation; it does not calculate observation-specific leverage h_ii. Primary: R `pls::plsr` 2.8-5 (LOO, unscaled SIMPLS), with PRESS pooled across responses. Four cases with one to five components pass, including duplicate channels (max absolute 7.4e-13). On the separate 40 by 60 reflectance design, R pls is less accurate than n4m at rank four. Against 50- and 80-digit fold refits, the maximum absolute PRESS errors are 8.5373e-12 for R and 4.1078e-15 for n4m.

### Sources and provenance

Current implementation: [cpp/src/core/extra_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/extra_pls.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_metrics_approximate_press_compute`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/metrics.h#L901). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`ApproximatePress(*, max_components=10)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L2730).

```python
from n4m.roles import ApproximatePress

result = ApproximatePress().run(X, y)
```

Use one sample per row. Put the corresponding measured responses in y.

**R (source-verified):** [`n4m_approximate_press(max_components = 10L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L955).

```r
library(n4m)
spec <- n4m_approximate_press()
result <- n4m_run(spec, X, y = y)
```

Use one row per sample and one column per feature. Match the response to the sample rows.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
result = n4m.procedure('diagnostics.approximate_press', X, struct(), [], y);
```

Use one row per sample and one column per feature. Match the response to the sample rows.

**JavaScript / WASM (source-verified):** [`ApproximatePress.run(X, y)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L2859).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const result = new n4m.ApproximatePress().run(X, y);
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row. Put the corresponding measured responses in y.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, run_procedure};

let ctx = Context::new()?;
let id = "diagnostics.approximate_press";
let inputs = FitInputs::new(x).y(y);
let result = run_procedure(&ctx, id, None, &inputs)?;
let rmse_per_component = result.double_matrix("rmse_per_component")?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. y holds the corresponding measured responses.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **`ref.python_scikit_learn`** (python · python) — `scikit-learn` 1.4.2 · strict (rmse_rel ≤ 1e-10) — Independent scalar-response leave-one-out PRESS using unscaled PLSRegression and predictions from each latent prefix.

- 📐 **`ref.r_pls`** (R · pls_loo) — `pls` 2.8.5 · diagnostic comparison — R pls::plsr with SIMPLS and validation='LOO'. Near-collinear predictors can amplify roundoff in this donor's PRESS curve.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)