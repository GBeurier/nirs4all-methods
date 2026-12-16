# `approximate_press` — PRESS by leave-one-out refitting

_Group_: **Diagnostic** · _Registry tolerance_: `1e-10`

## Description

Approximate-PRESS component selection (§29)

> **Registry note** — Strict scalar-response leave-one-out PRESS compared with independent scikit-learn PLS1. R pls SIMPLS is measured as a diagnostic. The explicit approximate_press_legacy option enables the historical training-residual approximation.

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `max_components` | `int` | `6` | registry benchmark cell value |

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

**Python:** no current AST-verified public `n4m` re-export was found for this method. The linked C ABI above is the documented surface in this checkout.

**R (source-verified):** [`approximate_press(X, Y, max_components)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/diagnostics.R).

The source signature has additional required inputs, so no example call is fabricated.

**MATLAB / Octave (source-verified):** [`approximate_press(X, Y, max_components)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/approximate_press.m).

The source signature has additional required inputs, so no example call is fabricated.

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