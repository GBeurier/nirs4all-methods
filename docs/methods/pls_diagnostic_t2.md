# `pls_diagnostic_t2` — Hotelling T² score

_Group_: **Diagnostic** · _Registry tolerance_: `1e-08`

## Description

PLS Hotelling T² (§9)

> **Registry note** — R `mdatools::pls` is the only widely installable external reference. Both use SIMPLS-style but differ on score normalization conventions — tolerance is wide enough to flag the R ref's presence.

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `n_components` | `int` | `4` | registry benchmark cell value |

## Explanations

### Bibliographic source

Hotelling, H. (1931). *The generalization of Student's ratio*. Annals of Mathematical Statistics 2(3), 360--378. DOI [10.1214/aoms/1177732979](https://doi.org/10.1214/aoms/1177732979).

### Mathematical principle

Hotelling T² measures how unusual a sample is **within the latent score space**: $T_i^2 = \mathbf{t}_i^{\top} \boldsymbol{\Lambda}^{-1} \mathbf{t}_i$ where $\boldsymbol{\Lambda}$ is the diagonal matrix of score variances. Under multivariate normality of the scores, $\frac{n(n-k)}{k(n^2-1)} T^2 \sim F_{k, n-k}$, giving an exact upper control limit at any $\alpha$.

T² complements the Q residual (next entry): Q measures the **distance to the model** (variation in $\mathbf{X}$ that the latent space does not explain), while T² measures the **distance within the model** (unusual score combination on otherwise well-explained samples). Joint T²/Q monitoring catches both kinds of out-of-control points.

Reported per-sample as a 1-D vector aligned with the rows of the input.

### Appropriate uses

Flagging observations with unusual leverage in the fitted PLS score space.

### Limits and validation

T-squared detects score-space leverage rather than large residuals; thresholds require an appropriate reference population.

### Implementation

`n4m_metrics_pls_diagnostics_compute` with stat='t2'. Reference: R `mdatools 0.15.0` (Kucheryavskiy).

### Sources and provenance

Current implementation: [cpp/src/core/pls_diagnostics.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/pls_diagnostics.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_metrics_pls_diagnostics_compute`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/metrics.h#L923). Use the linked public header for the exact signature, configuration, and result handles.

**Python:** no current AST-verified public `n4m` re-export was found for this method. The linked C ABI above is the documented surface in this checkout.

**R:** no current source-verified entry point was found for this catalog method.

**MATLAB / Octave:** no current source-verified entry point was found for this catalog method.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **`ref.r_mdatools`** (R · r) — `mdatools` 0.15.0 · strict (rmse_rel ≤ 1e-08) — R `mdatools::pls` with `predict()$xdecomp$T2 / $Q`. DModX is derived locally from $Q + DOF. mdatools uses different SIMPLS deflation / normalization conventions than pls4all, so cross-implementation parity is qualitative.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)