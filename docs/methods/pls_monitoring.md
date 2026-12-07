# `pls_monitoring` — PLS monitoring (T² + Q with control limits)

_Group_: **Diagnostic** · _Registry tolerance_: `1e-08`

## Description

PLS process monitoring (T²/Q thresholds + alarms) (§19)

> **Registry note** — Qualification measures stock R `mdatools::pls` and the adapted Methods control-limit profile.

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `n_components` | `int` | `4` | registry benchmark cell value |
| `alpha` | `float` | `0.05` | registry benchmark cell value |

## Explanations

### Bibliographic source

Kourti, T. & MacGregor, J. F. (1996). *Multivariate SPC methods for process and product monitoring and control*. Journal of Quality Technology 28(4), 409–428. Verified primary link: [https://doi.org/10.1080/00224065.1996.11979699](https://doi.org/10.1080/00224065.1996.11979699).

### Mathematical principle

The routine computes T-squared and Q statistics for the reference observations, sorts each empirical distribution, and chooses its $(1-\alpha)$ sample quantile as the corresponding control limit. New observations are flagged when either statistic exceeds that stored limit.

### Appropriate uses

Process or instrument monitoring with paired score-leverage and X-residual alarms.

### Limits and validation

Control limits are empirical reference quantiles, so small reference sets limit their resolution. In the archived rank-one cases, stock `mdatools::pls` and n4m agree on Q. On uncentered data, stock mdatools divides squared scores by its PLS score eigenvalue. The Methods protocol uses the centered sample variance. The scores agree under the same variance convention. Stock mdatools also uses moment-based limits, which can change the observations flagged. [Scientific qualification protocol](https://github.com/GBeurier/nirs4all-methods/blob/main/parity/SCIENTIFIC_QUALIFICATION.md#portable-c-executed-in-an-nirs4all-pipeline)

### Implementation

No parametric F approximation for T-squared and no Jackson--Mudholkar Q approximation is evaluated in this path. Reference-set size and representativeness directly determine the empirical limits.

### Sources and provenance

Current implementation: [cpp/src/core/pls_monitoring.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/pls_monitoring.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_metrics_pls_monitoring_run`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/metrics.h#L926). Use the linked public header for the exact signature, configuration, and result handles.

**Python:** no current AST-verified public `n4m` re-export was found for this method. The linked C ABI above is the documented surface in this checkout.

**R (source-verified):** [`pls_monitoring(model, X_reference, X_monitor, alpha = 0.95)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/diagnostics.R).

The source signature has additional required inputs, so no example call is fabricated.

**MATLAB / Octave (source-verified):** [`pls_monitoring(X_reference, Y_reference, X_monitor, ... n_components, alpha)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/pls_monitoring.m).

The source signature has additional required inputs, so no example call is fabricated.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **`ref.r_mdatools`** (R · r) — `mdatools` 0.15.0 · strict (rmse_rel ≤ 1e-08) — R `mdatools::pls` uses its PLS score eigenvalues for T². The qualification compares this stock definition and a centered-variance, empirical-quantile profile.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)