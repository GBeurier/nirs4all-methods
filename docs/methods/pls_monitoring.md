# `pls_monitoring` — PLS monitoring (Hotelling T² and Q with empirical limits)

_Group_: **Diagnostic** · _Registry tolerance_: `1e-08`

## Description

PLS process monitoring (T²/Q thresholds + alarms) (§19)

> **Registry note** — R `mdatools::pls` 0.15.0 is compared on centred data (statistics, empirical limits and alarms). Its stock moment-based limits and its uncentred T² are other definitions.

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `n_components` | `int` | `4` | registry benchmark cell value |
| `alpha` | `float` | `0.05` | registry benchmark cell value |

## Explanations

### Bibliographic source

Kourti, T. & MacGregor, J. F. (1996). Multivariate SPC methods for process and product
monitoring. Journal of Quality Technology 28(4), 409-428.
[DOI](https://doi.org/10.1080/00224065.1996.11979699).

Kucheryavskiy, S. (2020). mdatools - R package for chemometrics. Chemometrics and Intelligent
Laboratory Systems 198, 103937. [DOI](https://doi.org/10.1016/j.chemolab.2020.103937).

### Mathematical principle

Estimate a PLS score-space and residual-space reference on calibration spectra from the process operating normally. Evaluate each new spectrum against the fitted model and flag it when its statistic exceeds the corresponding limit.

In model space, for predictor row $x$, score row $t$ and loadings $P$, compute reconstruction error $Q=\|x-tP^\top\|_2^2$. Compute $T^2=\sum_a t_a^2/s_a^2$. For $m$ reference rows the default scale is $s_a^2=\sum_i(t_{ia}-\bar t_a)^2/(m-1)$. `uncentered_second_moment` instead uses $s_a^2=\sum_i t_{ia}^2/(m-1)$. The default thresholds are the empirical type-7 $1-\alpha$ quantiles of the calibration statistics. Distribution-based options use moments, robust distance summaries, or the residual eigenvalues, according to the selected convention.

### Appropriate uses

Monitor a spectral process against a PLS model fitted to its reference operating conditions.

Process or instrument monitoring with paired score-leverage and X-residual alarms from a PLS model of reference (phase-one) data.

The default limits are empirical reference quantiles, whose resolution depends on the reference set size, and the reference statistics are in-sample for the PLS model fitted on the same rows. The PLS model needs the reference responses; at least two reference rows are required, a zero reference score scale is an error, and `alpha` must lie in $(0,1)$. The default flags standardize X and Y; the centring and scaling flags change $T^2$ and $Q$ and must follow the intended convention.

### Limits and validation

All four empirical-primary comparisons passed on separate monitored spectra using one to
three components and tail probabilities of 0.01, 0.05 and 0.10 (maximum absolute difference
about 5e-13). The four stock-limit comparisons are equivalent on the tested centred, unscaled
two-component case at `alpha=0.05`. Maximum absolute and relative errors were 2.49e-14 and
1.04e-14, with exactly matching alarms. The uncentred score-distance comparison passed to
1.07e-14 absolute. See the <a href="../divergence-register.html#diagnostics.pls_monitoring">PLS monitoring divergences</a>.

### Implementation

The generic procedure takes calibration spectra and responses plus X_target for monitored
spectra. The monitoring fit retains the score convention and thresholds when assigning
separate and combined alarms. [Native
implementation](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/pls_monitoring.cpp).

The generic n4m procedure fits by NIPALS. The primary uses the centred SIMPLS geometry
of R mdatools 0.15.0 `pls` and `predict.pls` and applies `stats::quantile(type=7)` to its
calibration distances. Use `limit_type=empirical` and match components, centring and
scaling for the tested single-response composition.

The four stock-limit comparisons use the default `score_scale=centered_variance` on
the centred, unscaled single-response fit. Match the component count and tail probability.
Select the same extremes-limit convention with `limit_type=ddmoments`, `ddrobust`,
`chisq` or `jm`. For the separate uncentred, unscaled score-distance comparison use
`center_x=false`, `center_y=false`, `scale_x=false`, `scale_y=false` and
`score_scale=uncentered_second_moment`.

### Sources and provenance

Current implementation: [cpp/src/core/pls_monitoring.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/pls_monitoring.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_metrics_pls_monitoring_run`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/metrics.h#L931). Use the linked public header for the exact signature, configuration, and result handles.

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