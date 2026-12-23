# `pls_monitoring` — PLS monitoring (Hotelling T² and Q with empirical limits)

_Group_: **Diagnostic** · _Registry tolerance_: `1e-08`
 · [Qualification](#qualification)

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

The default limits are empirical quantiles of the reference rows, which also fitted the PLS model. New rows have larger statistics than these rows, so they exceed the limits more often than `alpha` says. On simulated normal spectra with 40 channels, three components and `alpha=0.05`, this share of new in-control rows raises an alarm (200 repetitions, standard error below 0.01):

| Reference rows | $T^2$ | $Q$ | $T^2$ or $Q$ |
|---|---|---|---|
| 30 | 0.13 | 0.22 | 0.30 |
| 60 | 0.09 | 0.12 | 0.19 |
| 120 | 0.07 | 0.07 | 0.13 |
| 500 | 0.06 | 0.05 | 0.11 |

`any_alarms` combines two tests at `alpha`. With exact limits it would flag about $2\alpha$ of the in-control rows, 0.10 here. For few reference rows use the parametric limits: on the same data `limit_type=jm` gives 0.05, 0.09 and 0.13 with 30 rows, and 0.05, 0.06 and 0.10 with 60 rows. They assume approximately normal scores and residuals.

The PLS model needs the reference responses; at least two reference rows are required, a zero reference score scale is an error, and `alpha` must lie in $(0,1)$. The default flags standardize X and Y; the centring and scaling flags change $T^2$ and $Q$ and must follow the intended convention.

### Limits and validation

The four stock-limit comparisons had maximum absolute error 2.49e-14 and maximum
relative error 1.04e-14. An analytic rank-one case verifies the default empirical
quantiles and the individual and combined alarm flags.

### Implementation

The generic procedure takes calibration spectra and responses plus X_target for monitored
spectra. The monitoring fit retains the score convention and thresholds when assigning
separate and combined alarms. [Native
implementation](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/pls_monitoring.cpp).

The primary compares directly returned R mdatools 0.15.0 fit and prediction distances
and extremes limits. Use `score_scale=centered_variance` on the centered, unscaled
two-component single-response profile with `alpha=0.05`. Select `ddmoments`, `ddrobust`,
`chisq` or `jm` for the corresponding stock limits.

### Sources and provenance

Current implementation: [cpp/src/core/pls_monitoring.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/pls_monitoring.cpp).

## Qualification

Primary reference: mdatools::pls and predict.pls (stock extremes limits) 0.15.0.
Centered, unscaled single-response fits on the 40-row, 12-channel, two-component design and independent 15-row query. Compare directly returned T2, Q and stock extremes limits at alpha=0.05 for ddmoments, ddrobust, chisq and jm.

[Package source or manual](https://rdrr.io/cran/mdatools/man/setDistanceLimits.pls.html)

T2, Q, reference T2 and Q, and stock extremes limits.

4 stock cases, maximum absolute 2.49e-14 and relative 1.04e-14. Native empirical limits and alarm flags have independent analytic coverage.
`benchmarks/cross_binding/tests/test_mdatools_compatibility.py:test_mdatools_diagnostics_and_monitoring`

Known calibration scores and residuals with independent query excursions.

atol 1e-12 + rtol 1e-10 for distances and limits; exact alarms.
`benchmarks/cross_binding/tests/test_pls_diagnostic_witnesses.py:test_empirical_pls_monitoring_limits_and_alarms`


### API and bindings

**C ABI (ABI 2):** [`n4m_metrics_pls_monitoring_run`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/metrics.h#L924). Use the linked public header for the exact signature, configuration, and result handles.

**R (source-verified):** [`pls_monitoring(model, X_reference, X_monitor, alpha = 0.95)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/diagnostics.R).

**MATLAB / Octave (source-verified):** [`pls_monitoring(X_reference, Y_reference, X_monitor, ... n_components, alpha)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/pls_monitoring.m).

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- Qualification is declared in the method's qualification section.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)