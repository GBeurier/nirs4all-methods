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

Kourti, T. & MacGregor, J. F. (1996). *Multivariate SPC methods for process and product monitoring*. Journal of Quality Technology 28(4), 409--428. DOI [10.1080/00224065.1996.11979699](https://doi.org/10.1080/00224065.1996.11979699). The paper covers $T^2$ control charts and monitoring based on principal component analysis and partial least squares. The control limits implemented here are empirical quantiles of the reference statistics, not limits derived from a distributional approximation.

Reference package: Kucheryavskiy, S. (2020). *mdatools -- R package for chemometrics*. Chemometrics and Intelligent Laboratory Systems 198, 103937. DOI [10.1016/j.chemolab.2020.103937](https://doi.org/10.1016/j.chemolab.2020.103937). The article records were checked against Crossref; the package citation is the output of R `citation("mdatools")` (version 0.15.0).

### Mathematical principle

A PLS model with $k$ components is fitted on the reference rows (phase one), with the centring and scaling flags of the procedure. For a row in the model's X space the scores are $\mathbf t=\mathbf R^\top\mathbf x$ and the two statistics are $T^2=\sum_a t_a^2/s_a^2$, where $s_a^2$ is the sample variance (divisor $m-1$) of the reference scores of component $a$, and $Q=\lVert\mathbf x-\mathbf P\mathbf t\rVert^2$, the squared residual of $\mathbf x$ after reconstruction by the loadings. Each control limit is the empirical $(1-\alpha)$ quantile of the statistic over the $m$ reference rows, with linear interpolation between order statistics at position $(1-\alpha)(m-1)$ (the type-7 rule of R `quantile`). A monitored row raises a $T^2$ alarm, a $Q$ alarm, or a combined alarm when the statistic is strictly greater than its limit. The reference statistics are in-sample for the PLS model.

### Appropriate uses

Process or instrument monitoring with paired score-leverage and X-residual alarms from a PLS model of reference (phase-one) data.

### Limits and validation

Control limits are empirical reference quantiles, so a small reference set limits their resolution, and the reference statistics are in-sample for the PLS model fitted on the same rows. The PLS model needs the reference responses; at least two reference rows are required, a zero score variance is an error, and `alpha` must lie in $(0,1)$. The default flags standardize X and Y; the centring and scaling flags change $T^2$ and $Q$ and must follow the intended convention.

Reference implementations and parity. Primary reference: an independent Python computation of the rank-one PLS geometry ($T^2$, $Q$ and the phase-one empirical quantile limits), composed from primitives. The anchored campaign compared it with the SDK results in 20 scopes, all within the budget $|a-b|\le10^{-12}+10^{-10}|b|$, with a largest difference of 1.4e-14. Secondary reference: R `mdatools::pls` 0.15.0 (Kucheryavskiy 2020), status equivalent on a domain. The adapter calls `pls(ncomp, center, scale, method = 'simpls', cv = NULL)` with the native flags set equal to the package's (`center_x` = `center_y` = `center`, `scale_x` = `scale_y` = `scale`), takes $T^2$ and $Q$ of the calibration rows from the model and those of the monitored rows from `predict`, and applies the type-7 empirical $(1-\alpha)$ quantile of `stats::quantile` to the package's reference statistics. On centred data (40 reference rows, 12 columns, 15 monitored rows; 2 components unscaled and 3 components standardized, plus an uncentred cell compared on $Q$ only) the monitored and reference statistics, the empirical limits and the alarms agree to 2.5e-14 absolute. Outside this domain: the stock mdatools limits are moment based (`lim.type = 'ddmoments'`) and differ from the empirical quantiles by up to 3.8 at $\alpha=0.05$; on uncentred data stock $T^2$ divides squared scores by its PLS score eigenvalue instead of the centred sample variance and differs by up to 35; with the native default (standardize X and Y) against a centring-only mdatools fit, $Q$ alone is off by up to 15.6, so the flags must be set equal. No open decision. Re-run: `python -m benchmarks.cross_binding.model_references.run --library build/dev-release/cpp/src/libn4m.so --out <dir> --only diagnostics.pls_monitoring`. [Scientific qualification protocol](https://github.com/GBeurier/nirs4all-methods/blob/main/parity/SCIENTIFIC_QUALIFICATION.md#portable-c-executed-in-an-nirs4all-pipeline)

### Implementation

`n4m_metrics_pls_monitoring_run` (procedure; inputs `y` and `target_domain` required). Parameters: `n_components` (default 2), `center_x`, `scale_x`, `center_y` and `scale_y` (default on) and `alpha` (default 0.05, in $(0,1)$). The procedure fits a PLS model with stored training scores on the training rows (phase one), derives both limits from those rows, and evaluates the target-domain rows (phase two). The result holds `t2` and `q` of the monitored rows, `t2_reference` and `q_reference` of the training rows, `t2_threshold`, `q_threshold` and `alpha`, and the integer alarm vectors `t2_alarms`, `q_alarms` and `any_alarms`. No parametric F approximation for $T^2$ and no Jackson--Mudholkar approximation for $Q$ is evaluated; the reference-set size and representativeness determine the empirical limits.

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