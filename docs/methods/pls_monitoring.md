# `pls_monitoring` — PLS monitoring (Hotelling T² and Q with empirical limits)

_Group_: **Diagnostic** · _Registry tolerance_: `1e-08`
 · [Qualification](#qualification)

## Description

PLS process monitoring (T²/Q thresholds + alarms) (§19)

> **Registry note** — R `mdatools::pls` 0.15.0 is compared on centred data (statistics, empirical limits and alarms). Its stock moment-based limits and its uncentred T² are other definitions.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_components` | `int` | `2` | Number of latent components extracted (k). Minimum `1`. |
| `center_x` | `bool` | `true` | Subtract the column mean of X before fitting. |
| `scale_x` | `bool` | `true` | Standardize X columns to unit variance before fitting. |
| `center_y` | `bool` | `true` | Subtract the column mean of y before fitting. |
| `scale_y` | `bool` | `true` | Standardize y columns to unit variance before fitting. |
| `alpha` | `double` | `0.05` | Upper-tail probability of each of the two limits. With empirical limits it is the share of the reference rows above the limit, not the false alarm rate for new rows. Minimum `0.0`. Maximum `1.0`. |
| `score_scale` | `enum` | `"centered_variance"` | Use sample variance or the uncentred sum of squared reference scores, both with divisor $m-1$. Values are `centered_variance`, `uncentered_second_moment`. |
| `limit_type` | `enum` | `"empirical"` | Use empirical type-7 quantiles, joint distance-distribution limits (`ddmoments` or `ddrobust`), or an F score limit with a chi-square (`chisq`) or Jackson–Mudholkar (`jm`) Q limit. Values are `empirical`, `ddmoments`, `chisq`, `ddrobust`, `jm`. |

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

**Python (source-verified):** [`PLSMonitoring(*, n_components=2, center_x=True, scale_x=True, center_y=True, scale_y=True, alpha=0.05, score_scale='centered_variance', limit_type='empirical')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L3204).

```python
from n4m.roles import PLSMonitoring

result = PLSMonitoring().run(X, y, X_target=X_target)
```

Use one sample per row. Put the corresponding measured responses in y. Use calibration spectra in X and new spectra in X_target.

**R (source-verified):** [`n4m_pls_monitoring(n_components = 2L, center_x = TRUE, scale_x = TRUE, center_y = TRUE, scale_y = TRUE, alpha = 0.05, score_scale = "centered_variance", limit_type = "empirical")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1073).

```r
library(n4m)
spec <- n4m_pls_monitoring()
result <- n4m_run(spec, X, y = y, X_target = X_target)
```

Use one row per sample and one column per feature. Match the response to the sample rows. Put reference spectra in X and new spectra in X_target.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
result = n4m.procedure('diagnostics.pls_monitoring', X, struct(), X_target, y);
```

Use one row per sample and one column per feature. Match the response to the sample rows. Put reference spectra in X and new spectra in X_target.

**JavaScript / WASM (source-verified):** [`PLSMonitoring.run(X, y, { XTarget: X_target })`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L3413).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const result = new n4m.PLSMonitoring().run(X, y, { XTarget: X_target });
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row. Put the corresponding measured responses in y. Use calibration spectra in X and new spectra in X_target.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, run_procedure};

let ctx = Context::new()?;
let id = "diagnostics.pls_monitoring";
let inputs = FitInputs::new(x).y(y).x_target(x_target);
let result = run_procedure(&ctx, id, None, &inputs)?;
let any_alarms = result.int_vector("any_alarms")?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. y holds the corresponding measured responses. Use reference samples in x and samples to monitor in x_target.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- Qualification is declared in the method's qualification section.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)