# `pls_diagnostics` — n4m.metrics.diagnostics.pls_diagnostics

_Namespace_: **`n4m.metrics.diagnostics`** · _Fully-qualified_: `n4m.metrics.diagnostics.pls_diagnostics` · _Catalog id_: `diagnostics.pls_diagnostics`

## API surface

**C ABI (ABI 2):** [`n4m_metrics_pls_diagnostics_compute`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/metrics.h#L928). Use the linked public header for the exact signature, configuration, and result handles.

**R (source-verified):** [`pls_diagnostics(model, X)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/diagnostics.R).

The source signature has additional required inputs, so no example call is fabricated.

**MATLAB / Octave (source-verified):** [`pls_diagnostics(X, Y, n_components, X_reference)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/pls_diagnostics.m).

The source signature has additional required inputs, so no example call is fabricated.

## Explanations

### Bibliographic source

Hotelling, H. (1931). The generalization of Student's ratio. The Annals of Mathematical
Statistics 2(3), 360-378. [DOI](https://doi.org/10.1214/aoms/1177732979).

Jackson, J. E., Mudholkar, G. S. (1979). Control Procedures for Residuals Associated With
Principal Component Analysis. Technometrics 21(3), 341-349.
[DOI](https://doi.org/10.1080/00401706.1979.10489779).

Wold, S., Sjöström, M., Eriksson, L. (2001). PLS-regression: a basic tool of chemometrics.
Chemometrics and Intelligent Laboratory Systems 58(2), 109-130.
[DOI](https://doi.org/10.1016/S0169-7439(01)00155-1).

### Mathematical principle

Use a fitted PLS projection to compute score-space leverage and predictor reconstruction error. The scores use their declared calibration scale and the residual distances can be expressed relative to the calibration reconstruction error.

For a model-space row $x$, score row $t$ and reconstruction loading matrix $P$, compute
$Q=\|x-tP^\top\|_2^2$. The score distance is $T^2=\sum_a t_a^2/s_a^2$. With $n_c$ calibration
rows, `centered_variance` uses $s_a^2=\sum_i(t_{ia}-\bar t_a)^2/(n_c-1)$ and
`uncentered_second_moment` uses $s_a^2=\sum_i t_{ia}^2/(n_c-1)$.

For $k$ directions and calibration residual sum $Q_c$, default DModX is
$\sqrt{Q(n_c-k-1)/Q_c}$. With `orthogonal_distance` the DModX field contains $\sqrt Q$.

### Appropriate uses

Detect unusual leverage or lack of spectral fit relative to a calibrated PLS model.

Use these model-relative diagnostics to evaluate calibration spectra or independent
observations at a fixed component count. The generic procedure fits on X and Y and scores X
unless you supply independent spectra as `X_target`. Its default DModX requires more channels
than latent directions and at least two more calibration rows than directions. A degenerate
calibration residual scale makes DModX undefined.

### Limits and validation

Six stock distance comparisons achieved maximum absolute difference 2.84e-14 and
maximum relative difference 1.52e-14. The analytic check also validates DModX against
an orthogonal two-channel calibration design.

### Implementation

The generic procedure fits on calibration X and Y and applies the chosen statistics to X or
X_target. The direct fitted-model diagnostic retains its default conventions. [Native
implementation](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/estimator/procedures.cpp).

The generic n4m procedure fits regression PLS by NIPALS. The stock R mdatools 0.15.0
SIMPLS statistic check extracts Q and T² from `pls` and `predict.pls` on single-response
data. On the uncentered, unscaled case use `score_scale=uncentered_second_moment`.
The calibration-normalized DModX is covered by a rank-one analytic witness.

### Sources and provenance

https://doi.org/10.1214/aoms/1177732979; https://doi.org/10.1080/00401706.1979.10489779; https://doi.org/10.1016/S0169-7439(01)00155-1; https://doi.org/10.1016/j.chemolab.2020.103937; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/pls_diagnostics.cpp

## Qualification

No published implementation verified. Direct mdatools Q and T2 are checked individually. The complete DModX diagnostics contract has an analytic witness.

- Secondary: mdatools::pls and predict.pls (direct Q and T2) 0.15.0 (`equivalent-on-domain`). Direct mdatools Q and T2 on single-response centered/unscaled, centered/scaled and uncentered/unscaled calibration and held-out data. The uncentered profile uses score_scale=uncentered_second_moment.

Orthogonal signal and residual columns and independent query rows.

atol 1e-12 + rtol 1e-10.
`benchmarks/cross_binding/tests/test_pls_diagnostic_witnesses.py:test_pls_dmodx_rank_one`

## Catalog note

Fits PLS on calibration X and Y and scores X_target when supplied. Returns Hotelling T2, squared predictor residual Q and DModX normalized by calibration residuals. Direct mdatools Q and T2 on single-response centered/unscaled, centered/scaled and uncentered/unscaled calibration and held-out data. The uncentered profile uses score_scale=uncentered_second_moment. Six direct distance checks, maximum absolute 2.84e-14 and relative 1.52e-14.


_See also_: [methods index](index.md).