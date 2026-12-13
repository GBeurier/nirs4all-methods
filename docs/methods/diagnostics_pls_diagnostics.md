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

Five centred primary cells with one to three components and calibration or independent
held-out rows passed, to 1.07e-13 absolute. The uncentred $T^2$ option passed to 6.22e-15
absolute and 1.77e-15 relative. Held-out $Q$ and its square root matched to 3.56e-15 absolute
and 1.53e-14 relative. See the <a href="../divergence-register.html#diagnostics.pls_diagnostics">PLS diagnostic divergences</a>.

### Implementation

The generic procedure fits on calibration X and Y and applies the chosen statistics to X or
X_target. The direct fitted-model diagnostic retains its default conventions. [Native
implementation](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/estimator/procedures.cpp).

The generic n4m procedure fits regression PLS by NIPALS. The primary R mdatools 0.15.0
comparison uses SIMPLS via `pls` and `predict.pls`. The demonstrated agreement covers
single-response fits with matched components, centring and scaling. For the uncentred,
unscaled stock $T^2$ comparison, set `center_x=false`, `center_y=false`, `scale_x=false`,
`scale_y=false` and `score_scale=uncentered_second_moment`. Match its squared $Q$ directly. Choose
`residual_scale=orthogonal_distance` to report the square root of that $Q$ in the DModX
field. mdatools provides $Q$, from which the primary adapter derives default
calibration-normalized DModX.

### Sources and provenance

https://doi.org/10.1214/aoms/1177732979; https://doi.org/10.1080/00401706.1979.10489779; https://doi.org/10.1016/S0169-7439(01)00155-1; https://doi.org/10.1016/j.chemolab.2020.103937; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/pls_diagnostics.cpp

## Catalog note

Fit PLS on calibration X and Y and score X_target when supplied. Return Hotelling T2, squared
predictor residual Q and DModX normalized by calibration residuals. The generic native
NIPALS fit was compared to mdatools 0.15.0 SIMPLS on single-response cases. For the
uncentred, unscaled stock T2 comparison, set center_x=false, center_y=false, scale_x=false,
scale_y=false and score_scale=uncentered_second_moment. Select
residual_scale=orthogonal_distance for the square root of Q in the DModX field.


_See also_: [methods index](index.md).