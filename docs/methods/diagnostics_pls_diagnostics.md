# `pls_diagnostics` — n4m.metrics.diagnostics.pls_diagnostics

_Namespace_: **`n4m.metrics.diagnostics`** · _Fully-qualified_: `n4m.metrics.diagnostics.pls_diagnostics` · _Catalog id_: `diagnostics.pls_diagnostics`

## API surface

**C ABI (ABI 2):** [`n4m_metrics_pls_diagnostics_compute`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/metrics.h#L923). Use the linked public header for the exact signature, configuration, and result handles.

**R (source-verified):** [`pls_diagnostics(model, X)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/diagnostics.R).

The source signature has additional required inputs, so no example call is fabricated.

**MATLAB / Octave (source-verified):** [`pls_diagnostics(X, Y, n_components, X_reference)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/pls_diagnostics.m).

The source signature has additional required inputs, so no example call is fabricated.

## Explanations

### Bibliographic source

Hotelling (1931), *The Generalization of Student's Ratio*, The Annals of Mathematical Statistics 2(3), 360–378, https://doi.org/10.1214/aoms/1177732979 (the $T^2$ statistic); Jackson & Mudholkar (1979), *Control Procedures for Residuals Associated With Principal Component Analysis*, Technometrics 21(3), 341–349, https://doi.org/10.1080/00401706.1979.10489779 (the squared-residual statistic $Q$; its control limit is not computed here); Wold, Sjöström & Eriksson (2001), *PLS-regression: a basic tool of chemometrics*, Chemometrics and Intelligent Laboratory Systems 58(2), 109–130, https://doi.org/10.1016/S0169-7439(01)00155-1 (the PLS model whose scores and loadings are used). No publisher record was found to verify the DModX normalization against a named paper, so none is cited for it.

Reference implementation: R `mdatools::pls` 0.15.0, Kucheryavskiy (2020), *mdatools – R package for chemometrics*, Chemometrics and Intelligent Laboratory Systems 198, 103937, https://doi.org/10.1016/j.chemolab.2020.103937.

### Mathematical principle

The procedure fits a PLS regression on the supplied rows (`n_components`, default solver, stored scores) and evaluates the diagnostics on those rows. A row is brought to the model's $X$ space (the fitted SNV/Savitzky–Golay pipeline when the model owns one, then centering and scaling with the model's mean and scale) and projected with the model rotations $R$, $t=xR$. $T^2_i=\sum_a t_{ia}^2/s_a^2$ runs over the latent directions the model kept, with $s_a^2$ the centered sample variance ($n-1$) of the scores of the reference rows; $Q_i=\|x_i-Pt_i\|^2$ is the squared residual after reconstruction with the loadings $P$; $\mathrm{DModX}_i=\sqrt{Q_i/(p-k)}/\sigma$ with $p$ features and $k$ latent directions, where $\sigma=1$ without reference rows and $\sigma=\sqrt{\sum Q_{ref}/((p-k)(n_{ref}-k-1))}$ with them. When the reference residual norm does not exceed the numerical resolution, DModX is NaN and a degenerate flag is set; $Q$ stays available. One call returns the three vectors plus model dimensions.

### Appropriate uses

Diagnosing extrapolation, leverage, and spectral lack of fit for observations evaluated against one fitted PLS model.

### Limits and validation

Statistics are model-relative and component-count dependent. $T^2$ needs a reference of at least two rows or stored training scores, and a nonzero score variance; DModX needs more features than latent directions and, with a reference, at least $k+2$ reference rows. The generic procedure uses the training rows as their own reference, so their $T^2$ and DModX are in-sample values. This is distinct from the standalone PCA utilities below.

Primary: R `mdatools::pls` and `predict.pls` 0.15.0 with matched centering and scaling. Its Q is squared reconstruction distance. The adapter converts it to the Methods DModX convention using the reference rows. Five centered cells include independent held-out observations and agree to 1.07e-13 absolute. Stock mdatools uncentered T² uses fitted eigenvalues; native T² uses centered score variance. See the discrepancy register and `benchmarks/cross_binding/model_references/diagnostics.py`.

### Implementation

The C ABI entry `n4m_metrics_pls_diagnostics_compute` (since ABI 1.0.0) takes a fitted model, the rows and optional reference rows and returns an `n4m_method_result_t` with `t2`, `q` and `dmodx` (one row of $n$ values), `n_components`, `n_latent_directions`, `n_features` and `dmodx_reference_degenerate`. The generic procedure `diagnostics.pls_diagnostics` (Python `n4m.roles.PLSDiagnostics`; `n_components` 2, `center_x`, `scale_x`, `center_y`, `scale_y` true by default; `y` required) fits the model with `n4m_model_fit` (default solver) and passes the training rows as both rows and reference. The public Python `n4m.metrics.diagnostics` module exposes no wrapper; formulas are in `cpp/src/core/pls_diagnostics.cpp`.

### Sources and provenance

https://doi.org/10.1214/aoms/1177732979; https://doi.org/10.1080/00401706.1979.10489779; https://doi.org/10.1016/S0169-7439(01)00155-1; https://doi.org/10.1016/j.chemolab.2020.103937; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/pls_diagnostics.cpp

## Catalog note

Hotelling T2 sums squared scores divided by their centered calibration sample variance. Q is the squared model-space reconstruction residual. With calibration reference data, DModX is sqrt(Q times (n_cal - k - 1) divided by the summed calibration Q). Primary mdatools::pls and predict.pls 0.15.0 supplies the centered SIMPLS geometry for the calibration and held-out rows; the adapter derives DModX from package Q. Five centered cells passed, max absolute 1.07e-13. Stock uncentered T2 uses the fitted eigenvalues and differs by up to 35.


_See also_: [methods index](index.md).