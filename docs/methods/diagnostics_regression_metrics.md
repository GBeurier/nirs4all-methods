# `regression_metrics` — n4m.metrics.scoring.regression_metrics

_Namespace_: **`n4m.metrics.scoring`** · _Fully-qualified_: `n4m.metrics.scoring.regression_metrics` · _Catalog id_: `diagnostics.regression_metrics`

## API surface

**C ABI (ABI 2):** [`n4m_metrics_regression_metrics_bias`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/metrics.h#L874) · [`n4m_metrics_regression_metrics_mae`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/metrics.h#L871) · [`n4m_metrics_regression_metrics_nrmse`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/metrics.h#L889) · [`n4m_metrics_regression_metrics_r2`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/metrics.h#L886) · [`n4m_metrics_regression_metrics_rmse`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/metrics.h#L868) · [`n4m_metrics_regression_metrics_rpd`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/metrics.h#L880) · [`n4m_metrics_regression_metrics_rpiq`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/metrics.h#L883) · [`n4m_metrics_regression_metrics_sep`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/metrics.h#L877). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):** `from n4m.metrics.scoring import nirs_metrics`

**Signature:** [`nirs_metrics(y_true, y_pred)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/native.py#L10791)

**R** · [Usage example](https://methods.nirs4all.org/methods/diagnostics_regression_metrics.html#panel-r) · [Binding source](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1081)

**MATLAB / Octave** · [Usage example](https://methods.nirs4all.org/methods/diagnostics_regression_metrics.html#panel-matlab) · [Binding source](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m)

### Parameters

| Name | Type | Default |
|---|---|---|
| `y_true` | `—` | `required` |
| `y_pred` | `—` | `required` |

## Explanations

### Bibliographic source

Phil C. Williams and Douglas C. Sobering (1993), *Comparison of Commercial Near Infrared Transmittance and Reflectance Instruments for Analysis of Whole Grains and Seeds*, Journal of Near Infrared Spectroscopy 1(1), 25–32. https://doi.org/10.1255/jnirs.3. RPIQ is described by Bellon-Maurel et al. (2010), https://doi.org/10.1016/j.trac.2010.05.006.

### Mathematical principle

RMSE, MAE and bias average over all residuals. SEP is the sample standard deviation of residuals about their mean, and RPD divides the sample target SD by SEP. Both sample SDs use n − 1. RPIQ is the target IQR divided by RMSE, using linear quartiles. R² is 1 − SSE/SST, with 1 for a perfectly predicted constant target and 0 otherwise.

### Appropriate uses

Reporting predictive error, systematic bias, and normalized performance in calibration and validation. Cross-validation scores use the same definitions.

### Limits and validation

Exact predictions give positive infinite RPD and RPIQ. A constant nonzero bias also gives infinite RPD for n ≥ 2 because SEP removes bias. Sample SEP is undefined for one observation. NRMSE divides by the signed target mean.

### Implementation

Use `conventions='extended'` for `sd`, `sd_population`, `sep_population`, `rpd_population`, `rpd_rmse` (yardstick 1.5.0, chillR 0.77, valmetrics 1.0.0 and modelskill 0.1.1), `rpd_rmse_population` (rchemo 0.1.4), `rpd_sep_population` (mdatools 0.15.0), `rpiq_rmse` (yardstick and chillR), and `r2_correlation` (caret 6.0-94 and yardstick). The compatibility quotients retain IEEE zero-division semantics except the historical `rpd_population` output, which maps a zero SEP to positive infinity. Published package comparisons use finite, unweighted pairs and pass atol 1e-12 + rtol 1e-10. `conventions='descriptive'` returns the extended outputs and adds `mse`, `max_error`, `median_ae`, `mape`, `explained_variance`, `consistency`, `nmse`, `nmae`, `nrmse_range`, `pearson_r` and `spearman_r`. A correlation is NaN when either series is constant, which includes a single observation.

### Sources and provenance

https://doi.org/10.1255/jnirs.3; https://doi.org/10.1016/j.trac.2010.05.006; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/utilities/nirs_metrics.c

## Qualification

Primary reference: modelskill::model_metrics 0.1.1.
Use model_metrics(extended=TRUE) on finite unweighted pairs with a nonconstant positive-mean target. Select native conventions=extended and read rpd_rmse and rpiq_rmse. Convert the published bias to prediction minus observation and relative RMSE from percent to a fraction. The bundle qualifies the RMSE-denominator extended convention. The default SEP-denominator RPD is outside its scope.

[Package source or manual](https://github.com/cran/modelskill/blob/0.1.1/R/model_metrics.R)

- Secondary: yardstick::rpd_vec 1.5.0 (`equivalent-on-domain`). Finite, unweighted pairs with a defined denominator. Measured on one five-observation fixture with finite, nonconstant observations and defined denominators.

- Secondary: chillR::RPD 0.77 (`equivalent-on-domain`). Finite, unweighted pairs with a defined denominator. Measured on one five-observation fixture with finite, nonconstant observations and defined denominators.

- Secondary: rchemo::rpd 0.1-4 (`equivalent-on-domain`). Finite, unweighted pairs with a defined denominator. Measured on one five-observation fixture with finite, nonconstant observations and defined denominators.

- Secondary: mdatools::regres 0.15.0 (`equivalent-on-domain`). Finite, unweighted pairs with a defined denominator. Measured on one five-observation fixture with finite, nonconstant observations and defined denominators.

- Secondary: caret::postResample 6.0-94 (`equivalent-on-domain`). Finite, unweighted pairs with a defined denominator. Measured on one five-observation fixture with finite, nonconstant observations and defined denominators. The R² comparison uses squared correlation.

- Secondary: valmetrics::rpd 1.0.0 (`equivalent-on-domain`). Finite, unweighted pairs with a defined denominator. Measured on one five-observation fixture with finite, nonconstant observations and defined denominators.

- Secondary: modelskill::rpd 0.1.1 (`equivalent-on-domain`). Finite, unweighted pairs with a defined denominator. Measured on one five-observation fixture with finite, nonconstant observations and defined denominators.

- Secondary: sklearn.metrics (regression) 1.9.1 (`equivalent-on-domain`). Finite, unweighted pairs with a nonconstant target. Positive and negative targets with ties. Read mse, max_error, median_ae, mape and explained_variance.

- Secondary: scipy.stats.pearsonr and spearmanr 1.17.1 (`equivalent-on-domain`). Finite, unweighted pairs with a nonconstant target. Positive and negative targets with ties. Read pearson_r and spearman_r.

- Secondary: rminer::mmetric 1.5.0 (`equivalent-on-domain`). Finite, unweighted pairs with a nonconstant target. Positive and negative targets with ties. Read nmse (RSE / 100), consistency (1 - RRSE / 100) and nmae (NMAE / 100), and also mse, max_error, median_ae, mape, explained_variance and pearson_r.

- Secondary: yardstick::rmse_relative_vec 1.5.0 (`equivalent-on-domain`). Finite, unweighted pairs with a nonconstant target. Positive and negative targets with ties. Read nrmse_range, and also mse and mape.

RMSE, MAE, bias, sample SEP, RPD using RMSE, RPIQ, residual R², and relative RMSE, including infinite RPD/RPIQ on perfect nonconstant fits.

3 CLI fixtures passed (maximum absolute difference 8.882e-16, maximum relative difference 2.25e-16 for nonzero reference terms). Elementwise budget 1e-12 + 1e-10 × |reference|.
`benchmarks/cross_binding/tests/test_published_diagnostics.py:test_published_diagnostic`

## Catalog note

Sample target SD and bias-corrected sample SEP use n - 1. RPD divides SD by SEP and is infinite at zero SEP for n >= 2 or on exact prediction. RMSE is uncorrected. Squared moments use binary-exponent scaling at extreme magnitudes, with exact constant-target detection. The extended output names select explicit published conventions for alternate denominators or divisors. The descriptive outputs contain the extended ones and add mse, max_error, median_ae, mape, explained_variance, consistency, nmse, nmae, nrmse_range, pearson_r and spearman_r. Undefined correlations are NaN. For a constant target, consistency is zero and nmse, nmae and nrmse_range are positive infinity even on a perfect fit, where r2 and explained_variance equal one. Use nrmse_range, sep_population and rpd_population for the Python SDK conventions named nrmse, sep and rpd.


_See also_: [methods index](index.md).