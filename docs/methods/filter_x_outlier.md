# `filter_x_outlier` — Multistrategy X-space outlier filter

_Group_: **Sample / feature filters** · _C ABI_: `n4m_outlier_detection_x_outlier_*`

## Description

Multivariate outlier filter on the design matrix ``X``.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `method` | `enum` | `"mahalanobis"` | Select the global or local measure of spectral outlyingness. Values are `mahalanobis`, `robust_mahalanobis`, `pca_residual`, `pca_leverage`, `isolation_forest`, `lof`. |
| `threshold` | `double` | `NaN` | Detector-specific cutoff on the selected outlier statistic. |
| `n_components` | `int` | `0` | Retained rank for PCA residual or leverage detection. Mahalanobis modes reduce wide inputs to calibration PCA scores when their dimension exceeds the effective cap, which also depends on the row count. Minimum `0`. |
| `contamination` | `double` | `0.1` | Expected outlying fraction used to establish a score cutoff where supported. |
| `seed` | `int` (optional) | `0` | Seed that makes random draws reproducible. Minimum `0`. |
| `n_estimators` | `int` | `100` | Number of trees in the isolation forest. Minimum `1`. |
| `max_samples` | `int` | `256` | Number of training spectra sampled for each isolation tree. Minimum `1`. |
| `mcd_schedule` | `enum` | `"paper"` | Use the paper schedule, the partitioned MinCovDet schedule above 500 rows, or refine every supplied initial support. Read only with method="robust_mahalanobis". Values are `paper`, `partition_500`, `refine_all`. |
| `mcd_start` | `enum` | `"elemental"` | Construct the initial support from an elemental set or a random h-subset. Read only with method="robust_mahalanobis". Values are `elemental`, `random_subset`. |
| `mcd_h_rounding` | `enum` | `"floor"` | Round support down using alpha or up at alpha 0.5. Read only with method="robust_mahalanobis". Values are `floor`, `ceiling`. |
| `mcd_raw_ddof` | `int` | `0` | Subtract from the raw support size for the covariance divisor. Read only with method="robust_mahalanobis". Minimum `0`. Maximum `1`. |
| `mcd_exact_fit_support` | `enum` | `"subspace"` | Include every point on a singular fitted subspace or keep the fitted subset. Read only with method="robust_mahalanobis". Values are `subspace`, `subset`. |
| `mcd_correct_trivial_fits` | `bool` | `false` | Apply correction and reweighting to univariate and full-support fits. Read only with method="robust_mahalanobis". |
| `mcd_raw_consistency` | `enum` | `"median"` | Use the median squared distance or the normal support-fraction correction. Read only with method="robust_mahalanobis". Values are `median`, `normal`. |
| `mcd_cutoff` | `enum` | `"inclusive"` | Include or exclude equality at the automatic reweighting and mask cutoffs. Read only with method="robust_mahalanobis". Values are `inclusive`, `strict`. |
| `mcd_reweight_ddof` | `int` | `1` | Subtract from the reweighted support size for the refit covariance divisor. Read only with method="robust_mahalanobis". Minimum `0`. Maximum `1`. |
| `mcd_reweight_consistency` | `enum` | `"none"` | Skip normal correction, always apply it, or apply only after trimming with no constant column. Read only with method="robust_mahalanobis". Values are `none`, `normal`, `normal_if_trimmed`. |
| `mcd_input` | `enum` | `"permutations"` | Type of supplied MCD initialization data (permutations, initial supports, raw support, or initial estimates). Read only with method="robust_mahalanobis". Values are `permutations`, `initial_supports`, `raw_support`, `initial_estimates`. |
| `mcd_h` | `int` | `0` | Raw support size, greater than the dimension. Below the paper default, breakdown protection decreases. Read only with method="robust_mahalanobis". Minimum `0`. |
| `mcd_support_fraction` | `double` | `NaN` | Fraction of rows in the raw robust covariance support when no exact count is specified. Read only with method="robust_mahalanobis". Minimum `0`. Maximum `1`. |
| `mcd_alpha` | `double` | `0.5` | Set the floor support and finite-sample corrections. Ceiling rounding requires 0.5. Read only with method="robust_mahalanobis". Minimum `0.5`. Maximum `1`. |
| `mcd_nsamp` | `int` | `500` | Number of random starting subsets considered by the robust covariance search. Read only with method="robust_mahalanobis". Minimum `1`. |
| `mcd_max_c_steps` | `int` | `0` | Maximum concentration steps in final refinement. Zero means to convergence. Read only with method="robust_mahalanobis". Minimum `0`. |
| `mcd_nmini` | `int` | `300` | Number of rows used to define a screening subset for large populations. Read only with method="robust_mahalanobis". Minimum `2`. |
| `mcd_kmini` | `int` | `5` | Maximum number of initial screening subsets in a large-population search. Read only with method="robust_mahalanobis". Minimum `1`. |
| `mcd_assume_centered` | `bool` | `false` | Use a fixed zero centre in the final raw and reweighted fits. Read only with method="robust_mahalanobis". |
| `mcd_finite_sample_correction` | `bool` | `false` | Adjust the robust covariance scale for the calibration sample size. Read only with method="robust_mahalanobis". |
| `lof_neighbourhood` | `enum` | `"k_distance"` | Include all observations at the k-distance or exactly k nearest neighbours. Values are `k_distance`, `exactly_k`. |
| `lof_n_neighbors` | `int` | `20` | Number of neighbours before including ties, capped at the training size minus one. Minimum `1`. Maximum `2147483647`. |
| `lof_density_offset` | `double` | `0.0` | Nonnegative offset added to the mean reachability distance before inversion. Minimum `0.0`. |
| `diagnostics` | `bool` | `false` | Include per-row scores in cutoff units and the fitted threshold. Robust fits also report support and ordinary distances. |
| `preset` | `enum` | `"none"` | For LOF, sklearn_1_9 selects exactly k neighbours and an offset of 1e-10. For robust Mahalanobis replay, sklearn_1_9 sets population refit scatter and robustbase_0_99 uses a sample divisor with finite-sample correction. Values are `none`, `sklearn_1_9`, `robustbase_0_99`, `robustbase_0_99_det`. |

A parameter that a call leaves unset (`None` in Python, `NULL` in R) takes the default of this table.

### Presets

`preset="<id>"` applies the values below. Fixed values are the package's conventions; an explicit other value is refused. Defaults are package argument defaults that an explicit value overrides. An explicit value equal to the catalog default counts as unset under a preset; use `preset="none"` to run with explicit options only.

| Preset | Reference | Fixed | Defaults |
|---|---|---|---|
| `sklearn_1_9` | scikit-learn 1.9 MinCovDet / EllipticEnvelope / LocalOutlierFactor | `mcd_schedule=partition_500`, `mcd_start=random_subset`, `mcd_h_rounding=ceiling`, `mcd_exact_fit_support=subset`, `mcd_correct_trivial_fits=true`, `mcd_raw_consistency=normal`, `mcd_cutoff=strict`, `mcd_reweight_ddof=0`, `mcd_reweight_consistency=normal`, `mcd_nsamp=30`, `mcd_max_c_steps=30`, `lof_neighbourhood=exactly_k`, `lof_density_offset=1e-10` | — |
| `robustbase_0_99` | robustbase 0.99 covMcd | `mcd_raw_ddof=1`, `mcd_exact_fit_support=subset`, `mcd_correct_trivial_fits=true`, `mcd_raw_consistency=normal`, `mcd_cutoff=strict`, `mcd_reweight_consistency=normal_if_trimmed` | `mcd_finite_sample_correction=true`, `mcd_max_c_steps=200` |
| `robustbase_0_99_det` | robustbase 0.99 covMcd with recorded DetMCD initHsets | `mcd_schedule=refine_all`, `mcd_input=initial_supports`, `mcd_raw_ddof=1`, `mcd_exact_fit_support=subset`, `mcd_correct_trivial_fits=true`, `mcd_raw_consistency=normal`, `mcd_cutoff=strict`, `mcd_reweight_consistency=normal_if_trimmed` | `mcd_finite_sample_correction=true`, `mcd_max_c_steps=200` |

## API and bindings

**C ABI:** [`n4m_outlier_detection_x_outlier_apply`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/outlier_detection.h#L216) · [`n4m_outlier_detection_x_outlier_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/outlier_detection.h#L198) · [`n4m_outlier_detection_x_outlier_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/outlier_detection.h#L208) · [`n4m_outlier_detection_x_outlier_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/outlier_detection.h#L209) · [`n4m_outlier_detection_x_outlier_is_fitted`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/outlier_detection.h#L211) · [`n4m_outlier_detection_x_outlier_load`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/outlier_detection.h#L234) · [`n4m_outlier_detection_x_outlier_save`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/outlier_detection.h#L231) · [`n4m_outlier_detection_x_outlier_scores`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/outlier_detection.h#L224). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`XOutlierFilter(*, method='mahalanobis', threshold=None, n_components=0, contamination=0.1, seed=None, n_estimators=100, max_samples=256, mcd_schedule='paper', mcd_start='elemental', mcd_h_rounding='floor', mcd_raw_ddof=0, mcd_exact_fit_support='subspace', mcd_correct_trivial_fits=False, mcd_raw_consistency='median', mcd_cutoff='inclusive', mcd_reweight_ddof=1, mcd_reweight_consistency='none', mcd_input='permutations', mcd_h=0, mcd_support_fraction=None, mcd_alpha=0.5, mcd_nsamp=500, mcd_max_c_steps=0, mcd_nmini=300, mcd_kmini=5, mcd_assume_centered=False, mcd_finite_sample_correction=False, lof_neighbourhood='k_distance', lof_n_neighbors=20, lof_density_offset=0, diagnostics=False, preset='none')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L3779).

```python
from n4m.roles import XOutlierFilter

model = XOutlierFilter()
model.fit(X_train)
keep = model.get_mask(X_train)
```

Use one sample per row. A true value keeps that training row.

**R (source-verified):** [`n4m_x_outlier(method = "mahalanobis", threshold = NULL, n_components = 0L, contamination = 0.1, seed = NULL, n_estimators = 100L, max_samples = 256L, mcd_schedule = "paper", mcd_start = "elemental", mcd_h_rounding = "floor", mcd_raw_ddof = 0L, mcd_exact_fit_support = "subspace", mcd_correct_trivial_fits = FALSE, mcd_raw_consistency = "median", mcd_cutoff = "inclusive", mcd_reweight_ddof = 1L, mcd_reweight_consistency = "none", mcd_input = "permutations", mcd_h = 0L, mcd_support_fraction = NULL, mcd_alpha = 0.5, mcd_nsamp = 500L, mcd_max_c_steps = 0L, mcd_nmini = 300L, mcd_kmini = 5L, mcd_assume_centered = FALSE, mcd_finite_sample_correction = FALSE, lof_neighbourhood = "k_distance", lof_n_neighbors = 20L, lof_density_offset = 0.0, diagnostics = FALSE, preset = "none")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1201).

```r
library(n4m)
spec <- n4m_x_outlier()
fit <- n4m_estimator_fit(spec, X_train)
keep <- n4m_sample_mask(fit, X_train)
```

Use training spectra only.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'filters.x_outlier');
model = n4m.RolePipeline({step});
model.fit(X_train, []);
keep = model.fitKeepMask();
model.close();
```

Use training spectra only.

**JavaScript / WASM (source-verified):** [`XOutlierFilter.fit(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L4090).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.XOutlierFilter();
let keep;
try {
  model.fit(X_train);
  keep = model.getMask(X_train);
} finally {
  model.dispose();
}
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row. A true value keeps that training row.

**Rust (source-verified):** [`n4m::roles::Estimator::new`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{Estimator, FitInputs};

let ctx = Context::new()?;
let id = "filters.x_outlier";
let inputs = FitInputs::new(x);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let keep = model.apply_mask(&ctx, x, None)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row.

## Explanations

### Bibliographic source

Liu, Ting & Zhou (2008), *Isolation Forest*, IEEE ICDM, 413–422 ([DOI](https://doi.org/10.1109/ICDM.2008.17)); Breunig, Kriegel, Ng & Sander (2000), *LOF: Identifying Density-Based Local Outliers*, ACM SIGMOD, 93–104 ([DOI](https://doi.org/10.1145/342009.335388)); Rousseeuw & Van Driessen (1999), *A Fast Algorithm for the Minimum Covariance Determinant Estimator*, Technometrics 41(3), 212–223 ([DOI](https://doi.org/10.1080/00401706.1999.10485670)). Croux & Haesbroeck (1999), *Influence Function and Efficiency of the Minimum Covariance Determinant Scatter Matrix Estimator*, Journal of Multivariate Analysis 71(2), 161–190 ([DOI](https://doi.org/10.1006/jmva.1999.1839)); Pison, Van Aelst & Willems (2002), *Small Sample Corrections for LTS and MCD*, Metrika 55(1–2), 111–123 ([DOI](https://doi.org/10.1007/s001840200191)).

### Mathematical principle

Robust Mahalanobis follows the 1999 paper by default. Its support rounds down. FAST-MCD constructs an initial support from an elemental start, takes two C-steps and refines up to ten distinct finalists. For more than 600 rows it screens disjoint random blocks, then expands candidates to the merged and full datasets. The raw covariance divides by h and uses the median squared-distance consistency factor. Reweighting includes the chi-square 97.5% boundary and divides the refit scatter by m−1. Full support returns population scatter and the univariate search minimizes variance over sorted windows. Both cases return before reweighting. Exact fits use all observations on the fitted subspace and score zero on it and infinity off it.

Isolation Forest uses the paper score: two to the negative normalized mean path length. By default LOF includes all neighbours tied at the k-distance, with k capped at the smaller of 20 and the training size minus one. The `sklearn_1_9` preset takes exactly k. It excludes each fitted row by index when scoring the complete fitted matrix in row order.

### Appropriate uses

Empirical and robust Mahalanobis use the exact chi-square cutoff in the effective PCA dimension. PCA residual and leverage default to their training 95th percentiles. Isolation Forest and LOF keep scores strictly below the contamination order statistic or user cutoff.

### Limits and validation

On clean Gaussian data with four variables, the default robust Mahalanobis rule rejected about 36%, 22% and 6.5% of rows in simulations with 30, 50 and 120 samples. The nominal rate is 2.5%. With `preset="robustbase_0_99"` the observed rates were 19%, 11% and 6.5%. R robustbase 0.99.7 gave about 20%, 12% and 4.5% in the same comparison. For four variables, prefer at least about 100 samples and check the flagged spectra.

Even on clean data, the default PCA rules flag about 5% of calibration rows. Isolation Forest and LOF flag about 10%. Ties can change these fractions. Both reject every row when all scores equal the cutoff. Set `threshold` explicitly or adjust `contamination` for Isolation Forest and LOF.

### Implementation

All six methods can be saved. After loading, use the `scores` query with the original or new spectra to obtain the scores and fitted threshold. Use the filter mask for the keep decisions. Only `lof` stores the complete training rows because it needs their neighbourhoods. Export requires explicit permission (`allow_training_rows=True` in Python or `N4M_EXPORT_ALLOW_TRAINING_ROWS` in C). Treat the saved LOF state as training data.

Use `n4m.roles.XOutlierFilter` in Python or `n4m_x_outlier` in R to set `preset` or the individual MCD options. Recorded `draws` may hold row permutations, initial supports, initial estimates or the final raw support, selected by `mcd_input`. In raw-support replay the single record gives distinct zero-based row indices. Fit diagnostics expose the supports, raw and final scatters, factors and training distances. The reference parity tests are in `benchmarks/cross_binding/tests/test_mcd_profiles.py`.

The ABI-2 implementation is the `n4m_outlier_detection_x_outlier_*` lifecycle in libn4m.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/filters/x_outlier.h; https://doi.org/10.1109/ICDM.2008.17; https://doi.org/10.1145/342009.335388; https://doi.org/10.1080/00401706.1999.10485670


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)