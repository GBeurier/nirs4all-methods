# `filter_x_outlier` — Multistrategy X-space outlier filter

_Group_: **Sample / feature filters** · _C ABI_: `n4m_outlier_detection_x_outlier_*`

## Description

Multivariate outlier filter on the design matrix ``X``.

<details>
<summary>Full binding docstring</summary>

```text
Multivariate outlier filter on the design matrix ``X``.

``method`` selects one of six scoring strategies; see
:c:type:`n4m_filter_x_outlier_method_t`.
```
</details>

## Parameters

| Name | Type | Default |
|------|------|---------|
| `method` | `str` | `'mahalanobis'` |
| `use_threshold` | `bool` | `False` |
| `threshold` | `float` | `0.0` |
| `n_components` | `int` | `0` |
| `contamination` | `float` | `0.1` |
| `seed` | `int` | `0` |
| `n_estimators` | `int` | `100` |
| `max_samples` | `int` | `256` |

## API and bindings

**C ABI (ABI 2):** [`n4m_outlier_detection_x_outlier_apply`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/outlier_detection.h#L214) · [`n4m_outlier_detection_x_outlier_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/outlier_detection.h#L196) · [`n4m_outlier_detection_x_outlier_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/outlier_detection.h#L206) · [`n4m_outlier_detection_x_outlier_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/outlier_detection.h#L207) · [`n4m_outlier_detection_x_outlier_is_fitted`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/outlier_detection.h#L209). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.outlier_detection import XOutlierFilter
```

Source signature: [`XOutlierFilter(method: str = 'mahalanobis', use_threshold: bool = False, threshold: float = 0.0, n_components: int = 0, contamination: float = 0.1, seed: int = 0, n_estimators: int = 100, max_samples: int = 256)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/filters.py#L131).

**R** · [Usage example](https://methods.nirs4all.org/methods/filter_x_outlier.html#panel-r) · [Binding source](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1129)

**MATLAB / Octave** · [Usage example](https://methods.nirs4all.org/methods/filter_x_outlier.html#panel-matlab) · [Binding source](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m)

## Explanations

### Bibliographic source

Liu, Ting & Zhou (2008), *Isolation Forest*, IEEE ICDM, 413–422 ([DOI](https://doi.org/10.1109/ICDM.2008.17)); Breunig, Kriegel, Ng & Sander (2000), *LOF: Identifying Density-Based Local Outliers*, ACM SIGMOD, 93–104 ([DOI](https://doi.org/10.1145/342009.335388)); Rousseeuw & Van Driessen (1999), *A Fast Algorithm for the Minimum Covariance Determinant Estimator*, Technometrics 41(3), 212–223 ([DOI](https://doi.org/10.1080/00401706.1999.10485670)). Croux & Haesbroeck (1999), *Influence Function and Efficiency of the Minimum Covariance Determinant Scatter Matrix Estimator*, Journal of Multivariate Analysis 71(2), 161–190 ([DOI](https://doi.org/10.1006/jmva.1999.1839)); Pison, Van Aelst & Willems (2002), *Small Sample Corrections for LTS and MCD*, Metrika 55(1–2), 111–123 ([DOI](https://doi.org/10.1007/s001840200191)).

### Mathematical principle

Robust Mahalanobis follows the 1999 paper by default. Its support rounds down. FAST-MCD constructs an initial support from an elemental start, takes two C-steps and refines up to ten distinct finalists. For more than 600 rows it screens disjoint random blocks, then expands candidates to the merged and full datasets. The raw covariance divides by h and uses the median squared-distance consistency factor. Reweighting includes the chi-square 97.5% boundary and divides the refit scatter by m−1. Full support returns population scatter and the univariate search minimizes variance over sorted windows. Both cases return before reweighting. Exact fits use all observations on the fitted subspace and score zero on it and infinity off it.

Isolation Forest uses the paper score: two to the negative normalized mean path length. LOF uses up to 20 neighbors. It excludes each fitted row by index when scoring the complete fitted matrix in row order.

### Appropriate uses

Empirical and robust Mahalanobis use the exact chi-square cutoff in the effective PCA dimension. PCA residual and leverage default to their training 95th percentiles. Isolation Forest and LOF keep scores strictly below the contamination order statistic or user cutoff. An old isolation depth cutoff t becomes 2^(-t).

### Limits and validation

The primary FAST-MCD reference is robustbase 0.99-7 `covMcd`. It shares floor support and the unbiased covariance refit with the paper. The `robustbase_0_99` profile uses an unbiased raw scatter, strict reweighting, and the package's support-fraction and .975 consistency factors. Its finite-sample corrections can be disabled. Both refit factors are one when the refit uses all rows or has a zero covariance column.

The secondary FAST-MCD reference is scikit-learn 1.9.1 `MinCovDet`. `sklearn_1_9` uses ceiling support, strict reweighting, population scatter at both stages and both normal-consistency factors. Both references pass the elementwise 1e-12 + 1e-10 × |reference| budget on nonsingular multivariate fits with their final uncorrected raw support injected. Package RNGs, partitions, convergence and ties differ. S3's historical distance failure came from different reweighting support.

Isolation Forest matches scikit-learn on the identical-partition profile. LOF uses a fixed neighbor count and stable tie breaks; the paper includes all neighbors tied at the k-distance.

### Implementation

Use `n4m.roles.XOutlierFilter` in Python or `n4m_x_outlier` in R to set `preset` or the individual MCD options. Recorded `draws` may hold row permutations, initial supports, initial estimates or the final raw support, selected by `mcd_input`. In raw-support replay the single record gives distinct zero-based row indices. Fit diagnostics expose the supports, raw and final scatters, factors and training distances. The reference parity tests are in `benchmarks/cross_binding/tests/test_mcd_profiles.py`.

The ABI-2 implementation is the `n4m_outlier_detection_x_outlier_*` lifecycle in libn4m.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/filters/x_outlier.h; https://doi.org/10.1109/ICDM.2008.17; https://doi.org/10.1145/342009.335388; https://doi.org/10.1080/00401706.1999.10485670


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)