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

**R:** no current source-verified entry point was found for this catalog method.

**MATLAB / Octave:** no current source-verified entry point was found for this catalog method.

## Explanations

### Bibliographic source

Liu, Ting & Zhou (2008), *Isolation Forest*, IEEE ICDM, 413–422 ([DOI](https://doi.org/10.1109/ICDM.2008.17)); Breunig, Kriegel, Ng & Sander (2000), *LOF: Identifying Density-Based Local Outliers*, ACM SIGMOD, 93–104 ([DOI](https://doi.org/10.1145/342009.335388)); Rousseeuw & Van Driessen (1999), *A Fast Algorithm for the Minimum Covariance Determinant Estimator*, Technometrics 41(3), 212–223 ([DOI](https://doi.org/10.1080/00401706.1999.10485670)).

### Mathematical principle

Robust Mahalanobis runs 500 elemental starts, two C-steps, then converges the ten lowest-determinant candidates. The raw covariance is corrected with the exact chi-square median, and distances below the 97.5% chi-square cutoff determine a reweighted, consistency-corrected covariance. Isolation Forest uses the paper score: two to the negative normalized mean path length. LOF uses up to 20 neighbors. It excludes each fitted row by index when scoring the complete fitted matrix in row order.

### Appropriate uses

Empirical and robust Mahalanobis default to the exact chi-square cutoff in the effective PCA dimension. PCA residual and leverage default to their training 95th percentiles. Isolation Forest and LOF keep scores strictly below the contamination order statistic or user cutoff. An old isolation depth cutoff t becomes 2^(-t).

### Limits and validation

The full-data MCD search requires a nonsingular support. scikit-learn 1.9.1 MinCovDet agrees on the tested default-cutoff mask and uses a different raw consistency correction, so its distances differ. robustbase 0.99.7 also applies small-sample corrections by default. Isolation Forest matches scikit-learn on the identical-partition profile. LOF uses a fixed neighbor count and stable tie breaks; the paper includes all neighbors tied at the k-distance.

### Implementation

Use the Python or R sample-filter role. Robust Mahalanobis accepts 500 zero-based full row permutations as optional fit-time `draws`. Other modes use their standard fit inputs.

The ABI-2 implementation is the `n4m_outlier_detection_x_outlier_*` lifecycle in libn4m.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/filters/x_outlier.h; https://doi.org/10.1109/ICDM.2008.17; https://doi.org/10.1145/342009.335388; https://doi.org/10.1080/00401706.1999.10485670


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)