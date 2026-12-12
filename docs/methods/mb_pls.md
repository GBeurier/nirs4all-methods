# `mb_pls` — Multi-block PLS (Westerhuis 1998)

_Group_: **Multi-block / cross-modal** · _Registry tolerance_: `1e-08`

## Description

MB-PLS (Westerhuis 1998, multiblock::mbpls defaults)

> **Registry note** — Westerhuis, Kourti & MacGregor (1998) MB-PLS as R multiblock::mbpls 0.8.10 with its defaults: centred blocks divided by sqrt(width), PLS2 on all responses (kernelpls). The other packages fit their own profiles to the same inputs for comparison.

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `n_components` | `—` | `2` | current public binding signature |
| `n_blocks` | `int` | `3` | registry benchmark cell value |
| `standardized` | `bool` | `False` | registry benchmark cell value |

## Explanations

### Bibliographic source

Westerhuis, J. A., Kourti, T. & MacGregor, J. F. (1998). *Analysis of multiblock and hierarchical PCA and PLS models*. Journal of Chemometrics 12(5), 301–321. DOI link: [https://doi.org/10.1002/(SICI)1099-128X(199809/10)12:5%3C301::AID-CEM515%3E3.0.CO;2-S](https://doi.org/10.1002/(SICI)1099-128X(199809/10)12:5%3C301::AID-CEM515%3E3.0.CO;2-S). Reference package: Liland, K. H. (2025). *multiblock: Multiblock Data Fusion in Statistics and Machine Learning*. R package version 0.8.10, <https://CRAN.R-project.org/package=multiblock>. The article record was checked against Crossref; the package citation is the output of R `citation("multiblock")`.

### Mathematical principle

Westerhuis, Kourti and MacGregor show that block-scaled MB-PLS is PLS regression on the concatenation of the scaled blocks: the super scores, super weights and regression coefficients are those of that single-block PLS, and the block weights and block scores are by-products. The native fit centres every predictor column on the calibration rows (the `mb_pls` profile does not standardize columns), divides block $b$ of width $p_b$ by $\sqrt{p_b}$, so $\tilde{\mathbf X}_b=(\mathbf X_b-\bar{\mathbf x}_b)/\sqrt{p_b}$, concatenates the blocks, centres the responses and fits a PLS2 regression with $k$ components (NIPALS directions) on all response columns together, so the fit does not depend on the order of the responses. The coefficients are mapped back to the original columns, $\mathbf B_{j\cdot}=p_{b(j)}^{-1/2}\tilde{\mathbf B}_{j\cdot}$, and the intercept is $\bar{\mathbf y}-\bar{\mathbf x}\mathbf B$, so held-out rows receive the calibration transformation.

### Appropriate uses

Joint calibration from explicitly defined predictor blocks such as instruments, spectral ranges, or sensor families.

### Limits and validation

Block scaling determines influence: dividing a block by the square root of its width equalises the weight of blocks of different width only when their columns have comparable variance, and it does not use the block inertia. Because the model is PLS on the concatenated blocks, its outputs do not prove block-specific effects. At least two rows are required.

Reference implementations and parity. All package comparisons use three equal 8-column blocks, 40 calibration rows and 15 held-out rows, one and two responses, 2 and 3 components, and the calibration preprocessing applied to the held-out rows (4 cells each, tolerance atol 1e-12 + rtol 1e-10). The primary reference is R `multiblock::mbpls` 0.8.10 (Liland, CRAN) with its defaults (`scale = FALSE`, `blockScale = "sqrtnvar"`, `pls::plsr` kernel PLS), with predictions from its fitted coefficients (`predict.mbpls` recentres a new batch): within, max abs 2.9e-15, max rel 2.1e-14. The former primary, the NumPy `numpy_reference.EqualBlockMBPLS` (composed from primitives, an analytical control), is an equivalent secondary: the anchored campaign compared it with the SDK results, all within the budget. Python `mbpls` 1.0.4 (NIPALS, `standardize=False` on blocks and responses centred beforehand; Baum & Vermue 2019, J. Open Source Softw. 4(34), 1190, DOI [10.21105/joss.01190](https://doi.org/10.21105/joss.01190)) is equivalent: 6.4e-15 and 3.0e-14. R `MBAnalysis::MBPLS` 2.1.1 (`scale = FALSE`, `scale.block = FALSE`, `scale.Y = FALSE`; Mahieu, Tchandao Mangamana, Vigneau & Cariou 2025, R package, <https://CRAN.R-project.org/package=MBAnalysis>) is equivalent: 3.6e-15 and 1.6e-14. Two comparisons are recorded as known divergences, not as failures of either side. R `ade4::mbpls` 1.7.24 (`option = "uniform"`; Bougeard & Dray 2018, J. Stat. Softw. 86(1), DOI [10.18637/jss.v086.i01](https://doi.org/10.18637/jss.v086.i01)) divides each block by the root of its own inertia whereas the native divides by the root of its width, so the two coincide only for standardized equal-width blocks and differ by 0.06 to 0.53 on three unscaled blocks (4 cells, none within tolerance). The earlier `multiblock::mbpls` covariance-weighting fit uses a different block weighting definition. Reproduce with `python -m benchmarks.cross_binding.model_references.run --only models.multiblock.mb_pls`. The article and package records were checked against Crossref or the output of R `citation()`.

### Implementation

`n4m_estimators_mb_pls_fit` (`fit_predict_mb_pls` in `cpp/src/core/mb_pls.cpp`; Python role `n4m.roles.MBPLS`). Parameter: `n_components` (default 2). The fit input `blocks` lists the ordered block widths, which are positive and sum to the number of columns. The role sets `scale_x` to false and keeps the NIPALS solver; it is the `scale = FALSE` profile of R `multiblock::mbpls` with its default `blockScale = "sqrtnvar"`. The [standardized SIMPLS profile](mb_pls_standardized_simpls.md) additionally standardizes every column (divisor $n-1$) before the block weighting and selects SIMPLS. The result holds the coefficients on the original scale, the intercept, the column means and scales, the block weights, in-sample predictions and the RMSE.

### Sources and provenance

Current implementation: [cpp/src/core/mb_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/mb_pls.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_estimators_mb_pls_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimators/multiblock.h#L145). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.roles import MBPLS
```

Source signature: `MBPLS(*, n_components = 2)` ([`n4m/roles/_generated.py`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L3169)).

**R (source-verified):** [`mb_pls(formula, data, ncomp = 2L, block_sizes, na.action = stats::na.omit)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/sklearn_methods.R).

The source signature has additional required inputs, so no example call is fabricated.

**MATLAB / Octave (source-verified):** [`mb_pls(X, Y, n_components, block_sizes)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/mb_pls.m).

The source signature has additional required inputs, so no example call is fabricated.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **`ref.python_mbpls`** (python · mbpls) — `mbpls` 1.0.4 · diagnostic comparison — Python mbpls 1.0.4 uses regression-derived superweights on centered, unscaled blocks.

- 📐 **`ref.r_ade4`** (R · ade4_uniform) — `ade4` 1.7-24 · diagnostic comparison — R ade4::mbpls(option='uniform', scale=FALSE), with covariance-derived block scores.

- 📐 **`ref.r_mbanalysis`** (R · mbanalysis_unscaled) — `MBAnalysis` 2.1.1 · diagnostic comparison — R MBAnalysis::MBPLS(scale=FALSE, scale.block=FALSE, scale.Y=FALSE).

- 📐 **`ref.r_multiblock`** (R · r) — `multiblock` 0.8.10 · strict (rmse_rel ≤ 1e-08) — R multiblock::mbpls with calibration-only centering and scaling: blocks divided by sqrt(width) (blockScale='sqrtnvar'); the unscaled profile keeps the package defaults (scale=FALSE, pls::plsr kernelpls), the standardized profile uses scale=TRUE and method='simpls'. The fitted coefficients predict on the explicitly transformed query blocks.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)