# `mb_pls_standardized_simpls` — Multi-block PLS with standardized SIMPLS

_Group_: **Multi-block / cross-modal** · _Registry tolerance_: `1e-08`

## Description

MB-PLS with standardized SIMPLS

> **Registry note** — Center and standardize columns, divide blocks by sqrt(width), then fit SIMPLS. The other packages fit their own profiles to the same inputs for comparison.

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `n_components` | `—` | `2` | current public binding signature |
| `n_blocks` | `int` | `3` | registry benchmark cell value |
| `standardized` | `bool` | `True` | registry benchmark cell value |

## Explanations

### Bibliographic source

Westerhuis, J. A., Kourti, T. & MacGregor, J. F. (1998). *Analysis of multiblock and hierarchical PCA and PLS models*. Journal of Chemometrics 12(5), 301–321, https://doi.org/10.1002/(SICI)1099-128X(199809/10)12:5%3C301::AID-CEM515%3E3.0.CO;2-S. The paper shows that multiblock PLS results can be computed from standard PLS on the concatenated blocks when the same variable scalings are applied; the block scaling and the SIMPLS solver (de Jong (1993), *SIMPLS: an alternative approach to partial least squares regression*, Chemometrics and Intelligent Laboratory Systems 18(3), 251–263, https://doi.org/10.1016/0169-7439(93)85002-X) are choices of this profile.

Reference implementations: R `multiblock::mbpls` 0.8.10, Liland (2025), *multiblock: Multiblock Data Fusion in Statistics and Machine Learning*, R package version 0.8.10, https://CRAN.R-project.org/package=multiblock, which supports Smilde, Næs & Liland, *Multiblock Data Fusion in Statistics and Machine Learning*, Wiley, https://doi.org/10.1002/9781119600978; Python `mbpls` 1.0.3, Baum & Vermue (2019), *Multiblock PLS: Block dependent prediction modeling for Python*, Journal of Open Source Software 4(34), 1190, https://doi.org/10.21105/joss.01190; R `ade4::mbpls` 1.7.24, Bougeard & Dray (2018), *Supervised Multiblock Analysis in R with the ade4 Package*, Journal of Statistical Software 86(1), https://doi.org/10.18637/jss.v086.i01; R `MBAnalysis::MBPLS` 2.1.1, Mahieu, Tchandao Mangamana, Vigneau & Cariou (2025), *MBAnalysis: Multiblock Exploratory and Predictive Data Analysis*, R package version 2.1.1, https://CRAN.R-project.org/package=MBAnalysis.

### Mathematical principle

On the calibration rows, center each predictor column and divide it by its sample standard deviation (a constant column keeps scale one), divide each block by the square root of its column count, concatenate the blocks, center the responses (they are not scaled) and fit SIMPLS on the concatenation. Super scores, X weights and regression coefficients are then those of the single-block PLS; block weights and block scores are by-products that this profile does not return. The model is stored as an affine predictor in the original feature coordinates, and the same calibration transformation applies to every prediction batch.

### Appropriate uses

Joint calibration with blocks of different widths and units, such as spectral ranges or different instruments. Use fixed, explicitly declared feature order and block widths.

### Limits and validation

Preserve the block partition and calibration fit scope; the block sizes must sum to the number of columns. The component count depends on calibration rank. A match with this profile does not establish equivalence to other MB-PLS weighting or deflation rules.

Reference implementations and parity. Primary: R `multiblock::mbpls` 0.8.10 (R 4.3.3, authors' code, deterministic) with `scale=TRUE`, `blockScale='sqrtnvar'` and `method='simpls'`, scaling fitted on the calibration rows only. Four cells (three equal blocks of 8 columns, one or two responses, two or three components, held-out predictions) agree with a maximum absolute difference of 1.1e-12 and a maximum relative difference of 1.6e-11, inside the budget |native − reference| ≤ 1e-12 + 1e-10 |reference|; the catalog profile compares held-out predictions on six calibration designs. Secondaries, all equivalent-on-domain: Python `mbpls` 1.0.3 (package metadata 1.0.4; NIPALS, `standardize=True`), `ade4::mbpls(option='uniform', scale=TRUE)` 1.7.24 and `MBAnalysis::MBPLS(scale=TRUE, scale.block=TRUE, scale.Y=FALSE)` 2.1.1 agree for one response (1.8e-15, 2.7e-13 and 1.3e-15 maximum absolute difference). With two responses they differ by up to 1.3 (`mbpls`) and 0.057 (`ade4`, `MBAnalysis`), outside the budget: they deflate by NIPALS, and `mbpls` also standardizes the responses, while the native centers them and uses SIMPLS. No decision is pending for this method. Reproduce with `python -m benchmarks.cross_binding.model_references.run --library build/dev-release/cpp/src/libn4m.so --out <dir> --only models.multiblock.mb_pls_standardized_simpls`.

### Implementation

The generic `models.multiblock.mb_pls_standardized_simpls` role (Python `n4m.roles.MBPLSStandardizedSIMPLS`, parameter `n_components`, default 2) uses `n4m_estimators_mb_pls_fit` with predictor standardization and the SIMPLS solver; the block widths are an input of the fit. It stores an affine predictor in the original feature coordinates (coefficients and intercept), in `cpp/src/core/mb_pls.cpp`; the unscaled sibling `models.multiblock.mb_pls` shares the code with `scale_x` off.

### Sources and provenance

https://doi.org/10.1002/(SICI)1099-128X(199809/10)12:5%3C301::AID-CEM515%3E3.0.CO;2-S; https://doi.org/10.1016/0169-7439(93)85002-X; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/mb_pls.cpp


### API and bindings

**C ABI:** no standalone exported symbol is declared for this method.

**Python (verified public re-export):**

```python
from n4m.roles import MBPLSStandardizedSIMPLS
```

Source signature: `MBPLSStandardizedSIMPLS(*, n_components = 2)` ([`n4m/roles/_generated.py`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L3188)).

**R (source-verified):** [`n4m_mb_pls_standardized_simpls(n_components = 2L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R).

```r
library(n4m)
result <- n4m_mb_pls_standardized_simpls()
```

**MATLAB / Octave:** no current source-verified entry point was found for this catalog method.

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