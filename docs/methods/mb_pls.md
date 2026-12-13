# `mb_pls` — Multi-block PLS (Westerhuis 1998)

_Group_: **Multi-block / cross-modal** · _Registry tolerance_: `1e-08`

## Description

MB-PLS (Westerhuis 1998, multiblock::mbpls defaults)

> **Registry note** — Westerhuis, Kourti & MacGregor (1998) MB-PLS as R multiblock::mbpls 0.8.10 with its defaults: centred blocks divided by sqrt(width), PLS2 on all responses (kernelpls). The other packages fit their own profiles to the same inputs for comparison.

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `n_components` | `—` | `2` | current public binding signature |
| `block_weighting` | `—` | `'sqrt_width'` | current public binding signature |
| `solver` | `—` | `'nipals'` | current public binding signature |
| `n_blocks` | `int` | `3` | registry benchmark cell value |
| `standardized` | `bool` | `False` | registry benchmark cell value |

## Explanations

### Bibliographic source

Westerhuis, J. A., Kourti, T. and MacGregor, J. F. (1998). Analysis of multiblock and
hierarchical PCA and PLS models. Journal of Chemometrics 12(5), 301-321.
[DOI](https://doi.org/10.1002/(SICI)1099-128X(199809/10)12:5%3C301::AID-CEM515%3E3.0.CO;2-S).

Liland, K. H. (2025). multiblock: Multiblock Data Fusion in Statistics and Machine Learning.
R package version 0.8.10. [Publication](https://CRAN.R-project.org/package=multiblock).

Baum, A. and Vermue, L. (2019). Multiblock PLS: Block dependent prediction modeling for
Python. Journal of Open Source Software 4(34), 1190.
[DOI](https://doi.org/10.21105/joss.01190).

Bougeard, S. and Dray, S. (2018). Supervised Multiblock Analysis in R with the ade4 Package.
Journal of Statistical Software 86(1), 1–17. [DOI](https://doi.org/10.18637/jss.v086.i01).

### Mathematical principle

Centre each predictor block and the responses on calibration rows. Scale the blocks according to the chosen weighting and fit PLS to their concatenation. Apply the same calibration transformation to queries.

For centred block $X_b$ with width $p_b$, let $S_b=\|X_b\|_F^2$. Divide it by $d_b$, with $d_b=\sqrt{p_b}$ by default, $1$ for no block weighting, $S_b$ for sum-of-squares weighting or $\sqrt{S_b B/n}$ for uniform inertia with $B$ blocks and $n$ calibration rows. Fit the selected PLS solver to $[X_1/d_1,\ldots,X_B/d_B]$ and use the fitted centring and divisors when predicting.

### Appropriate uses

Fit a joint latent calibration while limiting the contribution of blocks with many wavelengths.

Use for aligned spectral ranges or measurements from several instruments. Choose weights that make sense for the blocks' units and variability. Validate the combined predictor on held-out specimens.

### Limits and validation

The primary and the Python mbpls and MBAnalysis secondaries agree within the strict budget on
the equal-width cases. The primary's maximum absolute and relative differences were 2.9e-15
and 2.1e-14. The alternate multiblock settings passed four cases at 1.16e-14 absolute and
4.44e-14 relative, all with one response. The default multiblock, Python mbpls, MBAnalysis
and ade4 comparisons covered one and two responses on the tested equal-width designs,
with matched calibration preprocessing and held-out predictions. The four ade4 cases
passed at 8.10e-13 absolute and 4.32e-12 relative.

The supplementary comparison reconstructed block scores from the native PLS kernel and
checked unit-norm superscores up to component sign. The public role exposes the affine
predictor. From the repository root, reproduce the prediction comparisons with the
qualified reference environments and a built native library. The runner writes
`model-references-v1.json` in the output directory.

```bash
python -m benchmarks.cross_binding.model_references.run \
  --only models.multiblock.mb_pls \
  --library build/dev-release/cpp/src/libn4m.so \
  --out /tmp/mbpls-reference
```

### Implementation

The MBPLS role accepts a block-width vector with the calibration matrix and exports an affine
predictor in the original feature coordinates. [Native
implementation](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/mb_pls.cpp).

To match the primary R `multiblock::mbpls` 0.8.10 with `scale=FALSE`, `blockScale='sqrtnvar'`
and its default kernel PLS, use `block_weighting=sqrt_width` and `solver=nipals`. The
reference applies calibration block means and divisors and predicts from the fitted
coefficients. Stock `predict.mbpls` re-centres each new batch.

For the same package with `method='simpls'` and `scale=FALSE`, use `solver=simpls`. Select
`block_weighting=none` for `blockScale='none'` or `sum_squares` for `blockScale='ssq'`. To
match R `ade4::mbpls` 1.7-24 with `option='uniform'` and `scale=FALSE`, use
`block_weighting=uniform_inertia` and `solver=nipals` with uniform row weights.

The default n4m settings also match Python `mbpls` 1.0.4 with NIPALS, `standardize=False` and
calibration-centred equal-width blocks and responses. For the measured equal-width R
`MBAnalysis::MBPLS` 2.1.1 comparison, the package flags `scale`, `scale.block` and `scale.Y`
are all `FALSE`.

### Sources and provenance

Current implementation: [cpp/src/core/mb_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/mb_pls.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_estimators_mb_pls_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimators/multiblock.h#L145). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.roles import MBPLS
```

Source signature: `MBPLS(*, n_components = 2, block_weighting = 'sqrt_width', solver = 'nipals')` ([`n4m/roles/_generated.py`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L3288)).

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