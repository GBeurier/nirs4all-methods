# `group_sparse_pls` — Group-sparse PLS (Liquet 2016)

_Group_: **Sparse** · _Registry tolerance_: `1e-08`

## Description

Group sparse PLS (§7)

> **Registry note** — Related NumPy port of sgPLS; native group shrinkage is applied after SIMPLS.

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `X` | `Any` | `required` | current public binding signature |
| `y` | `Any` | `required` | current public binding signature |
| `n_components` | `int` | `2` | current public binding signature |
| `group_assignment` | `Any` | `required` | current public binding signature |
| `group_lambda` | `float` | `0.05` | current public binding signature |

## Explanations

### Bibliographic source

Liquet, B., de Micheaux, P. L., Hejblum, B. P. & Thiébaut, R. (2016). *Group and sparse group partial least squares approaches applied in genomics context*. Bioinformatics 32(1), 35–42. Verified primary link: [https://doi.org/10.1093/bioinformatics/btv535](https://doi.org/10.1093/bioinformatics/btv535).

### Mathematical principle

The routine fits ordinary SIMPLS, then applies the proximal map `B_g <- max(0, 1 - group_lambda / ||B_g||_F) B_g` to each group of predictive coefficient rows. Entire groups can be zeroed, but latent directions are not refitted.

### Appropriate uses

Exploratory group selection with predefined wavelength groups when post-fit coefficient shrinkage is acceptable.

### Limits and validation

The penalty acts on predictive coefficient groups after the latent fit. Its
units depend on the input and target scaling. Tune it on validation data.

Portable n4m C++ is the reference in both execution modes. The qualification
program that calls `pls::simpls.fit` and shrinks its fitted coefficients is an
adapted control. The separate `sgPLS::gPLS` 1.8.1 comparison uses standardized
inputs and selects three of four groups per component while fitting the
latent loadings. Its group count and n4m's post-fit penalty specify different
estimators. The observed prediction differences are published in the
external comparison row. [Package reference](https://search.r-project.org/CRAN/refmans/sgPLS/html/sgPLS.html)

### Implementation

`group_lambda` applies group-lasso proximal shrinkage to the returned SIMPLS predictive coefficients. This changes predictions but is not a latent-direction refit or a numerical implementation of sgPLS::gPLS.

### Sources and provenance

Current implementation: [cpp/src/core/extra_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/extra_pls.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_estimators_group_sparse_pls_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimators/regression.h#L209). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.estimators.regression.sparse import group_sparse_pls
```

Source signature: `group_sparse_pls(X: Any, y: Any, *, n_components: int = 2, group_assignment: Any, group_lambda: float = 0.05)` ([`n4m/estimators/regression/sparse.py`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/estimators/regression/sparse.py#L43)).

**R (source-verified):** [`group_sparse_pls_fit(X, Y, n_components, group_assignment, group_lambda = 0.05)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/methods_extra.R).

The source signature has additional required inputs, so no example call is fabricated.

**MATLAB / Octave (source-verified):** [`group_sparse_pls(X, Y, n_components, group_assignment, group_lambda)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/group_sparse_pls.m).

The source signature has additional required inputs, so no example call is fabricated.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **`ref.python_numpy`** (python · sgpls_numpy) — `numpy` in-tree · diagnostic comparison — In-tree NumPy port of Liquet et al. 2016 group sparse PLS (R `sgPLS::gPLS`, regression mode, scale=TRUE). The archived default Python reference uses that port. The opt-in native route uses post-SIMPLS coefficient shrinkage and is not numerically equivalent to sgPLS::gPLS.

- 📐 **`ref.r_pls`** (R · r) — `pls` 2.8.5 · strict (rmse_rel ≤ 1e-08) — R pls::simpls.fit followed by block soft-thresholding of its coefficients.

- 📐 **`ref.r_sgpls`** (R · sgpls) — `sgPLS` 1.8.1 · diagnostic comparison — R `sgPLS::gPLS(X, Y, ncomp, ind.block.x, keepX=length(bnd))` (regression, scale=TRUE). The pls4all default kernel is a deterministic NumPy port of this algorithm and agrees to 1e-14 against this reference.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)
