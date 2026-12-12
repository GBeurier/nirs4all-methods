# `rosa` — ROSA (Response-Oriented Sequential Alternation)

_Group_: **Multi-block / cross-modal** · _Registry tolerance_: `1e-06`

## Description

ROSA — Response-Oriented Sequential Alternation (§19)

> **Registry note** — Single-response qualification uses the canonical R algorithm. The NumPy control also covers separate centering for each response in multi-response fits.

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `n_targets` | `int` | `1` | registry benchmark cell value |
| `n_blocks` | `int` | `3` | registry benchmark cell value |
| `n_components` | `int` | `4` | registry benchmark cell value |

## Explanations

### Bibliographic source

Liland, K. H., Næs, T. & Indahl, U. G. (2016). *ROSA—a fast extension of partial least squares regression for multiblock data analysis*. Journal of Chemometrics 30(11), 651–662. DOI [10.1002/cem.2824](https://doi.org/10.1002/cem.2824). Reference package: Liland, K. H. (2025). *multiblock: Multiblock Data Fusion in Statistics and Machine Learning*. R package version 0.8.10, <https://CRAN.R-project.org/package=multiblock>. Canonical weights for several responses: Indahl, U. G., Liland, K. H. & Næs, T. (2009). *Canonical partial least squares—a unified PLS approach to classification and regression problems*. Journal of Chemometrics 23(9), 495–504. DOI [10.1002/cem.1243](https://doi.org/10.1002/cem.1243). The article records were checked against Crossref; the package citation is the output of R `citation("multiblock")`.

### Mathematical principle

The blocks are centred column-wise on the calibration rows and are neither scaled nor weighted; every response is centred by its own mean. Components are added one at a time. For component $a$ and each block $b$, with $\mathbf R$ the current response residual and $\mathbf X_b$ the block after the deflations so far, the candidate weight is $\mathbf w_b\propto\mathbf W_0\mathbf a$ with $\mathbf W_0=\mathbf X_b^\top\mathbf R$ and $\mathbf a$ the first canonical coefficient vector of the centred, undeflated $\mathbf X_b\mathbf W_0$ against $\mathbf R$ (the canonical PLS weight of `multiblock::rosa(canonical = TRUE)`, the default `weight_rule = "canonical"`); `weight_rule = "pls2"` takes the dominant left singular vector of $\mathbf W_0$ instead (`canonical = FALSE`), and the candidate score $\mathbf t_b=\mathbf X_b\mathbf w_b$ is orthogonalised against the scores already extracted. The block whose candidate maximises $\sum_j(\mathbf t_b^\top\mathbf r_j)^2/(\mathbf t_b^\top\mathbf t_b)$, the reduction of the residual sum of squares of Y, is selected (the lowest block index wins a tie). The response loading $\mathbf q=\mathbf R^\top\mathbf t/(\mathbf t^\top\mathbf t)$ is added to the fit, $\mathbf R$ is updated, and only the selected block is deflated by $\mathbf t$ with the loading $\mathbf p=\mathbf X_b^\top\mathbf t/(\mathbf t^\top\mathbf t)$; the package does not deflate the blocks, which gives the same scores because every candidate score is orthogonalised against the earlier ones. With one response both rules give the normalised $\mathbf X_b^\top\mathbf r$. The number of components is an input and is not cross-validated by the native fit. The maps of all components are accumulated into one affine predictor over the concatenated blocks, so held-out rows are centred with the calibration means, and the block selected for each component is returned as `selected_block_per_component`.

### Appropriate uses

Response-oriented sequential extraction across blocks when each component should be assigned to a contributing block.

### Limits and validation

Greedy block selection and block scaling can change the extraction order and the resulting interpretation. The blocks are not scaled, so a block with larger variance or more columns can win the selection unless the caller scales the blocks beforehand. The selection is made on the calibration fit, so the number of components must be validated on rows not used for fitting.

Reference implementations and parity. The primary is R `multiblock::rosa(canonical = TRUE)` 0.8.10 (R 4.3.3; the authors' package, Liland 2025, citation above), called with `validation = "none"` and predictions made on held-out rows, against the default `weight_rule = "canonical"`. With three 8-column blocks, 40 calibration rows, 15 held-out rows, one, two and three responses and 2, 3 and 4 components, all nine centered cases are within atol 1e-12 + rtol 1e-10 (max abs 2.0e-12, worst budget ratio 0.16). The responses are centred by the caller: for several responses the package subtracts `rep(colMeans(y), nrow(y))` from the column-major response matrix, which cycles through the means within each column (a reference defect, not reproduced: the native centres each response by its own mean, and on centred responses the package step is the identity). Two additional cases with distinct response means pass after the adapter centers and restores them per column (max absolute 1.53e-13). The unadjusted package differs by up to 3.15. `multiblock::rosa(canonical = FALSE)` is an equivalent secondary for `weight_rule = "pls2"` (6 of 6 cells with two and three responses, max abs 3.6e-15). Before Methods 1.7.0 the native used the PLS2 rule for several responses, 1.99, 2.11 and 0.24 (k = 2, 3, 4) from the default package fit on centred two-response data. The NumPy `numpy_reference.ROSA` (the previous primary reference) is equivalent on one response, where both rules coincide. The registry qualification (direct and R SDK) covers one and two components on tall normal and wide Student-t designs with a single response; the R recipe preserves the binary32 calibration targets of the paired SDK fit, and the results table reports the relative RMSE of the held-out predictions. Reproduce the cells with `python -m benchmarks.cross_binding.model_references.run --only models.multiblock.rosa`. The article record was checked against Crossref.

### Implementation

`n4m_estimators_rosa_fit` (`fit_rosa` in `cpp/src/core/multiblock_extensions.cpp`; Python role `n4m.roles.ROSA`). Parameters: `n_components` (default 2) and `weight_rule`. The fit input `blocks` lists the ordered block widths, which sum to the number of columns. No block scaling or block weights are applied. Parameter `weight_rule` (`canonical`, default, or `pls2`; `n4m_estimators_rosa_fit_v2`, ABI 2.29). Singular vectors come from the one-sided Jacobi SVD. The result holds the coefficients over the concatenated blocks, the per-block coefficient rows `block_coefficients_<b>`, `x_mean`, `y_mean`, `selected_block_per_component` and the in-sample predictions.

### Sources and provenance

Current implementation: [cpp/src/core/multiblock_extensions.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/multiblock_extensions.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_estimators_rosa_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimators/multiblock.h#L92) · [`n4m_estimators_rosa_fit_v2`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimators/multiblock.h#L109). Use the linked public header for the exact signature, configuration, and result handles.

**Python:** no current AST-verified public `n4m` re-export was found for this method. The linked C ABI above is the documented surface in this checkout.

**R (source-verified):** [`rosa_fit(X, Y, n_components, block_sizes)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/methods_extra.R).

The source signature has additional required inputs, so no example call is fabricated.

**MATLAB / Octave (source-verified):** [`rosa(X, Y, n_components, block_sizes)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/rosa.m).

The source signature has additional required inputs, so no example call is fabricated.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **`ref.python_numpy`** (python · python) — `numpy` 1.26.4 · strict (rmse_rel ≤ 1e-06) — Independent NumPy control for canonical ROSA (Liland, Næs & Indahl 2016). The control centers each response column separately in multi-response fits.

- 📐 **`ref.r_multiblock`** (R · r) — `multiblock` 0.8.10 · strict (rmse_rel ≤ 1e-06) — R `multiblock::rosa(canonical = TRUE)` 0.8.10 (Liland, Næs & Indahl 2016). The direct and nirs4all SDK comparisons use single-response inputs.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)