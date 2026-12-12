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

Liland, K. H., Næs, T. & Indahl, U. G. (2016). *ROSA—a fast extension of partial least squares regression for multiblock data analysis*. Journal of Chemometrics 30(11), 651–662. DOI [10.1002/cem.2824](https://doi.org/10.1002/cem.2824). Reference package: Liland, K. H. (2025). *multiblock: Multiblock Data Fusion in Statistics and Machine Learning*. R package version 0.8.10, <https://CRAN.R-project.org/package=multiblock>. The article record was checked against Crossref; the package citation is the output of R `citation("multiblock")`.

### Mathematical principle

The blocks are centred column-wise on the calibration rows and are neither scaled nor weighted; every response is centred by its own mean. Components are added one at a time. For component $a$ and each block $b$, with $\mathbf R$ the current response residual and $\mathbf X_b$ the block after the deflations so far, the candidate weight $\mathbf w_b$ is the dominant left singular direction of $\mathbf X_b^\top\mathbf R$ and the candidate score $\mathbf t_b=\mathbf X_b\mathbf w_b$ is orthogonalised against the scores already extracted. The block whose candidate maximises $\sum_j(\mathbf t_b^\top\mathbf r_j)^2/(\mathbf t_b^\top\mathbf t_b)$, the reduction of the residual sum of squares of Y, is selected (the lowest block index wins a tie). The response loading $\mathbf q=\mathbf R^\top\mathbf t/(\mathbf t^\top\mathbf t)$ is added to the fit, $\mathbf R$ is updated, and only the selected block is deflated by $\mathbf t$ with the loading $\mathbf p=\mathbf X_b^\top\mathbf t/(\mathbf t^\top\mathbf t)$. With one response the weight is the normalised $\mathbf X_b^\top\mathbf r$. The number of components is an input and is not cross-validated by the native fit. The maps of all components are accumulated into one affine predictor over the concatenated blocks, so held-out rows are centred with the calibration means, and the block selected for each component is returned as `selected_block_per_component`.

### Appropriate uses

Response-oriented sequential extraction across blocks when each component should be assigned to a contributing block.

### Limits and validation

Greedy block selection and block scaling can change the extraction order and the resulting interpretation. The blocks are not scaled, so a block with larger variance or more columns can win the selection unless the caller scales the blocks beforehand. The selection is made on the calibration fit, so the number of components must be validated on rows not used for fitting.

Reference implementations and parity. The primary is R `multiblock::rosa(canonical = TRUE)` 0.8.10 (R 4.3.3; the authors' package, Liland 2025, citation above), called with `validation = "none"` and predictions made on held-out rows. Its verified domain is one response: with three 8-column blocks, 40 calibration rows, 15 held-out rows and 2, 3 and 4 components, 3 of 3 cells are within atol 1e-12 + rtol 1e-10 (max abs 4.2e-15, max rel 8.5e-14). With two responses the 3 cells are outside the domain (max abs 1.96, 2.08 and 0.19 for 2, 3 and 4 components): for several responses the R package subtracts `rep(colMeans(y), nrow(y))` from the column-major response matrix, which cycles through the means within each column, whereas the native centres each response by its own mean. With the responses centred beforehand and `canonical = FALSE` a repeat of the comparison still found differences of 7e-8, 3e-9 and 7e-10 (k = 2, 3, 4). The secondary is the NumPy `numpy_reference.ROSA` (equivalent; the previous primary reference, centring each response by its own mean), which agrees with the native for several responses. The registry qualification (direct and R SDK) covers one and two components on tall normal and wide Student-t designs with a single response; the R recipe preserves the binary32 calibration targets of the paired SDK fit, and the results table reports the relative RMSE of the held-out predictions. Reproduce the cells with `python -m benchmarks.cross_binding.model_references.run --only models.multiblock.rosa`. The article record was checked against Crossref.

### Implementation

`n4m_estimators_rosa_fit` (`fit_rosa` in `cpp/src/core/multiblock_extensions.cpp`; Python role `n4m.roles.ROSA`). Parameter: `n_components` (default 2). The fit input `blocks` lists the ordered block widths, which sum to the number of columns. No block scaling or block weights are applied. With several responses the weight is a power-iteration estimate of the dominant singular direction (at most 64 steps, stopped when the squared change falls below 1e-12). The result holds the coefficients over the concatenated blocks, the per-block coefficient rows `block_coefficients_<b>`, `x_mean`, `y_mean`, `selected_block_per_component` and the in-sample predictions.

### Sources and provenance

Current implementation: [cpp/src/core/multiblock_extensions.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/multiblock_extensions.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_estimators_rosa_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimators/multiblock.h#L92). Use the linked public header for the exact signature, configuration, and result handles.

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