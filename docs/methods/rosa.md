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

Liland, K. H., Næs, T. & Indahl, U. G. (2016). *ROSA---a fast extension of partial least squares regression for multiblock data analysis*. Journal of Chemometrics 30(11), 651--662. DOI [10.1002/cem.2824](https://doi.org/10.1002/cem.2824).

### Mathematical principle

ROSA is a forward-greedy multi-block PLS: at each component extraction step, it tries one new component from **every block** and keeps the block whose new component most reduces residual variance in $\mathbf{y}$. The component sequence is therefore data-driven rather than pre-specified by the user.

This auto-attribution makes ROSA a strong default when the analyst has no prior on which block matters most: the block budget is allocated dynamically. ROSA is also much faster than SO-PLS for large block counts because it adds one component per iteration rather than refitting an inner PLS per block.

Output includes the **block-attribution vector** — the sequence of block indices selected — which is the main interpretive artefact: it tells you which block contributed which component, in order.

### Appropriate uses

Response-oriented sequential extraction across blocks when each component should be assigned to a contributing block.

### Limits and validation

Greedy block selection and block scaling can change the extraction order and the resulting interpretation.

The stock R reference is `multiblock::rosa(canonical = TRUE)` 0.8.10. Direct and SDK qualification covers one and two components on tall normal and wide Student-t designs with a single response. The R recipe preserves the binary32 calibration targets of the paired SDK fit. The results table reports the relative RMSE of the held-out predictions.

For multiple responses the R package subtracts `rep(colMeans(y), nrow(y))` from the column-major response matrix. This cycles through the means within each column. The NumPy analytical control centers each response by its own mean.

### Implementation

`n4m_estimators_rosa_fit`. Reference: CRAN `multiblock 0.8.10`.

### Sources and provenance

Current implementation: [cpp/src/core/extra_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/extra_pls.cpp).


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