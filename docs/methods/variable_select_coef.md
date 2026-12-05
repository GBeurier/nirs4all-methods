# `variable_select_coef` — Coefficient-magnitude selection

_Group_: **Variable selector** · _Registry tolerance_: `0.0`

## Description

|Coef| top-k selection

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `n_components` | `int` | `4` | registry benchmark cell value |
| `top_k` | `int` | `10` | registry benchmark cell value |

## Explanations

### Bibliographic source

Martens, H. & Næs, T. (1989). *Multivariate Calibration*, §5. — the simplest ranking baseline. Verified primary catalogue: [https://search.worldcat.org/title/Multivariate-calibration/oclc/19847282](https://search.worldcat.org/title/Multivariate-calibration/oclc/19847282).

### Mathematical principle

Rank features by the absolute magnitude of their PLS regression coefficient $|b_j|$ in the original feature scale. Pick the top-$k$ as the selected subset.

This is the simplest possible PLS variable selector. It is biased — features with large variance get smaller coefficients for the same predictive effect — so it should usually be applied after autoscaling to remove the variance-induced bias. Once autoscaled, $|b_j|$ ranks features by their **standardised partial effect on $y$**, which is statistically meaningful.

Useful as a sanity-check baseline against more sophisticated selectors. If a complex method does not beat coefficient-magnitude selection, it is probably over-engineered.

### Appropriate uses

Screening variables by fitted PLS coefficient magnitude when a compact linear predictor is desired.

### Limits and validation

Coefficient magnitude depends on variable scaling and is unstable among correlated wavelengths.

### Implementation

`n4m_feature_selection_variable_select_rank` with metric=COEF.

### Sources and provenance

Current implementation: [cpp/src/core/variable_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/variable_selection.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_feature_selection_variable_select_rank`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L74). Use the linked public header for the exact signature, configuration, and result handles.

**Python:** no current AST-verified public `n4m` re-export was found for this method. The linked C ABI above is the documented surface in this checkout.

**R:** no current source-verified entry point was found for this catalog method.

**MATLAB / Octave:** no current source-verified entry point was found for this catalog method.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **`ref.r_pls`** (R · r) — `pls` 2.8.5 · exact selected-variable set (Jaccard = 1) — R pls::simpls.fit; rank each feature by its largest absolute coefficient across the target columns.

- 📐 **`ref.r_plsvarsel`** (R · plsvarsel) — `plsVarSel` 0.10.0 · diagnostic comparison — R `plsVarSel::RC` (absolute regression coefficient of the first response) on the matched `pls::simpls.fit` of the canonical coefficient ranking; top k and tie-break are shared harness code.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)