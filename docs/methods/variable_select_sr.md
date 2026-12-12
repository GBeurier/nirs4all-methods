# `variable_select_sr` — Selectivity Ratio

_Group_: **Variable selector** · _Registry tolerance_: `0.0`

## Description

Selectivity-Ratio top-k

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `n_components` | `int` | `4` | registry benchmark cell value |
| `top_k` | `int` | `10` | registry benchmark cell value |

## Explanations

### Bibliographic source

Rajalahti, T., Arneberg, R., Berven, F. S., Myhr, K.-M., Ulvik, R. J. & Kvalheim, O. M. (2009). *Biomarker discovery in mass spectral profiles by means of selectivity ratio plot*. Chemometrics and Intelligent Laboratory Systems 95(1), 35–48. Verified primary link: [https://doi.org/10.1016/j.chemolab.2008.08.004](https://doi.org/10.1016/j.chemolab.2008.08.004).

### Mathematical principle

Rajalahti target projection projects centred X onto the score from the normalized regression coefficient vector. Each variable is ranked by its explained energy divided by its residual energy in that projection.

### Appropriate uses

Ranking variables by selectivity ratio to favour explained target-related variance over residual variance.

### Limits and validation

Scores depend on the fitted latent model and preprocessing; collinearity can distribute signal over neighbouring bands.

### Implementation

`n4m_feature_selection_variable_select_rank` with metric=SR.

### Sources and provenance

Current implementation: [cpp/src/core/variable_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/variable_selection.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_feature_selection_variable_select_rank`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L81). Use the linked public header for the exact signature, configuration, and result handles.

**Python:** no current AST-verified public `n4m` re-export was found for this method. The linked C ABI above is the documented surface in this checkout.

**R:** no current source-verified entry point was found for this catalog method.

**MATLAB / Octave:** no current source-verified entry point was found for this catalog method.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **`ref.r_pls`** (R · r) — `pls` 2.8.5 · exact selected-variable set (Jaccard = 1) — R pls::simpls.fit regression vector b: the centred X is projected on w = b / ||b||, and SR is the explained over the residual column energy of that one-component target projection (largest over target columns).

- 📐 **`ref.r_plsvarsel`** (R · plsvarsel) — `plsVarSel` 0.10.0 · diagnostic comparison — R `plsVarSel::SR` target-projection selectivity ratio (Rajalahti et al. 2009) on a fitted `pls::plsr` model and the column-centred X it was fitted on. Top-k indices.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)