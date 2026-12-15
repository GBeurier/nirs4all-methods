# `so_pls` — Sequential and Orthogonalised PLS (SO-PLS)

_Group_: **Multi-block / cross-modal** · _Registry tolerance_: `1e-06`
 · _Parity reference_: **published reference, recorded draws** (multiblock::sopls)

## Description

SO-PLS — Sequential & Orthogonalized multi-block PLS (§17)

> **Registry note** — R `multiblock::sopls 0.8.10` (Næs et al. 2011) canonical SO-PLS via fit$fitted at the full (k1,..,kB) slice. pls4all's NIPALS-based SO-PLS matches to ~1e-13.

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `n_components_per_block` | `int_array` | `required` | Per-block latent-component budget (one int per block). |

### Presets

`preset="<id>"` applies the values below. Fixed values are the package's conventions; an explicit other value is refused. Defaults are package argument defaults that an explicit value overrides. An explicit value equal to the catalog default counts as unset under a preset; use `preset="none"` to run with explicit options only.

| Preset | Reference | Fixed | Defaults |
|---|---|---|---|
| `multiblock_0_8_10` | multiblock 0.8.10 predict.sopls pools active block cross-products for every component | `prediction_basis=pooled` | — |

## Explanations

### Bibliographic source

Næs, T., Tomic, O., Mevik, B.-H. & Martens, H. (2011). *Path modelling by sequential PLS regression*. Journal of Chemometrics 25(1), 28–40. DOI [10.1002/cem.1357](https://doi.org/10.1002/cem.1357). Reference package: Liland, K. H. (2025). *multiblock: Multiblock Data Fusion in Statistics and Machine Learning*. R package version 0.8.10, <https://CRAN.R-project.org/package=multiblock>. The article record was checked against Crossref (online 2010-12-29, issue 25(1) of January 2011); the package citation is the output of R `citation("multiblock")`.

### Mathematical principle

The blocks are processed in the order given. Y and every block are centred on the calibration rows; there is no scaling and there are no block weights. Block $b$ is first orthogonalised against every score vector $\mathbf t_a$ extracted from the previous blocks, $\mathbf X_b^{\perp}=\mathbf X_b-\sum_a\mathbf t_a(\mathbf t_a^\top\mathbf X_b)/(\mathbf t_a^\top\mathbf t_a)$. A PLS2 regression with $k_b$ components, fitted on all response columns together (NIPALS components whose weight is the dominant left singular vector of the current $\mathbf X_b^{\perp\top}\mathbf Y$, computed exactly), then relates $\mathbf X_b^{\perp}$ to the current response residual, and its fitted contribution $\mathbf T_b\operatorname{diag}(\mathbf b)\mathbf Q^\top$ is subtracted from the residual before the next block. A block with $k_b=0$ contributes nothing. The coefficients of each block are composed with its accumulated orthogonalisation map, so the predictor is affine over the concatenated centred columns, $\hat{\mathbf y}=\bar{\mathbf y}+(\mathbf x-\bar{\mathbf x})\mathbf B$. The allocation $(k_1,\dots,k_B)$ is an input, and the block order changes the result because each block is judged only on what the previous blocks left unexplained.

### Appropriate uses

Sequential modelling of ordered data blocks after orthogonalizing each new block against previous block scores.

### Limits and validation

Results depend on block order and component allocation; validation must repeat the complete sequential procedure (block order and every per-block component count) inside each training fold. The component allocation is an input; the native routine does not select it.

Primary: R `multiblock::sopls` 0.8.10 on calibration fitted values. Eight cases with one or two responses and four block allocations pass (max absolute 3.1e-14). Secondary R `rchemo::soplsr` 0.1.4 with centered blocks and the same allocations passes all eight held-out cases (max absolute 7.4e-15). Stock `predict.sopls` differs from its own calibration fit by up to 0.791 in the replay. See the discrepancy register and `benchmarks/cross_binding/model_references/multiblock.py`.

### Implementation

`n4m_estimators_so_pls_fit` (`fit_so_pls` in `cpp/src/core/multiblock_extensions.cpp`; Python role `n4m.roles.SOPLS`). Parameter: `n_components_per_block`, an integer array with one non-negative entry per block, and the fit input `blocks` with the ordered block widths. Each component weight is the dominant left singular vector of the block cross-product (one-sided Jacobi SVD), the converged NIPALS PLS2 weight. The result holds the coefficients over the concatenated blocks, the per-block rows `block_coefficients_<b>`, `x_mean`, `y_mean` and the in-sample predictions.

### Sources and provenance

Current implementation: [cpp/src/core/multiblock_extensions.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/multiblock_extensions.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_estimators_so_pls_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimators/multiblock.h#L54). Use the linked public header for the exact signature, configuration, and result handles.

**Python:** no current AST-verified public `n4m` re-export was found for this method. The linked C ABI above is the documented surface in this checkout.

**R (source-verified):** [`so_pls_fit(X, Y, block_sizes, n_components_per_block)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/methods_extra.R).

The source signature has additional required inputs, so no example call is fabricated.

**MATLAB / Octave (source-verified):** [`so_pls(X, Y, n_components_per_block, block_sizes)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/so_pls.m).

The source signature has additional required inputs, so no example call is fabricated.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **Primary** — multiblock::sopls (R, authors-code): multiblock 0.8.10 sopls$fitted qualifies the calibration domain. See benchmarks/cross_binding/model_references/multiblock.py.. The native and published calls use the same calibration matrix.

- **Secondary** — rchemo::soplsr (R) · `equivalent-on-domain` · measured in the campaign: Held-out prediction, one or two responses, unweighted, mean-centered blocks and fixed component allocations.

- **Secondary** — R multiblock::predict.sopls (held-out rows) (R) · `known-divergence` · measured in the campaign: multiblock 0.8.10 predict.sopls fails to reproduce its fitted model on the calibration rows. See sopls-multiblock-predict-calibration in parity/discrepancy_register.json.

- 📐 **`ref.r_multiblock`** (R · r) — `multiblock` 0.8.10 · strict (rmse_rel ≤ 1e-06) — R `multiblock::sopls 0.8.10` (Næs et al. 2011) canonical SO-PLS — in-sample fitted values via fit$fitted at the full (k1,..,kB) slice match pls4all's canonical NIPALS SO-PLS to ~1e-15 in centered space.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)