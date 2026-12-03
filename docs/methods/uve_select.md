# `uve_select` — UVE — Uninformative Variable Elimination

_Group_: **Variable selector** · _Registry tolerance_: `0.0`

## Description

UVE noise-thresholded selection (§18 Phase 5d)

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `n_components` | `int` | `2` | current public binding signature |
| `noise_features` | `int` | `50` | current public binding signature |
| `noise_seed` | `int` | `0` | current public binding signature |
| `min_features` | `int \| None` | `None` | current public binding signature |

## Explanations

### Bibliographic source

Centner, V., Massart, D. L., de Noord, O. E., de Jong, S., Vandeginste, B. M. & Sterna, C. (1996). *Elimination of uninformative variables for multivariate calibration*. Analytical Chemistry 68(21), 3851–3858. Verified primary link: [https://doi.org/10.1021/ac960321m](https://doi.org/10.1021/ac960321m).

### Mathematical principle

UVE introduces a clever threshold: augment $\mathbf{X}$ with $p$ columns of **deterministic artificial noise** (unit-variance Gaussian, fixed seed), fit a PLS on the augmented $[\mathbf{X}, \mathbf{X}_{\mathrm{noise}}]$, then compute MC-UVE stability ratios for *all* columns. The noise columns establish a baseline distribution of stabilities under the null hypothesis 'this column contributes nothing'. Any real feature whose stability falls below the maximum stability of the noise columns is eliminated.

The threshold is therefore data-adaptive — it tightens automatically as $n$ grows (noise stabilities concentrate) and relaxes when the SNR is low. UVE is the canonical starting point for any chemometrics paper proposing a new selector; everything since is benchmarked against it.

### Appropriate uses

Eliminating variables whose PLS coefficient stability is no better than injected noise variables.

### Limits and validation

Results depend on resampling, noise construction, and scaling; UVE must be rerun inside each validation fold.

### Implementation

`n4m_feature_selection_uve_select`. Reference: R `plsVarSel`.

### Sources and provenance

Current implementation: [cpp/src/core/uve_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/uve_selection.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_feature_selection_uve_select`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L104). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.feature_selection.wrapper import UVE
```

Source signature: `UVE(*, n_components: int = 2, noise_features: int = 50, noise_seed: int = 0, min_features: int | None = None)` ([`n4m/_impl/selection.py`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/selection.py#L154)).

**R (source-verified):** [`uve_select(X, Y, n_components, noise_features = NULL, noise_seed = 0L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/methods_extra.R).

The source signature has additional required inputs, so no example call is fabricated.

**MATLAB / Octave (source-verified):** [`uve_select(X, Y, n_components, noise_features, noise_seed)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/uve_select.m).

The source signature has additional required inputs, so no example call is fabricated.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **`ref.r_pls`** (R · r) — `pls` 2.8.5 · exact selected-variable set (Jaccard = 1) — R pls::simpls.fit with common calibration folds and SplitMix64 noise. Real variables must exceed the most stable sample-standardized noise column.

- 📐 **`ref.r_plsvarsel`** (R · plsvarsel) — `plsVarSel` 0.10.0 · diagnostic comparison — R `plsVarSel::mcuve_pls` with a noise threshold — UVE elimination of low-stability features.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)