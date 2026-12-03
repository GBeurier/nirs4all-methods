# `emcuve_select` — EMCUVE — Ensemble MC-UVE

_Group_: **Variable selector** · _Registry tolerance_: `0.0`

## Description

EMCUVE ensemble MC-UVE (§18 Phase 5n)

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `n_components` | `int` | `2` | current public binding signature |
| `noise_features` | `int` | `50` | current public binding signature |
| `noise_seed` | `int` | `0` | current public binding signature |
| `n_ensembles` | `int` | `10` | current public binding signature |
| `vote_threshold` | `float` | `0.5` | current public binding signature |
| `n_folds` | `int` | `3` | current public binding signature |

## Explanations

### Bibliographic source

Han, Q.-J., Wu, H.-L., Cai, C.-B., Xu, L. & Yu, R.-Q. (2008). *An ensemble of Monte Carlo uninformative variable elimination for wavelength selection*. Analytica Chimica Acta 612(2), 121–125. https://doi.org/10.1016/j.aca.2008.02.032 — extends the MC-UVE procedure of Cai et al. (2008) (`stability_select`) by aggregating independent MC-UVE rounds through a vote rule.

### Mathematical principle

Run multiple independent MC-UVE rounds with different seeds, threshold each independently, then **vote** across rounds: a feature is selected if it survives thresholding in a majority of rounds. Robust against single-round instability caused by particular bootstrap samples.

The voting rule has a free parameter (majority threshold); the default of $\lceil R/2 \rceil$ is the median-style majority. Stricter thresholds give smaller but more reliable subsets.

### Appropriate uses

Combining Monte Carlo coefficient stability with UVE-style elimination for wavelength screening.

### Limits and validation

Noise-variable and resampling choices set the effective cutoff; stochastic stability is not evidence of mechanistic relevance.

### Implementation

`n4m_feature_selection_emcuve_select`.

### Sources and provenance

Current implementation: [cpp/src/core/emcuve_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/emcuve_selection.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_feature_selection_emcuve_select`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L311). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.feature_selection.wrapper import EMCUVE
```

Source signature: `EMCUVE(*, n_components: int = 2, noise_features: int = 50, noise_seed: int = 0, n_ensembles: int = 10, vote_threshold: float = 0.5, n_folds: int = 3)` ([`n4m/_impl/selection.py`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/selection.py#L674)).

**R (source-verified):** [`emcuve_select(X, Y, n_components, noise_features = NULL, noise_seed = 0L, n_ensembles = 5L, vote_threshold = 0.5)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/methods_extra.R).

The source signature has additional required inputs, so no example call is fabricated.

**MATLAB / Octave (source-verified):** [`emcuve_select(X, Y, n_components, noise_features, noise_seed, ... n_ensembles, vote_threshold)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/emcuve_select.m).

The source signature has additional required inputs, so no example call is fabricated.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **`ref.r_pls`** (R · r) — `pls` 2.8.5 · exact selected-variable set (Jaccard = 1) — R pls::simpls.fit with common calibration folds and SplitMix64 noise for each UVE member. Features at or above the vote cutoff survive.

- 📐 **`ref.r_plsvarsel`** (R · plsvarsel) — `plsVarSel` 0.10.0 · diagnostic comparison — R `plsVarSel::mcuve_pls` repeated N times with different seeds, then vote-aggregated. Same algorithm family as pls4all's EMCUVE. RNGs differ; mask metric ~0=perfect.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)