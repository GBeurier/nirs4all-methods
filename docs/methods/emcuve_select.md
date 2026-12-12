# `emcuve_select` — EMCUVE — Ensemble MC-UVE

_Group_: **Variable selector** · _Registry tolerance_: `0.0`
 · [Qualification](#qualification)

## Description

EMCUVE ensemble MC-UVE

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `n_components` | `int` | `2` | current public binding signature |
| `noise_features` | `int` | `0` | current public binding signature |
| `noise_scale` | `float` | `1e-10` | current public binding signature |
| `noise_seed` | `int` | `0` | current public binding signature |
| `n_ensembles` | `int` | `10` | current public binding signature |
| `vote_threshold` | `float` | `0.5` | current public binding signature |
| `sample_size` | `int` | `0` | current public binding signature |
| `n_runs` | `int` | `100` | current public binding signature |
| `threshold_mode` | `int` | `0` | current public binding signature |

## Explanations

### Bibliographic source

Han, Q.-J., Wu, H.-L., Cai, C.-B., Xu, L. & Yu, R.-Q. (2008). *An ensemble of Monte Carlo uninformative variable elimination for wavelength selection*. Analytica Chimica Acta 612(2), 121–125. Verified primary link: [https://doi.org/10.1016/j.aca.2008.02.032](https://doi.org/10.1016/j.aca.2008.02.032). UVE: Centner, V., Massart, D. L., de Noord, O. E., de Jong, S., Vandeginste, B. M. & Sterna, C. (1996). *Elimination of uninformative variables for multivariate calibration*. Analytical Chemistry 68(21), 3851–3858. Verified primary link: [https://doi.org/10.1021/ac960321m](https://doi.org/10.1021/ac960321m).

### Mathematical principle

Each of K members adds p artificial columns by default, drawing entries uniformly from [0, noise_scale] with noise_scale=1e-10. Fit centred, unscaled PLS with A components on N independent subsets of M distinct calibration rows. For each coefficient, divide the mean across fits by the sample standard deviation (N - 1). A zero coefficient throughout scores zero and a constant nonzero coefficient scores signed infinity. The literal Eq. 4 cutoff is abs(max(signed artificial reliability)). Choose threshold_mode=max_abs to take max(abs(artificial reliability)), the other reading of the cutoff. With multiple targets, each real feature uses the largest absolute reliability across targets and the artificial cutoff pools all targets. A member keeps features meeting its cutoff. Select features with at least rho * K votes, ordered by vote frequency then mean absolute reliability. Set A, M, N, K and rho through n_components, sample_size, n_runs, n_ensembles and vote_threshold. With sample_size=0, M is the larger of A + 1 and three quarters of the calibration rows rounded down. Han et al. used N=100 and K=500 with M from 7 to 20 and rho from 0.2 to 0.8.

### Appropriate uses

Screening wavelengths by aggregating stability votes from independent Monte Carlo calibration runs.

### Limits and validation

A tiny positive vote threshold takes the union of member selections. Features receiving zero votes remain excluded.

### Implementation

The generic draws input takes N records of M distinct zero-based calibration row indices, then one row-major record of rows times noise_features uniforms, for each of the K members. Without records, SplitMix64 starts at noise_seed. The kernel reports vote frequencies, mean absolute real reliability and each member cutoff.

### Sources and provenance

Current implementation: [cpp/src/core/emcuve_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/emcuve_selection.cpp).

## Qualification

No published implementation verified for the Han et al. ensemble procedure.

- Secondary: plsVarSel::mcuve_pls 0.10.0 (`known-divergence`). The package runs a single MCUVE stage with unit-range noise, per-subset LOO component selection, a strict max(abs(noise reliability)) cutoff and a top-component fallback.

The aligned stage has equal support and max absolute 1.40e-12, max relative 1.06e-14 (atol 1e-12 + rtol 1e-10). Under the Han defaults the numeric outputs diverge.
`benchmarks/cross_binding/tests/test_emcuve_stage.py:test_emcuve_loo_stage_matches_plsvarsel_on_aligned_policy`


### API and bindings

**C ABI (ABI 2):** [`n4m_feature_selection_emcuve_select_v2`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L407) · [`n4m_feature_selection_emcuve_select`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L721). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.feature_selection.wrapper import EMCUVE
```

Source signature: `EMCUVE(*, n_components: int = 2, noise_features: int = 0, noise_scale: float = 1e-10, noise_seed: int = 0, n_ensembles: int = 10, vote_threshold: float = 0.5, sample_size: int = 0, n_runs: int = 100, threshold_mode: int = 0)` ([`n4m/_impl/selection.py`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/selection.py#L751)).

**R (source-verified):** [`emcuve_select(X, Y, n_components = 2L, noise_features = 0L, noise_scale = 1e-10, noise_seed = 0L, n_ensembles = 10L, vote_threshold = 0.5, sample_size = 0L, n_runs = 100L, threshold_mode = c("abs_max", "max_abs"))`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/methods_extra.R).

```r
library(n4m)
result <- emcuve_select(X, Y)
```

**MATLAB / Octave (source-verified):** [`emcuve_select(X, Y, n_components, noise_features, noise_scale, noise_seed, ... n_ensembles, vote_threshold, sample_size, n_runs, threshold_mode)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/emcuve_select.m).

The source signature has additional required inputs, so no example call is fabricated.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- Qualification is declared in the method's qualification section.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)