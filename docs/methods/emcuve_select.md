# `emcuve_select` — EMCUVE — Ensemble MC-UVE

_Group_: **Variable selector** · _Registry tolerance_: `0.0` · [Qualification](#qualification)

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
| `n_folds` | `int` | `3` | current public binding signature |

## Explanations

### Bibliographic source

Han, Q.-J., Wu, H.-L., Cai, C.-B., Xu, L. & Yu, R.-Q. (2008). *An ensemble of Monte Carlo uninformative variable elimination for wavelength selection*. Analytica Chimica Acta 612(2), 121–125. Verified primary link: [https://doi.org/10.1016/j.aca.2008.02.032](https://doi.org/10.1016/j.aca.2008.02.032). UVE: Centner, V., Massart, D. L., de Noord, O. E., de Jong, S., Vandeginste, B. M. & Sterna, C. (1996). *Elimination of uninformative variables for multivariate calibration*. Analytical Chemistry 68(21), 3851–3858. Verified primary link: [https://doi.org/10.1021/ac960321m](https://doi.org/10.1021/ac960321m).

### Mathematical principle

EMCUVE runs `n_ensembles` UVE members, each with its own artificial variables (`noise_scale` · U(0, 1), as UVE). The vote frequency of a variable is the fraction of members that keep it; the variables with a frequency of at least `vote_threshold` are selected, ordered by frequency and then by mean stability.

### Appropriate uses

Voting over an ensemble of UVE runs, each with its own artificial variables, for a more stable wavelength screen.

### Limits and validation

Members inherit the UVE cutoff caveats; the vote threshold sets the subset size, and stability is not evidence of mechanistic relevance.

### Implementation

Each member receives its own record of artificial variables. The native kernel returns vote frequencies and mean stability in addition to the selected support.

### Sources and provenance

Current implementation: [cpp/src/core/emcuve_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/emcuve_selection.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_feature_selection_emcuve_select_v2`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L397) · [`n4m_feature_selection_emcuve_select`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L709). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.feature_selection.wrapper import EMCUVE
```

Source signature: `EMCUVE(*, n_components: int = 2, noise_features: int = 0, noise_scale: float = 1e-10, noise_seed: int = 0, n_ensembles: int = 10, vote_threshold: float = 0.5, n_folds: int = 3)` ([`n4m/_impl/selection.py`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/selection.py#L751)).

**R (source-verified):** [`emcuve_select(X, Y, n_components = 2L, noise_features = 0L, noise_scale = 1e-10, noise_seed = 0L, n_ensembles = 10L, vote_threshold = 0.5)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/methods_extra.R).

```r
library(n4m)
result <- emcuve_select(X, Y)
```

**MATLAB / Octave (source-verified):** [`emcuve_select(X, Y, n_components, noise_features, noise_scale, noise_seed, ... n_ensembles, vote_threshold)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/emcuve_select.m).

The source signature has additional required inputs, so no example call is fabricated.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- Qualification is declared in the method's qualification section.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

## Qualification

No published implementation verified for this ensemble UVE procedure.

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)