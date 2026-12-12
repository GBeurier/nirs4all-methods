# `irf_select` — Interval Random Frog (IRF) selection

_Group_: **Variable selector** · _Registry tolerance_: `0.0`
 · _Parity reference_: **published reference, recorded draws** (libPLS 1.95 irf)

## Description

Interval Random Frog

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `n_components` | `int` | `10` | current public binding signature |
| `pretreatment` | `str` | `'center'` | current public binding signature |
| `n_iterations` | `int` | `1000` | current public binding signature |
| `window_size` | `int` | `10` | current public binding signature |
| `initial_intervals` | `int` | `20` | current public binding signature |
| `seed` | `int` | `0` | current public binding signature |

## Explanations

### Bibliographic source

Yun, Y.-H. et al. (2013). *An efficient method of wavelength interval selection based on random frog for multivariate spectral calibration*. Spectrochimica Acta Part A 111, 31--36. DOI [10.1016/j.saa.2013.03.083](https://doi.org/10.1016/j.saa.2013.03.083). The shipped libPLS-compatible path may differ in details; it is not the random-forest IRF of Basu et al.

### Mathematical principle

IRF partitions the ordered variables into sliding intervals, uses absolute PLS coefficients to score them, and proposes random changes to the active interval subset. Cross-validated RMSE accepts or rejects proposals and selection frequencies summarize the sampled chain.

### Appropriate uses

Searching contiguous wavelength intervals with random-frog proposals and a PLS cross-validation objective.

### Limits and validation

IRF here means Interval Random Frog: it uses no random forest or interaction-aware tree importance, and depends on interval width and chain mixing.

### Implementation

`cpp/src/core/irf_selection.cpp` contains no decision trees or random-forest feature importance. Interval width, proposal count, seed, and chain mixing determine the frequency estimates.

### Sources and provenance

Current implementation: [cpp/src/core/irf_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/irf_selection.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_feature_selection_irf_select_v2`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L207) · [`n4m_feature_selection_irf_select`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L537). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.feature_selection.wrapper import IRF
```

Source signature: `IRF(*, n_components: int = 10, pretreatment: str = 'center', n_iterations: int = 1000, window_size: int = 10, initial_intervals: int = 20, seed: int = 0)` ([`n4m/_impl/selection.py`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/selection.py#L836)).

**R (source-verified):** [`irf_select(X, Y, n_components = 10L, pretreatment = c("center", "autoscaling"), n_iterations = 1000L, window_size = 10L, initial_intervals = 20L, seed = 0L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/methods_extra.R).

```r
library(n4m)
result <- irf_select(X, Y)
```

**MATLAB / Octave (source-verified):** [`irf_select(X, Y, n_components, pretreatment, n_iterations, window_size, ... initial_intervals, seed)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/irf_select.m).

The source signature has additional required inputs, so no example call is fabricated.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **Primary** — libPLS 1.95 irf (GNU Octave, authors-code): libPLS 1.95 irf.m (Y.-H. Yun, first author of Yun et al. 2013), GNU Octave 10.3; randperm/randn/rand recorded. Native output compared with the recorded reference draws injected.

- **Secondary** — libPLS::irf (GNU Octave) · `known-divergence` · measured in the campaign: The primary's own irf.m on its own Octave random stream seeded from the case seed, with the earlier fixed-width wrapper (union of the top_k ranked windows); its chain is another realisation, not replayed on the native draws.

- **Secondary** — auswahl::IntervalRandomFrog (Python) · `known-divergence` · measured in the campaign: auswahl IntervalRandomFrog selects a fixed number of intervals by selection frequency, scores its proposals by its own internal cross-validation and draws them from a NumPy RandomState; irf.m chooses the union by RMSECV.

- **Secondary** — pls::simpls.fit (_IrfPathPlsReference) (R) · `known-divergence` · measured in the campaign: Former primary, composed from pls::simpls.fit: it restated the pre-2.29 native (fixed component count, three-fold plan, union of the top_k ranked windows), not irf.m.

- **Parity evidence** — Selected variables equal; every compared trace within absolute tolerance 1e-12 plus relative tolerance 1e-10. `benchmarks/cross_binding/tests/test_selector_irf_published.py:test_irf_primary`; protocol in [selector published references](../parity/selector_published_references.md). Timings and the per-case comparison are in the anchored campaign.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)