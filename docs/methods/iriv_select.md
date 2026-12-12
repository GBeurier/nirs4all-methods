# `iriv_select` — IRIV — Iteratively Retaining Informative Variables

_Group_: **Variable selector** · _Registry tolerance_: `0.0`
 · _Parity reference_: **published reference, recorded draws** (libPLS 1.95 iriv)

## Description

Iteratively Retains Informative Variables

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `n_components` | `int` | `10` | current public binding signature |
| `n_folds` | `int` | `5` | current public binding signature |
| `pretreatment` | `str` | `'center'` | current public binding signature |
| `seed` | `int` | `0` | current public binding signature |

## Explanations

### Bibliographic source

Yun, Y. H., Wang, W. T., Tan, M. L., Liang, Y. Z., Li, H. D., Cao, D. S., Lu, H. M. & Xu, Q. S. (2014). *A strategy that iteratively retains informative variables for selecting optimal variable subset in multivariate calibration*. Analytica Chimica Acta 807, 36–43. Verified primary link: [https://doi.org/10.1016/j.aca.2013.11.032](https://doi.org/10.1016/j.aca.2013.11.032).

### Mathematical principle

IRIV classifies each variable into four categories at each iteration: **strongly informative**, **weakly informative**, **uninformative**, **interfering**. The first two are retained, the last two eliminated. Iteration continues until no further interfering variables remain.

Categories are determined by Monte-Carlo subset analysis with a permutation-based reference distribution: each variable's CV-RMSE contribution distribution is compared against the distribution under random subset inclusion. This four-way classification is more nuanced than single-threshold methods and tends to handle correlated predictors well (correlated features can both be 'weakly informative').

### Appropriate uses

Iteratively comparing variable subsets to classify informative and interfering wavelengths.

### Limits and validation

Repeated random subset tests are stochastic and computationally expensive; significance labels depend on the sampled combinations.

### Implementation

`n4m_feature_selection_iriv_select`.

### Sources and provenance

Current implementation: [cpp/src/core/iriv_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/iriv_selection.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_feature_selection_iriv_select_v2`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L513) · [`n4m_feature_selection_iriv_select`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L525). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.feature_selection.wrapper import IRIV
```

Source signature: `IRIV(*, n_components: int = 10, n_folds: int = 5, pretreatment: str = 'center', seed: int = 0)` ([`n4m/_impl/selection.py`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/selection.py#L811)).

**R (source-verified):** [`iriv_select(X, Y, n_components = 10L, n_folds = 5L, pretreatment = c("center", "autoscaling"), seed = 0L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/methods_extra.R).

```r
library(n4m)
result <- iriv_select(X, Y)
```

**MATLAB / Octave (source-verified):** [`iriv_select(X, Y, n_components, n_folds, pretreatment, seed)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/iriv_select.m).

The source signature has additional required inputs, so no example call is fabricated.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **Primary** — libPLS 1.95 iriv (GNU Octave, authors-code): libPLS 1.95 iriv.m (Y.-H. Yun, first author of Yun et al. 2014), GNU Octave 10.3 with statistics 1.7.7 ranksum; randperm recorded. Native output compared with the recorded reference draws injected.

- **Secondary** — libPLS::iriv (GNU Octave) · `known-divergence` · measured in the campaign: The primary's own iriv.m on its own Octave random stream seeded from the case seed; its binary matrices are another realisation, not replayed on the native draws.

- **Secondary** — pls::simpls.fit (_IrivPathPlsReference) (R) · `known-divergence` · measured in the campaign: Former primary, composed from pls::simpls.fit: it restated the pre-2.29 native (fixed component count, bounded rounds, at most eight binary-matrix redraws, no backward elimination), not iriv.m.

- **Parity evidence** — Selected variables equal; every compared trace within absolute tolerance 1e-12 plus relative tolerance 1e-10. `benchmarks/cross_binding/tests/test_selector_iriv_published.py:test_iriv_libpls`; protocol in [selector published references](../parity/selector_published_references.md). Timings and the per-case comparison are in the anchored campaign.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)