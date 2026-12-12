# `shaving_select` — Shaving (recursive elimination)

_Group_: **Variable selector** · _Registry tolerance_: `0.0`
 · _Parity reference_: **published reference, recorded draws** (plsVarSel 0.10.0 shaving)

## Description

Repeated shaving of variables

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `n_components` | `int` | `10` | current public binding signature |
| `method` | `str` | `'SR'` | current public binding signature |
| `prop` | `float` | `0.2` | current public binding signature |
| `min_left` | `float` | `2.0` | current public binding signature |
| `comp_type` | `str` | `'CV'` | current public binding signature |
| `n_segments` | `int` | `10` | current public binding signature |
| `seed` | `int` | `0` | current public binding signature |

## Explanations

### Bibliographic source

Mehmood, T., Liland, K. H., Snipen, L. & Sæbø, S. (2012). *A review of variable selection methods in Partial Least Squares Regression*. Chemometrics and Intelligent Laboratory Systems 118, 62–69. DOI [10.1016/j.chemolab.2012.07.010](https://doi.org/10.1016/j.chemolab.2012.07.010).

Mehmood, T., Sæbø, S. & Liland, K. H. (2020). *Comparison of variable selection methods in partial least squares regression*. Journal of Chemometrics 34(6), e3226. DOI [10.1002/cem.3226](https://doi.org/10.1002/cem.3226).

### Mathematical principle

Repeated shaving of variables, as R plsVarSel `shaving` (Mehmood et al. 2012, 2020). At each step a kernel PLS model is cross-validated, with components chosen by CV or fixed. The variables are ranked by the filter: selectivity ratio on raw X, VIP, |loading weights| or |regression coefficients| (sMC is refused). The max(1, round(prop * left)) lowest are removed until `min_left` remain, a fraction of the columns when below 1. The subset at the last minimum CV RMSE is selected. The direct C signature is (X, Y, n_components, method, prop, min_left, comp_type, n_segments, seed): the seed draws the random CV segments, and the role adapter also takes `fold_ids`.

### Appropriate uses

Backward elimination of low-importance wavelengths to trace a nested sequence of compact PLS models.

### Limits and validation

Removed variables cannot re-enter and correlated importance rankings are unstable; subset choice can overfit CV.

The primary is R plsVarSel 0.10.0 `shaving` (pls 2.8-5), written by the method authors; there is no secondary. All 62 deterministic lane cases match exact supports and traces with the reference's recorded draws injected through the `draws` fit input (atol 1e-12 + rtol 1e-10; maximum absolute 9.99e-16). The ABI 2.28 symbol refuses. See the [published selector protocol](../parity/selector_published_references.md#deterministic-selectors).

### Implementation

The native implementation is in `cpp/src/core/shaving_selection.cpp`.

### Sources and provenance

Current implementation: [cpp/src/core/shaving_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/shaving_selection.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_feature_selection_shaving_select_v2`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L324) · [`n4m_feature_selection_shaving_select`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L755). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.feature_selection.wrapper import Shaving
```

Source signature: `Shaving(*, n_components: int = 10, method: str = 'SR', prop: float = 0.2, min_left: float = 2.0, comp_type: str = 'CV', n_segments: int = 10, seed: int = 0)` ([`n4m/_impl/selection.py`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/selection.py#L461)).

**R (source-verified):** [`shaving_select(X, Y, n_components = 10L, method = 0L, prop = 0.2, min_left = 2.0, comp_type = 0L, n_segments = 10L, seed = 0L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/methods_extra.R).

```r
library(n4m)
result <- shaving_select(X, Y)
```

**MATLAB / Octave (source-verified):** [`shaving_select(X, Y, n_components, method, prop, min_left, comp_type, ... n_segments, seed)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/shaving_select.m).

The source signature has additional required inputs, so no example call is fabricated.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **Primary** — plsVarSel 0.10.0 shaving (R, established-package): R plsVarSel 0.10.0 (Liland, Mehmood, Sæbø) on pls 2.8-5, R 4.3.3: shaving, its random cross-validation segments (base::sample) recorded and injected. Native output compared with the recorded reference draws injected.

- **Parity evidence** — Selected variables equal; every compared trace within absolute tolerance 1e-12 plus relative tolerance 1e-10. `benchmarks/cross_binding/tests/test_selector_plsvarsel_published.py:test_plsvarsel_primary`; protocol in [selector published references](../parity/selector_published_references.md). Timings and the per-case comparison are in the anchored campaign.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)