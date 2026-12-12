# `rep_select` — REP-PLS — Regularized elimination procedure

_Group_: **Variable selector** · _Registry tolerance_: `0.0`
 · _Parity reference_: **published reference, recorded draws** (plsVarSel::rep_pls)

## Description

REP-PLS repeated coefficient pruning

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `n_components` | `int` | `10` | current public binding signature |
| `ratio` | `float` | `0.75` | current public binding signature |
| `vip_threshold` | `float` | `1.0` | current public binding signature |
| `n_repeats` | `int` | `3` | current public binding signature |
| `seed` | `int` | `0` | current public binding signature |

## Explanations

### Bibliographic source

Mehmood, T., Martens, H., Sæbø, S., Warringer, J. & Snipen, L. (2011). *A partial least squares based algorithm for parsimonious variable selection*. Algorithms for Molecular Biology 6, 27. Verified primary link: [https://doi.org/10.1186/1748-7188-6-27](https://doi.org/10.1186/1748-7188-6-27).

### Mathematical principle

REP-PLS runs the BVE-PLS VIP elimination path on `n_repeats` independent calibration/test splits. On each split the chosen step starts at the first minimum of the test error and moves to every later step whose test predictions a paired one-sided t test (the minimum's predictions against the later step's) does not separate at p > 0.1; the last such step wins. A variable is kept when its selection frequency over the splits exceeds mean(frequency) + sd(frequency) / p, with p the number of variables.

### Appropriate uses

Parsimonious selection by repeating VIP backward elimination over random splits and keeping frequently selected variables.

### Limits and validation

Frequencies depend on the number of repeats and the split ratio; the t-test step choice is heuristic and reuses the test rows.

### Implementation

`cpp/src/core/rep_selection.cpp`. Primary reference: R plsVarSel 0.10 `rep_pls` (pls 2.8-5); no secondary reference. The direct C function takes `n_components`, `ratio`, `vip_threshold`, `n_repeats` and `seed`. The native result is proven against the primary reference with its recorded random draws injected through the `draws` fit input: the selected variables and the exposed criteria agree within atol 1e-12 + rtol 1e-10 ([selector published references](../parity/selector_published_references.md)).

### Sources and provenance

Current implementation: [cpp/src/core/rep_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/rep_selection.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_feature_selection_rep_select_v2`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L381) · [`n4m_feature_selection_rep_select`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L520). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.feature_selection.wrapper import REP
```

Source signature: `REP(*, n_components: int = 10, ratio: float = 0.75, vip_threshold: float = 1.0, n_repeats: int = 3, seed: int = 0)` ([`n4m/_impl/selection.py`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/selection.py#L481)).

**R (source-verified):** [`rep_select(X, Y, n_components = 10L, ratio = 0.75, vip_threshold = 1.0, n_repeats = 3L, seed = 0L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/methods_extra.R).

```r
library(n4m)
result <- rep_select(X, Y)
```

**MATLAB / Octave (source-verified):** [`rep_select(X, Y, n_components, ratio, vip_threshold, n_repeats, seed)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/rep_select.m).

The source signature has additional required inputs, so no example call is fabricated.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **Primary** — plsVarSel::rep_pls (R, authors-code): R plsVarSel 0.10.0 (Liland, Mehmood, Saebo) on pls 2.8-5: rep_pls (Mehmood et al. 2011), split draws recorded. Native output compared with the recorded reference draws injected.

- **Parity evidence** — Selected variables equal; every compared trace within absolute tolerance 1e-12 plus relative tolerance 1e-10. `benchmarks/cross_binding/tests/test_qualify_selector_published.py:test_rep_plsvarsel`; protocol in [selector published references](../parity/selector_published_references.md). Timings and the per-case comparison are in the anchored campaign.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)