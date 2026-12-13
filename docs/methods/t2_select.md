# `t2_select` — Hotelling T² loading selection

_Group_: **Variable selector** · _Registry tolerance_: `0.0`
 · _Parity reference_: **published reference, recorded draws** (plsVarSel::T2_pls)

## Description

Hotelling T2-based PLS selection

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `alpha_thresholds` | `—` | `(0.2, 0.15, 0.1, 0.05, 0.01)` | current public binding signature |
| `n_components` | `int` | `10` | current public binding signature |
| `ratio` | `float` | `0.75` | current public binding signature |
| `seed` | `int` | `0` | current public binding signature |

## Explanations

### Bibliographic source

Mehmood, T. (2016). *Hotelling T² based variable selection in partial least squares regression*. Chemometrics and Intelligent Laboratory Systems 154, 23–28. DOI [10.1016/j.chemolab.2016.03.001](https://doi.org/10.1016/j.chemolab.2016.03.001).

### Mathematical principle

The native uses a seeded permutation to define calibration and test rows. T2-based variable screening and validation are compared conditional on that partition.

### Appropriate uses

Screening variables by their contribution to leverage in the implemented PLS weight space.

### Limits and validation

The cutoff uses a Beta quantile with an implementation-specific weight-based statistic, not the archived F-limit/top-k algorithm; min_selected may add variables.

50 cases pass with exact selected sets, maximum absolute 6.38e-16 and relative 4.56e-15 on RMSE.

### Implementation

The native implementation is in `cpp/src/core/t2_selection.cpp`.

### Sources and provenance

Current implementation: [cpp/src/core/t2_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/t2_selection.cpp).

## Qualification

Primary reference: plsVarSel::T2_pls 0.10.0.
Selection conditional on identical, harness-supplied calibration and test sets. The package's internal CV draws are replayed.

[Package source or manual](https://rdrr.io/cran/plsVarSel/man/T2_pls.html)

Selection conditional on identical, harness-supplied calibration and test sets. The package's internal CV draws are replayed.
Minimum-error and minimum-set variable indices and their reported test RMSE.

50 cases pass with exact selected sets, maximum absolute 6.38e-16 and relative 4.56e-15 on RMSE. Elementwise atol 1e-12 + rtol 1e-10.
`benchmarks/cross_binding/tests/test_selector_plsvarsel_published.py:test_plsvarsel_primary`


### API and bindings

**C ABI (ABI 2):** [`n4m_feature_selection_t2_select_v2`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L359) · [`n4m_feature_selection_t2_select`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L778). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.feature_selection.wrapper import T2
```

Source signature: `T2(alpha_thresholds = (0.2, 0.15, 0.1, 0.05, 0.01), *, n_components: int = 10, ratio: float = 0.75, seed: int = 0)` ([`n4m/_impl/selection.py`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/selection.py#L666)).

**R (source-verified):** [`t2_select(X, Y, n_components = 10L, alpha_thresholds = c(0.2, 0.15, 0.1, 0.05, 0.01), ratio = 0.75, seed = 0L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/methods_extra.R).

```r
library(n4m)
result <- t2_select(X, Y)
```

**MATLAB / Octave (source-verified):** [`t2_select(X, Y, n_components, alpha_thresholds, ratio, seed)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/t2_select.m).

The source signature has additional required inputs, so no example call is fabricated.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **Primary** — plsVarSel::T2_pls (R, authors-code): 50 cases pass with exact selected sets, maximum absolute 6.38e-16 and relative 4.56e-15 on RMSE.. Native output compared with the recorded reference draws injected.

- **Parity evidence** — 50 cases pass with exact selected sets, maximum absolute 6.38e-16 and relative 4.56e-15 on RMSE. Elementwise atol 1e-12 + rtol 1e-10. `benchmarks/cross_binding/tests/test_selector_plsvarsel_published.py:test_plsvarsel_primary`; protocol in [selector published references](../parity/selector_published_references.md). Timings and the per-case comparison are in the anchored campaign.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)