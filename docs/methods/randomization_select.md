# `randomization_select` — Randomisation test (Y-permutation)

_Group_: **Variable selector** · _Registry tolerance_: `0.0`

## Description

Randomization-test selector (§18 Phase 5o)

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `n_components` | `int` | `2` | current public binding signature |
| `n_permutations` | `int` | `200` | current public binding signature |
| `randomization_seed` | `int` | `0` | current public binding signature |
| `alpha` | `float` | `0.05` | current public binding signature |

## Explanations

### Bibliographic source

Westad, F. & Martens, H. (2000). *Variable selection in near infrared spectroscopy based on significance testing in partial least squares regression*. JNIRS 8(2), 117–124. Verified primary link: [https://doi.org/10.1255/jnirs.271](https://doi.org/10.1255/jnirs.271).

### Mathematical principle

For each variable, response permutations form a null distribution of its association score. The Monte Carlo p-value includes the usual finite-permutation correction, and the implementation retains variables whose p-value is less than or equal to alpha.

### Appropriate uses

Permutation testing of individual wavelength association under a specified exchangeability null.

### Limits and validation

Current selection uses p <= alpha without multiplicity correction; Benjamini--Hochberg is only a recommendation, not implemented.

### Implementation

The selector applies the unadjusted per-variable cutoff `p <= alpha`. False-discovery-rate control such as Benjamini--Hochberg is scientifically advisable for many simultaneous tests but is not implemented here.

### Sources and provenance

Current implementation: [cpp/src/core/randomization_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/randomization_selection.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_feature_selection_randomization_select`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L324). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.feature_selection.wrapper import Randomization
```

Source signature: `Randomization(*, n_components: int = 2, n_permutations: int = 200, randomization_seed: int = 0, alpha: float = 0.05)` ([`n4m/_impl/selection.py`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/selection.py#L702)).

**R (source-verified):** [`randomization_select(X, Y, n_components, n_permutations = 100L, randomization_seed = 0L, alpha = 0.05)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/methods_extra.R).

The source signature has additional required inputs, so no example call is fabricated.

**MATLAB / Octave (source-verified):** [`randomization_select(X, Y, n_components, n_permutations, ... randomization_seed, alpha)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/randomization_select.m).

The source signature has additional required inputs, so no example call is fabricated.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **`ref.r_pls`** (R · r) — `pls` 2.8.5 · exact selected-variable set (Jaccard = 1) — R pls::simpls.fit with shared SplitMix64 response permutations. The maximum coefficient magnitude across responses defines the feature statistic.

- 📐 **`ref.r_pls_stats`** (R · r_sample) — `pls+stats` 2.8.5+4.3.3 · diagnostic comparison — Base R: SIMPLS coefficients vs permuted-Y null distribution. Selects features with empirical p-value < alpha. Same idea as pls4all's randomization_test selector.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)