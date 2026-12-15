# `randomization_select` — Randomisation test (Y-permutation)

_Group_: **Variable selector** · _Registry tolerance_: `0.0`
 · _Parity reference_: **published reference, recorded draws** (scipy.stats.monte_carlo_test + sklearn.cross_decomposition.PLSRegression)

## Description

Randomization-test selector

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `n_components` | `int` | `2` | current public binding signature |
| `n_permutations` | `int` | `200` | current public binding signature |
| `randomization_seed` | `int` | `0` | current public binding signature |
| `alpha` | `float` | `0.05` | current public binding signature |

## Explanations

### Bibliographic source

Phipson, B. & Smyth, G. K. (2010). *Permutation p-values should never be zero: calculating exact p-values when permutations are randomly drawn*. Statistical Applications in Genetics and Molecular Biology 9(1), article 39. Verified primary link: [https://doi.org/10.2202/1544-6115.1585](https://doi.org/10.2202/1544-6115.1585). Westad, F. & Martens, H. (2000), JNIRS 8(2), 117–124 ([https://doi.org/10.1255/jnirs.271](https://doi.org/10.1255/jnirs.271)), formerly cited here, describes a different method: jack-knife significance tests of PLS coefficients in cross-validation (R pls `jack.test`).

### Mathematical principle

The PLS model is fitted on the observed responses, and the score of each variable is the largest absolute regression coefficient over the responses. The responses are permuted `n_permutations` times (B) and the model refitted each time; with c the number of permutations whose score reaches the observed one, the p-value is (c + 1) / (B + 1), and the variables with p <= alpha are retained.

### Appropriate uses

Permutation testing of individual wavelength association under a specified exchangeability null.

### Limits and validation

Current selection uses p <= alpha without multiplicity correction; Benjamini--Hochberg is only a recommendation, not implemented.

### Implementation

The native selector uses a continuous seeded SplitMix64 stream. The null calibration checks a coarse Kolmogorov–Smirnov bound across independent null datasets. No published implementation of this per-variable PLS coefficient permutation selector was identified. The unadjusted cutoff is p <= alpha.

### Sources and provenance

Current implementation: [cpp/src/core/randomization_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/randomization_selection.cpp).

## Qualification

The primary reference uses scipy.stats.monte_carlo_test + sklearn.cross_decomposition.PLSRegression (composed stock primitives).
One component, one response. Per-feature Monte Carlo tails on 19 shared seeded permutations. Compare selected support at alpha 0.1.


### API and bindings

**C ABI (ABI 2):** [`n4m_feature_selection_randomization_select`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L424). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.feature_selection.wrapper import Randomization
```

Source signature: `Randomization(*, n_components: int = 2, n_permutations: int = 200, randomization_seed: int = 0, alpha: float = 0.05)` ([`n4m/_impl/selection.py`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/selection.py#L794)).

**R (source-verified):** [`randomization_select(X, Y, n_components = 2L, n_permutations = 200L, randomization_seed, alpha = 0.05)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/legacy_selectors_generated.R).

The source signature has additional required inputs, so no example call is fabricated.

**MATLAB / Octave (source-verified):** [`randomization_select(X, Y, varargin)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/randomization_select.m).

```matlab
addpath('bindings/matlab')
result = n4m.randomization_select(X, Y);
```

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **Primary** — scipy.stats.monte_carlo_test + sklearn.cross_decomposition.PLSRegression (Python, composed-primitives): Composed stock primitives. scipy.stats.monte_carlo_test + sklearn.cross_decomposition.PLSRegression.. Native output compared with the recorded reference draws injected.

- **Parity evidence** — Exact set equality. `benchmarks/cross_binding/tests/test_preset_outputs.py:test_randomization_campaign_reference`; protocol in [selector published references](../parity/selector_published_references.md). Timings and the per-case comparison are in the anchored campaign.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)