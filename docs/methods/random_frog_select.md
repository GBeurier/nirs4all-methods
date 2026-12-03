# `random_frog_select` — Random Frog

_Group_: **Variable selector** · _Registry tolerance_: `0.0`

## Description

Random Frog selection (§18 Phase 5g)

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `top_k` | `int` | `required` | current public binding signature |
| `n_components` | `int` | `2` | current public binding signature |
| `n_iterations` | `int` | `100` | current public binding signature |
| `initial_size` | `int` | `20` | current public binding signature |
| `min_size` | `int \| None` | `None` | current public binding signature |
| `max_size` | `int \| None` | `None` | current public binding signature |
| `n_folds` | `int` | `3` | current public binding signature |
| `seed` | `int` | `0` | current public binding signature |

## Explanations

### Bibliographic source

Li, H., Xu, Q. & Liang, Y. (2012). *Random frog: an efficient reversible jump Markov chain Monte Carlo-like approach for variable selection*. Analytica Chimica Acta 740, 20–26. Verified primary link: [https://doi.org/10.1016/j.aca.2012.06.031](https://doi.org/10.1016/j.aca.2012.06.031).

### Mathematical principle

Random Frog runs a random walk over feature subsets: at each step it proposes a transition to a neighbouring subset (add / remove / swap a feature) and accepts the transition with a Metropolis-style probability based on the improvement in CV-RMSE. Features that appear frequently in the visited subsets are deemed important.

Output: the **inclusion frequency** vector — fraction of iterations in which each feature was selected. Sort by frequency and take the top-$k$ for the final subset.

Random Frog is sample-efficient compared to GA-PLS (no population of full subsets to maintain) but slower to mix on very high-dimensional data. Recommended on spectra of moderate size (a few hundred wavelengths).

### Appropriate uses

Sampling variable subsets to estimate inclusion probabilities under a PLS validation objective.

### Limits and validation

Finite-chain inclusion frequencies depend on initialization, proposal settings, and seed; they are not Bayesian posterior probabilities.

### Implementation

`n4m_feature_selection_random_frog_select`.

### Sources and provenance

Current implementation: [cpp/src/core/random_frog_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/random_frog_selection.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_feature_selection_random_frog_select`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L135). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.feature_selection.wrapper import RandomFrog
```

Source signature: `RandomFrog(top_k: int, *, n_components: int = 2, n_iterations: int = 100, initial_size: int = 20, min_size: int | None = None, max_size: int | None = None, n_folds: int = 3, seed: int = 0)` ([`n4m/_impl/selection.py`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/selection.py#L223)).

**R (source-verified):** [`random_frog_select(X, Y, n_components, n_iterations = 100L, initial_size = 30L, min_size = NULL, max_size = NULL, top_k = 10L, seed = 0L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/methods_extra.R).

The source signature has additional required inputs, so no example call is fabricated.

**MATLAB / Octave (source-verified):** [`random_frog_select(X, Y, n_components, n_iterations, ... initial_size, min_size, max_size, top_k, seed)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/random_frog_select.m).

The source signature has additional required inputs, so no example call is fabricated.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **`ref.matlab_libpls`** (matlab · libpls) — `libPLS` 1.95 · diagnostic comparison — Stock libPLS randomfrog_pls with Gaussian proposals and its component-selection policy.

- 📐 **`ref.python_auswahl`** (python · auswahl) — `auswahl` 0.9.0 · diagnostic comparison — AUSWAHL provides its own random draw sequence and candidate-size policy.

- 📐 **`ref.r_pls`** (R · r) — `pls` 2.8.5 · exact selected-variable set (Jaccard = 1) — R pls::simpls.fit with common SplitMix64 draws, coefficient-ranked proposals and validation loss. Features are ranked by chain inclusion frequency.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)