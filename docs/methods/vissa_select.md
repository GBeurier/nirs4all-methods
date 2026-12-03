# `vissa_select` — VISSA — Variable Iterative Space-Shrinkage

_Group_: **Variable selector** · _Registry tolerance_: `0.0`

## Description

VISSA-PLS — Variable Iterative Space Shrinkage (§49)

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `n_components` | `int` | `2` | current public binding signature |
| `n_iterations` | `int` | `10` | current public binding signature |
| `n_submodels` | `int` | `60` | current public binding signature |
| `ratio_kept` | `float` | `0.1` | current public binding signature |
| `threshold` | `float` | `0.5` | current public binding signature |
| `floor_probability` | `float` | `0.05` | current public binding signature |
| `n_folds` | `int` | `3` | current public binding signature |
| `seed` | `int` | `0` | current public binding signature |

## Explanations

### Bibliographic source

Deng, B. C., Yun, Y. H., Liang, Y. Z. & Yi, L. Z. (2015). *A new strategy to prevent over-fitting in partial least squares models based on model population analysis*. Analytica Chimica Acta 880, 32--41. DOI [10.1016/j.aca.2015.04.045](https://doi.org/10.1016/j.aca.2015.04.045).

### Mathematical principle

VISSA evaluates a **population of random subsets** of the same size, refines the population by selecting the best by CV-RMSE, and iteratively shrinks the search space toward features that survive in many high-performing subsets. Features that appear in many top subsets are deemed important; the search converges to a consensus subset.

Different from CARS in that the search space is shrunken **by consensus over a population** rather than by exponential decay over iterations. This gives smoother convergence and less sensitivity to single high-leverage subsets.

### Appropriate uses

Iteratively concentrating weighted sampling on wavelengths associated with better PLS subsets.

### Limits and validation

Sampling probabilities are path-dependent and stochastic; reported subsets need independent assessment.

### Implementation

`n4m_feature_selection_vissa_select`.

### Sources and provenance

Current implementation: [cpp/src/core/vissa_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/vissa_selection.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_feature_selection_vissa_select`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L232). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.feature_selection.wrapper import VISSA
```

Source signature: `VISSA(*, n_components: int = 2, n_iterations: int = 10, n_submodels: int = 60, ratio_kept: float = 0.1, threshold: float = 0.5, floor_probability: float = 0.05, n_folds: int = 3, seed: int = 0)` ([`n4m/_impl/selection.py`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/selection.py#L365)).

**R (source-verified):** [`vissa_select(X, Y, n_components, n_iterations = 20L, n_submodels = 100L, ratio_kept = 0.1, threshold = 0.5, floor_probability = 0.01, seed = 0L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/methods_extra.R).

The source signature has additional required inputs, so no example call is fabricated.

**MATLAB / Octave (source-verified):** [`vissa_select(X, Y, n_components, n_iterations, n_submodels, ... ratio_kept, threshold, floor_probability, seed)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/vissa_select.m).

The source signature has additional required inputs, so no example call is fabricated.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **`ref.python_auswahl`** (python · auswahl) — `auswahl` 0.9.0 · diagnostic comparison — AUSWAHL chooses a fixed number of features and exposes its submodel selection ratio. Methods uses a probability floor and threshold.

- 📐 **`ref.r_pls`** (R · r) — `pls` 2.8.5 · exact selected-variable set (Jaccard = 1) — R pls::simpls.fit with common Bernoulli uniforms, contiguous folds and a fixed iteration count. Selection uses the final probability cutoff.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)