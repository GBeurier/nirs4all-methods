# `scars_select` — SCARS — Stability-CARS

_Group_: **Variable selector** · _Registry tolerance_: `0.0`

## Description

SCARS stability + CARS (§18 Phase 5h)

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `n_components` | `int` | `2` | current public binding signature |
| `n_iterations` | `int` | `50` | current public binding signature |
| `min_features` | `int \| None` | `None` | current public binding signature |
| `sample_fraction` | `float` | `0.8` | current public binding signature |
| `n_folds` | `int` | `3` | current public binding signature |
| `seed` | `int` | `0` | current public binding signature |

## Explanations

### Bibliographic source

Zheng, K., Li, Q., Wang, J., Geng, J., Cao, P., Sui, T., Wang, X. & Du, Y. (2012). *Stability competitive adaptive reweighted sampling (SCARS) and its applications to multivariate calibration of NIR spectra*. Chemometrics and Intelligent Laboratory Systems 112, 48–54. Verified primary link: [https://doi.org/10.1016/j.chemolab.2012.01.002](https://doi.org/10.1016/j.chemolab.2012.01.002).

### Mathematical principle

Replace CARS's coefficient-magnitude weights with **coefficient-stability** weights: $w_j = |\bar{b}_j| / s(b_j)$ from the bootstrap distribution. Stability-weighted retention is more robust to spurious high-magnitude coefficients caused by particular bootstrap subsamples.

Otherwise identical to CARS: exponential decay schedule and stochastic competition. SCARS typically improves CARS on datasets with strong baseline drift or where a few high-leverage samples dominate the coefficient estimates.

### Appropriate uses

Sequential competitive elimination of weak wavelengths across repeated PLS evaluations.

### Limits and validation

Aggressive elimination is irreversible within a run and can discard correlated alternatives; validation reuse creates optimism.

### Implementation

`n4m_feature_selection_scars_select`.

### Sources and provenance

Current implementation: [cpp/src/core/scars_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/scars_selection.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_feature_selection_scars_select`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L150). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.feature_selection.wrapper import SCARS
```

Source signature: `SCARS(*, n_components: int = 2, n_iterations: int = 50, min_features: int | None = None, sample_fraction: float = 0.8, n_folds: int = 3, seed: int = 0)` ([`n4m/_impl/selection.py`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/selection.py#L259)).

**R (source-verified):** [`scars_select(X, Y, n_components, n_iterations = 50L, min_features = 5L, sample_fraction = 0.8, seed = 0L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/methods_extra.R).

The source signature has additional required inputs, so no example call is fabricated.

**MATLAB / Octave (source-verified):** [`scars_select(X, Y, n_components, n_iterations, min_features, ... sample_fraction, seed)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/scars_select.m).

The source signature has additional required inputs, so no example call is fabricated.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **`ref.python_scars_numpy_port`** (python · numpy) — `scars_numpy_port` 1.0.0 · diagnostic comparison — NumPy port of Stability CARS (Zheng 2014) — Monte-Carlo subsampling + stability scoring + CARS exponential shrinkage. Pinned `np.random.default_rng(seed)` for bit-exact reproducibility.

- 📐 **`ref.r_pls`** (R · r) — `pls` 2.8.5 · exact selected-variable set (Jaccard = 1) — R pls::simpls.fit on the shared SplitMix64-ranked row subsets. Normalized coefficient magnitudes accumulate before exponential pruning.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)