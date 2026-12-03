# `iriv_select` — IRIV — Iteratively Retaining Informative Variables

_Group_: **Variable selector** · _Registry tolerance_: `0.0`

## Description

Iteratively Retains Informative Variables (Phase 51)

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `n_components` | `int` | `2` | current public binding signature |
| `max_rounds` | `int` | `5` | current public binding signature |
| `n_folds` | `int` | `5` | current public binding signature |
| `seed` | `int` | `0` | current public binding signature |
| `fold` | `int` | `3` | registry benchmark cell value |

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

**C ABI (ABI 2):** [`n4m_feature_selection_iriv_select`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L408). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.feature_selection.wrapper import IRIV
```

Source signature: `IRIV(*, n_components: int = 2, max_rounds: int = 5, n_folds: int = 5, seed: int = 0)` ([`n4m/_impl/selection.py`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/selection.py#L728)).

**R (source-verified):** [`iriv_select(X, Y, n_components, max_rounds = 20L, seed = 0L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/methods_extra.R).

The source signature has additional required inputs, so no example call is fabricated.

**MATLAB / Octave (source-verified):** [`iriv_select(X, Y, n_components, max_rounds, seed)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/iriv_select.m).

The source signature has additional required inputs, so no example call is fabricated.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **`ref.matlab_libpls`** (matlab · libpls) — `libPLS` 1.95 · diagnostic comparison — Stock libPLS iriv chooses components by CV and finishes with backward elimination.

- 📐 **`ref.python_iriv_numpy_port`** (python · numpy) — `iriv_numpy_port` 1.0.0 · diagnostic comparison — NumPy port of libPLS `iriv` (Yun 2014). Mann-Whitney U test via `scipy.stats.mannwhitneyu`; binary-matrix sampler keyed to `np.random.default_rng(seed)` for bit-exact reproducibility.

- 📐 **`ref.r_pls`** (R · r) — `pls` 2.8.5 · exact selected-variable set (Jaccard = 1) — R pls::simpls.fit and tie-adjusted Mann–Whitney ranks on shared balanced masks. Each variable contrast compares pooled validation RMSE with and without that variable.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)