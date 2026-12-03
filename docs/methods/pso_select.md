# `pso_select` — PSO-PLS — Particle Swarm Optimisation

_Group_: **Variable selector** · _Registry tolerance_: `0.0`

## Description

PSO-PLS — Binary Particle Swarm variable selection (§48)

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `n_components` | `int` | `2` | current public binding signature |
| `n_swarm` | `int` | `30` | current public binding signature |
| `n_iterations` | `int` | `50` | current public binding signature |
| `w` | `float` | `0.729` | current public binding signature |
| `c1` | `float` | `1.494` | current public binding signature |
| `c2` | `float` | `1.494` | current public binding signature |
| `v_max` | `float` | `4.0` | current public binding signature |
| `n_folds` | `int` | `3` | current public binding signature |
| `seed` | `int` | `0` | current public binding signature |

## Explanations

### Bibliographic source

Kennedy, J. & Eberhart, R. (1995). *Particle swarm optimization*. IEEE ICNN 1995, vol. 4, 1942–1948. — binary PSO variant used for variable selection. Verified primary link: [https://doi.org/10.1109/ICNN.1995.488968](https://doi.org/10.1109/ICNN.1995.488968).

### Mathematical principle

Binary PSO maintains a swarm of particles where each particle's position is a $p$-bit feature mask. Velocity updates blend the particle's personal best, the swarm's global best, and an inertia term; positions are stochastically rounded to 0/1 via a sigmoid.

Compared to GA-PLS, PSO converges faster on smooth fitness landscapes but is more susceptible to premature convergence on multi-modal ones. The two methods are complementary: PSO for quick reconnaissance, GA for final polish.

Recommended swarm size: 20–50. The fitness is again PLS CV-RMSE on the masked subset.

### Appropriate uses

Population-based exploration of binary wavelength masks under a predictive fitness function.

### Limits and validation

Binary PSO is a heuristic without global-optimum guarantees and can overfit a repeatedly queried validation set.

### Implementation

`n4m_feature_selection_pso_select`. Reference: Python `pyswarms` for the PSO core, wrapped against PLS CV-RMSE.

### Sources and provenance

Current implementation: [cpp/src/core/pso_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/pso_selection.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_feature_selection_pso_select`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L194). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.feature_selection.wrapper import PSO
```

Source signature: `PSO(*, n_components: int = 2, n_swarm: int = 30, n_iterations: int = 50, w: float = 0.729, c1: float = 1.494, c2: float = 1.494, v_max: float = 4.0, n_folds: int = 3, seed: int = 0)` ([`n4m/_impl/selection.py`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/selection.py#L329)).

**R (source-verified):** [`pso_select(X, Y, n_components, n_swarm = 30L, n_iterations = 50L, w = 0.729, c1 = 1.494, c2 = 1.494, v_max = 4.0, seed = 0L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/methods_extra.R).

The source signature has additional required inputs, so no example call is fabricated.

**MATLAB / Octave (source-verified):** [`pso_select(X, Y, n_components, n_swarm, n_iterations, ... w, c1, c2, v_max, seed)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/pso_select.m).

The source signature has additional required inputs, so no example call is fabricated.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **`ref.python_pyswarms`** (python · pyswarms) — `pyswarms` 1.3.0 · diagnostic comparison — Python pyswarms.discrete.BinaryPSO and contiguous three-fold PLS-CV RMSE. The seed and swarm budget match the cell. Draw sequences and swarm topology can differ across implementations.

- 📐 **`ref.r_pls`** (R · r) — `pls` 2.8.5 · exact selected-variable set (Jaccard = 1) — R pls::simpls.fit and a global-best binary swarm on common SplitMix64 draws. Each particle updates and is evaluated before the next particle.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)