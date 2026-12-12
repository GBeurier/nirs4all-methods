# `pso_select` — PSO-PLS — Particle Swarm Optimisation

_Group_: **Variable selector** · _Registry tolerance_: `0.0`
 · _Parity reference_: **published reference, recorded draws** (pyswarms 1.3.0 BinaryPSO)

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

Kennedy, J. & Eberhart, R. C. (1997). *A discrete binary version of the particle swarm algorithm*. IEEE International Conference on Systems, Man, and Cybernetics, vol. 5, 4104–4108. Verified primary link: [https://doi.org/10.1109/ICSMC.1997.637339](https://doi.org/10.1109/ICSMC.1997.637339). Particle swarm optimization: Kennedy, J. & Eberhart, R. (1995). IEEE ICNN 1995, vol. 4, 1942–1948. [https://doi.org/10.1109/ICNN.1995.488968](https://doi.org/10.1109/ICNN.1995.488968).

### Mathematical principle

Each of the `n_swarm` particles is a binary mask over the p variables with a continuous velocity. Positions start uniform on {0, 1} and velocities uniform on [−`v_max`, `v_max`]. Each step evaluates every particle by the CV RMSE of PLS on its variables; a personal best moves only on a strictly smaller RMSE, and the global best is updated once the whole swarm is evaluated (synchronous). The velocity becomes clamp(w v + c1 r1 (pbest − x) + c2 r2 (gbest − x), ±`v_max`) and each bit is set when a uniform draw is below the sigmoid 1 / (1 + e^(−v)). Declared repair, outside the paper: a mask with fewer than `n_components` variables gets random unselected variables turned on until it has `n_components`. The selection is the global-best mask.

### Appropriate uses

Population-based exploration of binary wavelength masks under a PLS cross-validation RMSE.

### Limits and validation

Binary PSO has no global-optimum guarantee and can overfit the queried folds; masks with fewer than n_components variables are completed by a declared repair outside the paper.

### Implementation

`cpp/src/core/pso_selection.cpp`. Primary reference: PySwarms 1.3.0 `discrete.BinaryPSO` with a ring neighbourhood spanning the swarm. Its recorded draws are replayed through the `draws` fit input, broadcasting position uniforms across particles. Selected variables and RMSECV agree within the budget on masks that never trigger repair. The n4m repair extension reports `n_repairs` and has a separate test.

### Sources and provenance

Current implementation: [cpp/src/core/pso_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/pso_selection.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_feature_selection_pso_select`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L283). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.feature_selection.wrapper import PSO
```

Source signature: `PSO(*, n_components: int = 2, n_swarm: int = 30, n_iterations: int = 50, w: float = 0.729, c1: float = 1.494, c2: float = 1.494, v_max: float = 4.0, n_folds: int = 3, seed: int = 0)` ([`n4m/_impl/selection.py`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/selection.py#L395)).

**R (source-verified):** [`pso_select(X, Y, n_components, n_swarm = 30L, n_iterations = 50L, w = 0.729, c1 = 1.494, c2 = 1.494, v_max = 4.0, seed = 0L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/methods_extra.R).

The source signature has additional required inputs, so no example call is fabricated.

**MATLAB / Octave (source-verified):** [`pso_select(X, Y, n_components, n_swarm, n_iterations, ... w, c1, c2, v_max, seed)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/pso_select.m).

The source signature has additional required inputs, so no example call is fabricated.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **Primary** — pyswarms 1.3.0 BinaryPSO (Python, established-package): PySwarms 1.3.0 discrete.BinaryPSO (Ring neighbourhood spanning the swarm). Qualification covers masks with at least n_components active features throughout; the n4m minimum-size repair is tested separately. The package position uniforms are repeated per particle when replaying the recorded draws.. Native output compared with the recorded reference draws injected.

- **Parity evidence** — Selected variables equal; every compared trace within absolute tolerance 1e-12 plus relative tolerance 1e-10. `benchmarks/cross_binding/tests/test_qualify_selector_published.py:test_pso_pyswarms`; protocol in [selector published references](../parity/selector_published_references.md). Timings and the per-case comparison are in the anchored campaign.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)