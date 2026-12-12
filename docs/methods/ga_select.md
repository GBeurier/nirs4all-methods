# `ga_select` — GA-PLS — Genetic Algorithm variable selection

_Group_: **Variable selector** · _Registry tolerance_: `0.0`
 · _Parity reference_: **published reference, recorded draws** (Leardi gapls.m)

## Description

GA-PLS genetic algorithm selection

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `autoscaling` | `str` | `'autoscaling'` | current public binding signature |
| `n_deletion_groups` | `int` | `5` | current public binding signature |
| `population_size` | `int` | `30` | current public binding signature |
| `initial_variables_mean` | `float` | `5.0` | current public binding signature |
| `max_variables` | `int` | `30` | current public binding signature |
| `mutation_probability` | `float` | `0.01` | current public binding signature |
| `crossover_probability` | `float` | `0.5` | current public binding signature |
| `backward_frequency` | `int` | `100` | current public binding signature |
| `n_runs` | `int` | `100` | current public binding signature |
| `max_components` | `int` | `15` | current public binding signature |
| `n_evaluations` | `int` | `200` | current public binding signature |
| `seed` | `int` | `0` | current public binding signature |

## Explanations

### Bibliographic source

Leardi, R. (2000). *Application of genetic algorithm–PLS for feature selection in spectral data sets*. Journal of Chemometrics 14(5–6), 643–655. Verified primary link: [https://doi.org/10.1002/1099-128X(200009/12)14:5/6%3C643::AID-CEM621%3E3.0.CO;2-E](https://doi.org/10.1002/1099-128X(200009/12)14:5/6%3C643::AID-CEM621%3E3.0.CO;2-E). The hybrid algorithm with backward stepwise elimination: Leardi, R. & Lupiáñez González, A. (1998). *Genetic algorithms applied to feature selection in PLS regression: how and when to use them*. Chemometrics and Intelligent Laboratory Systems 41(2), 195–207. [https://doi.org/10.1016/S0169-7439(98)00051-3](https://doi.org/10.1016/S0169-7439(98)00051-3).

### Mathematical principle

Each of `n_runs` independent runs evolves `population_size` chromosomes (30), binary masks started with on average `initial_variables_mean` variables and at most `max_variables`. The response of a chromosome is the percentage of y variance explained in cross-validation with `n_deletion_groups` venetian-blind deletion groups (5), at the best number of components. Crossover and mutation produce new chromosomes, and a backward stepwise elimination runs every `backward_frequency` evaluations (100) until `n_evaluations` evaluations. The variables are then ranked by how many runs select them, and a final stepwise over that ranking selects the prefix of maximum cross-validated variance.

### Appropriate uses

Leardi's hybrid genetic algorithm with backward stepwise elimination, repeated over independent runs, for small high-variance spectral subsets.

### Limits and validation

The search is stochastic and reuses the CV data heavily; set the number of evaluations with care and validate the selection externally.

### Implementation

`cpp/src/core/ga_selection.cpp`, a port of the authors' MATLAB `gapls.m` with its defaults (100 runs). Primary reference: Leardi's `gapls.m` from the PLS-Genetic Algorithm toolbox ([genpls.zip](https://ucphchemometrics.com/pls-genetic/)), run in GNU Octave. Its sources carry no license, so they are never redistributed; the harness reads them from the `N4M_SELECTOR_REFERENCES` directory and pins them by SHA-256. Secondary reference: R plsVarSel `ga_pls` (via genalg), known-divergence (a different GA design). The native result is proven against the primary reference with its recorded random draws injected through the `draws` fit input: the selected variables and the exposed criteria agree within atol 1e-12 + rtol 1e-10 ([selector published references](../parity/selector_published_references.md)).

### Sources and provenance

Current implementation: [cpp/src/core/ga_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/ga_selection.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_feature_selection_ga_select_v2`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L248) · [`n4m_feature_selection_ga_select`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L659). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.feature_selection.wrapper import GA
```

Source signature: `GA(*, autoscaling: str = 'autoscaling', n_deletion_groups: int = 5, population_size: int = 30, initial_variables_mean: float = 5.0, max_variables: int = 30, mutation_probability: float = 0.01, crossover_probability: float = 0.5, backward_frequency: int = 100, n_runs: int = 100, max_components: int = 15, n_evaluations: int = 200, seed: int = 0)` ([`n4m/_impl/selection.py`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/selection.py#L349)).

**R (source-verified):** [`ga_select(X, Y, autoscaling = c("autoscaling", "raw", "center"), n_deletion_groups = 5L, population_size = 30L, initial_variables_mean = 5.0, max_variables = 30L, mutation_probability = 0.01, crossover_probability = 0.5, backward_frequency = 100L, n_runs = 100L, max_components = 15L, n_evaluations = 200L, seed = 0L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/methods_extra.R).

```r
library(n4m)
result <- ga_select(X, Y)
```

**MATLAB / Octave (source-verified):** [`ga_select(X, Y, autoscaling, n_deletion_groups, population_size, ... initial_variables_mean, max_variables, mutation_probability, ... crossover_probability, backward_frequency, n_runs, ... max_components, n_evaluations, seed)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/ga_select.m).

The source signature has additional required inputs, so no example call is fabricated.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **Primary** — Leardi gapls.m (GNU Octave, authors-code): R. Leardi's gapls.m (genpls.zip, files pinned by SHA-256, not redistributed), GNU Octave 10.3. Native output compared with the recorded reference draws injected.

- **Secondary** — plsVarSel 0.10.0 ga_pls (genalg 0.2.1) (R) · `known-divergence` · not run: plsVarSel ga_pls runs a genalg genetic algorithm with its own design (population, fitness and stopping), not the hybrid GA with backward stepwise of gapls.m; it is not run.

- **Parity evidence** — Selected variables equal; every compared trace within absolute tolerance 1e-12 plus relative tolerance 1e-10. `benchmarks/cross_binding/tests/test_qualify_selector_published.py:test_ga_leardi_gapls`; protocol in [selector published references](../parity/selector_published_references.md). Timings and the per-case comparison are in the anchored campaign.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)