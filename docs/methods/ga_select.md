# `ga_select` — GA-PLS — Genetic Algorithm variable selection

_Group_: **Variable selector** · _Registry tolerance_: `0.0`
 · _Parity reference_: **published reference, recorded draws** (Leardi gapls.m (stock))

## Description

GA-PLS genetic algorithm selection

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `autoscaling` | `enum` | `"autoscaling"` | Standardize wavelength columns using their calibration variability. Values are `raw`, `center`, `autoscaling`. |
| `n_deletion_groups` | `int` | `5` | Number of groups considered during the variable deletion step. Minimum `2`. |
| `population_size` | `int` | `30` | Number of candidate feature subsets per generation. Minimum `2`. |
| `initial_variables_mean` | `double` | `5.0` | Expected number of active wavelengths in the initial candidate masks. Minimum `0.0`. |
| `max_variables` | `int` | `30` | Maximum number of wavelengths allowed in a candidate mask. Minimum `1`. |
| `mutation_probability` | `double` | `0.01` | Probability controlling random edits to a candidate wavelength mask. Minimum `0.0`. Maximum `1.0`. |
| `crossover_probability` | `double` | `0.5` | Probability of generating a candidate by combining parent masks. Minimum `0.0`. Maximum `1.0`. |
| `backward_frequency` | `int` | `100` | Frequency of attempts to prune variables by backward elimination. Minimum `1`. |
| `n_runs` | `int` | `100` | Number of repeated randomized models or searches used to estimate the final ranking. Minimum `1`. |
| `max_components` | `int` | `15` | Upper limit on the PLS component counts scored within each candidate calibration. Minimum `1`. |
| `n_evaluations` | `int` | `200` | Budget of candidate evaluations for the genetic search. Minimum `1`. |
| `seed` | `int` | `0` | Seed that makes random draws reproducible. Minimum `0`. |
| `procedure` | `enum` | `"hybrid_stepwise"` | Use the hybrid stepwise search or a binary genetic algorithm with elitism. Values are `hybrid_stepwise`, `elitist_binary`. |
| `binary_population_size` | `int` | `100` | Number of chromosomes per generation in the plsVarSel preset. Minimum `5`. |
| `generations` | `int` | `5` | Number of scored generations in the plsVarSel preset. Minimum `1`. |
| `zero_to_one_ratio` | `int` | `10` | Relative weight of zero versus one in initial and replacement bits. Minimum `1`. |
| `preset` | `enum` | `"none"` | plsvarsel retains parent fitness at endpoint crossover and returns the first widest terminal mask. Values are `none`, `plsvarsel`. |

### Presets

`preset="<id>"` applies the values below. Fixed values are the package's conventions; an explicit other value is refused. Defaults are package argument defaults that an explicit value overrides. An explicit value equal to the catalog default counts as unset under a preset; use `preset="none"` to run with explicit options only.

| Preset | Reference | Fixed | Defaults |
|---|---|---|---|
| `plsvarsel` | plsVarSel 0.10.0 ga_pls (genalg 0.2.1) | `procedure=elitist_binary`, `mutation_fitness=parent`, `terminal_rule=first_widest` | — |

## Explanations

### Bibliographic source

Leardi, R. (2000). *Application of genetic algorithm–PLS for feature selection in spectral data sets*. Journal of Chemometrics 14(5–6), 643–655. Verified primary link: [https://doi.org/10.1002/1099-128X(200009/12)14:5/6%3C643::AID-CEM621%3E3.0.CO;2-E](https://doi.org/10.1002/1099-128X(200009/12)14:5/6%3C643::AID-CEM621%3E3.0.CO;2-E). The hybrid algorithm with backward stepwise elimination: Leardi, R. & Lupiáñez González, A. (1998). *Genetic algorithms applied to feature selection in PLS regression: how and when to use them*. Chemometrics and Intelligent Laboratory Systems 41(2), 195–207. [https://doi.org/10.1016/S0169-7439(98)00051-3](https://doi.org/10.1016/S0169-7439(98)00051-3). Hasegawa, K., Miyashita, Y. & Funatsu, K. (1997). *GA strategy for variable selection in QSAR studies: GA-based PLS analysis of calcium channel antagonists*. Journal of Chemical Information and Computer Sciences 37(2), 306–310. [DOI](https://doi.org/10.1021/ci960047x).

### Mathematical principle

Each of `n_runs` independent runs evolves `population_size` chromosomes (30), binary masks started with on average `initial_variables_mean` variables and at most `max_variables`. The response of a chromosome is the percentage of y variance explained in cross-validation with `n_deletion_groups` venetian-blind deletion groups (5), at the best number of components. Crossover and mutation produce new chromosomes, and a backward stepwise elimination runs every `backward_frequency` evaluations (100) until `n_evaluations` evaluations. The variables are then ranked by how many runs select them, and a final stepwise over that ranking selects the prefix of maximum cross-validated variance.

### Appropriate uses

Leardi's hybrid genetic algorithm with backward stepwise elimination, repeated over independent runs, for small high-variance spectral subsets.

### Limits and validation

The search is stochastic and reuses the CV data heavily; set the number of evaluations with care and validate the selection externally.

### Implementation

`cpp/src/core/ga_selection.cpp`, a port of the authors' MATLAB `gapls.m` with its defaults (100 runs). Primary reference: Leardi's `gapls.m` from the PLS-Genetic Algorithm toolbox ([genpls.zip](https://ucphchemometrics.com/pls-genetic/)), run in GNU Octave. Its sources carry no license, so they are never redistributed; the harness reads them from the `N4M_SELECTOR_REFERENCES` directory and pins them by SHA-256. Secondary reference: R plsVarSel 0.10.0 `ga_pls` with genalg 0.2.1. Set preset=plsvarsel for its ranked binary search, generations for iters, binary_population_size for popSize, and zero_to_one_ratio for GA.threshold. Its fitness is 10-fold PRESS at the penultimate fitted component. A chromosome with fewer than two features has no PRESS and loses against all others; under the preset it gets 100, as in the package, so there the result depends on the unit of y. mutation_fitness=parent replays genalg’s stale cache for mutated crossover endpoints. The native selection takes the first chromosome of minimum terminal fitness. The package returns the widest terminal chromosome. The Leardi profile is proven against the primary reference with its recorded random draws injected through the `draws` fit input: the selected variables and the exposed criteria agree within atol 1e-12 + rtol 1e-10 ([selector published references](../parity/selector_published_references.md)).

### Sources and provenance

Current implementation: [cpp/src/core/ga_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/ga_selection.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_feature_selection_ga_select_v2`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L248) · [`n4m_feature_selection_ga_select`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L672). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`GA(*, autoscaling='autoscaling', n_deletion_groups=5, population_size=30, initial_variables_mean=5, max_variables=30, mutation_probability=0.01, crossover_probability=0.5, backward_frequency=100, n_runs=100, max_components=15, n_evaluations=200, seed=0, procedure='hybrid_stepwise', binary_population_size=100, generations=5, zero_to_one_ratio=10, preset='none')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L7950).

```python
from n4m.roles import GA

model = GA()
model.fit(X_train, y_train)
selected = model.transform(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_ga(autoscaling = "autoscaling", n_deletion_groups = 5L, population_size = 30L, initial_variables_mean = 5.0, max_variables = 30L, mutation_probability = 0.01, crossover_probability = 0.5, backward_frequency = 100L, n_runs = 100L, max_components = 15L, n_evaluations = 200L, seed = 0L, procedure = "hybrid_stepwise", binary_population_size = 100L, generations = 5L, zero_to_one_ratio = 10L, preset = "none")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1963).

```r
library(n4m)
spec <- n4m_ga()
fit <- n4m_estimator_fit(spec, X_train, y = y_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'selection.ga');
model = n4m.RolePipeline({step});
model.fit(X_train, y_train);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**JavaScript / WASM (source-verified):** [`GA.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L8639).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.GA();
let selected;
try {
  model.fit(X_train, y_train);
  selected = model.transform(X_new);
} finally {
  model.dispose();
}
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**Rust (source-verified):** [`n4m::roles::Estimator::new`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{Estimator, FitInputs};

let ctx = Context::new()?;
let id = "selection.ga";
let inputs = FitInputs::new(x).y(y);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let selected = model.selected_indices()?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. y holds the corresponding measured responses. Keep the same column order for new samples in x_new.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **Primary** — Leardi gapls.m (stock) (GNU Octave, authors-code): R. Leardi's SHA-256-pinned gapls.m and helpers from genpls.zip, byte-identical in GNU Octave 10.3.0. RNG initialization and graphics use path shims. Unmodified function output determines support, returned rank, frequencies and stepwise table. Native output compared with the recorded reference draws injected.

- **Secondary** — plsVarSel 0.10.0 ga_pls (genalg 0.2.1) (R) · `known-divergence` · registered comparison: Stock ga_pls returns the widest final chromosome. The plsvarsel preset replays its search and chooses the first terminal minimum fitness.

- **Parity evidence** — Four stock replays. Support, ordering and frequencies are exact; stepwise table maximum absolute difference 1.42e-14. `benchmarks/cross_binding/tests/test_qualify_selector_published.py:test_ga_leardi_gapls`; protocol in [selector published references](../parity/selector_published_references.md). Timings and the per-case comparison are in the anchored campaign.

- **Parity evidence** — Exact chromosomes and selections; fitness atol 1e-12 plus rtol 1e-10. `benchmarks/cross_binding/tests/test_ga_plsvarsel_reference.py:test_ga_plsvarsel_live_reference`; protocol in [selector published references](../parity/selector_published_references.md). Timings and the per-case comparison are in the anchored campaign.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)