# `energy_distance` — n4m.stats.energy_distance

_Namespace_: **`n4m.stats`** · _Fully-qualified_: `n4m.stats.energy_distance` · _Catalog id_: `diagnostics.energy_distance`

## API surface

**C ABI:** [`n4m_stats_energy_distance`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/metrics.h#L753). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`EnergyDistance(*, n_permutations=999, seed=None, preset='none')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L2823).

```python
from n4m.roles import EnergyDistance

result = EnergyDistance().run(X, groups=groups)
```

Use one sample per row. Give each row an integer group code.

**R (source-verified):** [`n4m_energy_distance(n_permutations = 999L, seed = NULL, preset = "none")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1001).

```r
library(n4m)
spec <- n4m_energy_distance()
result <- n4m_run(spec, X, groups = groups)
```

Use one row per sample and one column per feature. Give a group ID for each row.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
aux = struct('groups', groups);
result = n4m.procedure('diagnostics.energy_distance', X, struct(), [], [], aux);
```

Use one row per sample and one column per feature. Give a group ID for each row.

**JavaScript / WASM (source-verified):** [`EnergyDistance.run(X, undefined, { groups })`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L2983).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const result = new n4m.EnergyDistance().run(X, undefined, { groups });
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row. Give each row an integer group code.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, run_procedure};

let ctx = Context::new()?;
let id = "diagnostics.energy_distance";
let inputs = FitInputs::new(x).groups(&groups);
let result = run_procedure(&ctx, id, None, &inputs)?;
let energy = result.double_matrix("energy")?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. Use one integer group code per row.

**Python function:** [`energy_distance(x: ArrayLike, groups: ArrayLike, n_groups: int, *, permutations: int = 0, seed: int = 0)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/metrics/diagnostics.py#L442). Import it with `from n4m.metrics.diagnostics import energy_distance`. It has the parameters of this signature and not those of the table.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_permutations` | `int` | `999` | Number of random group membership permutations under the equal-distribution null. Minimum `0`. Maximum `1000000`. |
| `seed` | `int` (optional) | `0` | Seed that makes random draws reproducible. Minimum `0`. |
| `preset` | `enum` | `"none"` | The `energy` preset counts only strictly larger statistics. With ties or very small groups this can give p-values that are too small. Ten identical rows give 0.001 with 999 permutations. Keep the inclusive default for inference. Values are `none`, `energy`. |

A parameter that a call leaves unset (`None` in Python, `NULL` in R) takes the default of this table.

### Presets

`preset="<id>"` applies the values below. Fixed values are the package's conventions; an explicit other value is refused. Defaults are package argument defaults that an explicit value overrides. An explicit value equal to the catalog default counts as unset under a preset; use `preset="none"` to run with explicit options only.

| Preset | Reference | Fixed | Defaults |
|---|---|---|---|
| `energy` | energy eqdist.etest | `permutation_tail=strict` | — |

## Explanations

### Bibliographic source

Székely & Rizzo (2004), *Testing for equal distributions in high dimension*, InterStat 5; Rizzo & Székely (2016), *Energy distance*, WIREs Computational Statistics 8(1), 27–38, https://doi.org/10.1002/wics.1375; Székely & Rizzo (2013), *Energy statistics: A class of statistics based on distances*, Journal of Statistical Planning and Inference 143(8), 1249–1272, https://doi.org/10.1016/j.jspi.2013.03.018.

### Mathematical principle

With $M_{ab}$ the mean Euclidean distance over all ordered row pairs of groups $a$ and $b$ (a V-statistic, so within a group the zero self-pairs count), the energy distance between the empirical distributions is $E_{ab}=2M_{ab}-M_{aa}-M_{bb}\ge 0$. The K-sample statistic is $T=\sum_{a<b}\frac{n_an_b}{n_a+n_b}E_{ab}$, as R `energy::eqdist.etest`. The Monte Carlo test permutes the group labels and reports $(1+b)/(1+B)$ with $b$ the draws where $T_{perm}\ge T-\sqrt{\epsilon}|T|$; draws within the rounding estimate of that threshold are counted as undecidable, and a conservative p-value counts them as ties.

### Appropriate uses

Comparing the distributions of spectra (or of other coordinates) across instruments, campaigns or partitions without a bandwidth or kernel to choose.

### Limits and validation

The `energy` preset counts only strictly larger statistics. With ties or very small groups this can give p-values that are too small. Ten identical rows give 0.001 with 999 permutations. Keep the inclusive default for inference. Rows must be exchangeable under the null. Euclidean distances weight every column equally and are scale dependent. Supported domain: finite values, nonzero $|x|$ in $[2^{-256}, 2^{256}]$ and a spread of at most $2^{32}$; other inputs return `N4M_ERR_UNSUPPORTED`. Distances come from local pairwise differences; sums and the combination are double-double and each $E$ carries a conservative rounding estimate (not a certified bound). Budgets (20 million pairs, 50 million cells, 10 million group pairs, 10^12 operations) are checked before allocation.

### Implementation

The ABI-2 symbol `n4m_stats_energy_distance` in `n4m/metrics.h` is implemented in `cpp/src/c_api/c_api_preflight.cpp` and wrapped in JS/WASM by `statsEnergyDistance`. `parity/generators/domain_shift_v1.py` writes `parity/fixtures/domain_shift_v1.json` (SciPy `cdist`, exact rational energies and permutation statistics), checked by `cpp/tests/test_domain_shift.cpp`.

### Sources and provenance

https://doi.org/10.1002/wics.1375; https://doi.org/10.1016/j.jspi.2013.03.018; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_preflight.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/parity/fixtures/domain_shift_v1.json

## Qualification

Primary reference: energy::eqdist.e 1.7-12.
Compare the direct omnibus statistic and the recomputed original statistic on each shared recorded PCG64 permutation. The package pairwise values are size-weighted and the unweighted conversion is a derived check. Tail p-values and rounding estimates are outside direct qualification.

[Package source or manual](https://github.com/cran/energy/blob/1.7-12/R/Eeqdist.R)

Direct omnibus and permutation statistics. Dividing the package pairwise E-distances by their sample-size multiplier gives a separately reported derived check.

3 CLI fixtures passed (maximum absolute difference 3.73e-14, maximum relative difference 1.425e-14 for nonzero reference terms). Elementwise budget 1e-12 + 1e-10 × |reference|.
`benchmarks/cross_binding/tests/test_published_diagnostics.py:test_published_diagnostic`

## Catalog note

Energy distance (Szekely-Rizzo) between groups of rows (Euclidean, V-statistic mean distances, symmetric, with conservative rounding estimates) and the K-sample energy statistic sum n_a n_b/(n_a+n_b) E_ab of R energy::eqdist.etest, with a seeded Monte Carlo label permutation test (PCG64, numpy.random.default_rng parity; declared tie rule T_perm >= T - sqrt(eps)|T|, numerically undecidable draws counted separately with a conservative p-value). Supported domain: finite values, nonzero |x| in [2^-256, 2^256], spread <= 2^32 (refused otherwise). Reference gate: parity/generators/domain_shift_v1.py -> parity/fixtures/domain_shift_v1.json (scipy cdist, exact rational energies and permutation statistics), cpp/tests/test_domain_shift.cpp.


_See also_: [methods index](index.md).