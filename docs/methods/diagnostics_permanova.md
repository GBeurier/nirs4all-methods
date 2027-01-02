# `permanova` — n4m.stats.permanova

_Namespace_: **`n4m.stats`** · _Fully-qualified_: `n4m.stats.permanova` · _Catalog id_: `diagnostics.permanova`

## API surface

**C ABI:** [`n4m_stats_permanova`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/metrics.h#L600) · [`n4m_stats_permanova_freedman_lane`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/metrics.h#L543). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`Permanova(*, scheme='unrestricted', n_permutations=999, seed=None)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L3100).

```python
from n4m.roles import Permanova

result = Permanova().run(X, labels=labels)
```

Use one sample per row. Assign an integer label to each row.

**R (source-verified):** [`n4m_permanova(scheme = "unrestricted", n_permutations = 999L, seed = NULL)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1067).

```r
library(n4m)
spec <- n4m_permanova()
result <- n4m_run(spec, X, labels = labels)
```

Use one row per sample and one column per feature. Provide integer labels for each sample.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
aux = struct('labels', labels);
result = n4m.procedure('diagnostics.permanova', X, struct(), [], [], aux);
```

Use one row per sample and one column per feature. Provide integer labels for each sample.

**JavaScript / WASM (source-verified):** [`Permanova.run(X, undefined, { labels })`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L3298).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const result = new n4m.Permanova().run(X, undefined, { labels });
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row. Assign an integer label to each row.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, run_procedure};

let ctx = Context::new()?;
let id = "diagnostics.permanova";
let inputs = FitInputs::new(x).labels(&labels);
let result = run_procedure(&ctx, id, None, &inputs)?;
let pseudo_f = result.scalar("pseudo_f")?;
let p_value = result.scalar("p_value")?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. Use one integer label per row.

**Python function:** [`permanova(x: ArrayLike, groups: ArrayLike, *, strata: ArrayLike | None = None, conditions: ArrayLike | None = None, permutations: int = 0, seed: int = 0)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/metrics/diagnostics.py#L483). Import it with `from n4m.metrics.diagnostics import permanova`. It has the parameters of this signature and not those of the table.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `scheme` | `enum` | `"unrestricted"` | For `stratified`, supply strata in `groups`. For `freedman_lane`, supply the other factor in `groups`. Omit `groups` for `unrestricted`. Values are `unrestricted`, `stratified`, `freedman_lane`. |
| `n_permutations` | `int` | `999` | Number of random permutations under the selected exchangeability design. With strata, rows are permuted only within their strata. Minimum `0`. Maximum `1000000`. |
| `seed` | `int` (optional) | `0` | Seed that makes random draws reproducible. Minimum `0`. |

A parameter that a call leaves unset (`None` in Python, `NULL` in R) takes the default of this table.

## Explanations

### Bibliographic source

Anderson (2001), *A new method for non-parametric multivariate analysis of variance*, Austral Ecology 26, 32–46, https://doi.org/10.1111/j.1442-9993.2001.01070.pp.x; McArdle & Anderson (2001), *Fitting multivariate models to community data: a comment on distance-based redundancy analysis*, Ecology 82, 290–297, https://doi.org/10.1890/0012-9658(2001)082[0290:FMMTCD]2.0.CO;2; Anderson & ter Braak (2003), *Permutation tests for multi-factorial analysis of variance*, Journal of Statistical Computation and Simulation 73, 85–113, https://doi.org/10.1080/00949650215733; Anderson (2001), *Permutation tests for univariate or multivariate analysis of variance and regression*, Canadian Journal of Fisheries and Aquatic Sciences 58, 626–639, https://doi.org/10.1139/f01-004.

### Mathematical principle

With Euclidean distances the PERMANOVA sums of squares are traces of projections of the centered coordinates. For a term given strata in the additive model strata + term, $SS_{term}=SS(strata+term)-SS(strata)$ is computed from the reduced normal equations $M_{ab}=\delta_{ab}n_a-\sum_s n_{as}n_{bs}/n_s$ after dropping one reference level per connected component of the level-stratum occupancy graph, whose count $c$ gives the identifiable df $=$ levels $-\,c$ (0 when the term is aliased with the strata). pseudo-$F=(SS_{term}/df_{term})/(SS_{res}/df_{res})$. The Monte Carlo test permutes rows only inside their stratum, counts permuted $F\ge F_{obs}-\sqrt{\epsilon}$ as vegan `anova.cca`, and reports $(1+b)/(1+B)$. A second symbol tests the term given the additive main effects of condition factors by Freedman–Lane permutation: the residuals $E$ of the reduced model are permuted, $\hat Y_{red}+PE$ is refitted on both designs and the partial pseudo-F is compared in the same way.

### Appropriate uses

Exploratory variance partition of a multivariate structure (for example PCA scores of spectra) by categorical design factors such as instrument or campaign, with explicit detection of factors that cannot be separated from the others.

### Limits and validation

The test assumes exchangeable rows inside each stratum: it tests the term together with any interaction with the strata, and a stratum where the term is constant contributes nothing. With unequal group sizes, greater spread in the smaller group can produce false positives. Greater spread in the larger group can hide a location difference. Check group sizes and PERMDISP. The Freedman–Lane test is approximate (exchangeable reduced-model residuals) and tests the main effect given the other main effects only. Only the Euclidean metric on the supplied coordinates is offered. Inputs outside the supported numerical domain (nonzero $|x|$ in $[2^{-256},2^{256}]$, max/min nonzero $|x|$ at most $2^{32}$) return `N4M_ERR_UNSUPPORTED` before any computation. A pseudo-F is undefined only when its residual SS is exactly zero; otherwise it is published with a resolution ratio (a conservative first-order error estimate of the residual SS divided by it) and flagged numerically unresolved when that ratio is at least 1. Terms above 2048 levels and workloads above 250 million operations return `N4M_ERR_UNSUPPORTED`.

### Implementation

The ABI-2 symbols `n4m_stats_permanova` and `n4m_stats_permanova_freedman_lane` in `n4m/metrics.h` are implemented in `cpp/src/c_api/c_api_preflight.cpp` and wrapped in JS/WASM by `statsPermanova` and `statsPermanovaFreedmanLane`. Draws reuse the PCG64 generator seeded like `numpy.random.default_rng`; the optional `draws` input replaces them with recorded permutations (one permutation of $0..n-1$ per draw; within strata, one record per stratum in ascending stratum code over the stratum's rows in ascending order). Primary reference: R vegan 2.7.3 `adonis2` (Euclidean), whose permutation matrix is recorded and replayed: 4 cells (unrestricted with 199 and 999 permutations, within-strata `by = 'margin'`, Freedman–Lane `by = 'margin'`) agree on the sums of squares, R², pseudo-F, df and p-value to 3.6e-13 absolute, inside atol 1e-12 + rtol 1e-10. Re-run: `python -m benchmarks.cross_binding.qualify_draws_published --library build/dev-release/cpp/src/libn4m.so --out <dir> --only diagnostics.permanova`. `parity/generators/permanova_v1.py` writes `parity/fixtures/permanova_v1.json` (NumPy least squares on full one-hot designs, scikit-bio `permanova`, NumPy permutation counts, a Freedman–Lane refit oracle), checked by `cpp/tests/test_permanova.cpp`.

### Sources and provenance

https://doi.org/10.1111/j.1442-9993.2001.01070.pp.x; https://doi.org/10.1890/0012-9658(2001)082[0290:FMMTCD]2.0.CO;2; https://doi.org/10.1080/00949650215733; https://doi.org/10.1139/f01-004; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_preflight.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/parity/fixtures/permanova_v1.json

## Qualification

Primary reference: vegan::adonis2 .

atol 1e-12 + rtol 1e-10 (the reference-model equivalence budget).
`benchmarks/cross_binding/tests/test_qualify_draws_published.py:test_permanova_replays_vegan_adonis2`

## Catalog note

PERMANOVA (Anderson 2001) of one categorical term on Euclidean distances between rows, optionally given strata (additive strata + term SS, the vegan adonis2 by='margin' SS for one other factor), with exact identifiable df from the connected components of the level-stratum graph a seeded within-strata Monte Carlo test (PCG64, numpy.random.default_rng parity), and n4m_stats_permanova_freedman_lane: the partial test given additive main effects of condition factors by Freedman-Lane permutation of reduced-model residuals. The primary reference is R vegan adonis2: on its recorded permutation matrix the decomposition, pseudo-F and p-value agree within the equivalence budget. The optional draws fit input replaces the seeded permutations: one record per permutation (a permutation of 0..n-1; within strata, one record per stratum in ascending stratum code, permuting positions among the stratum's members in ascending row order). Reference gate: parity/generators/permanova_v1.py -> parity/fixtures/permanova_v1.json, cpp/tests/test_permanova.cpp.


_See also_: [methods index](index.md).