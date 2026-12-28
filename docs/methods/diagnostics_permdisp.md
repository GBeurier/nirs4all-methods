# `permdisp` — n4m.stats.permdisp

_Namespace_: **`n4m.stats`** · _Fully-qualified_: `n4m.stats.permdisp` · _Catalog id_: `diagnostics.permdisp`

## API surface

**C ABI (ABI 2):** [`n4m_stats_permdisp`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/metrics.h#L544). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`Permdisp(*, n_permutations=999, seed=None)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L3138).

```python
from n4m.roles import Permdisp

result = Permdisp().run(X, groups=groups)
```

Use one sample per row. Give each row an integer group code.

**R (source-verified):** [`n4m_permdisp(n_permutations = 999L, seed = NULL)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1065).

```r
library(n4m)
spec <- n4m_permdisp()
result <- n4m_run(spec, X, groups = groups)
```

Use one row per sample and one column per feature. Give a group ID for each row.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
aux = struct('groups', groups);
result = n4m.procedure('diagnostics.permdisp', X, struct(), [], [], aux);
```

Use one row per sample and one column per feature. Give a group ID for each row.

**JavaScript / WASM (source-verified):** [`Permdisp.run(X, undefined, { groups })`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L3332).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const result = new n4m.Permdisp().run(X, undefined, { groups });
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row. Give each row an integer group code.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, run_procedure};

let ctx = Context::new()?;
let id = "diagnostics.permdisp";
let inputs = FitInputs::new(x).groups(&groups);
let result = run_procedure(&ctx, id, None, &inputs)?;
let f = result.scalar("f")?;
let p_value = result.scalar("p_value")?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. Use one integer group code per row.

**Python function:** [`permdisp(x: ArrayLike, groups: ArrayLike, *, permutations: int = 0, seed: int = 0)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/metrics/diagnostics.py#L546). Import it with `from n4m.metrics.diagnostics import permdisp`. It has the parameters of this signature and not those of the table.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_permutations` | `int` | `999` | Number of permutations of the centroid-distance ANOVA residuals. Minimum `0`. Maximum `1000000`. |
| `seed` | `int` (optional) | `0` | Seed that makes random draws reproducible. Minimum `0`. |

A parameter that a call leaves unset (`None` in Python, `NULL` in R) takes the default of this table.

## Explanations

### Bibliographic source

Anderson (2006), *Distance-based tests for homogeneity of multivariate dispersions*, Biometrics 62, 245–253, https://doi.org/10.1111/j.1541-0420.2005.00440.x.

### Mathematical principle

Each row's Euclidean distance $z_i$ to its group centroid is computed, then a one-way ANOVA $F$ compares the groups' mean distances. As in vegan `betadisper(type = "centroid")` and `permutest`, the Monte Carlo test permutes the ANOVA residuals $z_i-\bar z_{g(i)}$ over all rows, refits and counts permuted $F\ge F_{obs}-\sqrt{\epsilon}$.

### Appropriate uses

Reporting whether groups differ in spread, alongside a PERMANOVA whose location test is sensitive to dispersion differences.

### Limits and validation

The residual-permutation test is approximate. Dispersion differences neither validate nor invalidate exchangeability or a PERMANOVA result. Only centroids are offered (not the spatial median variant). Inputs outside the supported numerical domain (nonzero $|x|$ in $[2^{-256},2^{256}]$, max/min nonzero $|x|$ at most $2^{32}$) return `N4M_ERR_UNSUPPORTED` before any computation. A pseudo-F is undefined only when its residual SS is exactly zero; otherwise it is published with a resolution ratio (a conservative first-order error estimate of the residual SS divided by it) and flagged numerically unresolved when that ratio is at least 1. Workloads above 250 million operations return `N4M_ERR_UNSUPPORTED`.

### Implementation

The ABI-2 symbol `n4m_stats_permdisp` in `n4m/metrics.h` is implemented in `cpp/src/c_api/c_api_preflight.cpp` and wrapped in JS/WASM by `statsPermdisp`. The generic procedure can replay the residual permutations generated by vegan 2.7.3. The two recorded designs agreed within 3.8e-14 absolute across their distances and ANOVA outputs.

### Sources and provenance

https://doi.org/10.1111/j.1541-0420.2005.00440.x; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_preflight.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/parity/fixtures/permanova_v1.json

## Qualification

Primary reference: vegan::betadisper and permutest 2.7.3.
Euclidean centroid dispersions with bias.adjust=FALSE. Replay the package-generated permutation matrix using zero-based indices.

Two draws profiles with 30 and 45 samples and 199 and 999 permutations. Maximum absolute 3.73e-14, relative 3.67e-15 and exact p-values and degrees of freedom. Permutation indices are recorded inputs.
`benchmarks/cross_binding/tests/test_stochastic_diagnostic_references.py:test_vegan_permdisp_draws`

## Catalog note

Computes Euclidean distances to group centroids and tests group dispersion with ANOVA on those distances. Supply one row permutation of centered ANOVA residuals per draw. Vegan is compared with type=centroid and bias.adjust=FALSE.


_See also_: [methods index](index.md).