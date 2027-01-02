# `factor_association` — n4m.metrics.preflight.factor_association

_Namespace_: **`n4m.metrics.preflight`** · _Fully-qualified_: `n4m.metrics.preflight.factor_association` · _Catalog id_: `diagnostics.preflight_factor_association`

## API surface

**C ABI:** [`n4m_preflight_factor_association`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/metrics.h#L449). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`PreflightFactorAssociation(*, categorical=False, n_permutations=0, seed=0)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L3263).

```python
from n4m.roles import PreflightFactorAssociation

result = PreflightFactorAssociation().run(X, y, labels=labels)
```

Use one sample per row. Put the corresponding measured responses in y. Assign an integer label to each row.

**R (source-verified):** [`n4m_preflight_factor_association(categorical = FALSE, n_permutations = 0L, seed = 0L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1091).

```r
library(n4m)
spec <- n4m_preflight_factor_association()
result <- n4m_run(spec, X, y = y, labels = labels)
```

Use one row per sample and one column per feature. Match the response to the sample rows. Provide integer labels for each sample.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
aux = struct('labels', labels);
result = n4m.procedure('diagnostics.preflight_factor_association', X, struct(), [], y, aux);
```

Use one row per sample and one column per feature. Match the response to the sample rows. Provide integer labels for each sample.

**JavaScript / WASM (source-verified):** [`PreflightFactorAssociation.run(X, y, { labels })`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L3448).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const result = new n4m.PreflightFactorAssociation().run(X, y, { labels });
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row. Put the corresponding measured responses in y. Assign an integer label to each row.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, run_procedure};

let ctx = Context::new()?;
let id = "diagnostics.preflight_factor_association";
let inputs = FitInputs::new(x).y(y).labels(&labels);
let result = run_procedure(&ctx, id, None, &inputs)?;
let effect = result.scalar("effect")?;
let p_value = result.scalar("p_value")?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. y holds the corresponding measured responses. Use one integer label per row.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `categorical` | `bool` | `false` | Use the contingency table statistic for categorical targets. |
| `n_permutations` | `int` | `0` | Zero returns NaN for the p-value. Use at least 999 permutations for a test. Minimum `0`. |
| `seed` | `int` | `0` | Seed for the target permutation sequence. Minimum `0`. |

## Explanations

### Bibliographic source

Good (2005), Permutation, Parametric, and Bootstrap Tests of Hypotheses. https://doi.org/10.1007/b138696.

### Mathematical principle

Compare between-level and total variation for a continuous response or compare observed and expected contingency counts for a categorical response. For a continuous target, $\eta^2=SS_{between}/SS_{total}$. For a contingency table with $r$ rows and $c$ columns, $V=\sqrt{\chi^2/(n\min(r-1,c-1))}$.

### Appropriate uses

Screen acquisition batches or instrument identifiers for possible confounding before splitting a calibration population.

### Limits and validation

With `n_permutations=0` (default), the p-value is NaN. For $B>0$ permutations, $p=(1+b)/(1+B)$, where $b$ counts permuted $\eta^2$ or $V^2$ values at least as large as the observed value within $\sqrt{\epsilon}$ of double precision. Use at least 999 permutations and exchangeable observations. Repeated scans of the same specimen violate exchangeability.

### Implementation

The generic procedure calls the same native kernel as the dedicated Preflight operation. Quantify association between a categorical factor and the measured response.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_preflight.cpp

## Qualification

The primary reference uses scipy.stats.f_oneway (composed stock primitives).
Continuous response and two factor levels, F statistic.

## Catalog note

Generic procedure for n4m_preflight_factor_association.


_See also_: [methods index](index.md).