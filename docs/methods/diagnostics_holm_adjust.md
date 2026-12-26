# `holm_adjust` — n4m.metrics.multiple_testing.holm_adjust

_Namespace_: **`n4m.metrics.multiple_testing`** · _Fully-qualified_: `n4m.metrics.multiple_testing.holm_adjust` · _Catalog id_: `diagnostics.holm_adjust`

## API surface

**C ABI (ABI 2):** [`n4m_preflight_holm_adjust`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/metrics.h#L461). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`HolmAdjust()`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L2936).

```python
from n4m.roles import HolmAdjust

result = HolmAdjust().run(p_values)
```

Supply one column of p-values from the same family of tests.

**R (source-verified):** [`n4m_holm_adjust()`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1011).

```r
library(n4m)
spec <- n4m_holm_adjust()
result <- n4m_run(spec, p_values)
```

Use a single column of p-values.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
result = n4m.procedure('diagnostics.holm_adjust', p_values);
```

Use a single column of p-values.

**JavaScript / WASM (source-verified):** [`HolmAdjust.run(p_values)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L3100).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const result = new n4m.HolmAdjust().run(p_values);
```

Use matrices with rows, cols and a row-major Float64Array named data. Supply one column of p-values from the same family of tests.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, run_procedure};

let ctx = Context::new()?;
let id = "diagnostics.holm_adjust";
let inputs = FitInputs::new(x);
let result = run_procedure(&ctx, id, None, &inputs)?;
let adjusted = result.double_matrix("adjusted")?;
```

Represent matrices with n4m::MatrixRef. x is a single column of p-values from one family of tests.

### Parameters

This operation has no declared tuning parameters.

## Explanations

### Bibliographic source

Holm (1979), *A Simple Sequentially Rejective Multiple Test Procedure*, Scandinavian Journal of Statistics 6, 65–70, https://www.jstor.org/stable/4615733 (the step-down procedure and its family-wise error guarantee under arbitrary dependence; the paper has no DOI, so volume and pages were checked against the OpenAlex and zbMATH records; the JSTOR identifier comes from a secondary reference listing because the JSTOR page is not machine-readable).

Reference implementations: R `stats::p.adjust(method = "holm")`, R Core Team (2024), *R: A Language and Environment for Statistical Computing*, R Foundation for Statistical Computing, Vienna, https://www.R-project.org/ (R 4.3.3); statsmodels 0.15.0 `multipletests(method="holm")`, Seabold & Perktold (2010), *Statsmodels: Econometric and Statistical Modeling with Python*, Proceedings of the 9th Python in Science Conference, 92–96, https://doi.org/10.25080/Majora-92bf1922-011.

### Mathematical principle

For one family of $m$ p-values sorted ascending (stable sort) as $p_{(1)}\le\dots\le p_{(m)}$, the adjusted value of the hypothesis of rank $i$ is $\min(1,\max_{j\le i}(m-j+1)p_{(j)})$: the running maximum of the step-down multipliers, capped at one. Tied p-values receive the same adjusted value whatever their input order, as in R `p.adjust(method = "holm")`. The result is returned in the input order; hypothesis $i$ is rejected at family-wise level $\alpha$ when its adjusted value is at most $\alpha$.

### Appropriate uses

Controlling the family-wise error rate when several Preflight factor-association tests are reported together, without assuming independence between the tests.

### Limits and validation

Holm controls the family-wise error rate, not the false discovery rate, and is conservative for many correlated tests. The caller defines the family. Inputs must lie in $[0,1]$ and $m\ge 1$ (otherwise `N4M_ERR_INVALID_ARGUMENT`); nonzero p-values below $2^{-1022}$ (subnormal) are refused with `N4M_ERR_UNSUPPORTED`.

Reference implementations and parity. Primary: R `stats::p.adjust(method = "holm")` (R 4.3.3, established package, deterministic). Six p-value vectors (ties, 0 and 1, tiny values, singleton, n up to 500) agree with the native result with maximum absolute and relative difference 0, inside the budget |native − reference| ≤ 1e-12 + 1e-10 |reference|. Secondaries: statsmodels 0.15.0 `multipletests(method="holm")`, equivalent, maximum absolute difference 0 on the same six vectors; NumPy sort with a monotone cumulative adjustment, equivalent (campaign record, kept as an analytic control). No divergence or domain restriction is declared. Reproduce with `python -m benchmarks.cross_binding.model_references.run --library build/dev-release/cpp/src/libn4m.so --out <dir> --only diagnostics.holm_adjust`.

### Implementation

The ABI-2 symbol `n4m_preflight_holm_adjust` (`n4m/metrics.h`, since ABI 2.19.0) takes one family of $m\ge 1$ binary64 p-values and writes $m$ adjusted values; it has no parameters or defaults. It sorts a stable index permutation ascending and sweeps the ranks upward with a running maximum, in `cpp/src/c_api/c_api_preflight.cpp`. It is wrapped in Python as `n4m.metrics.diagnostics.holm_adjust`, in JS/WASM as `preflightHolmAdjust` and in the R binding. Hand-computed R `p.adjust` values are pinned in `cpp/tests/test_preflight.cpp`.

### Sources and provenance

https://www.jstor.org/stable/4615733; https://doi.org/10.25080/Majora-92bf1922-011; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_preflight.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/tests/test_preflight.cpp

## Catalog note

Holm step-down adjusted p-values for one hypothesis family: with p(1) <= ... <= p(m) in a stable ascending order, adjusted p(i) = min(1, max over j <= i of (m - j + 1) p(j)), returned in the input order. Inputs must lie in [0, 1] and nonzero values below 2^-1022 are refused. The primary reference is R stats::p.adjust(method = "holm") 4.3.3, which agrees exactly on six vectors; statsmodels 0.15.0 multipletests(method = "holm") is an equivalent secondary (0).


_See also_: [methods index](index.md).