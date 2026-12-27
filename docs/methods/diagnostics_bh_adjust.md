# `bh_adjust` — n4m.metrics.multiple_testing.bh_adjust

_Namespace_: **`n4m.metrics.multiple_testing`** · _Fully-qualified_: `n4m.metrics.multiple_testing.bh_adjust` · _Catalog id_: `diagnostics.bh_adjust`

## API surface

**C ABI (ABI 2):** [`n4m_stats_bh_adjust`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/metrics.h#L524). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`BhAdjust()`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L2746).

```python
from n4m.roles import BhAdjust

result = BhAdjust().run(p_values)
```

Supply one column of p-values from the same family of tests.

**R (source-verified):** [`n4m_bh_adjust()`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L965).

```r
library(n4m)
spec <- n4m_bh_adjust()
result <- n4m_run(spec, p_values)
```

Use a single column of p-values.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
result = n4m.procedure('diagnostics.bh_adjust', p_values);
```

Use a single column of p-values.

**JavaScript / WASM (source-verified):** [`BhAdjust.run(p_values)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L2881).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const result = new n4m.BhAdjust().run(p_values);
```

Use matrices with rows, cols and a row-major Float64Array named data. Supply one column of p-values from the same family of tests.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, run_procedure};

let ctx = Context::new()?;
let id = "diagnostics.bh_adjust";
let inputs = FitInputs::new(x);
let result = run_procedure(&ctx, id, None, &inputs)?;
let adjusted = result.double_matrix("adjusted")?;
```

Represent matrices with n4m::MatrixRef. x is a single column of p-values from one family of tests.

### Parameters

This operation has no declared tuning parameters.

## Explanations

### Bibliographic source

Benjamini & Hochberg (1995), *Controlling the False Discovery Rate: A Practical and Powerful Approach to Multiple Testing*, Journal of the Royal Statistical Society Series B 57(1), 289–300, https://doi.org/10.1111/j.2517-6161.1995.tb02031.x (the step-up procedure and its guarantee for independent test statistics); Benjamini & Yekutieli (2001), *The control of the false discovery rate in multiple testing under dependency*, The Annals of Statistics 29(4), 1165–1188, https://doi.org/10.1214/aos/1013699998 (the same procedure keeps the guarantee under positive regression dependency; the harmonic-sum correction for arbitrary dependence of that paper is not implemented).

Reference implementations: R `stats::p.adjust(method = "BH")`, R Core Team (2024), *R: A Language and Environment for Statistical Computing*, R Foundation for Statistical Computing, Vienna, https://www.R-project.org/ (R 4.3.3); statsmodels 0.15.0 `multipletests(method="fdr_bh")`, Seabold & Perktold (2010), *Statsmodels: Econometric and Statistical Modeling with Python*, Proceedings of the 9th Python in Science Conference, 92–96, https://doi.org/10.25080/Majora-92bf1922-011.

### Mathematical principle

For one family of $m$ p-values sorted ascending (stable sort) as $p_{(1)}\le\dots\le p_{(m)}$, the adjusted value of rank $i$ is $\min(1,\min_{j\ge i} m\,p_{(j)}/j)$. The suffix minimum runs from the largest rank down in binary64, so tied p-values receive the same adjusted value whatever their input order, the adjusted values are monotone in the rank and p = 0 stays 0. The result is returned in the input order; hypothesis $i$ is rejected at false discovery level $q$ when its adjusted value is at most $q$.

### Appropriate uses

Publishing an exploratory false-discovery-rate view of a hypothesis family next to a family-wise (Holm) decision rule.

### Limits and validation

BH controls the false discovery rate under independence or positive regression dependence (PRDS) of the test statistics, not the family-wise error rate. The caller defines the family. Inputs must lie in $[0,1]$ and $m\ge 1$ (otherwise `N4M_ERR_INVALID_ARGUMENT`); nonzero p-values below $2^{-1022}$ (subnormal) are refused with `N4M_ERR_UNSUPPORTED` rather than carried at reduced precision.

Reference implementations and parity. Primary: R `stats::p.adjust(method = "BH")` (R 4.3.3, established package, deterministic). Six p-value vectors (ties, 0 and 1, tiny values, singleton, n up to 500) agree with the native result with maximum absolute and relative difference 0, inside the budget |native − reference| ≤ 1e-12 + 1e-10 |reference|. Secondaries: statsmodels 0.15.0 `multipletests(method="fdr_bh")`, equivalent, maximum absolute difference 1.1e-16 on the same six vectors; NumPy sort with a monotone cumulative adjustment, equivalent (campaign record, kept as an analytic control). No divergence or domain restriction is declared. Reproduce with `python -m benchmarks.cross_binding.model_references.run --library build/dev-release/cpp/src/libn4m.so --out <dir> --only diagnostics.bh_adjust`.

### Implementation

The ABI-2 symbol `n4m_stats_bh_adjust` (`n4m/metrics.h`, since ABI 2.20.0) takes one family of $m\ge 1$ binary64 p-values and writes $m$ adjusted values; it has no parameters or defaults. It sorts a stable index permutation ascending and sweeps the ranks downward with a running minimum, in `cpp/src/c_api/c_api_preflight.cpp`. It is wrapped in Python as `n4m.metrics.diagnostics.bh_adjust`, in JS/WASM as `statsBhAdjust` and in the R binding. Hand-computed, statsmodels 0.15.0 and SciPy 1.15.3 `false_discovery_control` values are pinned in `cpp/tests/test_preflight.cpp`.

### Sources and provenance

https://doi.org/10.1111/j.2517-6161.1995.tb02031.x; https://doi.org/10.1214/aos/1013699998; https://doi.org/10.25080/Majora-92bf1922-011; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_preflight.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/tests/test_preflight.cpp

## Catalog note

Benjamini-Hochberg step-up adjusted p-values for one hypothesis family: with p(1) <= ... <= p(m) in a stable ascending order, adjusted p(i) = min(1, min over j >= i of m p(j) / j), returned in the input order. Inputs must lie in [0, 1] and nonzero values below 2^-1022 are refused. The primary reference is R stats::p.adjust(method = "BH") 4.3.3, which agrees exactly on six vectors; statsmodels 0.15.0 multipletests(method = "fdr_bh") is an equivalent secondary (1.1e-16).


_See also_: [methods index](index.md).