# `target_sampler` — n4m.utilities.target_sampler

_Namespace_: **`n4m.utilities`** · _Fully-qualified_: `n4m.utilities.target_sampler` · _Catalog id_: `utilities.target_sampler`

## API surface

**C ABI:** no standalone exported symbol is declared for this method.

**Python (source-verified):** [`TargetSampler(*, coefficients=None, law='linear', lognormal_sigma=0.5, target_range=(), noise_std=0, thresholds=(), class_weights=(), seed=None)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L10432).

```python
from n4m.roles import TargetSampler

result = TargetSampler(coefficients=[1.0, -2.0]).run(concentrations)
```

concentrations holds the concentrations of two components, one sample for each row.

**R (source-verified):** [`n4m_target_sampler(coefficients = NULL, law = "linear", lognormal_sigma = 0.5, target_range = c(), noise_std = 0.0, thresholds = c(), class_weights = c(), seed = NULL)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L2275).

```r
library(n4m)
spec <- n4m_target_sampler(coefficients = c(1, -2))
result <- n4m_run(spec, concentrations)
```

concentrations holds the concentrations of two components, one sample for each row.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
params = struct('coefficients', [1 -2]);
result = n4m.procedure('utilities.target_sampler', concentrations, params);
```

concentrations holds the concentrations of two components, one sample for each row.

**JavaScript / WASM (source-verified):** [`TargetSampler.run(concentrations)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L10681).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const result = new n4m.TargetSampler({ coefficients: [1.0, -2.0] }).run(concentrations);
```

Use matrices with rows, cols and a row-major Float64Array named data. concentrations holds the concentrations of two components, one sample for each row.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, Params, run_procedure};

let ctx = Context::new()?;
let id = "utilities.target_sampler";
let inputs = FitInputs::new(x);
let mut params = Params::new(&ctx, id)?;
params.set_double_array("coefficients", &[1.0, -2.0])?;
let result = run_procedure(&ctx, id, Some(&params), &inputs)?;
let y = result.double_matrix("y")?;
```

Represent matrices with n4m::MatrixRef. x holds the concentrations of two components, one sample for each row.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `coefficients` | `double_array` (required) | `—` | Weight of each component in the score, one for each column of the input. |
| `law` | `enum` | `"linear"` | Law of the target, or ordered classes. Values are `linear`, `uniform`, `normal`, `lognormal`, `classes`. |
| `lognormal_sigma` | `double` | `0.5` | Standard deviation of the logarithm of the target. The median is one before the range is applied. Minimum `0.0`. |
| `target_range` | `double_array` | `[]` | Lowest and highest target before the noise. Empty keeps the values of the law. |
| `noise_std` | `double` | `0.0` | Standard deviation of the normal error added to the target, or to the score for classes. Minimum `0.0`. |
| `thresholds` | `double_array` | `[]` | Increasing limits between the classes. A score equal to a limit takes the lower class. |
| `class_weights` | `double_array` | `[]` | Share of the samples in each class, in any unit. Give this or `thresholds`, not both. |
| `seed` | `int` (optional) | `0` | Seed that makes random draws reproducible. Minimum `0`. |

A parameter that a call leaves unset (`None` in Python, `NULL` in R) takes the default of this table.

## Explanations

### Bibliographic source

Beasley, T. M., Erickson, S. and Allison, D. B. (2009). Rank-based inverse normal transformations are increasingly used, but are they merited? Behavior Genetics 39(5), 580-595. [DOI](https://doi.org/10.1007/s10519-009-9281-0). Ordered classes from a cut score: McCullagh, P. (1980). Regression models for ordinal data. Journal of the Royal Statistical Society B 42(2), 109-127. [DOI](https://doi.org/10.1111/j.2517-6161.1980.tb01109.x).

### Mathematical principle

Take the weighted sum of the concentrations, give it a uniform, normal or log-normal law through its ranks, or cut it into ordered classes.

### Appropriate uses

Targets of simulated samples with a known link to the composition.

### Limits and validation

The laws by ranks use all samples of the call. Draw training and test samples together or use the linear law.

### Implementation

The ranks are divided by n + 1, as in Beasley et al. with the van der Waerden offset. The result holds the target with and without noise, or the labels, the thresholds and the score.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/utilities/target_sampler.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/parity/synthesis_reference.py; https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/tests/test_synthesis_references.py

## Qualification

The primary reference uses scipy.stats rankdata, norm.ppf and lognorm.ppf, numpy.quantile, numpy.digitize and Generator.standard_normal (composed stock primitives).
The five laws, the range, the noise with the same PCG64 seed, and classes by shares or by thresholds.

## Catalog note

Make a target or class labels from concentrations: their weighted sum, given one of four laws through its ranks, or cut into ordered classes.


_See also_: [methods index](index.md).