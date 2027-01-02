# `concentration_sampler` — n4m.utilities.concentration_sampler

_Namespace_: **`n4m.utilities`** · _Fully-qualified_: `n4m.utilities.concentration_sampler` · _Catalog id_: `utilities.concentration_sampler`

## API surface

**C ABI:** no standalone exported symbol is declared for this method.

**Python (source-verified):** [`ConcentrationSampler(*, law='dirichlet', n_samples=None, correlation=(), seed=None)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L10364).

```python
from n4m.roles import ConcentrationSampler

result = ConcentrationSampler(n_samples=100).run(law)
```

law holds one row for each component with its Dirichlet parameter.

**R (source-verified):** [`n4m_concentration_sampler(law = "dirichlet", n_samples = NULL, correlation = c(), seed = NULL)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L2259).

```r
library(n4m)
spec <- n4m_concentration_sampler(n_samples = 100)
result <- n4m_run(spec, law)
```

law holds one row for each component with its Dirichlet parameter.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
params = struct('n_samples', 100);
result = n4m.procedure('utilities.concentration_sampler', law, params);
```

law holds one row for each component with its Dirichlet parameter.

**JavaScript / WASM (source-verified):** [`ConcentrationSampler.run(law)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L10550).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const result = new n4m.ConcentrationSampler({ n_samples: 100 }).run(law);
```

Use matrices with rows, cols and a row-major Float64Array named data. law holds one row for each component with its Dirichlet parameter.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, Params, run_procedure};

let ctx = Context::new()?;
let id = "utilities.concentration_sampler";
let inputs = FitInputs::new(x);
let mut params = Params::new(&ctx, id)?;
params.set_int("n_samples", 100)?;
let result = run_procedure(&ctx, id, Some(&params), &inputs)?;
let concentrations = result.double_matrix("concentrations")?;
```

Represent matrices with n4m::MatrixRef. x holds one row for each component with its Dirichlet parameter.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `law` | `enum` | `"dirichlet"` | Statistical law of the concentrations. Values are `dirichlet`, `uniform`, `lognormal`, `logistic_normal`. |
| `n_samples` | `int` (required) | `—` | Number of samples to draw. Minimum `1`. |
| `correlation` | `double_array` | `[]` | Correlation matrix of the logarithms, row by row. Empty means independent. A matrix that is not positive semidefinite is refused. |
| `seed` | `int` (optional) | `0` | Seed that makes random draws reproducible. Minimum `0`. |

A parameter that a call leaves unset (`None` in Python, `NULL` in R) takes the default of this table.

## Explanations

### Bibliographic source

Aitchison, J. and Shen, S. M. (1980). Logistic-normal distributions: some properties and uses. Biometrika 67(2), 261-272. [DOI](https://doi.org/10.1093/biomet/67.2.261). Gamma variables: Marsaglia, G. and Tsang, W. W. (2000). ACM Transactions on Mathematical Software 26(3), 363-372. [DOI](https://doi.org/10.1145/358407.358414).

### Mathematical principle

Draw Dirichlet, uniform, log-normal or logistic-normal concentrations. The logarithms of the last two laws can have a correlation matrix.

### Appropriate uses

Compositions of the mixtures in a simulated data set.

### Limits and validation

The covariances of a Dirichlet law are all negative. The draws have no link with a real product.

### Implementation

For 500 draws with seed 42 and Dirichlet parameters (2, 3, 4), the maximum absolute difference from `numpy.random.default_rng(42).dirichlet` in NumPy 1.26.4 was 2.3e-16 or less. When a parameter is 1 or smaller, the same seed can produce different draws from the same law. Logarithmic gamma draws support very small concentration parameters.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/utilities/concentration_sampler.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/parity/synthesis_reference.py; https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/tests/test_synthesis_references.py

## Qualification

The primary reference uses numpy.random.Generator dirichlet, uniform and standard_normal, numpy.linalg.cholesky (composed stock primitives).
The four laws with the same PCG64 seed. NumPy has no function for the log-normal and logistic-normal laws with a correlation: they are the exponential of its normal draws, closed to one for the logistic-normal law.

## Catalog note

Draw the concentrations of a mixture. Each row of X holds the parameters of the law of one component: alpha, or low and high, or the mean and standard deviation of the logarithm.


_See also_: [methods index](index.md).