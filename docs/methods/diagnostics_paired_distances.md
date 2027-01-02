# `paired_distances` — n4m.diagnostics.paired_distances

_Namespace_: **`n4m.diagnostics`** · _Fully-qualified_: `n4m.diagnostics.paired_distances` · _Catalog id_: `diagnostics.paired_distances`

## API surface

**C ABI:** no standalone exported symbol is declared for this method.

**Python (source-verified):** [`PairedDistances(*, metric='euclidean', covariance='both', n_components=2, quantiles=(0.25, 0.5, 0.75))`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L3120).

```python
from n4m.roles import PairedDistances

result = PairedDistances().run(X, y)
```

Supply X and y with the same shape. Each row of y is paired with the corresponding row of X.

**R (source-verified):** [`n4m_paired_distances(metric = "euclidean", covariance = "both", n_components = 2L, quantiles = c(0.25, 0.5, 0.75))`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1071).

```r
library(n4m)
spec <- n4m_paired_distances()
result <- n4m_run(spec, X, y = y)
```

Supply X and y with the same shape. Each row of y is paired with the corresponding row of X.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
result = n4m.procedure('diagnostics.paired_distances', X, struct(), [], y);
```

Supply X and y with the same shape. Each row of y is paired with the corresponding row of X.

**JavaScript / WASM (source-verified):** [`PairedDistances.run(X, y)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L3288).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const result = new n4m.PairedDistances().run(X, y);
```

Use matrices with rows, cols and a row-major Float64Array named data. Supply X and y with the same shape. Each row of y is paired with the corresponding row of X.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, run_procedure};

let ctx = Context::new()?;
let id = "diagnostics.paired_distances";
let inputs = FitInputs::new(x).y(y);
let result = run_procedure(&ctx, id, None, &inputs)?;
let distances = result.double_matrix("distances")?;
```

Represent matrices with n4m::MatrixRef. x and y contain matching rows and columns. y holds the corresponding measured responses.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `metric` | `enum` | `"euclidean"` | Choose euclidean, manhattan, cosine, spectral_angle, correlation, mahalanobis or pca. Values are `euclidean`, `manhattan`, `cosine`, `correlation`, `spectral_angle`, `mahalanobis`, `pca`. |
| `covariance` | `enum` | `"both"` | Both stacks X and y. First uses X alone. User takes independent rows of the same width through X_target. Applies to Mahalanobis and PCA. Values are `both`, `first`, `user`. |
| `n_components` | `int` | `2` | Number of resolved PCA directions retained for score distances. Minimum `1`. |
| `quantiles` | `double_array` | `[0.25, 0.5, 0.75]` | Probabilities in requested order, with linear interpolation between adjacent sorted distances. Minimum `0.0`. Maximum `1.0`. |

## Explanations

### Bibliographic source

Ledoit and Wolf (2004). [A well-conditioned estimator for large-dimensional covariance matrices](https://doi.org/10.1016/S0047-259X(03)00096-4).

### Mathematical principle

Each pair contributes one distance. Cosine and spectral angle compare directions.
Correlation subtracts each row mean first. Mahalanobis weights differences by a
Ledoit–Wolf covariance estimate. PCA projects the difference onto leading axes
learned from the selected covariance rows. The reported summaries exclude undefined pairs.

Let $x,y$ denote paired column vectors with $p$ entries and $h=x-y$.
Euclidean and Manhattan distances are $\|h\|_2$ and $\|h\|_1$.
For unit directions $u=x/\|x\|_2$ and $v=y/\|y\|_2$ the cosine distance is
$\|u-v\|_2^2/2$ and the angle in radians is
$2\operatorname{atan2}(\|u-v\|_2,\|u+v\|_2)$.
Correlation distance applies the cosine rule to centred vectors.
With leading orthonormal PCA loadings in $V$, score distance is $\|V^T h\|_2$.

For $m$ centred rows $z_i^T$ of $Z$, let $S=Z^TZ/m$, $\mu=\mathrm{tr}(S)/p$
and $C=(1-\lambda)S+\lambda\mu I$, where $I$ is the identity.
Clip $\lambda=(\sum_i\|z_i\|_2^4/m-\|S\|_F^2)/(m\|S-\mu I\|_F^2)$
to the unit interval, using zero for an isotropic covariance. The subscript $F$
denotes the Frobenius norm. Mahalanobis distance is $\sqrt{h^TC^{-1}h}$.

### Appropriate uses

Quantify changes between two sets of measurements paired row for row.

Compare repeat scans, instrument transfer or processing effects after aligning channels
and sample order. Supply the two equal-shaped matrices as X and y. Fit covariance or
principal axes on independent calibration rows when paired rows include held-out samples.

### Limits and validation

Read distances, missing_count, mean, std (population divisor) and quantiles.
Zero directions and constant rows for correlation give missing distances. Singular
covariance is refused. When channels outnumber covariance rows, the solve uses the
row Gram matrix. Live comparisons use SciPy cdist, scikit-learn LedoitWolf and PCA
on tall and wide matrices and check the small-angle limit separately.

### Implementation

The native kernel evaluates paired distances without a cross-distance matrix. The wide covariance path factors the row Gram matrix.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/estimator/row_distances.cpp and https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/tests/test_exploration.py

## Qualification

The primary reference uses SciPy cdist with sklearn.covariance.LedoitWolf (composed stock primitives).
Matched observations. City block distance or Mahalanobis distance with joint covariance.

## Catalog note

Compare matched spectra or rows of scores.


_See also_: [methods index](index.md).