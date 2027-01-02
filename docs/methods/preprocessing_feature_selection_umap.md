# `umap` — n4m.decomposition.umap

_Namespace_: **`n4m.decomposition`** · _Fully-qualified_: `n4m.decomposition.umap` · _Catalog id_: `preprocessing.feature_selection.umap`

## API surface

**C ABI:** no standalone exported symbol is declared for this method.

**Python (source-verified):** [`UMAP(*, n_components=2, n_neighbors=15, min_dist=0.1, spread=1, metric='euclidean', n_epochs=0, init='spectral', seed=42)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L6693).

```python
from n4m.roles import UMAP

model = UMAP()
model.fit(X_train)
transformed = model.transform(X_new)
```

Use one sample per row. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_umap(n_components = 2L, n_neighbors = 15L, min_dist = 0.1, spread = 1.0, metric = "euclidean", n_epochs = 0L, init = "spectral", seed = 42L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1713).

```r
library(n4m)
spec <- n4m_umap()
fit <- n4m_estimator_fit(spec, X_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'preprocessing.feature_selection.umap');
model = n4m.RolePipeline({step});
model.fit(X_train, []);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order.

**JavaScript / WASM (source-verified):** [`UMAP.fit(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L7167).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.UMAP();
let transformed;
try {
  model.fit(X_train);
  transformed = model.transform(X_new);
} finally {
  model.dispose();
}
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row. Keep the same columns for new samples in X_new.

**Rust (source-verified):** [`n4m::roles::Estimator::new`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{Estimator, FitInputs};

let ctx = Context::new()?;
let id = "preprocessing.feature_selection.umap";
let inputs = FitInputs::new(x);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. Keep the same column order for new samples in x_new.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_components` | `int` | `2` | Layout dimensions, fewer than the number of training rows. Minimum `1`. |
| `n_neighbors` | `int` | `15` | Exact neighbourhood size including self, strictly below the row count. Minimum `2`. |
| `min_dist` | `double` | `0.1` | Radius of the flat part of the target curve, at most the spread. Minimum `0.0`. |
| `spread` | `double` | `1.0` | Positive decay length for the target curve. Minimum `0.0`. |
| `metric` | `enum` | `"euclidean"` | Euclidean, Manhattan, cosine or correlation distance. Directional distances require nonzero vectors after any centring. Values are `euclidean`, `manhattan`, `cosine`, `correlation`. |
| `n_epochs` | `int` | `0` | Zero chooses 500 through 10,000 rows and 200 above, with 100 projection epochs. An explicit budget gives one third as many projection epochs rounded down. Minimum `0`. Maximum `2147483647`. |
| `init` | `enum` | `"spectral"` | Spectral uses the normalized graph Laplacian of each connected part of the graph. PCA requires enough resolved components. Values are `spectral`, `random`, `pca`. |
| `seed` | `int` | `42` | Integer seed for initialization and per-vertex negative sampling. Minimum `0`. Maximum `4294967295`. |

## Explanations

### Bibliographic source

McInnes, Healy and Melville (2018). [UMAP](https://arxiv.org/abs/1802.03426). [Software DOI](https://doi.org/10.21105/joss.00861).

### Mathematical principle

Exact search includes the row itself first, breaking other ties by training order.
A local radius and bandwidth turn directed neighbour relations into memberships.
Symmetrisation gives a sparse fuzzy graph. The layout attracts neighbouring vertices
and repels negative samples, with five negative draws per positive sampling interval.
A new row starts at a weighted average of its neighbours and moves against a fixed
training layout. A matching row uses the first exact match. Replaying the training
matrix preserves the separate positions of duplicate vertices.

For row $i$, let $d_{ij}$ be its distance to neighbour $j$ and $\rho_i$ the first
positive distance (zero if absent). For $k$ neighbours, solve
$\sum_{j\ne i} w_{ij}=\log_2 k$ with
$w_{ij}=\exp[-\max(0,d_{ij}-\rho_i)/\sigma_i]$ over that list.
Ties at the radius have weight one. The bandwidth $\sigma_i$ has a floor of
one thousandth of the mean distance. Absent edges have weight zero.
The symmetric membership is $p_{ij}=w_{ij}+w_{ji}-w_{ij}w_{ji}$.

For layout positions $z_i,z_j$, put $r=\|z_i-z_j\|_2$ and $q_{ij}=1/(1+a r^{2b})$.
Fit positive $a,b$ by least squares to $\exp[-\max(0,r-m)/s]$ at 300 radii
between zero and $3s$, with minimum distance $m$ and spread $s$.
The ideal binary cross entropy per pair is
$-p_{ij}\log q_{ij}-(1-p_{ij})\log(1-q_{ij})$. Stochastic updates sample
repulsion and clip coordinate gradients at four.

### Appropriate uses

Map spectra into a few coordinates that preserve local neighbourhoods.

Inspect clusters, replicate agreement or gradual changes along a concentration gradient.
Fit on training data before projecting a validation set. Compare neighbourhoods across seeds.
Distances between far groups have no direct meaning.

### Limits and validation

Well separated groups can have no common neighbour. Each connected part then has its own
spectral start, placed on both ends of the layout axes, or by a spectral embedding of the
group centroids when there are more than two parts per axis. The distance between such
groups in the layout has no meaning.

Exact search costs quadratic time in the number of training rows.
Export requires explicit consent because the fitted state contains training spectra.
The fit exposes neighbours, local scales, edges, curve parameters, the start and the layout.

The BSD umap-learn 0.6.1 comparison uses its compatibility layout for the paper's SGD.
It checks each graph stage, spectral coordinates up to sign, and short runs from the
same start and random draws. Over 20 seeds it compares distributions of trustworthiness
and cross entropy. Rounding can move the optimizer to different solutions, so final
coordinates are not expected to match. For 80 rows with five features, the maximum
spectral-start discrepancy after three epochs was 0.04014 against the package's
single-precision layout and below $2.4\times10^{-11}$ against the double-precision
equations with the same package draws. Over seeds 0 to 19, the Wasserstein distances
between distributions were 0.00144 for five-neighbour trustworthiness and 0.00116
for mean cross entropy over unordered pairs.

### Implementation

Exact neighbours, sparse graph, normalized Laplacian and serial seeded optimization. The saved training rows require consent.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/estimator/umap.cpp and https://github.com/GBeurier/nirs4all-methods/blob/main/benchmarks/cross_binding/tests/test_exploration_references.py

## Catalog note

Embed local neighbourhoods by fuzzy graph cross-entropy optimisation.


_See also_: [methods index](index.md).