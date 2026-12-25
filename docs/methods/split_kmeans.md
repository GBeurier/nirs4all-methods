# `split_kmeans` — K-means++ representative-sample split

_Group_: **Splitters** · _C ABI_: `n4m_model_selection_kmeans_*`

## Description

K-means++ diversity splitter.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `test_size` | `double` | `0.25` | Fraction of observations assigned to the held-out partition. Minimum `0.0`. Maximum `1.0`. |
| `seed` | `int` (optional) | `0` | Seed that makes random draws reproducible. Minimum `0`. |
| `max_iter` | `int` | `100` | Maximum iterations for iterative solvers. Minimum `1`. |
| `metric` | `enum` | `"euclidean"` | Use Euclidean distance, absolute differences summed over predictors or one minus cosine similarity. This affects representative selection only. Values are `euclidean`, `manhattan`, `cosine`. |
| `pca_components` | `int` | `0` | Project the split design onto this many centered principal components before computing distances. Zero keeps all original columns. Minimum `0`. |

A parameter that a call leaves unset (`None` in Python, `NULL` in R) takes the default of this table.

## API and bindings

**C ABI (ABI 2):** [`n4m_model_selection_kmeans_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/model_selection.h#L124) · [`n4m_model_selection_kmeans_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/model_selection.h#L127) · [`n4m_model_selection_kmeans_split`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/model_selection.h#L128). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`KMeans(*, test_size=0.25, seed=None, max_iter=100, metric='euclidean', pca_components=0)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L9092).

```python
from n4m.roles import KMeans

folds = list(KMeans().split(X))
```

Use one sample per row.

**R (source-verified):** [`n4m_kmeans(test_size = 0.25, seed = NULL, max_iter = 100L, metric = "euclidean", pca_components = 0L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L2125).

```r
library(n4m)
spec <- n4m_kmeans()
folds <- n4m_split(spec, X)
```

Use one row per sample and one column per feature.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
result = n4m.procedure('splitters.kmeans', X);
folds = result.folds;  % Add 1 to train and test indices before indexing X.
```

Use one row per sample and one column per feature.

**JavaScript / WASM (source-verified):** [`KMeans.split(X)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L9859).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const folds = new n4m.KMeans().split(X);
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, run_procedure};

let ctx = Context::new()?;
let id = "splitters.kmeans";
let inputs = FitInputs::new(x);
let result = run_procedure(&ctx, id, None, &inputs)?;
let folds = result.folds()?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row.

## Explanations

### Bibliographic source

Arthur & Vassilvitskii (2007), *k-means++: The Advantages of Careful Seeding*, SODA, 1027–1035 (https://dl.acm.org/doi/10.5555/1283383.1283494). Lloyd (1982), *Least squares quantization in PCM*, IEEE Transactions on Information Theory 28(2), 129–137, https://doi.org/10.1109/TIT.1982.1056489. The surrounding representative split is implementation-specific.

### Mathematical principle

Set k to the requested training count, initialize k centroids with seeded k-means++, and run Lloyd iterations up to `max_iter`. Select the nearest observed sample to each centroid, deduplicate those indices, and use the sorted complement as test.

### Appropriate uses

Selecting observed spectra near cluster centers as a representative training subset.

### Limits and validation

Deduplication can yield fewer training samples than requested when centroids choose the same row. Results depend on scaling and seed; the native PCG64 implementation is not scikit-learn KMeans. With the same initial centres, R `stats::kmeans(algorithm = 'Lloyd')` selects the same rows when the number of clusters is at most half the rows; at 30 clusters of 40 rows the two Lloyd fits stop in different partitions.

### Implementation

Python role API `n4m.model_selection.splitters.KMeans`; binding class `KMeansSplitter`; ABI 2 family `n4m_model_selection_kmeans_{create,split,destroy}`. Primary reference: scikit-learn `KMeans` with explicit starting centres and one Lloyd fit (shared initialisation, `bindings/python/tests/test_catalog_splitter_references.py::test_kmeans_representatives_with_shared_initial_centroids`). Secondary reference: R `stats::kmeans(algorithm = 'Lloyd')` (R 4.3.3, `iter.max = 100`) with the native k-means++ centres passed as `centers` and the training rows taken as the observed row nearest to each fitted centre, `equivalent-on-domain` (clusters at most half the rows): identical row sets on the six clustered campaign cases and on unstructured data with 5 to 20 clusters of 40 to 200 rows (`benchmarks/cross_binding/tests/test_published_references_splitters.py::test_kmeans_matches_r_lloyd_on_clustered_rows`).

The ABI-2 implementation is the `n4m_model_selection_kmeans_*` lifecycle in libn4m.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/splitters/kmeans.h; https://dl.acm.org/doi/10.5555/1283383.1283494; https://doi.org/10.1109/TIT.1982.1056489

## Qualification

No published implementation verified. The qualified scikit-learn Lloyd profile covers clustering with matched initial centers. The complete representative-selection splitter has no published implementation verified.

- Secondary: ml-kmeans kmeans 7.0.1 (`equivalent-on-domain`). Partial control of Lloyd clustering from identical starting centers, followed by nearest observed representatives and the exact holdout complement.

- Secondary: stats::kmeans 4.3.3 (`equivalent-on-domain`). Partial control of Lloyd clustering from identical starting centers, followed by nearest observed representatives and the exact holdout complement.

- Secondary: sklearn.cluster.KMeans 1.9.1 (`equivalent-on-domain`). Partial control of Lloyd clustering from identical starting centers, followed by nearest observed representatives and the exact holdout complement.


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)