# `split_kmeans` — K-means++ representative-sample split

_Group_: **Splitters** · _C ABI_: `n4m_model_selection_kmeans_*`

## Description

K-means++ diversity splitter.

## Parameters

| Name | Type | Default |
|------|------|---------|
| `test_size` | `float` | `0.25` |
| `seed` | `int` | `0` |
| `max_iter` | `int` | `100` |

## API and bindings

**C ABI (ABI 2):** [`n4m_model_selection_kmeans_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/model_selection.h#L124) · [`n4m_model_selection_kmeans_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/model_selection.h#L127) · [`n4m_model_selection_kmeans_split`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/model_selection.h#L128). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.model_selection.splitters import KMeans
```

Source signature: [`KMeans(test_size: float = 0.25, seed: int = 0, max_iter: int = 100)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/splitters.py#L272).

**R** · [Usage example](https://methods.nirs4all.org/methods/split_kmeans.html#panel-r) · [Binding source](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L2089)

**MATLAB / Octave** · [Usage example](https://methods.nirs4all.org/methods/split_kmeans.html#panel-matlab) · [Binding source](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m)

## Explanations

### Bibliographic source

Arthur & Vassilvitskii (2007), *k-means++: The Advantages of Careful Seeding*, SODA, 1027–1035 (https://dl.acm.org/doi/10.5555/1283383.1283494). Lloyd (1982), *Least squares quantization in PCM*, IEEE Transactions on Information Theory 28(2), 129–137, https://doi.org/10.1109/TIT.1982.1056489. The surrounding representative split is implementation-specific.

### Mathematical principle

Set k to the requested training count, initialize k centroids with seeded k-means++, and run Lloyd iterations up to `max_iter`. Select the nearest observed sample to each centroid (the first of equally near ones), deduplicate those indices, and use the sorted complement as test.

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