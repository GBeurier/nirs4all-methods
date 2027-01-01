# `jaccard_matrix` — n4m.cluster.jaccard_matrix

_Namespace_: **`n4m.cluster`** · _Fully-qualified_: `n4m.cluster.jaccard_matrix` · _Catalog id_: `diagnostics.cluster_jaccard_matrix`

## API surface

**C ABI:** [`n4m_cluster_jaccard_matrix`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/metrics.h#L258). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`ClusterJaccardMatrix(*, n_clusters_a=None, n_clusters_b=None)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L2773).

```python
from n4m.roles import ClusterJaccardMatrix

result = ClusterJaccardMatrix(n_clusters_a=n_clusters_a, n_clusters_b=n_clusters_b).run(X, labels=labels, groups=groups)
```

Use one sample per row. The role requires X only for the row count. Pass any matrix with one row per sample. Give both cluster counts. Assign an integer label to each row. Give each row an integer group code.

**R (source-verified):** [`n4m_cluster_jaccard_matrix(n_clusters_a = NULL, n_clusters_b = NULL)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L981).

```r
library(n4m)
spec <- n4m_cluster_jaccard_matrix(
  n_clusters_a = n_clusters_a,
  n_clusters_b = n_clusters_b
)
result <- n4m_run(spec, X, labels = labels, groups = groups)
```

Use one row per sample and one column per feature. Provide integer labels for each sample. Give a group ID for each row. Give both cluster counts and number clusters from zero.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
params = struct('n_clusters_a', n_clusters_a, 'n_clusters_b', n_clusters_b);
aux = struct('labels', labels, 'groups', groups);
result = n4m.procedure('diagnostics.cluster_jaccard_matrix', X, params, [], [], aux);
```

Use one row per sample and one column per feature. Provide integer labels for each sample. Give a group ID for each row. Give both cluster counts and number clusters from zero.

**JavaScript / WASM (source-verified):** [`ClusterJaccardMatrix.run(X, undefined, { labels, groups })`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L2924).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const result = new n4m.ClusterJaccardMatrix({ n_clusters_a, n_clusters_b }).run(X, undefined, { labels, groups });
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row. The role requires X only for the row count. Pass any matrix with one row per sample. Give both cluster counts. Assign an integer label to each row. Give each row an integer group code.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, Params, run_procedure};

let ctx = Context::new()?;
let id = "diagnostics.cluster_jaccard_matrix";
let inputs = FitInputs::new(x).labels(&labels).groups(&groups);
let mut params = Params::new(&ctx, id)?;
params.set_int("n_clusters_a", n_clusters_a)?;
params.set_int("n_clusters_b", n_clusters_b)?;
let result = run_procedure(&ctx, id, Some(&params), &inputs)?;
let jaccard = result.double_matrix("jaccard")?;
```

Represent matrices with n4m::MatrixRef. Use zero-based cluster labels and groups aligned with x. Give the cluster count for each partition.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_clusters_a` | `int` (required) | `—` | Declared number of clusters in the first partition. Minimum `0`. |
| `n_clusters_b` | `int` (required) | `—` | Declared number of clusters in the second partition. Minimum `0`. |

## Explanations

### Bibliographic source

Jaccard (1912), *The distribution of the flora in the alpine zone*, New Phytologist 11(2), 37–50, https://doi.org/10.1111/j.1469-8137.1912.tb05611.x; Hennig (2007), *Cluster-wise assessment of cluster stability*, Computational Statistics & Data Analysis 52(1), 258–271, https://doi.org/10.1016/j.csda.2006.11.025.

### Mathematical principle

For two labelings of the same $n$ elements, unassigned (negative) labels belong to no cluster. The kernel counts $|A_i|$, $|B_j|$ and $|A_i\cap B_j|$ and returns $J_{ij}=|A_i\cap B_j|/(|A_i|+|B_j|-|A_i\cap B_j|)$ for every cluster pair, NaN when both clusters are empty.

### Appropriate uses

Matching the clusters of a resampled or perturbed partition to a reference partition, for example to count how often each reference cluster reappears under subsampling.

### Limits and validation

The Jaccard index ignores unassigned elements and cluster shape; the caller restricts both labelings to the elements they share. Matching and thresholds are the caller's protocol (see `n4m_linear_sum_assignment`). The matrix is limited to 100 million cells.

### Implementation

The ABI-2 symbol `n4m_cluster_jaccard_matrix` in `n4m/metrics.h` is implemented in `cpp/src/c_api/c_api_preflight.cpp` and wrapped in JS/WASM by `clusterJaccardMatrix`. `parity/generators/cluster_matching_null_v1.py` writes scikit-learn 1.9.1 `contingency_matrix` references to `parity/fixtures/cluster_matching_null_v1.json`, which `cpp/tests/test_cluster_matching_null.cpp` checks exactly.

### Sources and provenance

https://doi.org/10.1111/j.1469-8137.1912.tb05611.x; https://doi.org/10.1016/j.csda.2006.11.025; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_preflight.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/parity/fixtures/cluster_matching_null_v1.json

## Qualification

Primary reference: OTclust::jaccard 1.0.6.
Two ordinary populated partitions with consecutive cluster labels and no noise. Map native zero-based labels to R one-based labels. The package returns the Jaccard matrix only.

[Package source or manual](https://search.r-project.org/CRAN/refmans/OTclust/html/jaccard.html)

Jaccard similarity matrix. The analytic witness covers intersection and marginal counts, noise and declared empty clusters.

3/3 role comparisons passed exactly on the complete 2×3, 3×2 and 3×3 cluster matrices (maximum absolute and relative differences 0). Elementwise atol 1e-12 + rtol 1e-10.
`benchmarks/cross_binding/tests/test_published_diagnostics.py:test_published_diagnostic`

## Catalog note

Cluster overlap between two partitions of the same elements: intersection counts, cluster sizes and Jaccard indices |A_i ∩ B_j| / |A_i ∪ B_j|, with negative labels unassigned. Analytic regression control: parity/generators/cluster_matching_null_v1.py -> parity/fixtures/cluster_matching_null_v1.json, cpp/tests/test_cluster_matching_null.cpp.


_See also_: [methods index](index.md).