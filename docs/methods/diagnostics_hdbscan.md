# `hdbscan` — n4m.cluster.hdbscan

_Namespace_: **`n4m.cluster`** · _Fully-qualified_: `n4m.cluster.hdbscan` · _Catalog id_: `diagnostics.hdbscan`

## API surface

**C ABI (ABI 2):** [`n4m_cluster_hdbscan`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/metrics.h#L224). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`Hdbscan(*, min_cluster_size=5, min_samples=None, selection_method='eom', allow_single_cluster=False, count_self=True, preset='none')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L2895).

```python
from n4m.roles import Hdbscan

result = Hdbscan().run(X)
```

Use one sample per row.

**R (source-verified):** [`n4m_hdbscan(min_cluster_size = 5L, min_samples = NULL, selection_method = "eom", allow_single_cluster = FALSE, count_self = TRUE, preset = "none")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1011).

```r
library(n4m)
spec <- n4m_hdbscan()
result <- n4m_run(spec, X)
```

Use one row per sample and one column per feature.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
result = n4m.procedure('diagnostics.hdbscan', X);
```

Use one row per sample and one column per feature.

**JavaScript / WASM (source-verified):** [`Hdbscan.run(X)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L3073).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const result = new n4m.Hdbscan().run(X);
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, run_procedure};

let ctx = Context::new()?;
let id = "diagnostics.hdbscan";
let inputs = FitInputs::new(x);
let result = run_procedure(&ctx, id, None, &inputs)?;
let labels = result.int64_vector("labels")?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row.

**Python function:** [`hdbscan(x: ArrayLike, min_cluster_size: int, min_samples: int, *, selection: str = 'eom', allow_single_cluster: bool = False)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/metrics/diagnostics.py#L752). Import it with `from n4m.metrics.diagnostics import hdbscan`. It has the parameters of this signature and not those of the table.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `min_cluster_size` | `int` | `5` | Smallest number of spectra accepted as a cluster. Minimum `2`. |
| `min_samples` | `int` (optional) | `5` | Number of neighbours used to estimate local density. Minimum `1`. |
| `selection_method` | `enum` | `"eom"` | Select clusters by excess of mass or by extracting leaves of the density hierarchy. Values are `eom`, `leaf`. |
| `allow_single_cluster` | `bool` | `false` | Allow the hierarchy to return one cluster for the entire population. |
| `count_self` | `bool` | `true` | Include the observation itself in the density count by default. Disable this to count only other rows. |
| `preset` | `enum` | `"none"` | The hdbscan_generic preset counts other rows. Supply the runtime tie permutation separately. Values are `none`, `hdbscan_generic`. |

A parameter that a call leaves unset (`None` in Python, `NULL` in R) takes the default of this table.

### Presets

`preset="<id>"` applies the values below. Fixed values are the package's conventions; an explicit other value is refused. Defaults are package argument defaults that an explicit value overrides. An explicit value equal to the catalog default counts as unset under a preset; use `preset="none"` to run with explicit options only.

| Preset | Reference | Fixed | Defaults |
|---|---|---|---|
| `hdbscan_generic` | hdbscan.HDBSCAN 0.8.44 generic with runtime tie permutation | `count_self=false`, `mst_tie_order=recorded` | — |

## Explanations

### Bibliographic source

Campello, Moulavi & Sander (2013), *Density-Based Clustering Based on Hierarchical Density Estimates*, in Advances in Knowledge Discovery and Data Mining (PAKDD 2013), Lecture Notes in Computer Science 7819, 160–172, https://doi.org/10.1007/978-3-642-37456-2_14 (HDBSCAN*, mutual reachability and the cluster hierarchy); Campello, Moulavi, Zimek & Sander (2015), *Hierarchical Density Estimates for Data Clustering, Visualization, and Outlier Detection*, ACM Transactions on Knowledge Discovery from Data 10(1), 1–51, https://doi.org/10.1145/2733381 (cluster stability, optimal flat extraction by excess of mass, and the GLOSH outlier score); McInnes & Healy (2017), *Accelerated Hierarchical Density Based Clustering*, 2017 IEEE International Conference on Data Mining Workshops (ICDMW), 33–42, https://doi.org/10.1109/ICDMW.2017.12 (the accelerated algorithm of the `hdbscan` package; the accelerated tree search is not ported, the native code runs Prim on the implicit mutual-reachability graph as scikit-learn does).

Reference implementations: Python `hdbscan` 0.8.44, McInnes, Healy & Astels (2017), *hdbscan: Hierarchical density based clustering*, The Journal of Open Source Software 2(11), 205, https://doi.org/10.21105/joss.00205; scikit-learn 1.9.1 `sklearn.cluster.HDBSCAN`, Pedregosa et al. (2011), *Scikit-learn: Machine Learning in Python*, Journal of Machine Learning Research 12, 2825–2830, https://jmlr.org/papers/v12/pedregosa11a.html.

### Mathematical principle

The core distance of a row is the Euclidean distance to its `min_samples`-th nearest row, counting the row itself. The mutual-reachability distance is $d_m(a,b)=\max(\mathrm{core}(a),\mathrm{core}(b),d(a,b))$. A minimum spanning tree over $d_m$ (Prim on the implicit graph) gives a single-linkage hierarchy. It is condensed with `min_cluster_size`, with density $\lambda=1/d$, and clusters are selected by excess of mass (EOM, a node is replaced by its children only when their summed stability is strictly larger) or as leaves. The result has labels (-1 for noise, clusters numbered by increasing condensed-tree node), membership strengths (scikit-learn `probabilities_`), GLOSH outlier scores in $[0,1]$, cluster persistence and the condensed tree (parent, size, label, birth and death $\lambda$, stability).

### Appropriate uses

Exploratory detection of dense sample groups and outliers in spectral or score spaces, without fixing the number of clusters in advance.

### Limits and validation

Results depend on `min_cluster_size`, `min_samples`, `selection_method` and `allow_single_cluster`, and on the metric, here Euclidean on the supplied features. Membership is a relative strength, not a probability. Cost is quadratic in rows, and workloads above $10^{12}$ distance products are refused; finite inputs with nonzero |x| in [2^-256, 2^256] and spread at most 2^32 are required. Equal-weight MST edges keep Prim insertion order, which scikit-learn leaves unspecified, so designs with tied mutual-reachability weights have a hierarchy that depends on row order.

The hdbscan generic path qualifies four campaign scenarios. Pure noise, the continuum and duplicate rows exercise hierarchies sensitive to MST edge order. The frozen stable-tree fixtures check native condensed-tree structure and ABI behavior.

### Implementation

The ABI-2 symbol `n4m_cluster_hdbscan` (`n4m/metrics.h`, since ABI 2.19.0) is a C++ port of scikit-learn 1.9.1 `sklearn.cluster.HDBSCAN` (`alpha` 1, no `cluster_selection_epsilon` or `max_cluster_size`), with GLOSH scores and persistence from scikit-learn-contrib/hdbscan 0.8.44 (BSD-3-Clause), in `cpp/src/core/clustering/_vendored/hdbscan.cpp`. Parameters of the generic procedure `diagnostics.hdbscan` (role `n4m.roles.Hdbscan`): `min_cluster_size` (default 5, at least 2), `min_samples` (unset means `min_cluster_size`, the scikit-learn convention; between 1 and the row count), `selection_method` (`eom` default, `leaf`; `selection` in the Python function), `allow_single_cluster` (default false). `parity/generators/hdbscan_v1.py` writes the reference fixture `parity/fixtures/hdbscan_v1.json`, which `cpp/tests/test_hdbscan.cpp` checks. Python `n4m.metrics.diagnostics.hdbscan`, JS/WASM `clusterHdbscan`.

### Sources and provenance

https://doi.org/10.1007/978-3-642-37456-2_14; https://doi.org/10.1145/2733381; https://doi.org/10.1109/ICDMW.2017.12; https://doi.org/10.21105/joss.00205; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/clustering/_vendored/hdbscan.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/parity/fixtures/hdbscan_v1.json; https://github.com/GBeurier/nirs4all-methods/blob/main/docs/dev/hdbscan.md

## Qualification

Primary reference: hdbscan.HDBSCAN.fit 0.8.44.
Generic Euclidean HDBSCAN with hdbscan_generic. Supply the number of other neighbors and the installed NumPy argsort permutation of the generic Prim edges as mst_tie_order. Only ties in native weights use that order.

[Package source or manual](https://github.com/scikit-learn-contrib/hdbscan/tree/release-0.8.44)

Partition and noise, membership, GLOSH and cluster persistence. Cluster labels are aligned by member identity.

All eight seeded cases including noise, a continuum and duplicates agree with hdbscan 0.8.44. The two-band reflectance control isolates distance cancellation in GLOSH. Elementwise atol 1e-12 + rtol 1e-10.
`benchmarks/cross_binding/tests/test_published_diagnostics.py:test_published_diagnostic`

## Catalog note

Euclidean HDBSCAN uses mutual reachability, Prim's minimum spanning tree, a condensed tree, and EOM or leaf selection. A stable sort keeps Prim insertion order within each equal weight; the order of equal-weight edges is not specified by the method, and unstable sorts in other implementations can change tied hierarchies. Frozen stable-tree fixtures exercise native traversal, duplicate handling and the public ABI.


_See also_: [methods index](index.md).