# `hdbscan` — n4m.cluster.hdbscan

_Namespace_: **`n4m.cluster`** · _Fully-qualified_: `n4m.cluster.hdbscan` · _Catalog id_: `diagnostics.hdbscan`

## API surface

**C ABI (ABI 2):** [`n4m_cluster_hdbscan`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/metrics.h#L224). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):** `from n4m.metrics.diagnostics import hdbscan`

**Signature:** [`hdbscan(x: ArrayLike, min_cluster_size: int, min_samples: int, *, selection: str = 'eom', allow_single_cluster: bool = False)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/metrics/diagnostics.py#L752)

**R (source-verified):** [`hdbscan(x, min_cluster_size, min_samples, selection = c("eom", "leaf"), allow_single_cluster = FALSE)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/diagnostic_statistics.R).

The source signature has additional required inputs, so no example call is fabricated.

**MATLAB / Octave (source-verified):** [`hdbscan(values, min_cluster_size, min_samples, selection, allow_single_cluster)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/hdbscan.m).

The source signature has additional required inputs, so no example call is fabricated.

### Parameters

| Name | Type | Default |
|---|---|---|
| `x` | `ArrayLike` | `required` |
| `min_cluster_size` | `int` | `required` |
| `min_samples` | `int` | `required` |
| `selection` | `str` | `'eom'` |
| `allow_single_cluster` | `bool` | `False` |

## Explanations

### Bibliographic source

Campello, Moulavi & Sander (2013), *Density-Based Clustering Based on Hierarchical Density Estimates*, in Advances in Knowledge Discovery and Data Mining (PAKDD 2013), Lecture Notes in Computer Science 7819, 160–172, https://doi.org/10.1007/978-3-642-37456-2_14 (HDBSCAN*, mutual reachability and the cluster hierarchy); Campello, Moulavi, Zimek & Sander (2015), *Hierarchical Density Estimates for Data Clustering, Visualization, and Outlier Detection*, ACM Transactions on Knowledge Discovery from Data 10(1), 1–51, https://doi.org/10.1145/2733381 (cluster stability, optimal flat extraction by excess of mass, and the GLOSH outlier score); McInnes & Healy (2017), *Accelerated Hierarchical Density Based Clustering*, 2017 IEEE International Conference on Data Mining Workshops (ICDMW), 33–42, https://doi.org/10.1109/ICDMW.2017.12 (the accelerated algorithm of the `hdbscan` package; the accelerated tree search is not ported, the native code runs Prim on the implicit mutual-reachability graph as scikit-learn does).

Reference implementations: Python `hdbscan` 0.8.44, McInnes, Healy & Astels (2017), *hdbscan: Hierarchical density based clustering*, The Journal of Open Source Software 2(11), 205, https://doi.org/10.21105/joss.00205; scikit-learn 1.9.1 `sklearn.cluster.HDBSCAN`, Pedregosa et al. (2011), *Scikit-learn: Machine Learning in Python*, Journal of Machine Learning Research 12, 2825–2830, https://jmlr.org/papers/v12/pedregosa11a.html.

### Mathematical principle

The core distance of a row is the Euclidean distance to its `min_samples`-th nearest row, counting the row itself. The mutual-reachability distance is $d_m(a,b)=\max(\mathrm{core}(a),\mathrm{core}(b),d(a,b))$. A minimum spanning tree over $d_m$ (Prim on the implicit graph) gives a single-linkage hierarchy. It is condensed with `min_cluster_size`, with density $\lambda=1/d$, and clusters are selected by excess of mass (EOM, a node is replaced by its children only when their summed stability is strictly larger) or as leaves. The result has labels (-1 for noise, clusters numbered by increasing condensed-tree node), membership strengths (scikit-learn `probabilities_`), GLOSH outlier scores in $[0,1]$, cluster persistence and the condensed tree (parent, size, label, birth and death $\lambda$, stability).

### Appropriate uses

Exploratory detection of dense sample groups and outliers in spectral or score spaces, without fixing the number of clusters in advance.

### Limits and validation

Results depend on `min_cluster_size`, `min_samples`, `selection_method` and `allow_single_cluster`, and on the metric, here Euclidean on the supplied features. Membership is a relative strength, not a probability. Cost is quadratic in rows, and workloads above 2.5e9 distance products are refused; finite inputs with nonzero |x| in [2^-256, 2^256] and spread at most 2^32 are required. Equal-weight MST edges keep Prim insertion order, which scikit-learn leaves unspecified, so designs with tied mutual-reachability weights have a hierarchy that depends on row order.

Reference implementations and parity. Primary: scikit-learn 1.9.1 stable minimum spanning tree and the `hdbscan` 0.8.44 condensed tree (composed primitives, deterministic; MST edges sorted stably because the scikit-learn order of equal weights is unspecified). The reference lane measured no new cell against it; the frozen fixture `parity/fixtures/hdbscan_v1.json` and the live test `test_hdbscan_live_pinned_c_abi` of the catalog profiles are its evidence. Secondary: Python `hdbscan` 0.8.44 `HDBSCAN`, equivalent-on-domain, with `algorithm='generic'` (exact all-pairs MST) and `min_samples` equal to the native value minus one (the native counts the row itself). On designs without tied mutual-reachability weights (separated blobs, varying density with EOM and leaf selection, pure noise) labels, membership, GLOSH scores, persistence and the condensed tree agree to 6.7e-14 absolute (4 cells, inside the budget |native − reference| ≤ 1e-12 + 1e-10 |reference|). With tied weights (a continuum, duplicated rows) the hierarchies differ by tie order (2 outside-domain cells), and the package's default KD-tree algorithms already give another partition on all three tie-free designs. No decision is pending for this method. Reproduce with `python -m benchmarks.cross_binding.model_references.run --library build/dev-release/cpp/src/libn4m.so --out <dir> --only diagnostics.hdbscan`.

### Implementation

The ABI-2 symbol `n4m_cluster_hdbscan` (`n4m/metrics.h`, since ABI 2.19.0) is a C++ port of scikit-learn 1.9.1 `sklearn.cluster.HDBSCAN` (`alpha` 1, no `cluster_selection_epsilon` or `max_cluster_size`), with GLOSH scores and persistence from scikit-learn-contrib/hdbscan 0.8.44 (BSD-3-Clause), in `cpp/src/core/clustering/_vendored/hdbscan.cpp`. Parameters of the generic procedure `diagnostics.hdbscan` (role `n4m.roles.Hdbscan`): `min_cluster_size` (default 5, at least 2), `min_samples` (unset means `min_cluster_size`, the scikit-learn convention; between 1 and the row count), `selection_method` (`eom` default, `leaf`; `selection` in the Python function), `allow_single_cluster` (default false). `parity/generators/hdbscan_v1.py` writes the reference fixture `parity/fixtures/hdbscan_v1.json`, which `cpp/tests/test_hdbscan.cpp` checks. Python `n4m.metrics.diagnostics.hdbscan`, JS/WASM `clusterHdbscan`.

### Sources and provenance

https://doi.org/10.1007/978-3-642-37456-2_14; https://doi.org/10.1145/2733381; https://doi.org/10.1109/ICDMW.2017.12; https://doi.org/10.21105/joss.00205; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/clustering/_vendored/hdbscan.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/parity/fixtures/hdbscan_v1.json; https://github.com/GBeurier/nirs4all-methods/blob/main/docs/dev/hdbscan.md

## Catalog note

Euclidean HDBSCAN* ported from scikit-learn 1.9.1 sklearn.cluster.HDBSCAN (mutual reachability, Prim minimum spanning tree with stable ties, condensed tree, excess-of-mass or leaf selection), with GLOSH outlier scores and cluster persistence from scikit-learn-contrib/hdbscan 0.8.44 (BSD-3-Clause, cpp/src/core/clustering/_vendored). The primary reference is composed from scikit-learn primitives and the hdbscan condensed tree with a stable MST edge order (frozen fixture and live test in the catalog profiles); hdbscan 0.8.44 with algorithm='generic' is an equivalent-on-domain secondary that agrees to 6.7e-14 on tie-free designs and differs by tie order on designs with tied mutual-reachability weights. Reference gate: parity/generators/hdbscan_v1.py -> parity/fixtures/hdbscan_v1.json, cpp/tests/test_hdbscan.cpp; reuse assessment in docs/dev/hdbscan.md.


_See also_: [methods index](index.md).