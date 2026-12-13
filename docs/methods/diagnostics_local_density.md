# `local_density` — n4m.diagnostics.local_density

_Namespace_: **`n4m.diagnostics`** · _Fully-qualified_: `n4m.diagnostics.local_density` · _Catalog id_: `diagnostics.local_density`

## API surface

**C ABI:** no standalone exported symbol is declared for this method.

**Python (verified public re-export):** `from n4m.roles import LocalDensity`

**Signature:** [`LocalDensity(*, valid_mask = (), mode = 'training', n_neighbors = 20, profile = 'fixed_k')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L2293)

**R (source-verified):** [`n4m_local_density(valid_mask = c(), mode = "training", n_neighbors = 20L, profile = "fixed_k")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R).

```r
library(n4m)
result <- n4m_local_density()
```

**MATLAB / Octave:** no current source-verified entry point was found for this catalog method.

### Parameters

| Name | Type | Default |
|---|---|---|
| `valid_mask` | `—` | `()` |
| `mode` | `—` | `'training'` |
| `n_neighbors` | `—` | `20` |
| `profile` | `—` | `'fixed_k'` |

## Explanations

### Bibliographic source

Breunig, Kriegel, Ng and Sander (2000), *LOF: identifying density-based local outliers*, ACM SIGMOD Record 29(2), 93–104, https://doi.org/10.1145/335191.335388.

Reference implementations: scikit-learn 1.9.1 `sklearn.neighbors.LocalOutlierFactor`, Pedregosa et al. (2011), *Scikit-learn: Machine Learning in Python*, Journal of Machine Learning Research 12, 2825–2830, https://jmlr.org/papers/v12/pedregosa11a.html; R `dbscan::lof` 1.3.0, Hahsler, Piekenbrock and Doran (2019), *dbscan: Fast Density-Based Clustering with R*, Journal of Statistical Software 91(1), 1–30, https://doi.org/10.18637/jss.v091.i01.

### Mathematical principle

Let $N_k(p)$ be the $k$ nearest reference rows of $p$ in Euclidean distance (ties broken by row index), $d_k(o)$ the distance of $o$ to its $k$-th nearest reference row, $\mathrm{reach}_k(p,o)=\max(d_k(o),d(p,o))$ and $\mathrm{lrd}_k(p)=1/\mathrm{mean}_{o\in N_k(p)}\mathrm{reach}_k(p,o)$. The score is $\mathrm{LOF}_k(p)=\mathrm{mean}_{o\in N_k(p)}\mathrm{lrd}_k(o)/\mathrm{lrd}_k(p)$, the mean neighbor reachability density divided by the row density. Training mode scores the rows against their own neighborhoods and excludes the row itself; novelty mode fits the reference on `X_target` and scores the query rows against it. The effective $k$ is `n_neighbors` capped by the reference rows minus one, and fewer than two reference rows give no score.

### Appropriate uses

Comparing local density under an explicit representation, population and Euclidean distance protocol; exposing genuine LOF separately from kNN distance-ratio proxies.

### Limits and validation

The default fixed-k profile resolves distance ties by row index. The training-only `dbscan` profile includes every neighbor at the k-distance and maps the package's undefined zero-over-zero density ratio to 1. Complete data are required; distance over differing masked coordinate subsets is not inferred. LOF is neither a calibrated anomaly probability nor a physical cause label.

The primary scikit-learn 1.9.1 `LocalOutlierFactor` comparisons use negated scores in training and novelty mode. The largest absolute error was 8.88e-16 in S24. The secondary R `dbscan::lof` 1.3.0 comparison uses Euclidean distances (`minPts` equal to `n_neighbors` + 1, Euclidean). Select `profile='dbscan'` for its training neighborhood convention. Four S24 cases pass with maximum absolute error 6.66e-16. On a 9 x 9 lattice the fixed-k profile differs from stock by up to 0.04358. R `dbscan::lof` exposes training scores. Reproduce with `python -m benchmarks.cross_binding.model_references.run --library build/dev-release/cpp/src/libn4m.so --out <dir> --only diagnostics.local_density`.

### Implementation

The generic procedure `diagnostics.local_density` (since ABI 2.20.0, no dedicated C symbol; Python `n4m.roles.LocalDensity`, R `n4m_local_density`) takes `mode` (`training` default, `novelty`), `profile` (`fixed_k` default, `dbscan`), `n_neighbors` (default 20, at least 1), and an optional `valid_mask` whose entries must all be valid (incomplete data are refused). It reuses cpp/src/core/filters/_vendored/lof.c (`n4m_lof_fit`, `n4m_lof_training_scores`, `n4m_lof_score`, brute-force neighbors). The dbscan profile uses finite Euclidean reference rows and admits only training mode. Independent scikit-learn training and novelty witnesses qualify the fixed-k profile.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/estimator/intrinsic_diagnostics.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/tests/test_intrinsic_diagnostics.py; https://github.com/GBeurier/nirs4all-methods/blob/main/docs/intrinsic_diagnostics_contract.v1.json

## Catalog note

>-


_See also_: [methods index](index.md).