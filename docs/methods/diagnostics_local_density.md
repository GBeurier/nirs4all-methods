# `local_density` — n4m.diagnostics.local_density

_Namespace_: **`n4m.diagnostics`** · _Fully-qualified_: `n4m.diagnostics.local_density` · _Catalog id_: `diagnostics.local_density`

## API surface

**C ABI:** no standalone exported symbol is declared for this method.

**Python (verified public re-export):** `from n4m.roles import LocalDensity`

**Signature:** [`LocalDensity(*, valid_mask = (), mode = 'training', n_neighbors = 20, neighbourhood = 'k_distance', density_offset = 0, preset = 'none')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L2750)

**R (source-verified):** [`n4m_local_density(valid_mask = c(), mode = "training", n_neighbors = 20L, neighbourhood = "k_distance", density_offset = 0.0, preset = "none")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R).

```r
library(n4m)
result <- n4m_local_density()
```

**MATLAB / Octave** · [Usage example](https://methods.nirs4all.org/methods/diagnostics_local_density.html#panel-matlab) · [Binding source](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m)

### Parameters

| Name | Type | Default |
|---|---|---|
| `valid_mask` | `—` | `()` |
| `mode` | `—` | `'training'` |
| `n_neighbors` | `—` | `20` |
| `neighbourhood` | `—` | `'k_distance'` |
| `density_offset` | `—` | `0` |
| `preset` | `—` | `'none'` |

### Presets

`preset="<id>"` applies the values below. Fixed values are the package's conventions; an explicit other value is refused. Defaults are package argument defaults that an explicit value overrides. An explicit value equal to the catalog default counts as unset under a preset; use `preset="none"` to run with explicit options only.

| Preset | Reference | Fixed | Defaults |
|---|---|---|---|
| `sklearn` | scikit-learn 1.9 LocalOutlierFactor | `neighbourhood=exactly_k`, `density_offset=1e-10` | — |

## Explanations

### Bibliographic source

Breunig, Kriegel, Ng and Sander (2000), *LOF: identifying density-based local outliers*, ACM SIGMOD Record 29(2), 93–104, https://doi.org/10.1145/335191.335388.

Reference implementations: R `dbscan::lof` 1.3.0, Hahsler, Piekenbrock and Doran (2019), *dbscan: Fast Density-Based Clustering with R*, Journal of Statistical Software 91(1), 1–30, https://doi.org/10.18637/jss.v091.i01; scikit-learn 1.9.1 `sklearn.neighbors.LocalOutlierFactor`, Pedregosa et al. (2011), *Scikit-learn: Machine Learning in Python*, Journal of Machine Learning Research 12, 2825–2830, https://jmlr.org/papers/v12/pedregosa11a.html.

### Mathematical principle

Let $N_k(p)$ be the reference rows of $p$ at or within its $k$-distance in Euclidean distance (every tie included), $d_k(o)$ the distance of $o$ to its $k$-th nearest reference row, $\mathrm{reach}_k(p,o)=\max(d_k(o),d(p,o))$ and $\mathrm{lrd}_k(p)=1/\mathrm{mean}_{o\in N_k(p)}\mathrm{reach}_k(p,o)$. The score is $\mathrm{LOF}_k(p)=\mathrm{mean}_{o\in N_k(p)}\mathrm{lrd}_k(o)/\mathrm{lrd}_k(p)$, the mean neighbor reachability density divided by the row density. Training mode scores the rows against their own neighborhoods and excludes the row itself; novelty mode fits the reference on `X_target` and scores the query rows against it. The effective $k$ is `n_neighbors` capped by the reference rows minus one, and fewer than two reference rows give no score.

### Appropriate uses

Comparing local density under an explicit representation, population and Euclidean distance protocol; exposing genuine LOF separately from kNN distance-ratio proxies.

### Limits and validation

The default k_distance neighbourhood includes every neighbor at the k-distance, in training and novelty mode, and maps the undefined ratio of two infinite densities to 1, as `dbscan::lof` does. The sklearn preset reproduces scikit-learn: exactly k neighbors with distance ties broken by row index and 1e-10 added to the mean reachability distance. Complete data are required; distance over differing masked coordinate subsets is not inferred. LOF is neither a calibrated anomaly probability nor a physical cause label.

The primary R `dbscan::lof` 1.3.0 comparison uses Euclidean distances (`minPts` equal to `n_neighbors` + 1) and the default neighbourhood. Five training cases pass with maximum absolute error 6.66e-16, including a 9 x 9 tied lattice and 25 latent-reflectance spectra on 220 channels. R `dbscan::lof` exposes training scores only; novelty scores have no published k-distance implementation and are checked against the paper's equations. The secondary scikit-learn 1.9.1 `LocalOutlierFactor` comparisons use negated scores with `preset='sklearn'` in training and novelty mode; the largest absolute error was 8.88e-16. On the lattice the default neighbourhood differs from scikit-learn by up to 0.04358. Reproduce with `python -m benchmarks.cross_binding.model_references.run --library build/dev-release/cpp/src/libn4m.so --out <dir> --only diagnostics.local_density`.

### Implementation

The generic procedure `diagnostics.local_density` (since ABI 2.20.0, no dedicated C symbol; Python `n4m.roles.LocalDensity`, R `n4m_local_density`) takes `mode` (`training` default, `novelty`), `neighbourhood` (`k_distance` default, `exactly_k`), `density_offset` (default zero), `n_neighbors` (default 20, at least 1), and an optional `valid_mask` whose entries must all be valid (incomplete data are refused). It reuses cpp/src/core/filters/_vendored/lof.c (`n4m_lof_fit_with_ties`, `n4m_lof_fit`, `n4m_lof_training_scores`, `n4m_lof_score`, brute-force neighbors) on finite Euclidean reference rows. Stock `dbscan::lof` qualifies the default neighbourhood in training mode; scikit-learn qualifies the sklearn preset in both modes.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/estimator/intrinsic_diagnostics.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/tests/test_intrinsic_diagnostics.py; https://github.com/GBeurier/nirs4all-methods/blob/main/docs/intrinsic_diagnostics_contract.v1.json

## Catalog note

>-


_See also_: [methods index](index.md).