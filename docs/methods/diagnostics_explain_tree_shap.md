# `tree_shap` — n4m.explain.tree_shap

_Namespace_: **`n4m.explain`** · _Fully-qualified_: `n4m.explain.tree_shap` · _Catalog id_: `diagnostics.explain.tree_shap`

## API surface

**C ABI:** [`n4m_explain_tree_path_dependent_v1`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/explain.h#L287). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`tree_shap(X: ArrayLike, ensemble: TreeEnsemble, *, feature_group: ArrayLike | None = None, n_groups: int | None = None)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/explain.py#L600).

```python
from n4m.explain import tree_shap

import numpy as np
from n4m.explain import TreeEnsemble

# forest is a fitted single-output scikit-learn RandomForestRegressor.
trees = [model.tree_ for model in forest.estimators_]
left = np.concatenate([t.children_left for t in trees])
ensemble = TreeEnsemble(
    tree_offsets=np.cumsum([0] + [t.node_count for t in trees]),
    feature=np.where(left < 0, -1, np.concatenate([t.feature for t in trees])),
    threshold=np.concatenate([t.threshold for t in trees]),
    left=left,
    right=np.concatenate([t.children_right for t in trees]),
    cover=np.concatenate([t.weighted_n_node_samples for t in trees]),
    value=np.concatenate([t.value[:, 0, 0] for t in trees]),
    n_outputs=1,
    tree_scale=1 / len(trees),
)
result = tree_shap(X, ensemble)
```

Use spectra X with the same feature order as the fitted tree ensemble.

**R (source-verified):** [`tree_shap(x, ensemble, feature_group = NULL, n_groups = if (is.null(feature_group)) ncol(x) else max(feature_group) + 1)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/tree_shap.R).

```r
library(n4m)
result <- tree_shap(X, ensemble)
```

Supply spectra and the fitted tree ensemble in the n4m node format with zero-based indices.

**MATLAB / Octave (source-verified):** [`n4m.tree_shap(x, ensemble, feature_group, n_groups)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/tree_shap.m).

```matlab
addpath('bindings/matlab');
result = n4m.tree_shap(X, ensemble);
```

Supply spectra and the fitted tree ensemble in the n4m node format with zero-based indices.

**JavaScript / WASM (source-verified):** [`treeShap({ X, trees })`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/explain.ts).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const result = n4m.treeShap({ X, trees });
```

Use matrices with rows, cols and a row-major Float64Array named data. Use spectra X with the same feature order as the fitted tree ensemble. Supply a FlatTreeEnsemble as trees.

**Rust (source-verified):** [`n4m::explain::tree_shap`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/explain.rs).

```rust
use n4m::explain::tree_shap;
use n4m::Context;

let ctx = Context::new()?;
let result = tree_shap(&ctx, x, ensemble, None)?;
```

Use a MatrixRef of spectra and a fitted n4m::explain::TreeEnsemble with the same feature order.

### Parameters

This table gives the parameters of the Python function `tree_shap`.

| Name | Type | Default |
|------|------|---------|
| `X` | `ArrayLike` | `required` |
| `ensemble` | `TreeEnsemble` | `required` |
| `feature_group` | `ArrayLike \| None` | `None` |
| `n_groups` | `int \| None` | `None` |

## Explanations

### Bibliographic source

Lundberg, Erion, Chen, DeGrave, Prutkin, Nair, Katz, Himmelfarb, Bansal and Lee (2020), From local explanations to global understanding with explainable AI for trees, Nature Machine Intelligence 2, 56-67, Algorithm 2, https://doi.org/10.1038/s42256-019-0138-9.

### Mathematical principle

Path-dependent TreeSHAP computes exact Shapley values of the conditional expectation estimated by each tree, where an absent feature follows both children weighted by their training covers. Algorithm 2 tracks, along each root-to-leaf path, the proportion of coalitions of each size that reach the node (extend and unwind of the unique-feature path), giving polynomial cost in depth instead of exponential cost in features. Zero fractions are cover[child]/(cover[left]+cover[right]) and the expected value is the same recursive cover-weighted mean, so additivity is exact for every tree. The ensemble output is base_offset plus tree_scale times the sum of leaf values; grouped values are sums of per-feature values.

### Appropriate uses

Exact explanations of exported decision trees, random forests (tree_scale 1/n_trees) and gradient-boosted ensembles (learning rate and base offset), with multi-output leaves, scikit-learn/LightGBM or XGBoost split conventions and default-left handling of missing values.

### Limits and validation

Branch covers estimate path probabilities from the training samples. Even for independent features these estimates can give different contributions from interventional SHAP. Groups sum individual contributions. Supply positive, finite covers, finite thresholds and finite leaf values. Missing values require `default_left`.

### Implementation

A C++17 kernel behind n4m_explain_tree_path_dependent_v1, written after the reference shap tree_shap.h with an explicit stack so deep trees cannot exhaust small WebAssembly stacks, consumes a flat ensemble of concatenated nodes with per-tree offsets and local child indices. Python n4m.explain.tree_shap and JavaScript treeShap marshal the ABI. Tests compare a brute-force conditional-expectation oracle and pin parity with shap 0.51 TreeExplainer (tree_path_dependent) for scikit-learn trees, forests and gradient boosting.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/explain.h; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/explain/tree_shap.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/explain/explain_common.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_explain.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/tests/test_explain.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/tests/test_explain.py; https://github.com/GBeurier/nirs4all-methods/blob/main/docs/EXPLAIN.md

## Catalog note

Path-dependent TreeSHAP (Lundberg et al. 2020, Algorithm 2) over a generic flat multi-output tree ensemble with cover-consistent zero fractions; grouped values are sums of per-feature values.


_See also_: [methods index](index.md).