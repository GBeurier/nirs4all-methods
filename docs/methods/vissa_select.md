# `vissa_select` — VISSA — Variable Iterative Space-Shrinkage

_Group_: **Variable selector** · _Registry tolerance_: `0.0`
 · _Parity reference_: **paper-only** (Qualified out of band against Deng et al. 2014 authors' vissa.m (Octave) with recorded draws: benchmarks/cross_binding/qualify_selector_published.py.)

## Description

VISSA-PLS — Variable Iterative Space Shrinkage (§49)

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `n_components` | `int` | `10` | current public binding signature |
| `n_folds` | `int` | `5` | current public binding signature |
| `pretreatment` | `str` | `'center'` | current public binding signature |
| `n_submodels` | `int` | `5000` | current public binding signature |
| `ratio` | `float` | `0.05` | current public binding signature |
| `seed` | `int` | `0` | current public binding signature |

## Explanations

### Bibliographic source

Deng, B.-C., Yun, Y.-H., Liang, Y.-Z. & Yi, L.-Z. (2014). *A novel variable selection approach that iteratively optimizes variable space using weighted binary matrix sampling*. Analyst 139(19), 4836–4845. Verified primary link: [https://doi.org/10.1039/C4AN00730A](https://doi.org/10.1039/C4AN00730A).

### Mathematical principle

Each step draws `n_submodels` sub-models (5000) by weighted binary matrix sampling: variable j enters a sub-model with its current weight. Every sub-model is scored by its minimum RMSECV over 1 to `n_components` components (`n_folds` folds, centred or autoscaled data); the new weight of a variable is its frequency in the best `ratio` (5 %) of the sub-models. A step is kept only while it lowers the mean RMSECV of the best sub-models. Outer rounds repeat these inner shrinking steps on the variables of weight 1 and stop at the first round that does not improve the RMSECV; the selection is the last improving variable space.

### Appropriate uses

Iteratively shrinking the variable space by weighted binary matrix sampling while the RMSECV of the best sub-models improves.

### Limits and validation

Thousands of sub-models per step make it costly; sampling weights are path-dependent and stochastic, so reported subsets need independent assessment.

### Implementation

`cpp/src/core/vissa_selection.cpp`, a port of the authors' MATLAB code of 3 April 2014 that the paper links (`vissa.m`, `vissa_round.m`, `plscvfold.m`). Primary reference: that code (SourceForge `multivariate-analysis`, VISSA.rar), run in GNU Octave; it is not redistributed, and the harness reads it from the `N4M_SELECTOR_REFERENCES` directory, pinned by SHA-256. The later File Exchange version (BSD-2, August 2014) is a different procedure and is not ported. Secondary reference: auswahl VISSA, known-divergence (fixed `n_features_to_select`, scikit-learn PLS without component optimisation, integer-truncated frequencies). The native result is proven against the primary reference with its recorded random draws injected through the `draws` fit input: the selected variables and the exposed criteria agree within atol 1e-12 + rtol 1e-10 ([selector published references](../parity/selector_published_references.md)).

### Sources and provenance

Current implementation: [cpp/src/core/vissa_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/vissa_selection.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_feature_selection_vissa_select_v2`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L254) · [`n4m_feature_selection_vissa_select`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L592). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.feature_selection.wrapper import VISSA
```

Source signature: `VISSA(*, n_components: int = 10, n_folds: int = 5, pretreatment: str = 'center', n_submodels: int = 5000, ratio: float = 0.05, seed: int = 0)` ([`n4m/_impl/selection.py`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/selection.py#L398)).

**R (source-verified):** [`vissa_select(X, Y, n_components = 10L, n_folds = 5L, pretreatment = c("center", "autoscaling"), n_submodels = 5000L, ratio = 0.05, seed = 0L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/methods_extra.R).

```r
library(n4m)
result <- vissa_select(X, Y)
```

**MATLAB / Octave (source-verified):** [`vissa_select(X, Y, n_components, n_folds, pretreatment, n_submodels, ... ratio, seed)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/vissa_select.m).

The source signature has additional required inputs, so no example call is fabricated.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📜 **Paper-only** — no executable parity reference; the paper citation is recorded in *Bibliographic source*.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)