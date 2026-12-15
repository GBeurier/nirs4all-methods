# `vissa_select` — VISSA — Variable Iterative Space-Shrinkage

_Group_: **Variable selector** · _Registry tolerance_: `0.0`
 · _Parity reference_: **published reference, recorded draws** (Deng et al. vissa.m (2014))

## Description

VISSA-PLS — Variable Iterative Space Shrinkage (§49)

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `n_components` | `int` | `10` | Number of latent components extracted (k). |
| `n_folds` | `int` | `5` | Number of cross-validation folds used inside the selector. |
| `pretreatment` | `enum` | `center` | Choices: center, autoscaling |
| `n_submodels` | `int` | `5000` | Number of bootstrap sub-models drawn per VISSA iteration. |
| `ratio` | `double` | `0.05` |  |
| `seed` | `int` | `0` | Random seed for reproducible sampling/initialization. |
| `procedure` | `enum` | `nested_shrinking_rounds` | Choices: nested_shrinking_rounds, frequency_top_k |
| `top_k` | `int` | `0` | Number of features to retain. |
| `max_iter` | `int` | `100` | Maximum iterations for iterative solvers. |

### Presets

`preset="<id>"` applies the values below. Fixed values are the package's conventions; an explicit other value is refused. Defaults are package argument defaults that an explicit value overrides. An explicit value equal to the catalog default counts as unset under a preset; use `preset="none"` to run with explicit options only.

| Preset | Reference | Fixed | Defaults |
|---|---|---|---|
| `auswahl_0_9` | auswahl 0.9.0 VISSA | `procedure=frequency_top_k`, `cutoff_order=median_partition` | `pretreatment=autoscaling`, `n_submodels=1000` |
| `auswahl_0_9_center` | Centered PLS, auswahl 0.9.0 VISSA | `procedure=frequency_top_k`, `cutoff_order=median_partition` | `n_submodels=1000` |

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

`cpp/src/core/vissa_selection.cpp`, a port of the authors' MATLAB code of 3 April 2014 that the paper links (`vissa.m`, `vissa_round.m`, `plscvfold.m`). Primary reference: that code (SourceForge `multivariate-analysis`, VISSA.rar), run in GNU Octave; it is not redistributed, and the harness reads it from the `N4M_SELECTOR_REFERENCES` directory, pinned by SHA-256. The later File Exchange version (BSD-2, August 2014) is a different procedure. The auswahl profile uses fixed-cardinality ranking and an integer-truncated resampling quota. The native result is proven against the primary reference with its recorded random draws injected through the `draws` fit input: the selected variables and the exposed criteria agree within atol 1e-12 + rtol 1e-10 ([selector published references](../parity/selector_published_references.md)).

### Sources and provenance

Current implementation: [cpp/src/core/vissa_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/vissa_selection.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_feature_selection_vissa_select_v2`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L303) · [`n4m_feature_selection_vissa_select`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L686). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.feature_selection.wrapper import VISSA
```

Source signature: `VISSA(*, n_components: int = 10, n_folds: int = 5, pretreatment: str = 'center', n_submodels: int = 5000, ratio: float = 0.05, seed: int = 0)` ([`n4m/_impl/selection.py`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/selection.py#L431)).

**R (source-verified):** [`vissa_select(X, Y, n_components = 10L, n_folds = 5L, pretreatment = "center", n_submodels = 5000L, ratio = 0.05, seed = 0L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/legacy_selectors_generated.R).

```r
library(n4m)
result <- vissa_select(X, Y)
```

**MATLAB / Octave (source-verified):** [`vissa_select(X, Y, varargin)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/vissa_select.m).

```matlab
addpath('bindings/matlab')
result = n4m.vissa_select(X, Y);
```

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **Primary** — Deng et al. vissa.m (2014) (GNU Octave, authors-code): The authors' VISSA code of 3 April 2014 (SourceForge VISSA.rar, the version the paper links; pinned by SHA-256, not redistributed), GNU Octave 10.3. A stock run with unmodified helper and no recording shadows reproduces the selected support and package CV results. Native output compared with the recorded reference draws injected.

- **Secondary** — auswahl 0.9.0 VISSA (Python) · `equivalent-on-domain` with `preset=auswahl_0_9`. auswahl 0.9.0 with NumPy 1.26.4 and scikit-learn 1.4.2, fixed PLS parameters and finite single-response designs with numerically resolved comparisons. No tie crosses the retained frequency cutoff or the elite MSE cutoff. 2/4 ordered supports exact. Compared numeric fields across all four designs: max abs 1.78e-15, max rel 1.68e-15, within atol 1e-12 + rtol 1e-10. The remaining supports differ only at tied visit or mask frequencies. Live comparison in benchmarks/cross_binding/tests/test_selector_package_profiles.py.

- **Parity evidence** — Selected variables equal; every compared trace within absolute tolerance 1e-12 plus relative tolerance 1e-10. `benchmarks/cross_binding/tests/test_qualify_selector_published.py:test_vissa_authors_code`; protocol in [selector published references](../parity/selector_published_references.md). Timings and the per-case comparison are in the anchored campaign.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)