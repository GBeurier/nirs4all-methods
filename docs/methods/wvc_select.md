# `wvc_select` — WVC — Weighted Variable Contribution

_Group_: **Variable selector** · _Registry tolerance_: `0.0`
 · _Parity reference_: **published reference, recorded draws** (plsVarSel::WVC_pls (threshold=NULL))

## Description

WVC weighted-variable-component top-k

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `top_k` | `int` | `required` | current public binding signature |
| `n_components` | `int` | `2` | current public binding signature |
| `normalize` | `bool` | `True` | current public binding signature |

## Explanations

### Bibliographic source

Lin, W., Hang, H., Zhuang, Y. & Zhang, S. (2018). *Variable selection in partial least squares with the weighted variable contribution to the first singular value of the covariance matrix*. Chemometrics and Intelligent Laboratory Systems 183, 113–121. DOI [10.1016/j.chemolab.2018.11.003](https://doi.org/10.1016/j.chemolab.2018.11.003).

Mehmood, T., Sæbø, S. & Liland, K. H. (2020). *Comparison of variable selection methods in partial least squares regression*. Journal of Chemometrics 34(6), e3226. DOI [10.1002/cem.3226](https://doi.org/10.1002/cem.3226).

### Mathematical principle

Rank variables using the final component's cumulative WVC2 scores. The native top-k selection can normalize each component's score column by its maximum. No singular-value decomposition or cross-validation occurs in this selector.

### Appropriate uses

Ranking wavelengths by the shipped weighted variable-contribution score across sequential PLS1 components.

### Limits and validation

The implementation uses PLS weights, score energy, and residual energy; it performs no SVD and should not be interpreted as a singular-value criterion.

plsVarSel::WVC_pls is the partial-output primary for the WVC scores, W, P and Q; the top-k ranking is outside its output.

### Implementation

The native implementation is in `cpp/src/core/wvc_selection.cpp`.

### Sources and provenance

Current implementation: [cpp/src/core/wvc_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/wvc_selection.cpp).

## Qualification

Primary reference: plsVarSel::WVC_pls (threshold=NULL) 0.10.0.
Partial output, numeric single response, no threshold, n_components and normalize as given: wvc_scores (all cumulative columns), final_scores (last WVC column), weights_w, loadings_p and y_loadings_q, with the largest |W| entry of each component made positive on both sides. The top_k ranking is outside the package output. Components fitted to the post-signal residual of a low-rank design are rounding-limited (register wvc-plsvarsel-residual-component-rounding).

One component and two equal-variance orthogonal predictors, with and without normalization.
Closed-form scores from the 3:4 covariance ratio and exact support [1].

The native witness checks the stated analytic or limiting prediction through the public binding.
`bindings/python/tests/test_reference_selection_witnesses.py:test_wvc_top_k_single_component`


### API and bindings

**C ABI (ABI 2):** [`n4m_feature_selection_wvc_select`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L372). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.feature_selection.wrapper import WVC
```

Source signature: `WVC(top_k: int, *, n_components: int = 2, normalize: bool = True)` ([`n4m/_impl/selection.py`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/selection.py#L698)).

**R (source-verified):** [`wvc_select(X, Y, n_components = 2L, top_k, normalize = TRUE)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/legacy_selectors_generated.R).

The source signature has additional required inputs, so no example call is fabricated.

**MATLAB / Octave (source-verified):** [`wvc_select(X, Y, varargin)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/wvc_select.m).

```matlab
addpath('bindings/matlab')
result = n4m.wvc_select(X, Y);
```

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **Primary** — plsVarSel::WVC_pls (threshold=NULL) (R, established-package): Six profiles cover the band 40 x 30 and latent-reflectance 40 x 120 designs. Only W and P exceed budget on reflectance at three and five components (maximum absolute 4.41e-12, maximum ratio 1.49). The 50- and 80-digit control verifies the native values. See benchmarks/campaign/pls_precision.py and benchmarks/cross_binding/tests/test_partial_output_references.py::test_partial_output_reference.. The native and published calls use the same calibration matrix.

- **Parity evidence** — The signal components, scores and Q retain atol 1e-12 and rtol 1e-10. The residual weights and loadings require MF6. On reflectance, plsVarSel is less accurate than n4m against the 50- and 80-digit control. Maximum absolute errors for weights and loadings are 2.2174e-12 and 4.1699e-12 at rank three and 3.2548e-12 and 4.4041e-12 at rank five. The largest native error is 1.6654e-15. `benchmarks/cross_binding/tests/test_partial_output_references.py:test_partial_output_reference`; protocol in [selector published references](../parity/selector_published_references.md). Timings and the per-case comparison are in the anchored campaign.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)