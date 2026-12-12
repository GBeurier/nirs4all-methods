# `uve_select` — UVE — Uninformative Variable Elimination

_Group_: **Variable selector** · _Registry tolerance_: `0.0`
 · _Parity reference_: **published reference, recorded draws** (paper-derived UVE)

## Description

UVE noise-thresholded selection

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `n_components` | `int` | `2` | current public binding signature |
| `noise_features` | `int` | `0` | current public binding signature |
| `noise_scale` | `float` | `1e-10` | current public binding signature |
| `noise_seed` | `int` | `0` | current public binding signature |
| `min_features` | `int \| None` | `None` | current public binding signature |
| `n_folds` | `int` | `0` | current public binding signature |

## Explanations

### Bibliographic source

Centner, V., Massart, D. L., de Noord, O. E., de Jong, S., Vandeginste, B. M. & Sterna, C. (1996). *Elimination of uninformative variables for multivariate calibration*. Analytical Chemistry 68(21), 3851–3858. Verified primary link: [https://doi.org/10.1021/ac960321m](https://doi.org/10.1021/ac960321m).

### Mathematical principle

X is augmented with `noise_features` artificial variables (0 means as many as X has columns) drawn as `noise_scale` · U(0, 1), without standardization; the default `noise_scale` 1e-10 follows Centner et al., so the artificial variables do not change the PLS model while their coefficient stability, which is scale invariant, stays defined. PLS is fitted on [X, noise] on every training fold (leave-one-out when the role's `cv` is 0, the jackknife of the paper). The stability of variable j is mean(b_j) / sd(b_j) over the fits; a real variable is kept when its |stability| exceeds the largest |stability| of the artificial variables.

### Appropriate uses

Eliminating variables whose PLS coefficient stability over the training folds does not exceed that of added low-amplitude random variables.

### Limits and validation

The cutoff depends on the folds and on the number of artificial variables; UVE must be rerun inside each validation fold.

### Implementation

`cpp/src/core/uve_selection.cpp`; the noise amplitude is the declared parameter `noise_scale` (after `noise_features` in the direct C function). Primary reference: the paper-derived shared-draw UVE of the published-reference harness (`run_uve_paper`). Secondary reference: R plsVarSel `mcuve_pls`, known-divergence (Monte Carlo resampling and unit-amplitude noise); the opt-in `N4M_RNG_MT_R` path still reproduces it and is checked by the ctest `test_uve_r_exact`. The selector role completes a short selection to `min_features` with the most stable real variables (unchanged). The native result is proven against the primary reference with its recorded random draws injected through the `draws` fit input: the selected variables and the exposed criteria agree within atol 1e-12 + rtol 1e-10 ([selector published references](../parity/selector_published_references.md)).

### Sources and provenance

Current implementation: [cpp/src/core/uve_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/uve_selection.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_feature_selection_uve_select_v2`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L115) · [`n4m_feature_selection_uve_select`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L618). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.feature_selection.wrapper import UVE
```

Source signature: `UVE(*, n_components: int = 2, noise_features: int = 0, noise_scale: float = 1e-10, noise_seed: int = 0, min_features: int | None = None, n_folds: int = 0)` ([`n4m/_impl/selection.py`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/selection.py#L166)).

**R (source-verified):** [`uve_select(X, Y, n_components = 2L, noise_features = 0L, noise_scale = 1e-10, noise_seed = 0L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/methods_extra.R).

```r
library(n4m)
result <- uve_select(X, Y)
```

**MATLAB / Octave (source-verified):** [`uve_select(X, Y, n_components, noise_features, noise_scale, noise_seed)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/uve_select.m).

The source signature has additional required inputs, so no example call is fabricated.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **Primary** — paper-derived UVE (Python, composed-primitives): Centner et al. 1996: jackknife PLS coefficients of [X, noise_scale U(0, 1)], stability |mean|/sd, threshold the largest artificial stability (run_uve_paper). Native output compared with the recorded reference draws injected.

- **Secondary** — plsVarSel 0.10.0 mcuve_pls (R) · `known-divergence` · measured in the campaign: mcuve_pls draws Monte Carlo calibration subsets (N = 3, ratio 0.75) and unit-amplitude noise instead of the leave-one-out jackknife on noise_scale U(0, 1); the opt-in N4M_RNG_MT_R native path reproduces it (ctest test_uve_r_exact).

- **Parity evidence** — Selected variables equal; every compared trace within absolute tolerance 1e-12 plus relative tolerance 1e-10. `benchmarks/cross_binding/tests/test_qualify_selector_published.py:test_uve_paper_reference`; protocol in [selector published references](../parity/selector_published_references.md). Timings and the per-case comparison are in the anchored campaign.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)