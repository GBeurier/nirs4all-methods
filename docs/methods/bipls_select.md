# `bipls_select` — biPLS — Backward Interval PLS

_Group_: **Variable selector** · _Registry tolerance_: `0.0`
 · _Parity reference_: **published reference, recorded draws** (mdatools::ipls(method='backward'))

## Description

biPLS backward interval elimination

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `n_components` | `int` | `10` | Number of latent components extracted (k). |
| `n_intervals` | `int` | `10` |  |
| `min_intervals` | `int` | `1` | Minimum number of intervals retained by biPLS backward elimination. |
| `cv` | `int` | `3` |  |
| `procedure` | `enum` | `nipals_segments` | Choices: nipals_segments, simpls_stepwise |
| `component_selection` | `enum` | `minimum` | Choices: minimum, wold, fixed |
| `max_steps` | `int` | `30` |  |
| `full_path` | `bool` | `False` |  |
| `scoring` | `enum` | `rmse` | Choices: rmse, r2 |
| `combination_method` | `enum` | `union` | Choices: union, best |
| `n_folds` | `int` | `3` | current public binding signature |

### Presets

`preset="<id>"` applies the values below. Fixed values are the package's conventions; an explicit other value is refused. Defaults are package argument defaults that an explicit value overrides. An explicit value equal to the catalog default counts as unset under a preset; use `preset="none"` to run with explicit options only.

| Preset | Reference | Fixed | Defaults |
|---|---|---|---|
| `mdatools` | mdatools 0.15.0 ipls backward | `procedure=simpls_stepwise` | — |

## Explanations

### Bibliographic source

Leardi, R. & Nørgaard, L. (2004). *Sequential application of backward interval partial least
squares and genetic algorithms for the selection of relevant spectral regions*. Journal of
Chemometrics 18(11), 486–497. [DOI](https://doi.org/10.1002/cem.893).

### Mathematical principle

Partition channels as evenly as possible into contiguous intervals. Fit and score the subsets obtained by omitting one interval at a time, then continue backwards from the best omission. The default `itoolbox` path compares the full model with all retained elimination steps. The `mdatools` profile uses the full model as a diagnostic and selects among subsets after at least one removal.

Let $S$ be the current set of intervals. At each step compare the CV errors of PLS fits on $S\setminus\{j\}$ for each $j\in S$, then remove the interval giving the smallest error. In `itoolbox` the full model can win. In `mdatools` rank subsets by the pooled RMSE of the response after component selection. Several responses are refused, except with `scoring=r2`, which averages $R^2$ over them. Accept successive component counts while every response RMSE is nonincreasing (a tie stops a two-count search). For `wold` with more than two feasible counts, each response RMSE must be at most $\sqrt{0.95}$ times its previous value. Select the first minimum on the removal path.

### Appropriate uses

Identify spectral regions that improve prediction by iteratively removing candidate wavelength intervals.

Backward elimination of predefined spectral intervals using PLS validation error.

Greedy deletion cannot recover removed intervals and repeated CV comparison can produce optimistic subset estimates.

### Limits and validation

64 cases pass, including Wold and early-stop profiles, maximum absolute 5.87e-15 and relative 9.06e-14.

### Implementation

The generic selector exposes both profiles. The direct n4m_feature_selection_bipls_select_v2
entry point exposes the iToolbox path and its removal trace. [Native
implementation](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/interval_selection.cpp).

mdatools::ipls(method='backward') 0.15.0. preset=mdatools, one response, explicit CV folds and interval bounds. Map the component cap, component_selection, max_steps and full_path to the package options. Use the mdatools compatibility profile for the package's search. The native iToolbox profile applies the paper's interval search convention.

### Sources and provenance

Current implementation: [cpp/src/core/bipls_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/bipls_selection.cpp).

## Qualification

Primary reference: mdatools::ipls(method='backward') 0.15.0.
preset=mdatools, one response, explicit CV folds and interval bounds. Map the component cap, component_selection, max_steps and full_path to the package options.

[Package source or manual](https://mda.tools/docs/ipls.html)

preset=mdatools, one response, explicit CV folds and interval bounds. Map the component cap, component_selection, max_steps and full_path to the package options.
Selected variables, interval path and CV outputs.

64 cases pass, including Wold and early-stop profiles, maximum absolute 5.87e-15 and relative 9.06e-14. Elementwise atol 1e-12 + rtol 1e-10.
`benchmarks/cross_binding/tests/test_mdatools_intervals.py:test_mdatools_interval_search`


### API and bindings

**C ABI (ABI 2):** [`n4m_feature_selection_bipls_select_v2`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L443) · [`n4m_feature_selection_bipls_select`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L604). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.feature_selection.wrapper import BiPLS
```

Source signature: `BiPLS(*, n_components: int = 10, n_intervals: int = 10, min_intervals: int = 1, n_folds: int = 3)` ([`n4m/_impl/selection.py`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/selection.py#L619)).

**R (source-verified):** [`bipls_select(X, Y, n_components = 10L, n_intervals = 10L, min_intervals = 1L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/legacy_selectors_generated.R).

```r
library(n4m)
result <- bipls_select(X, Y)
```

**MATLAB / Octave (source-verified):** [`bipls_select(X, Y, varargin)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/bipls_select.m).

```matlab
addpath('bindings/matlab')
result = n4m.bipls_select(X, Y);
```

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **Primary** — mdatools::ipls(method='backward') (R, established-package): Use preset=mdatools. 64 cases pass, including Wold and early-stop profiles, maximum absolute 5.87e-15 and relative 9.06e-14.. The native and published calls use the same calibration matrix.

- **Parity evidence** — 64 cases pass, including Wold and early-stop profiles, maximum absolute 5.87e-15 and relative 9.06e-14. Elementwise atol 1e-12 + rtol 1e-10. `benchmarks/cross_binding/tests/test_mdatools_intervals.py:test_mdatools_interval_search`; protocol in [selector published references](../parity/selector_published_references.md). Timings and the per-case comparison are in the anchored campaign.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)