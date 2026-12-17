# `variable_select_sr` — Selectivity Ratio

_Group_: **Variable selector** · _Registry tolerance_: `0.0`
 · _Parity reference_: **published reference, recorded draws** (auswahl.VIP)

## Description

Selectivity-Ratio top-k

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `top_k` | `int` | `required` | current public binding signature |
| `n_components` | `int` | `2` | current public binding signature |
| `rank_method` | `int` | `0` | current public binding signature |

## Explanations

### Bibliographic source

Mehmood, T., Sæbø, S. & Liland, K. H. (2020). *Comparison of variable selection methods in partial least squares regression*. Journal of Chemometrics 34(6), e3226. DOI [10.1002/cem.3226](https://doi.org/10.1002/cem.3226).

Wold, S., Sjöström, M. & Eriksson, L. (2001). *PLS-regression: a basic tool of chemometrics*. Chemometrics and Intelligent Laboratory Systems 58(2), 109–130. DOI [10.1016/s0169-7439(01)00155-1](https://doi.org/10.1016/s0169-7439(01)00155-1).

Rajalahti, T., Arneberg, R., Berven, F. S., Myhr, K. M., Ulvik, R. J. & Kvalheim, O. M. (2009). *Biomarker discovery in mass spectral profiles by means of selectivity ratio plot*. Chemometrics and Intelligent Laboratory Systems 95(1), 35–48. DOI [10.1016/j.chemolab.2008.08.004](https://doi.org/10.1016/j.chemolab.2008.08.004).

### Mathematical principle

Rank features by VIP, coefficient magnitudes or selectivity ratio. The published selector covers VIP. No published implementation verified for the full multi-criterion selector.

### Appropriate uses

Ranking variables by selectivity ratio to favour explained target-related variance over residual variance.

### Limits and validation

Scores depend on the fitted latent model and preprocessing; collinearity can distribute signal over neighbouring bands.

50 cases pass with exact selected sets, maximum absolute 1.39e-13 and relative 1.66e-12 on VIP scores.

### Implementation

The native implementation is in `cpp/src/core/variable_selection.cpp`.

### Sources and provenance

Current implementation: [cpp/src/core/variable_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/variable_selection.cpp).

## Qualification

Primary reference: auswahl.VIP 0.9.0.
VIP ranking, one response, centered unscaled PLS1, matched PLS component count and top_k. Compare support as a set.

[Package source or manual](https://auswahl.readthedocs.io/en/latest/generated/auswahl.VIP.html)

VIP ranking, one response, centered unscaled PLS1, matched PLS component count and top_k. Compare support as a set.
Selected-variable set and direct VIP scores.

50 cases pass with exact selected sets, maximum absolute 1.39e-13 and relative 1.66e-12 on VIP scores. Elementwise atol 1e-12 + rtol 1e-10.
`benchmarks/cross_binding/tests/test_selector_deterministic_published.py:test_deterministic_published_primary`


### API and bindings

**C ABI (ABI 2):** [`n4m_feature_selection_variable_select_rank`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L81). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.feature_selection.ranking import VariableSelect
```

Source signature: `VariableSelect(top_k: int, *, n_components: int = 2, rank_method: int = 0)` ([`n4m/_impl/selection.py`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/selection.py#L93)).

**R** · [Usage example](https://methods.nirs4all.org/methods/variable_select_vip.html#panel-r) · [Binding source](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L2017)

**MATLAB / Octave** · [Usage example](https://methods.nirs4all.org/methods/variable_select_vip.html#panel-matlab) · [Binding source](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m)

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **Primary** — auswahl.VIP (Python, established-package): 50 cases pass with exact selected sets, maximum absolute 1.39e-13 and relative 1.66e-12 on VIP scores.. The native and published calls use the same calibration matrix.

- **Parity evidence** — 50 cases pass with exact selected sets, maximum absolute 1.39e-13 and relative 1.66e-12 on VIP scores. Elementwise atol 1e-12 + rtol 1e-10. `benchmarks/cross_binding/tests/test_selector_deterministic_published.py:test_deterministic_published_primary`; protocol in [selector published references](../parity/selector_published_references.md). Timings and the per-case comparison are in the anchored campaign.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)