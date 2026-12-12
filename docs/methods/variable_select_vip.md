# `variable_select_vip` — VIP (Variable Importance in Projection)

_Group_: **Variable selector** · _Registry tolerance_: `0.0`
 · _Parity reference_: **published reference** (plsVarSel 0.10.0 RC / SR / VIP)

## Description

VIP top-k variable selection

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

Fit centred, unscaled SIMPLS and select the top-ranked variables. Coefficient ranking uses the largest absolute regression coefficient across responses. Selectivity ratio ranks each variable by explained over residual energy after target projection onto the normalized coefficient direction. VIP combines squared normalized loading weights with explained response energy across components.

### Appropriate uses

Ranking wavelengths by their aggregate contribution to response-oriented PLS components.

### Limits and validation

VIP is model-dependent and correlated variables can share or exchange importance; a threshold of one is heuristic.

The primary on the measured single-response domain is R `plsVarSel::RC`, `SR` and `VIP` 0.10.0 with `pls` 2.8-5. All 186 cases matched the exact support and every score at atol 1e-12 + rtol 1e-10 (maximum absolute 3.18e-13, relative 4.10e-11). The former R `pls` 2.8-5 campaign harness remains an equivalent-on-domain secondary for the selected mask. See the [published selector protocol](../parity/selector_published_references.md#deterministic-selectors).

### Implementation

The native implementation is in `cpp/src/core/variable_selection.cpp`.

### Sources and provenance

Current implementation: [cpp/src/core/variable_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/variable_selection.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_feature_selection_variable_select_rank`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L81). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.feature_selection.ranking import VariableSelect
```

Source signature: `VariableSelect(top_k: int, *, n_components: int = 2, rank_method: int = 0)` ([`n4m/_impl/selection.py`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/selection.py#L93)).

**R:** no current source-verified entry point was found for this catalog method.

**MATLAB / Octave:** no current source-verified entry point was found for this catalog method.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **Primary** — plsVarSel 0.10.0 RC / SR / VIP (R, established-package): R 4.3.3, pls 2.8-5. Stock filter scores followed by top-k on single-response, centred and unscaled band designs. The 186 comparisons cover one and two components, with exact support and all scores within budget.. The native and published calls use the same calibration matrix.

- **Secondary** — pls 2.8-5 PLS coefficient, SR or VIP harness (R) · `equivalent-on-domain` · measured in the campaign: Exact selected mask in 186 single-response, centred, unscaled band cases with one and two components. This adapter emits only the mask.

- **Parity evidence** — Exact selected indices and elementwise atol=1e-12 + rtol=1e-10 on numeric fields. `benchmarks/cross_binding/tests/test_selector_deterministic_published.py:test_deterministic_published_primary`; protocol in [selector published references](../parity/selector_published_references.md). Timings and the per-case comparison are in the anchored campaign.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)