# `transform_vsn` — Correlation-weighted SNV

_Group_: **Signal transforms** · _C ABI_: `n4m_transform_vsn_*`

## Description

VSN-style data-derived weighted SNV.

## Parameters

| Name | Type | Default |
|------|------|---------|
| `eps` | `float` | `1e-12` |

## API and bindings

**C ABI (ABI 2):** [`n4m_transform_vsn_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L181) · [`n4m_transform_vsn_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L182) · [`n4m_transform_vsn_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L183) · [`n4m_transform_vsn_is_fitted`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L188) · [`n4m_transform_vsn_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L185). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.transform.scatter import VariableSortingNormalization
```

Source signature: [`VariableSortingNormalization(eps: float = 1e-12)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/advanced.py#L255).

**R:** no current source-verified entry point was found for this catalog method.

**MATLAB / Octave:** no current source-verified entry point was found for this catalog method.

## Explanations

### Bibliographic source

Original n4m weighting variant motivated by Gilles Rabatel, Federico Marini, Beata Walczak and Jean-Michel Roger (2020), *VSN: Variable sorting for normalization*, Journal of Chemometrics 34(2), e3164. https://doi.org/10.1002/cem.3164.

### Mathematical principle

Fit computes each wavelength's absolute Pearson correlation across samples with the vector of per-spectrum means, floors the weights at `eps`, then normalizes them. Transform standardizes each row using the fitted weights.

### Appropriate uses

Weighting wavelengths associated with global row-level scatter during SNV.

### Limits and validation

Fit within each training fold. Correlations can also capture chemical or batch structure. The cited article uses a RANSAC-like procedure to learn weights.

### Implementation

The historical ID `preprocessing.scatter.vsn` and `n4m_transform_vsn_*` still run correlation-weighted SNV. The published Rabatel procedure awaits the full specification or an independently replayable implementation.

The ABI-2 implementation is the `n4m_transform_vsn_*` lifecycle in libn4m.

### Sources and provenance

https://doi.org/10.1002/cem.3164; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_advanced.cpp


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)