# `pp_arpls` — Asymmetrically reweighted penalized least squares (arPLS)

_Group_: **Baseline correction** · _C ABI_: `n4m_transform_arpls_*`

## Description

Asymmetrically reweighted penalized least squares.

## Parameters

| Name | Type | Default |
|------|------|---------|
| `lam` | `float` | `100000.0` |
| `max_iter` | `int` | `50` |
| `tol` | `float` | `0.001` |

## API and bindings

**C ABI (ABI 2):** [`n4m_transform_arpls_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/baseline.h#L69) · [`n4m_transform_arpls_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/baseline.h#L72) · [`n4m_transform_arpls_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/baseline.h#L73). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.transform.baseline import ArPLS
```

Source signature: [`ArPLS(lam: float = 100000.0, max_iter: int = 50, tol: float = 0.001)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/baseline.py#L98).

**R:** no current source-verified entry point was found for this catalog method.

**MATLAB / Octave:** no current source-verified entry point was found for this catalog method.

## Explanations

### Bibliographic source

- Baek, S.-J., Park, A., Ahn, Y.-J. & Choo, J. (2015). Baseline correction using asymmetrically reweighted penalized least squares smoothing. The Analyst 140(1), 250–257. https://doi.org/10.1039/C4AN01061B

### Mathematical principle

arPLS alternates a Whittaker smoothness solve with a logistic update of weights estimated from negative residual statistics. Positive peak residuals are progressively downweighted without requiring a fixed asymmetry parameter.

### Appropriate uses

Automatic baseline removal for spectra with positive peaks and slowly varying backgrounds, especially when a fixed AsLS asymmetry is hard to choose.

### Limits and validation

The negative-residual distribution must represent baseline noise. Very broad bands, negative peaks, or an ill-chosen smoothness penalty bias the estimate.

### Implementation

`n4m.transform.baseline.ArPLS` calls `n4m_transform_arpls_*`; the iterative reweighting and penalized solver are in `preprocessing/baselines/arpls.c`.

The ABI-2 implementation is the `n4m_transform_arpls_*` lifecycle in libn4m.

### Sources and provenance

https://doi.org/10.1039/C4AN01061B; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/baselines/arpls.c

### Agreement at large smoothing penalties

Large smoothing penalties make arPLS sensitive to floating-point rounding. At a penalty of 7,000, the largest differences from pybaselines 1.2.1 ranged from 1.3e-12 to 6.0e-12 across the test spectra. The comparison tolerance is scaled to the penalty as described in the [Protocol](../benchmarks/methodology.md#tolerance-for-large-smoothing-penalties).


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)