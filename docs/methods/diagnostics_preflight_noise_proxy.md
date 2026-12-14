# `noise_proxy` — n4m.metrics.preflight.noise_proxy

_Namespace_: **`n4m.metrics.preflight`** · _Fully-qualified_: `n4m.metrics.preflight.noise_proxy` · _Catalog id_: `diagnostics.preflight_noise_proxy`

## API surface

**C ABI (ABI 2):** [`n4m_preflight_noise_proxy_compute`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/metrics.h#L349). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):** `from n4m.metrics.preflight import noise_proxy`

**Signature:** [`noise_proxy(x: ArrayLike, window_length: int, polyorder: int, *, valid_mask: ArrayLike | None = None)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/metrics/preflight.py#L253)

**R (source-verified):** [`preflight_noise_proxy(x, window_length, polyorder, valid_mask = NULL)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/preflight.R).

The source signature has additional required inputs, so no example call is fabricated.

**MATLAB / Octave (source-verified):** [`preflight_noise_proxy(x, window_length, polyorder, valid_mask)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/preflight_noise_proxy.m).

The source signature has additional required inputs, so no example call is fabricated.

### Parameters

| Name | Type | Default |
|---|---|---|
| `x` | `ArrayLike` | `required` |
| `window_length` | `int` | `required` |
| `polyorder` | `int` | `required` |
| `valid_mask` | `ArrayLike \| None` | `None` |

## Explanations

### Bibliographic source

Savitzky and Golay (1964), Smoothing and Differentiation of Data by Simplified Least Squares Procedures. https://doi.org/10.1021/ac60214a047

### Mathematical principle

Subtract a local polynomial smooth and normalize the residual root mean square by the gain of the residual filter. With smoothing weights $w$ and center impulse $e$, the noise gain is $\lVert e-w\rVert_2$. Only complete windows contribute.

### Appropriate uses

Compare instrument noise on equally spaced spectral bands where the signal is locally smooth.

### Limits and validation

Sharp spectral peaks also produce large residuals. Band counts distinguish missing estimates at the edges from low noise.

### Implementation

The generic procedure calls the same native kernel as the dedicated Preflight operation. Estimate high-frequency residual variation at each usable wavelength.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_preflight.cpp

## Qualification

No published implementation verified. The independent Preflight profile in bindings/python/tests/test_catalog_preflight_references.py checks the full Spectral noise proxy output by composition.

## Catalog note

Generic procedure for n4m_preflight_noise_proxy_compute.


_See also_: [methods index](index.md).