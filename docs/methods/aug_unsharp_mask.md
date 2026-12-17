# `aug_unsharp_mask` — Unsharp spectral masking

_Group_: **Augmentation** · _C ABI_: `n4m_augmentation_unsharp_mask_*`

## Description

Random unsharp spectral mask.

## Parameters

| Name | Type | Default |
|------|------|---------|
| `amount_lo` | `float` | `0.1` |
| `amount_hi` | `float` | `0.5` |
| `sigma` | `float` | `1.0` |
| `kernel_width` | `int` | `11` |
| `rng` | `Optional[PCG64]` | `None` |
| `seed` | `int` | `0` |

## API and bindings

**C ABI (ABI 2):** [`n4m_augmentation_unsharp_mask_apply`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/spectral.h#L67) · [`n4m_augmentation_unsharp_mask_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/spectral.h#L62) · [`n4m_augmentation_unsharp_mask_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/spectral.h#L70). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.augmentation.spectral import UnsharpMask
```

Source signature: [`UnsharpMask(amount_lo: float = 0.1, amount_hi: float = 0.5, sigma: float = 1.0, kernel_width: int = 11, rng: Optional[PCG64] = None, seed: int = 0)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/augmentation.py#L653).

**R** · [Usage example](https://methods.nirs4all.org/methods/aug_unsharp_mask.html#panel-r) · [Binding source](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L859)

**MATLAB / Octave** · [Usage example](https://methods.nirs4all.org/methods/aug_unsharp_mask.html#panel-matlab) · [Binding source](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m)

## Explanations

### Bibliographic source

Unsharp masking is a classical signal/image sharpening construction, but no single NIR paper defines this stochastic parameterization; source code is normative.

### Mathematical principle

Build a Gaussian-smoothed row $S_i=G_{\sigma,w}*X_i$, draw $a_i\sim U(\text{amount_lo},\text{amount_hi})$, and compute $X'_i=X_i+a_i(X_i-S_i)$. `sigma` and odd `kernel_width` set the low-pass scale; `amount_*` controls sharpening.

### Appropriate uses

Varying apparent spectral resolution and sensitivity to narrow bands during training.

### Limits and validation

Sharpening amplifies high-frequency noise and can create overshoot. Reflect padding changes behavior near the first and last wavelengths.

### Implementation

Python role API `n4m.augmentation.spectral.UnsharpMask`; ABI 2 family `n4m_augmentation_unsharp_mask_{create,apply,destroy}`.

The ABI-2 implementation is the `n4m_augmentation_unsharp_mask_*` lifecycle in libn4m.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/augmentation/spectral/unsharp_mask.h

## Qualification

Primary reference: skimage.filters.unsharp_mask 0.25.2.
Float64 spectra processed row by row with fixed amount and preserve_range=True. Map native sigma to radius and set kernel_width to 2*round(4*sigma)+1 for the tested integer radii.

3 cases, maximum absolute 8.88e-16 and relative 1.20e-14.
`benchmarks/cross_binding/tests/test_published_spectral_augmentation.py:test_unsharp_mask`


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)