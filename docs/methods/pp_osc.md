# `pp_osc` — Orthogonal signal correction (O-PLS orthogonal filter)

_Group_: **Feature extraction** · _C ABI_: `n4m_transform_osc_*`

## Description

Orthogonal signal correction by the O-PLS orthogonal filter (Trygg and Wold, 2002).

<details>
<summary>Full binding docstring</summary>

```text
Orthogonal signal correction by the O-PLS orthogonal filter (Trygg and Wold, 2002).

Removes ``n_components`` directions of ``X`` that are orthogonal to the univariate response ``y``
(J. Chemometrics 16, 119-128, https://doi.org/10.1002/cem.695). With ``scale=True`` ``X`` and ``y``
are centred and scaled by their column mean and sample standard deviation for the fit and the corrected
spectra are returned on the input scale; with ``scale=False`` nothing is centred or scaled, so the filter
acts on the raw matrix. A centred ``X`` of rank one is returned unchanged. The outputs equal
``pyopls.OPLS(scale=True)`` returned on the input scale.
```
</details>

## Parameters

| Name | Type | Default |
|------|------|---------|
| `n_components` | `int` | `1` |
| `scale` | `bool` | `True` |

## API and bindings

**C ABI (ABI 2):** [`n4m_transform_osc_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/orthogonalization.h#L13) · [`n4m_transform_osc_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/orthogonalization.h#L15) · [`n4m_transform_osc_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/orthogonalization.h#L16) · [`n4m_transform_osc_inverse_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/orthogonalization.h#L22) · [`n4m_transform_osc_is_fitted`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/orthogonalization.h#L25) · [`n4m_transform_osc_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/orthogonalization.h#L19). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.transform.orthogonalization import OSC
```

Source signature: [`OSC(n_components: int = 1, scale: bool = True)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/feature_extraction.py#L27).

**R** · [Usage example](https://methods.nirs4all.org/methods/pp_osc.html#panel-r) · [Binding source](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1591)

**MATLAB / Octave** · [Usage example](https://methods.nirs4all.org/methods/pp_osc.html#panel-matlab) · [Binding source](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m)

## Explanations

### Bibliographic source

Trygg & Wold (2002), *Orthogonal projections to latent structures (O-PLS)*, Journal of Chemometrics 16(3), 119–128, https://doi.org/10.1002/cem.695. The earlier orthogonal signal correction of Wold, Antti, Lindgren & Öhman (1998), *Orthogonal signal correction of near-infrared spectra*, Chemometrics and Intelligent Laboratory Systems 44(1–2), 175–185, https://doi.org/10.1016/S0169-7439(98)00109-9, is the historical method; it is not the algorithm implemented here.

### Mathematical principle

For a univariate response $y$, with $X$ and $y$ centred and scaled when `scale=True`, the predictive weight is $w=X^{T}y/\lVert X^{T}y\rVert$. Each orthogonal component takes the score $t=Xw$ and loading $p=X^{T}t/(t^{T}t)$, removes the part of $p$ along $w$ to give $w_\perp=(p-(p^{T}w)w)/\lVert\cdot\rVert$, then $t_\perp=Xw_\perp$, $p_\perp=X^{T}t_\perp/(t_\perp^{T}t_\perp)$, and deflates $X\leftarrow X-t_\perp p_\perp^{T}$. The weights and loadings of the retained components are stored; a new row is deflated by the same sequence ($t_\perp=xw_\perp$, $x\leftarrow x-t_\perp p_\perp$) and returned on the input scale. At most $\min(n_{features}-1,\,n_{samples}-2)$ components are fitted, and fitting stops early when a direction vanishes.

### Appropriate uses

Supervised removal of structured spectral variation known to be unrelated to the calibration target.

### Limits and validation

OSC uses the response and therefore must be fit inside every validation fold. If the calibration set is small or confounded, it can remove transferable analyte signal; component count needs validation. With `scale=True` the columns of $X$ and $y$ are centred and scaled by their sample standard deviation (a deviation below 1e-10 is replaced by 1) and the corrected spectra are returned on the input scale. With `scale=False` nothing is centred or scaled, so the filter acts on the raw, uncentred matrix; pyopls with `scale=False` still centres; the direct comparison supplies both implementations the same centered calibration. A centred $X$ of rank one has no orthogonal variation: the native returns $X$ unchanged, where pyopls normalises rounding noise. The response must be univariate, a response with no covariance with $X$ is refused, and the operator is not invertible.

### Implementation

`n4m.transform.orthogonalization.OSC` wraps `n4m_transform_osc_*`; the O-PLS component extraction and deflation are in `preprocessing/orthogonalization/osc.c`.

The ABI-2 implementation is the `n4m_transform_osc_*` lifecycle in libn4m.

### Sources and provenance

https://doi.org/10.1002/cem.695; https://doi.org/10.1016/S0169-7439(98)00109-9; https://github.com/BiRG/pyopls; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/orthogonalization/osc.c

## Qualification

Primary reference: pyopls.OPLS (centered inputs) 20.3.post1.
Common centered X and univariate y, centered calibration rank above the number of components, and scale=False in both implementations.

[Package source or manual](https://github.com/BiRG/pyopls)

Direct O-PLS transform on common centered calibration. Raw-scale output after an internal autoscaling fit uses native qualification.

- Secondary: ml-pls oplsNipals 4.4.1 (`equivalent-on-domain`). One supervised orthogonal direction on centered predictors and centered response.

Three centered 32 × 8 designs, one and two orthogonal components and six held-out rows.
Complete held-out array.

Elementwise atol 1e-12 + rtol 1e-10. Six of six pass; maximum absolute 5.10703e-15 and relative 5.02460e-13.
`benchmarks/cross_binding/tests/test_s20b_published.py:test_centered_osc`


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)