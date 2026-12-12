# `pp_direct_standardization` — Direct standardization (DS)

_Group_: **Signal transforms** · _C ABI_: `n4m_domain_adaptation_direct_standardization_*`

## Description

Direct standardization transfer map between paired instruments.

## Parameters

| Name | Type | Default |
|------|------|---------|
| `fit_intercept` | `bool` | `True` |
| `ridge` | `float` | `0.0` |

## API and bindings

**C ABI (ABI 2):** [`n4m_domain_adaptation_direct_standardization_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L94) · [`n4m_domain_adaptation_direct_standardization_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L96) · [`n4m_domain_adaptation_direct_standardization_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L98) · [`n4m_domain_adaptation_direct_standardization_is_fitted`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L104) · [`n4m_domain_adaptation_direct_standardization_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L101). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.domain_adaptation.standardization import direct_standardization
```

Source signature: [`direct_standardization(X_source, X_target, X = None, fit_intercept: bool = True, ridge: float = 0.0)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/native.py#L9799).

**R:** no current source-verified entry point was found for this catalog method.

**MATLAB / Octave:** no current source-verified entry point was found for this catalog method.

## Explanations

### Bibliographic source

Wang, Y., Veltkamp, D. J. & Kowalski, B. R. (1991), *Multivariate instrument standardization*, Analytical Chemistry 63(23), 2750–2756, https://doi.org/10.1021/ac00023a016.

### Mathematical principle

Using n paired source and target spectra, DS fits a global affine map $X_s F+\mathbf{1}a\approx X_t$. Without ridge, F is the minimum-norm least-squares solution $F=X_{s,c}^{+}X_{t,c}$ on column-centred rows, with $a=\bar x_t-F^\top\bar x_s$; the pseudo-inverse keeps the singular values above max(n, p)·eps·s_max (the numpy.linalg.matrix_rank convention), so with n − 1 ≤ p channels the map is the minimum-norm one, as in the published DS. With `fit_intercept=false` the rows are not centred. With `ridge > 0` the normal equations are regularized, including the intercept coefficient.

### Appropriate uses

Transferring a calibration between instruments or measurement conditions when representative paired standards are available.

### Limits and validation

It requires paired samples and assumes one global linear relation. With many wavelengths the map can overfit unless regularized; extrapolation beyond transfer standards is unsafe. Methods releases before 1.7.0 returned an arbitrary exact fit, not the minimum-norm map, when n − 1 ≤ p.

### Implementation

`n4m.domain_adaptation.standardization.DirectStandardization` and the generic role wrap `n4m_domain_adaptation_direct_standardization_*`; the SVD-based fit is in `cpp/src/c_api/c_api_advanced.cpp`. Primary reference: pycaltransfer 0.1.8 `ds_pc_transfer_fit` with max_ncp = rank of the centred source (PCR form of Wang et al.), equivalent on 32 pairs with 8 to 100 channels (max abs difference 8.7e-12 within atol 1e-12 + rtol 1e-10) except at 32 and 33 channels, where pycaltransfer inverts the eigenvalues of the centred Gram matrix and loses digits (2 to 5 budget units from the native, numpy.linalg.pinv and scikit-learn alike); there the native agrees with numpy.linalg.pinv and scikit-learn LinearRegression within the budget. Secondary: scikit-learn least squares (equivalent).

The ABI-2 implementation is the `n4m_domain_adaptation_direct_standardization_*` lifecycle in libn4m.

### Sources and provenance

https://doi.org/10.1021/ac00023a016; https://pypi.org/project/pycaltransfer/; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_advanced.cpp


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)