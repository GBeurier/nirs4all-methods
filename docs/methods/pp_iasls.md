# `pp_iasls` — Improved asymmetric least-squares baseline correction (IAsLS)

_Group_: **Baseline correction** · _C ABI_: `n4m_transform_iasls_*`

## Description

Improved asymmetric least-squares baseline correction.

## Parameters

| Name | Type | Default |
|------|------|---------|
| `lam` | `float` | `1000000.0` |
| `p` | `float` | `0.01` |
| `lam_1` | `float` | `0.0001` |
| `polyorder` | `int` | `2` |
| `diff_order` | `int` | `2` |
| `max_iter` | `int` | `50` |
| `tol` | `float` | `0.001` |

## API and bindings

**C ABI (ABI 2):** [`n4m_transform_iasls_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/baseline.h#L143) · [`n4m_transform_iasls_create_ex`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/baseline.h#L147) · [`n4m_transform_iasls_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/baseline.h#L153) · [`n4m_transform_iasls_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/baseline.h#L154). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.transform.baseline import IAsLS
```

Source signature: [`IAsLS(lam: float = 1000000.0, p: float = 0.01, lam_1: float = 0.0001, polyorder: int = 2, diff_order: int = 2, max_iter: int = 50, tol: float = 0.001)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/baseline.py#L216).

**R:** no current source-verified entry point was found for this catalog method.

**MATLAB / Octave:** no current source-verified entry point was found for this catalog method.

## Explanations

### Bibliographic source

- He, S., Zhang, W., Liu, L., Huang, Y., He, J., Xie, W., Wu, P. & Du, C. (2014). Baseline correction for Raman spectra using an improved asymmetric least squares method. Analytical Methods 6(12), 4402–4407. https://doi.org/10.1039/C4AY00068D

### Mathematical principle

IAsLS augments asymmetric Whittaker fitting with a derivative fidelity penalty controlled by `lam_1`; it estimates an initial polynomial background, then iterates asymmetric weights while penalizing the configured baseline difference order.

### Appropriate uses

Baseline correction when ordinary AsLS leaves peak-dependent distortion and a derivative-aware smoothness term is useful.

### Limits and validation

The result is sensitive to two penalties, asymmetry, polynomial order, and stopping criteria. Published IAsLS variants differ, so this page describes the shipped kernel.

### Implementation

`n4m.transform.baseline.IAsLS` uses `n4m_transform_iasls_*`; the exact polynomial initialization and weighted solve are in `preprocessing/baselines/iasls.c`.

The ABI-2 implementation is the `n4m_transform_iasls_*` lifecycle in libn4m.

### Sources and provenance

https://doi.org/10.1039/C4AY00068D; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/baselines/iasls.c

### Conditioning and parity

IAsLS solves the Whittaker system with $W=\operatorname{diag}(w^2)$ and a first-difference fidelity term. Increasing $\lambda$ stiffens the curvature penalty in $(W+\lambda D_2^\top D_2+\lambda_1D_1^\top D_1)z =(W+\lambda_1D_1^\top D_1)y$ and raises the condition number $\kappa$. The attainable float64 relative accuracy for a backward-stable solve has scale $\kappa u$, where $u=2^{-53}$. At $\lambda=5{,}000$, $p=0.02$, and $\lambda_1=10^{-4}$, the three lane B differences from the primary reference pybaselines 1.2.1 range from $2.3\times10^{-10}$ to $4.7\times10^{-9}$. A 60-digit lane B replay of one row followed the same five solves and measured errors of $1.7\times10^{-9}$ for n4m and $4.1\times10^{-9}$ for pybaselines. On that row, the native is as accurate as the published implementation. For the declared Whittaker term, the squared final weights returned by pybaselines give $\kappa$ from $1.04\times10^8$ to $2.00\times10^8$. All three cells pass within the conditioning budget. The pybaselines reference uses a fixed quadratic initialization.


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)