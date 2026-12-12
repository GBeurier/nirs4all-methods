# `pp_asls` — Asymmetric least-squares baseline correction (AsLS)

_Group_: **Baseline correction** · _C ABI_: `n4m_transform_asls_*`

## Description

Asymmetric Least Squares (Eilers & Boelens 2005).

## Parameters

| Name | Type | Default |
|------|------|---------|
| `lam` | `float` | `1000000.0` |
| `p` | `float` | `0.01` |
| `max_iter` | `int` | `50` |
| `tol` | `float` | `0.001` |

## API and bindings

**C ABI (ABI 2):** [`n4m_transform_asls_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/baseline.h#L28) · [`n4m_transform_asls_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/baseline.h#L31) · [`n4m_transform_asls_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/baseline.h#L32). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.transform.baseline import AsLS
```

Source signature: [`AsLS(lam: float = 1000000.0, p: float = 0.01, max_iter: int = 50, tol: float = 0.001)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/baseline.py#L30).

**R:** no current source-verified entry point was found for this catalog method.

**MATLAB / Octave:** no current source-verified entry point was found for this catalog method.

## Explanations

### Bibliographic source

- Eilers, P. H. C. & Boelens, H. F. M. (2005). Baseline correction with asymmetric least squares smoothing. Technical report, Leiden University Medical Centre.
- Eilers, P. H. C. (2003). A Perfect Smoother. Analytical Chemistry 75(14), 3631–3636. https://doi.org/10.1021/ac034173t

### Mathematical principle

AsLS alternates minimization of $\sum_j w_j(y_j-z_j)^2+\lambda\|D^2z\|^2$ with $w_j=p$ for positive residuals and $w_j=1-p$ otherwise. Subtracting the smooth $z$ preserves narrow peaks while suppressing background curvature.

### Appropriate uses

Baseline correction for Raman/NIR-like traces when the sign of analyte peaks is known and a controllable smoothness/asymmetry trade-off is wanted.

### Limits and validation

Both $\lambda$ and $p$ require tuning; broad peaks may enter the baseline and the binary residual weighting can converge slowly near ambiguous points.

### Implementation

`n4m.transform.baseline.AsLS` wraps `n4m_transform_asls_*`; the Whittaker system and weight updates live in `preprocessing/baselines/asls.c`.

The ABI-2 implementation is the `n4m_transform_asls_*` lifecycle in libn4m.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/baselines/asls.c; https://doi.org/10.1039/C4AN01061B

### Conditioning and parity

AsLS solves $(W + \lambda D_2^\top D_2)z = Wy$ for the baseline $z$. Increasing $\lambda$ stiffens the curvature penalty while leaving the weight term to constrain constant and linear trends. This increases the condition number $\kappa$ and brings the attainable float64 relative accuracy to the scale of $\kappa u$, where $u=2^{-53}$. At $\lambda=50{,}000$ and $p=0.02$, the three lane B comparisons with pybaselines 1.2.1 differ by at most $8.6\times10^{-11}$ to $4.3\times10^{-10}$. The 60-digit lane B replay of the same weight trajectory measured errors of $2.3\times10^{-10}$ for n4m and $2.9\times10^{-10}$ for pybaselines, placing the native solver at the same accuracy as the primary reference on that replay. R baseline 1.3-7, equivalent on the declared domain $\lambda\le100$, differed from the replay by $1.3\times10^{-10}$. Using the final weights returned by pybaselines, the dense systems give $\kappa$ from $2.63\times10^7$ to $3.26\times10^7$. All three cells pass within the conditioning budget.


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)