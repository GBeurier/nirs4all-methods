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

He, Zhang, Liu, Huang, He, Xie, Wu & Du (2014), *Baseline correction for Raman spectra using an improved asymmetric least squares method*, Analytical Methods 6(12), 4402–4407, https://doi.org/10.1039/C4AY00068D.

### Mathematical principle

IAsLS minimizes $\sum_i w_i^2(y_i-z_i)^2+\lambda\|D_2z\|^2+\lambda_1\|D_1(y-z)\|^2$, which adds a first-difference fidelity term controlled by `lam_1` to AsLS. The initial weights come from a polynomial fit of order `polyorder` ($w=p$ above it, $1-p$ below); each iteration solves $(\mathrm{diag}(w^2)+\lambda D_2^TD_2+\lambda_1D_1^TD_1)z=w^2y+\lambda_1D_1^TD_1y$, resets $w=p$ where $y>z$ and $1-p$ otherwise, and stops when the relative L2 change of the weights is below `tol` or after `max_iter + 1` solves. Only the second-difference order (`diff_order=2`) is implemented.

### Appropriate uses

Baseline correction when ordinary AsLS leaves peak-dependent distortion and a derivative-aware smoothness term is useful.

### Limits and validation

The result is sensitive to two penalties, asymmetry, polynomial order, and stopping criteria. Published IAsLS variants differ, so this page describes the shipped kernel. For large $\lambda$ the penalty system is ill-conditioned (condition number up to 2e8 for the Whittaker systems measured): against the primary reference even lam 100 is 5 to 27 budget units apart, and the difference is solver rounding, not a different algorithm (see below).

### Implementation

`n4m.transform.baseline.IAsLS` uses `n4m_transform_iasls_*`; the polynomial initialization and weighted solve are in `preprocessing/baselines/iasls.c`. Primary reference: Python `pybaselines.Baseline.iasls` (pybaselines 1.2.1, D. Erb, established package; He et al. weights, `lam_1` first-difference term), with `lam`, `p`, `lam_1`, `max_iter` and `tol` mapped one-to-one; pybaselines fixes the initial polynomial order at 2, so a native `polyorder` other than 2 is not covered. R baseline has no IAsLS (`baseline::irls` is a different method). At lam 5000, p 0.02, lam_1 1e-4 the max abs difference is 2.4e-9, 2.3e-10 and 4.7e-9 on the three campaign scenarios (budget ratios 35, 160 and 290, atol 1e-12 + rtol 1e-10); at lam 100 it is 7.3e-11, 1.2e-11 and 8.4e-11 (ratios 27, 5 and 5.4). An exact-arithmetic replay (60 digits) of the first row of pls-normal-tall-v1 (5 solves, condition number 2e8) places the native 1.7e-9 and pybaselines 4.1e-9 from the exact solution: both follow the same weight trajectory and differ by rounding, so no independent double-precision solver meets the budget here. Parity test: `benchmarks/cross_binding/tests/test_published_references_baselines.py::test_whittaker_baselines_at_the_campaign_penalty_are_limited_by_conditioning`.

The ABI-2 implementation is the `n4m_transform_iasls_*` lifecycle in libn4m.

### Sources and provenance

https://doi.org/10.1039/C4AY00068D; https://pypi.org/project/pybaselines/; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/baselines/iasls.c

### Conditioning and parity

IAsLS solves the Whittaker system with $W=\operatorname{diag}(w^2)$ and a first-difference fidelity term. Increasing $\lambda$ stiffens the curvature penalty in $(W+\lambda D_2^\top D_2+\lambda_1D_1^\top D_1)z =(W+\lambda_1D_1^\top D_1)y$ and raises the condition number $\kappa$. The attainable float64 relative accuracy for a backward-stable solve has scale $\kappa u$, where $u=2^{-53}$. At $\lambda=5{,}000$, $p=0.02$, and $\lambda_1=10^{-4}$, the three lane B differences from the primary reference pybaselines 1.2.1 range from $2.3\times10^{-10}$ to $4.7\times10^{-9}$. A 60-digit lane B replay of one row followed the same five solves and measured errors of $1.7\times10^{-9}$ for n4m and $4.1\times10^{-9}$ for pybaselines. On that row, the native is as accurate as the published implementation. The campaign bound for the declared Whittaker term is about $2.0\times10^8$; the pybaselines reference uses a fixed quadratic initialization.


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)