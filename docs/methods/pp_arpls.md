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

Baek, Park, Ahn & Choo (2015), *Baseline correction using asymmetrically reweighted penalized least squares smoothing*, The Analyst 140(1), 250–257, https://doi.org/10.1039/C4AN01061B.

### Mathematical principle

arPLS alternates a Whittaker smoothness solve $(W+\lambda D^2{}^{T}D^2)z=Wy$ with a logistic update of the weights from the statistics of the negative residuals $d=y-z$: with $m$ and $s$ their mean and sample standard deviation, $w_i=1/(1+\exp(2(d_i-(2s-m))/s))$. Positive peak residuals are progressively downweighted without a fixed asymmetry parameter. Iteration stops when the relative L2 change of the weights is below `tol`, when fewer than two residuals are negative, or after `max_iter + 1` solves.

### Appropriate uses

Automatic baseline removal for spectra with positive peaks and slowly varying backgrounds, especially when a fixed AsLS asymmetry is hard to choose.

### Limits and validation

The negative-residual distribution must represent baseline noise. Very broad bands, negative peaks, or an ill-chosen smoothness penalty bias the estimate. For large $\lambda$ the penalty system is ill-conditioned (condition number up to 2e8 for the Whittaker systems measured): against the primary reference lam 100 and 1000 are inside the budget, lam 7000 is at the budget limit and lam 1e5 reaches 6 to 35 budget units.

### Implementation

`n4m.transform.baseline.ArPLS` calls `n4m_transform_arpls_*`; the iterative reweighting and penalized solver are in `preprocessing/baselines/arpls.c`. Primary reference: Python `pybaselines.Baseline.arpls` (pybaselines 1.2.1, D. Erb, established package; Baek et al. logistic weights and relative weight-change stop), `lam`, `max_iter` and `tol` mapped one-to-one; R baseline has no arPLS. At lam 7000, 50 iterations, tol 1e-3 the max abs difference is 1.3e-12, 1.6e-12 and 6.0e-12 on the three campaign scenarios (budget ratios 0.47, 1.2 and 0.40, atol 1e-12 + rtol 1e-10; the smooth reflectance scenario sits 1.2 times the budget). Parity test: `benchmarks/cross_binding/tests/test_published_references_baselines.py::test_baselines_match_pybaselines_within_the_budget`.

The ABI-2 implementation is the `n4m_transform_arpls_*` lifecycle in libn4m.

### Sources and provenance

https://doi.org/10.1039/C4AN01061B; https://pypi.org/project/pybaselines/; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/baselines/arpls.c

### Conditioning and parity

arPLS solves $(W + \lambda D_2^\top D_2)z = Wy$ with logistic weights. Increasing $\lambda$ makes the curvature modes stiffer while the weights constrain constant and linear trends. The condition number $\kappa$ grows, and the attainable float64 relative accuracy for a backward-stable solve has scale $\kappa u$, where $u=2^{-53}$. At $\lambda=7{,}000$, the differences from pybaselines 1.2.1 on the three lane B cells were $1.3\times10^{-12}$, $1.6\times10^{-12}$ and $6.0\times10^{-12}$. The native and published outputs agree within the standard budget on two cells. The reflectance-wide cell is at 1.2 times that budget. Native logistic weights can be zero, and this result does not expose them, so the campaign has no finite bound to qualify that cell.


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)