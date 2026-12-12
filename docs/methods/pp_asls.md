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

Eilers & Boelens (2005), *Baseline correction with asymmetric least squares smoothing*, technical report, Leiden University Medical Centre (no DOI). It builds on the Whittaker smoother of Eilers (2003), *A Perfect Smoother*, Analytical Chemistry 75(14), 3631–3636, https://doi.org/10.1021/ac034173t.

### Mathematical principle

AsLS alternates minimization of $\sum_j w_j(y_j-z_j)^2+\lambda\|D^2z\|^2$ with $w_j=p$ for positive residuals and $w_j=1-p$ otherwise, starting from $w=1$. Each solve is a pentadiagonal system, and iteration stops when the relative L2 change of the weights is below `tol` or after `max_iter + 1` solves. The corrected spectrum is $y-z$, so narrow peaks are preserved while background curvature is suppressed.

### Appropriate uses

Baseline correction for Raman/NIR-like traces when the sign of analyte peaks is known and a controllable smoothness/asymmetry trade-off is wanted.

### Limits and validation

Both $\lambda$ and $p$ require tuning; broad peaks may enter the baseline and the binary residual weighting can converge slowly near ambiguous points. For large $\lambda$ the penalty system is ill-conditioned (condition number up to 2e8 for the Whittaker systems measured), so independent double-precision solvers agree with each other only to about 1e-10 (see the primary reference below), not to the 1e-12 budget used for well-conditioned operations.

### Implementation

`n4m.transform.baseline.AsLS` wraps `n4m_transform_asls_*`; the Whittaker system and weight updates live in `preprocessing/baselines/asls.c`. Primary reference: Python `pybaselines.Baseline.asls` (pybaselines 1.2.1, D. Erb, established package), with the same weights, second-difference penalty and relative weight-change stop; `lam`, `p`, `max_iter` and `tol` map one-to-one. Inside the budget (atol 1e-12 + rtol 1e-10) for lam up to 100 (worst ratio 0.38 on the three campaign scenarios); at the campaign setting lam 5e4 the max abs difference is 4.3e-10, 8.6e-11 and 1.6e-10 (ratios 54, 68 and 20). An exact-arithmetic replay (60 digits) of one row's weight trajectory puts the native 2.3e-10, pybaselines 2.9e-10 and R `baseline::als` 1.3e-10 from the exact solution, so no independent double-precision solver meets the budget at that penalty. Secondary reference: R `baseline::baseline(method = 'als')` (baseline 1.3-7, K. H. Liland), `equivalent-on-domain` (lam up to 100). Parity tests: `benchmarks/cross_binding/tests/test_published_references_baselines.py::test_baselines_match_pybaselines_within_the_budget`, `benchmarks/cross_binding/tests/test_published_references_baselines.py::test_whittaker_baselines_at_the_campaign_penalty_are_limited_by_conditioning` and `benchmarks/cross_binding/tests/test_published_references_baselines.py::test_asls_matches_baseline_als_at_a_well_conditioned_penalty`.

The ABI-2 implementation is the `n4m_transform_asls_*` lifecycle in libn4m.

### Sources and provenance

https://doi.org/10.1021/ac034173t; https://pypi.org/project/pybaselines/; https://CRAN.R-project.org/package=baseline; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/baselines/asls.c

### Conditioning and parity

AsLS solves $(W + \lambda D_2^\top D_2)z = Wy$ for the baseline $z$. Increasing $\lambda$ stiffens the curvature penalty while leaving the weight term to constrain constant and linear trends. This increases the condition number $\kappa$ and brings the attainable float64 relative accuracy to the scale of $\kappa u$, where $u=2^{-53}$. At $\lambda=50{,}000$ and $p=0.02$, the three lane B comparisons with pybaselines 1.2.1 differ by at most $8.6\times10^{-11}$ to $4.3\times10^{-10}$. The 60-digit lane B replay of the same weight trajectory measured errors of $2.3\times10^{-10}$ for n4m and $2.9\times10^{-10}$ for pybaselines, placing the native solver at the same accuracy as the primary reference on that replay. R baseline 1.3-7, equivalent on the declared domain $\lambda\le100$, differed from the replay by $1.3\times10^{-10}$. The campaign uses the parameter bound on $\kappa$, about $4.0\times10^7$ on these cells.


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)