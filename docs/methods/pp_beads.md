# `pp_beads` — Baseline estimation and denoising with sparsity (BEADS)

_Group_: **Baseline correction** · _C ABI_: `n4m_transform_beads_*`

## Description

Baseline estimation and denoising with sparsity.

## Parameters

| Name | Type | Default |
|------|------|---------|
| `lam_0` | `float` | `100.0` |
| `lam_1` | `float` | `0.5` |
| `lam_2` | `float` | `0.5` |
| `max_iter` | `int` | `50` |
| `tol` | `float` | `0.001` |

## API and bindings

**C ABI (ABI 2):** [`n4m_transform_beads_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/baseline.h#L196) · [`n4m_transform_beads_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/baseline.h#L200) · [`n4m_transform_beads_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/baseline.h#L201). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.transform.baseline import BEADS
```

Source signature: [`BEADS(lam_0: float = 100.0, lam_1: float = 0.5, lam_2: float = 0.5, max_iter: int = 50, tol: float = 0.001)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/baseline.py#L300).

**R** · [Usage example](https://methods.nirs4all.org/methods/pp_beads.html#panel-r) · [Binding source](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1489)

**MATLAB / Octave** · [Usage example](https://methods.nirs4all.org/methods/pp_beads.html#panel-matlab) · [Binding source](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m)

## Explanations

### Bibliographic source

Ning, X., Selesnick, I. W. and Duval, L. (2014). Chromatogram baseline estimation and
denoising using sparsity (BEADS). Chemometrics and Intelligent Laboratory Systems 139,
156–167. [DOI](https://doi.org/10.1016/j.chemolab.2014.09.014).

### Mathematical principle

BEADS separates a slowly varying baseline from sparse, mostly positive peaks. It applies a
high-pass filter and penalizes signal amplitude and first and second differences. The native
solver applies banded QR to the stacked least-squares system in each update.

Let $y_c$ be the input after subtracting the endpoint parabola, $H$ the high-pass filter and $x$ the fitted sparse peak signal. Fit $x$ using the high-pass residual and penalties on its amplitude and first and second differences. Stop when the relative change in the objective falls below tolerance. Return $x+H(y_c-x)$, so high-frequency residual detail is retained.

### Appropriate uses

Separate positive spectral peaks from slowly varying background by penalizing peak amplitude and roughness.

Use for simultaneous background removal and sparse peak denoising in spectra or
chromatograms. The sparsity assumptions suit isolated peaks. Tune the three penalties and the
convergence budget for broad or overlapping peaks.

### Limits and validation

pybaselines forms the normal matrix $B^\top B+A^\top M A$ at each update. This squares the
condition number of the stacked least-squares operator used by the native QR solver. The
measured $\kappa_2$ is the maximum over every row and update of the actual reference solve.

| Fixture | Peak reference $\kappa_2$ | Maximum absolute error | Conditioning tolerance | Verdict |
| --- | ---: | ---: | ---: | --- |
| Gaussian, 8 × 48 | 8.68e11 | 3.62e-7 | 1.63e-6 | Pass |
| Laplace, 11 × 63 | 4.36e10 | 1.09e-15 | 3.25e-8 | Pass |
| Uniform, 15 × 96 | 6.12e13 | 1.32e-3 | 2.72e-5 | Fail |

Laplace meets the strict elementwise budget. Gaussian passes using the
[conditioning tolerance](../benchmarks/methodology.md#tolerance-for-large-smoothing-penalties),
capped at a relative allowance of 1e-6 because $4\kappa_2 u$ exceeds it on all three
fixtures. Uniform fails against the primary: at $\kappa_2=6.12\times10^{13}$ the reference
normal equations cannot discriminate a rounding-limited result. The independent 50- and
80-digit controls agree after rounding to binary64, and native meets the strict budget
against them on all three fixtures, with a maximum absolute baseline error of 7.47e-12.
That control is a diagnostic witness, not a published reference.

### Implementation

The BEADS transformer fits each trace independently and returns the baseline-corrected
signal. [Native
implementation](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/baselines/beads.c).

The native banded QR profile uses lam_0=0.15, lam_1=lam_2=0.5, max_iter=29 and tol=0. The direct pybaselines 1.2.1 baseline comparison enables fit_parabola and uses 30 fixed updates, filter order 1, cutoff 0.005, asymmetry 6, L1_v2, and both epsilons set to 1e-6.

The ABI-2 implementation is the `n4m_transform_beads_*` lifecycle in libn4m.

### Sources and provenance

https://doi.org/10.1016/j.chemolab.2014.09.014; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/baselines/beads.c

## Qualification

Primary reference: pybaselines.Baseline.beads (baseline) 1.2.1.
Frozen Gaussian (8 × 48), Laplace (11 × 63), and uniform (15 × 96) fixtures, endpoint parabola enabled, filter order 1, cutoff 0.005, asymmetry 6, L1_v2, eps_0=eps_1=1e-6, penalties (0.15, 0.5, 0.5), 30 fixed updates (max_iter=29, tol=0).

[Package source or manual](https://pybaselines.readthedocs.io/en/latest/generated/api/pybaselines.Baseline.beads.html)

Laplace meets the strict elementwise budget. Gaussian passes the declared conditioning budget using the peak measured κ₂ over the stock normal-equation solves, capped at a relative allowance of 1e-6. Uniform (κ₂ 6.12e13) differs by 1.32e-3 and fails: the capped tolerance is 2.72e-5. The 50- and 80-digit controls agree after rounding to binary64, and native banded QR meets the strict budget against that control on all three fixtures.

Qualified on the frozen Gaussian (8 × 48), Laplace (11 × 63) and uniform (15 × 96) fixtures with endpoint parabola, filter order 1, cutoff 0.005, asymmetry 6, L1_v2, eps_0=eps_1=1e-6, lam_0=0.15, lam_1=lam_2=0.5, max_iter=29 and tol=0.
Complete baseline inferred from native residual and returned directly by pybaselines.

Laplace passes directly. Gaussian passes the capped conditioning budget. On the uniform baseline, pybaselines is less accurate than n4m. Maximum absolute errors against the 50- and 80-digit control are 1.3244e-3 for pybaselines and 6.7502e-14 for n4m. The native backward error of 8.7293e-16 is below the MF6 limit of 2.2204e-15.
`benchmarks/cross_binding/tests/test_s20b_published.py:test_beads_baseline`


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)