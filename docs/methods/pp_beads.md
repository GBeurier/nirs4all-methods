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

**R:** no current source-verified entry point was found for this catalog method.

**MATLAB / Octave:** no current source-verified entry point was found for this catalog method.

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

Laplace passes at the strict budget. Gaussian and uniform fail, with maximum absolute baseline errors of 3.62e-7 and 1.32441e-3.

### Implementation

The BEADS transformer fits each trace independently and returns the baseline-corrected
signal. [Native
implementation](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/baselines/beads.c).

The native banded QR profile uses lam_0=0.15, lam_1=lam_2=0.5, max_iter=29 and tol=0. The direct pybaselines 1.2.1 baseline comparison enables fit_parabola and uses 30 fixed updates.

The ABI-2 implementation is the `n4m_transform_beads_*` lifecycle in libn4m.

### Sources and provenance

https://doi.org/10.1016/j.chemolab.2014.09.014; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/baselines/beads.c

## Qualification

Primary reference: pybaselines.Baseline.beads (baseline) 1.2.1.
Frozen 11 × 63 Laplace fixture, endpoint parabola enabled, filter order 1, cutoff 0.005, asymmetry 6, L1_v2, eps_0=eps_1=1e-6, penalties (0.15, 0.5, 0.5), 30 fixed updates (max_iter=29, tol=0).

[Package source or manual](https://pybaselines.readthedocs.io/en/latest/generated/api/pybaselines.Baseline.beads.html)

pybaselines 1.2.1 baseline agrees on the Laplace fixture (1.09e-15 max absolute). Stock normal equations lose accuracy on the Gaussian and uniform fixtures. Native banded QR meets the strict budget against the 50-decimal recurrence on all three fixtures.

Qualified on the frozen 11 × 63 Laplace fixture with endpoint parabola, filter order 1, cutoff 0.005, asymmetry 6, L1_v2, eps_0=eps_1=1e-6, lam_0=0.15, lam_1=lam_2=0.5, max_iter=29 and tol=0. Gaussian and uniform are defect probes outside the qualified domain.
Complete baseline inferred from native residual and returned directly by pybaselines.

Laplace passes at elementwise atol 1e-12 + rtol 1e-10 (1.09e-15 max absolute, 1.88e-13 max relative). The pybaselines banded normal-equation solve misses the budget on Gaussian (3.62e-7 absolute) and uniform (1.32e-3 absolute).
`benchmarks/cross_binding/tests/test_s20b_published.py:test_beads_baseline`


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)