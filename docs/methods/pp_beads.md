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
Parabola enabled, filter order 1, cutoff 0.005, asymmetry 6, three positive penalties and 30 fixed updates.

[Package source or manual](https://pybaselines.readthedocs.io/en/latest/generated/api/pybaselines.Baseline.beads.html)

Direct baseline field from stock pybaselines. The native baseline is input minus the returned residual. The Gaussian and uniform cases fail the strict budget.

Gaussian 8 × 48, Laplace 11 × 63 and uniform 15 × 96 fixtures with lam_0=0.15, lam_1=lam_2=0.5, max_iter=29 and tol=0.
Complete baseline inferred from native residual and returned directly by pybaselines.

Elementwise atol 1e-12 + rtol 1e-10. One of three within tolerance; maximum absolute 1.32441e-3 and relative 3.09644e-4. See beads-pybaselines-sparse-rounding.
`benchmarks/cross_binding/tests/test_s20b_published.py:test_beads_baseline`


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)