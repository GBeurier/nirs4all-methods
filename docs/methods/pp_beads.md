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

At matched fixed iterations, both pybaselines paths passed the strict comparison on Laplace
data. Gaussian and uniform fixtures were numerically equivalent within absolute warning
bounds of 3.62e-7 and 1.325e-3 respectively. Iteration amplifies arithmetic differences
between the solvers. See the [primary toolbox study](../parity/beads_solver_sensitivity.md)
and the <a href="../divergence-register.html#beads-pybaselines-sparse-rounding">pybaselines solver divergence</a>.

### Implementation

The BEADS transformer fits each trace independently and returns the baseline-corrected
signal. [Native
implementation](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/baselines/beads.c).

The primary is the authors' MATLAB BEADS toolbox dated 2014-10-29, run in GNU Octave 10.3.
The settings to replay the comparison in n4m are `lam_0=0.15`, `lam_1=0.5`, `lam_2=0.5`,
`max_iter=29`, and `tol=0`. The solver counts from zero through `max_iter`, giving 30
updates with early stopping disabled. All three penalties must be strictly positive.
The native fixed settings are filter order 1, cutoff 0.005, asymmetry ratio 6,
L1_v2 penalties and endpoint-parabola preprocessing.

Use those same n4m settings for secondary pybaselines 1.2.1, with the corresponding
penalties, cutoff and fixed-iteration controls and parabola enabled in pybaselines. The
native role always uses banded QR. The package uses LAPACK banded solves with Numba available
and sparse LU otherwise. There is no native solver switch.

The ABI-2 implementation is the `n4m_transform_beads_*` lifecycle in libn4m.

### Sources and provenance

https://doi.org/10.1016/j.chemolab.2014.09.014; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/baselines/beads.c


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)