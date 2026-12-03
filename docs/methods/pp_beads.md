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

**C ABI (ABI 2):** [`n4m_transform_beads_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/baseline.h#L155) · [`n4m_transform_beads_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/baseline.h#L159) · [`n4m_transform_beads_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/baseline.h#L160). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.transform.baseline import BEADS
```

Source signature: [`BEADS(lam_0: float = 100.0, lam_1: float = 0.5, lam_2: float = 0.5, max_iter: int = 50, tol: float = 0.001)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/baseline.py#L243).

**R:** no current source-verified entry point was found for this catalog method.

**MATLAB / Octave:** no current source-verified entry point was found for this catalog method.

## Explanations

### Bibliographic source

Ning, Selesnick & Duval (2014), *Chromatogram baseline estimation and denoising using sparsity (BEADS)*, Chemometrics and Intelligent Laboratory Systems 139, 156–167, https://doi.org/10.1016/j.chemolab.2014.09.014.

### Mathematical principle

BEADS decomposes a trace into a slowly varying baseline and a sparse signal by penalizing signal amplitude and first/second differences while constraining the baseline through a high-pass filter model. The native solver iterates this sparse penalized approximation with `lam_0`, `lam_1`, and `lam_2`.

### Appropriate uses

Spectra or chromatograms needing simultaneous smooth-background removal and sparse peak denoising.

### Limits and validation

Its sparsity assumptions suit isolated peaks better than broad overlapping bands; three penalties and the convergence budget need tuning. The native implementation is an iterative approximation of the published formulation.

The Native validation runs the [authors’ BEADS toolbox dated 2014-10-29](https://eeweb.engineering.nyu.edu/iselesni/pubs/BEADS_toolbox.zip) in GNU Octave. The comparison covers Gaussian (8 × 48), Laplace (11 × 63), and uniform (15 × 96) synthetic spectra with different amplitudes. Both n4m and the Octave reference remove the same endpoint parabola before fitting and restore it to the estimated baseline. The test compares baseline-corrected spectra after 30 iterations with filter order 1, cutoff 0.005, asymmetry ratio 6, and regularization weights `(0.15, 0.5, 0.5)`. The elementwise test uses `rtol=1e-7` and `atol=1e-6`.

The table shows direct execution through the n4m C ABI and `pybaselines.Baseline.beads` against the authors’ Octave reference. The Python binding is checked against the direct n4m output. A difference in the pybaselines row leaves the n4m verdict unchanged. The version and measured difference appear on each implementation’s row.

To reproduce the comparisons, download the source archive above, install the packages in [`parity/environments/spectral-live-python.lock`](https://github.com/GBeurier/nirs4all-methods/blob/main/parity/environments/spectral-live-python.lock), and make GNU Octave available on `PATH`. With a local portable build of n4m, run the [live spectral campaign](https://github.com/GBeurier/nirs4all-methods/blob/main/benchmarks/cross_binding/spectral_live_evidence.py) from the repository root.

```bash
N4M_BEADS_TOOLBOX=/path/to/BEADS_toolbox.zip \
N4M_LIB_PATH="$PWD/build/dev-release/cpp/src/libn4m.so" \
PYTHONPATH="$PWD/bindings/python/src:$PWD" \
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
python -m benchmarks.cross_binding.spectral_live_evidence \
  --method preprocessing.baselines.beads --out /tmp/n4m-live-spectral
```

The uniform case stresses the reweighted linear system. The native solver uses banded QR, which avoids forming the normal equations. The authors’ Octave result is sensitive to its sparse solver on this case, and the published validation retains the measured deviation. To check the cause independently, install `mpmath==1.3.0` in the same environment and run the numerical diagnostic on the freshly generated receipt. It solves the published recurrence at 50 and 80 decimal digits with banded Cholesky and reports each implementation’s deviation from that result.

```bash
python -m parity.scripts.beads_precision_diagnostic /tmp/n4m-live-spectral/live-spectral-v1.json
```

### Implementation

`n4m.transform.baseline.BEADS` wraps `n4m_transform_beads_*`; the shipped solver is `cpp/src/core/preprocessing/baselines/beads.c`.

The ABI-2 implementation is the `n4m_transform_beads_*` lifecycle in libn4m.

### Sources and provenance

https://doi.org/10.1016/j.chemolab.2014.09.014; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/baselines/beads.c


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)
