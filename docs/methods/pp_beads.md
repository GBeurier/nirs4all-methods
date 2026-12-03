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

The Native validation runs the [authors’ BEADS toolbox dated 2014-10-29](https://eeweb.engineering.nyu.edu/iselesni/pubs/BEADS_toolbox.zip) in GNU Octave. The comparison covers Gaussian (8 × 48), Laplace (11 × 63), and uniform (15 × 96) synthetic spectra using seed `20261203` and amplitude multipliers `1`, `0.02` and `17`, respectively. Both n4m and the Octave reference remove the same endpoint parabola before fitting and restore it to the estimated baseline. The test compares baseline-corrected spectra after 30 iterations with filter order 1, cutoff 0.005, asymmetry ratio 6, L1_v2 loss, smoothing constants of `1e-6`, and regularization weights `(0.15, 0.5, 0.5)`. The elementwise test uses `rtol=1e-7` and `atol=1e-6`.

The table shows direct execution through the n4m C ABI and `pybaselines.Baseline.beads` against the authors’ Octave reference. The Python binding is checked against the direct n4m output. A difference in the pybaselines row leaves the n4m verdict unchanged. The version and measured difference appear on each implementation’s row.

### Floating-point sensitivity on the uniform dataset

Each BEADS iteration recomputes penalty weights from the current signal estimate. The authors’ MATLAB code forms the weighted normal-equation matrix `BᵀB + AᵀMA` and solves it with Octave’s sparse left division. pybaselines 1.2.1 forms the same mathematical system and, in the measured environment without Numba, solves it with SciPy `spsolve`. The estimated 2-norm condition number of the normal system reaches `6.1e13` on the uniform dataset. At that conditioning, small differences in the floating-point solve can affect the recovered signal and the weights for the next iteration. [BEADS paper, Table 3](https://eeweb.engineering.nyu.edu/iselesni/pubs/BEADS_2014.pdf) · [pybaselines 1.2.1 source](https://github.com/derb12/pybaselines/blob/v1.2.1/pybaselines/misc.py)

An iteration-by-iteration check uses temporary copies of the authors’ code with the budget set to 2 or 3. The 30-iteration comparison uses the unmodified toolbox. On the uniform dataset, the maximum absolute difference between n4m and Octave rises from `7.06e-7` at iteration 2 to `8.04e-5` at iteration 3. Against pybaselines, 40 of 1,440 values already exceed tolerance at iteration 2. Stopping n4m at 2 rather than 30 iterations changes its corrected spectrum by up to `4.73e-2` on this dataset. The shorter budget provides evidence about only the first two updates.

| Pair on the uniform dataset at 30 iterations | Maximum absolute difference | Values outside tolerance |
| --- | ---: | ---: |
| n4m vs GNU Octave | `1.31e-3` | 1,438 / 1,440 |
| n4m vs pybaselines | `8.00e-4` | 1,426 / 1,440 |
| GNU Octave vs pybaselines | `1.63e-3` | 1,439 / 1,440 |

An independent banded Cholesky implementation of the published recurrence at 50 and 80 decimal digits produces identical arrays after rounding to binary64. The maximum absolute differences from that result are `7.47e-12` for n4m, `1.31e-3` for the authors’ code in Octave and `8.00e-4` for pybaselines.

With the paper’s notation, the stacked least-squares operator is `K = [B; sqrt(2 λ₀ Γ) A; sqrt(Λ) D A]`, where semicolons denote vertical stacking and the square roots apply to the diagonal weights. Its normal equations use `KᵀK`, whose 2-norm condition number is the square of `K`’s. n4m applies banded QR directly to `K`. In an independent control, replacing the authors’ inner solve with Octave’s dense QR on the same stacked system brings Octave within tolerance of n4m on all three datasets. On the uniform dataset their maximum absolute difference is `1.27e-10`.

Changing only Octave’s sparse solver selection with `spparms('bandden', 1)` moves the 30-iteration result by up to `1.60e-3` on the uniform dataset. That run remains `8.45e-4` from the high-precision result. The solver selection and the QR control isolate the sensitivity of the normal equations in this BEADS implementation. The experiment ran the MATLAB source under GNU Octave 10.3.0 with n4m 1.6.0, pybaselines 1.2.1, SciPy 1.18.1, NumPy 2.5.5 and mpmath 1.3.0, on an x86-64 Intel Core i9-12900K. [GNU Octave sparse solver selection](https://docs.octave.org/v10.3.0/Sparse-Linear-Algebra.html)

The validation table uses the original inner solve at 30 iterations and reports the uniform case outside tolerance. The QR control and the high-precision solve test the numerical formulation independently.

### Reproduction

Download the source archive above and make GNU Octave 10.3.0 available on `PATH`. In a Python 3.14 environment, install [`parity/environments/spectral-live-python.lock`](https://github.com/GBeurier/nirs4all-methods/blob/main/parity/environments/spectral-live-python.lock) and `mpmath==1.3.0`. Build the portable preset with `cmake --preset dev-release` followed by `cmake --build --preset dev-release`. Run the following commands at the repository root.

```bash
export N4M_BEADS_TOOLBOX=/path/to/BEADS_toolbox.zip
export N4M_LIB_PATH="$PWD/build/dev-release/cpp/src/libn4m.so"
export PYTHONPATH="$PWD/bindings/python/src:$PWD"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m benchmarks.cross_binding.spectral_live_evidence \
  --method preprocessing.baselines.beads --out /tmp/n4m-live-spectral
```

The campaign writes its receipt and exits with status `1` when a comparison fails. Use that receipt to run the [solver diagnostic](https://github.com/GBeurier/nirs4all-methods/blob/main/parity/scripts/beads_precision_diagnostic.py). It reads the exact seeded input matrices from the receipt, runs all three implementations again, and reports pairwise deltas for budgets of 2, 3 and 30 iterations. On the uniform dataset it also runs both Octave solver controls and the high-precision recurrence. The JSON includes the input and library digests, parameters, versions, hardware and the per-comparison count above `atol + rtol × abs(reference)`.

```bash
python -m parity.scripts.beads_precision_diagnostic \
  /tmp/n4m-live-spectral/live-spectral-v1.json \
  --json /tmp/n4m-live-spectral/solver-diagnostic.json
```

### Implementation

`n4m.transform.baseline.BEADS` wraps `n4m_transform_beads_*`; the shipped solver is `cpp/src/core/preprocessing/baselines/beads.c`.

The ABI-2 implementation is the `n4m_transform_beads_*` lifecycle in libn4m.

### Sources and provenance

https://doi.org/10.1016/j.chemolab.2014.09.014; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/baselines/beads.c


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)
