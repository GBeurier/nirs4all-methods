# BEADS solver sensitivity

This investigation accompanies the [BEADS method page](../methods/pp_beads.md).

## Validation setup

The native validation runs the [authors’ BEADS toolbox dated 2014-10-29](https://eeweb.engineering.nyu.edu/iselesni/pubs/BEADS_toolbox.zip) in GNU Octave. The comparison covers Gaussian (8 × 48), Laplace (11 × 63), and uniform (15 × 96) synthetic spectra using seed `20261203` and amplitude multipliers `1`, `0.02` and `17`, respectively. Both n4m and the Octave reference remove the same endpoint parabola before fitting and restore it to the estimated baseline. The test compares baseline-corrected spectra after 30 iterations with filter order 1, cutoff 0.005, asymmetry ratio 6, L1_v2 loss, smoothing constants of `1e-6`, and regularization weights `(0.15, 0.5, 0.5)`. The elementwise test uses `rtol=1e-7` and `atol=1e-6`.

The three binary64 input arrays are fixed test fixtures. An independent regeneration on a different processor changed four values of the uniform array by one unit in the last place and shifted the Octave comparison. Reusing the exact input arrays keeps the solver test independent of rounding during data generation. Each execution computes fresh outputs for all implementations. [Input fixtures](https://github.com/GBeurier/nirs4all-methods/tree/main/parity/fixtures)

The BEADS method page shows direct execution through the n4m C ABI and `pybaselines.Baseline.beads` against the authors’ Octave reference. The Python binding is checked against the direct n4m output. A difference in the pybaselines row leaves the n4m verdict unchanged. The version and measured difference appear on each implementation’s row.

The paired n4a run executes all three alternatives through the Python SDK
on the same held-out spectra stored in float32. At a maximum absolute
tolerance of `1e-6`, both alternatives agree with the Octave toolbox on the
Gaussian and Laplace cases. On the high-amplitude uniform case, n4m differs
from the toolbox by `9.64e-4` and pybaselines differs by `1.04e-3`. The table
records the n4m limit and the external comparison separately. The replay page
links all three archives for each dataset.

The validation tables link the uniform case to this study only when the measured configuration equals the one above: the fixed input digest, the parameters, the `rtol=1e-7`, `atol=1e-6` tolerance, GNU Octave 10.3.0 with the 2014-10-29 toolbox and, for the pybaselines row, pybaselines 1.2.1 with NumPy 2.5.5 and SciPy 1.18.1. The link is a pointer on a failed row. The recorded failure, its tolerance and its maximum absolute difference stay unchanged. Any other input, parameter, tolerance or package version keeps an unannotated failure.

## Floating-point sensitivity on the uniform dataset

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

That validation table uses the original inner solve at 30 iterations and reports the uniform case outside tolerance. The QR control and the high-precision solve test the numerical formulation independently.

The n4a archives reproduce the same limitation with the authors’ toolbox as the common reference. On the uniform dataset the BLAS, OpenMP, BLAS + OpenMP and Core WASM SDK rows each differ from the toolbox by about `9.64e-4`, against an absolute tolerance of `1e-6` for these archives. The same routes pass their conformance checks against the portable n4m pipeline.

## Refinement in Methods 1.10.0

The earlier measurements above describe Methods 1.6.0. Recovering the peaks
as `A u` after QR can lose precision when neighbouring entries of `u` nearly
cancel. Each new weight then depends on the error in the previous peak estimate.
For each fixed set of weights, Methods now solves a second least-squares problem
for the correction to the peaks. The data target is the high-pass filtered
residual. The penalty targets subtract the weighted peaks and their weighted
differences. This translation preserves the objective and iteration count.
For `A = B + t C`, the high-pass filter is evaluated as `I − t C A⁻¹`.

On Linux x86-64 with GCC 12 the maximum uniform baseline error fell from
`7.47e-12` to `6.75e-14` against the 50/80-digit control. The backward error
was `8.73e-16` (limit `2.22e-15`) and relative forward error was `3.69e-15`
(limit `2.71e-14`). The pybaselines 1.2.1 banded result differed from the
control by up to `1.3244e-3`. Reproduce the comparison with
`python -m pytest -s benchmarks/cross_binding/tests/test_s20b_published.py::test_beads_baseline`.

## Reproduction

Download the source archive above and make GNU Octave 10.3.0 available on `PATH`. On Linux, use a Python 3.14 environment with [`parity/environments/spectral-live-python.lock`](https://github.com/GBeurier/nirs4all-methods/blob/main/parity/environments/spectral-live-python.lock) and `mpmath==1.3.0`. Run the following commands at the repository root to build the required native probe.

```bash
cmake --preset dev-release -DN4M_BUILD_BENCH=ON
cmake --build --preset dev-release --target n4m_spectral_estimator_probe
```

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
