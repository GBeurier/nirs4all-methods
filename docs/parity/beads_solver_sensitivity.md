# BEADS solver sensitivity

The December 2026 investigation compared Methods 1.6.0 with the Octave
toolbox on three synthetic datasets. The refinement below concerns
Methods 1.10.0. See the [BEADS method page](../methods/pp_beads.md).

## Validation setup

The native validation runs the [authors’ BEADS toolbox dated 2014-10-29](https://eeweb.engineering.nyu.edu/iselesni/pubs/BEADS_toolbox.zip) in GNU Octave. The comparison covers Gaussian (8 × 48), Laplace (11 × 63), and uniform (15 × 96) synthetic spectra using seed `20261203` and amplitude multipliers `1`, `0.02` and `17`, respectively. Both n4m and the Octave reference remove the same endpoint parabola before fitting and restore it to the estimated baseline. The test compares baseline-corrected spectra after 30 iterations with filter order 1, cutoff 0.005, asymmetry ratio 6, L1_v2 loss, smoothing constants of `1e-6`, and regularization weights `(0.15, 0.5, 0.5)`. The elementwise test uses `rtol=1e-7` and `atol=1e-6`.

Use the [fixed binary64 inputs](https://github.com/GBeurier/nirs4all-methods/tree/main/parity/fixtures)
to distinguish changes in the solver from rounding in input generation.

## Floating-point sensitivity on the uniform dataset

Each BEADS iteration recomputes penalty weights from the current signal
estimate. Write the stacked least-squares operator as
`K = [B; sqrt(2 λ₀ Γ) A; sqrt(Λ) D A]`, with vertical stacking and
elementwise square roots of diagonal weights. For full column rank,
`κ₂(KᵀK) = κ₂(K)²` because the eigenvalues of the normal matrix are the
squared singular values of `K`. A small change in the solution can alter
the weights in the next iteration. Banded QR works directly on `K`.

## Refinement in Methods 1.10.0

The earlier measurements above describe Methods 1.6.0. Recovering the peaks
as `A u` after QR can lose precision when neighbouring entries of `u` nearly
cancel. Each new weight then depends on the error in the previous peak estimate.
For each fixed set of weights, Methods now solves a second least-squares problem
for the correction to the peaks. The data target is the high-pass filtered
residual. The penalty targets subtract the weighted peaks and their weighted
differences. This translation preserves the objective and iteration count.
For `A = B + t C`, the high-pass filter is evaluated as `I − t C A⁻¹`.

The current regression test compares the native baseline with the
pybaselines calculation and examines the conditioning of the reference
normal equations. The uniform case exceeds the raw error budget. The
test also checks a separate 50- and 80-digit calculation.

## Reproduction

Use the same library as the Python binding, with pybaselines and
mpmath installed. From the repository root run

```bash
python -m pytest -q -s benchmarks/cross_binding/tests/test_s20b_published.py::test_beads_baseline
```

For the separate Octave experiment,
[the solver diagnostic](https://github.com/GBeurier/nirs4all-methods/blob/main/parity/scripts/beads_precision_diagnostic.py)
requires a live spectral comparison record and the original toolbox.
It compares iteration budgets of 2, 3 and 30.
