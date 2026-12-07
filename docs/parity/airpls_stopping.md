# AirPLS numerical stopping

The paired Python SDK comparison uses `pybaselines` 1.2.1, second differences,
unnormalized weights, `lam=4000`, `max_iter=50` and `tol=0.001`. On the tall normal
dataset, the worst held-out spectrum differs by `0.093367934` after SDK storage.
The standalone C++ and standalone pybaselines calls each reproduce their SDK
result after the same precision conversion.

On that spectrum, iteration four has two remaining positive weights. The exact
minimizer is the line through those two active points. Their residuals are zero,
and only one other residual is negative. The stopping rule returns this solution.
Floating-point solves can assign either sign to the two near-zero residuals.
The observed pybaselines solve treats both as negative and runs another update.

| Implementation | Maximum absolute difference from the high-precision result after float32 rounding |
| --- | ---: |
| n4m Python SDK | `2.96e-12` |
| pybaselines Python SDK | `9.34e-2` |

The independent control agrees at 50 and 80 decimal digits. The SDK table
retains the measured divergence against pybaselines. The control applies to the
worst archived spectrum under these parameters. The candidate with Methods ABI
2.28, Python 3.14.3, NumPy 2.5.5 and SciPy 1.18.1 reproduces the same observed
delta and the same high-precision result. On the same held-out dataset, the
stored spectra, sample order and axis of all three compute builds (BLAS,
OpenMP and BLAS + OpenMP) exactly match the C++ pipeline. The CLI comparison
also records zero differences from portable C++ across its Gaussian, Laplace
and uniform datasets. The partial rating concerns the C++ comparison with
pybaselines on the tall SDK dataset. To reproduce the high-precision check, download both
archives for `pls-normal-tall-v1` from the SDK replay page, install `mpmath` in
the qualification environment and run the [diagnostic](https://github.com/GBeurier/nirs4all-methods/blob/main/benchmarks/cross_binding/diagnose_airpls_stopping.py).

```bash
python -m benchmarks.cross_binding.diagnose_airpls_stopping \
  --binding ./python-binding.n4a --reference ./python-reference.n4a \
  --core-sdk /path/to/nirs4all/src/index.js
```

See the [AirPLS method page](../methods/pp_airpls.md) for the operator and its comparison table.
