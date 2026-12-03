# `pp_airpls` — Adaptive iteratively reweighted penalized least squares (airPLS)

_Group_: **Baseline correction** · _C ABI_: `n4m_transform_airpls_*`

## Description

Adaptive iteratively reweighted PLS (Zhang 2010).

## Parameters

| Name | Type | Default |
|------|------|---------|
| `lam` | `float` | `1000000.0` |
| `max_iter` | `int` | `50` |
| `tol` | `float` | `0.001` |

## API and bindings

**C ABI (ABI 2):** [`n4m_transform_airpls_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/baseline.h#L41) · [`n4m_transform_airpls_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/baseline.h#L44) · [`n4m_transform_airpls_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/baseline.h#L45). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.transform.baseline import AirPLS
```

Source signature: [`AirPLS(lam: float = 1000000.0, max_iter: int = 50, tol: float = 0.001)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/baseline.py#L58).

**R:** no current source-verified entry point was found for this catalog method.

**MATLAB / Octave:** no current source-verified entry point was found for this catalog method.

## Explanations

### Bibliographic source

Zhang, Chen & Liang (2010), *Baseline correction using adaptive iteratively reweighted penalized least squares*, Analyst 135, 1138–1146, https://doi.org/10.1039/B922045C.

### Mathematical principle

For a spectrum $y$, airPLS repeatedly solves a Whittaker problem $\min_z \|W^{1/2}(y-z)\|_2^2+\lambda\|D^2z\|_2^2$. Points above the current baseline receive zero weight; negative residuals receive exponentially increasing weights until their mass is small or the iteration budget is spent.

### Appropriate uses

Removal of smooth fluorescence or background drift when peaks are expected to lie mainly above the baseline.

### Limits and validation

The result depends strongly on $\lambda$ and iteration stopping. Broad, dense, or negative bands can be mistaken for baseline; it is not a physical scatter model.

#### Numerical stopping on the paired SDK spectra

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
worst archived spectrum under these parameters. To reproduce it, download both
archives for `pls-normal-tall-v1` from the SDK replay page, install `mpmath` in
the qualification environment and run the [diagnostic](https://github.com/GBeurier/nirs4all-methods/blob/main/benchmarks/cross_binding/diagnose_airpls_stopping.py).

```bash
python -m benchmarks.cross_binding.diagnose_airpls_stopping \
  --binding ./python-binding.n4a --reference ./python-reference.n4a \
  --core-sdk /path/to/nirs4all/src/index.js
```

### Implementation

`n4m.transform.baseline.AirPLS` wraps the ABI-2 `n4m_transform_airpls_*` lifecycle; the numerical loop is in `cpp/src/core/preprocessing/baselines/airpls.c`.

The ABI-2 implementation is the `n4m_transform_airpls_*` lifecycle in libn4m.

### Sources and provenance

https://doi.org/10.1039/B922045C; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/baselines/airpls.c


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)
