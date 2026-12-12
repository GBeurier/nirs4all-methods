# `pp_imodpoly` — Improved modified-polynomial baseline correction (IModPoly)

_Group_: **Baseline correction** · _C ABI_: `n4m_transform_imodpoly_*`

## Description

Improved modified polynomial baseline correction.

## Parameters

| Name | Type | Default |
|------|------|---------|
| `polyorder` | `int` | `2` |
| `max_iter` | `int` | `250` |
| `tol` | `float` | `0.001` |

## API and bindings

**C ABI (ABI 2):** [`n4m_transform_imodpoly_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/baseline.h#L96) · [`n4m_transform_imodpoly_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/baseline.h#L99) · [`n4m_transform_imodpoly_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/baseline.h#L100). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.transform.baseline import IModPoly
```

Source signature: [`IModPoly(polyorder: int = 2, max_iter: int = 250, tol: float = 0.001)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/baseline.py#L148).

**R:** no current source-verified entry point was found for this catalog method.

**MATLAB / Octave:** no current source-verified entry point was found for this catalog method.

## Explanations

### Bibliographic source

Zhao, Lui, McLean & Zeng (2007), *Automated Autofluorescence Background Subtraction Algorithm for Biomedical Raman Spectroscopy*, Applied Spectroscopy 61(11), 1225–1232, https://doi.org/10.1366/000370207782597003. It extends the modified polynomial fit of Lieber & Mahadevan-Jansen (2003) (see ModPoly); the improved iterative polynomial fitting with an automatic threshold of Gan, Ruan & Mo (2006), *Baseline correction by improved iterative polynomial fitting with automatic threshold*, Chemometrics and Intelligent Laboratory Systems 82(1–2), 59–65, https://doi.org/10.1016/j.chemolab.2005.08.009, is the related method.

### Mathematical principle

A polynomial $z$ of order `polyorder` is fitted to the spectrum and the residual standard deviation $\sigma=\mathrm{std}(y-z)$ (`ddof=0`) is taken. Each iteration clips the working spectrum to $z+\sigma$, refits the polynomial, recomputes $\sigma$ and stops when the relative change of $\sigma$ is below `tol` or after `max_iter` iterations. The output is the original spectrum minus the last polynomial; no initial peak masking is applied.

### Appropriate uses

Automatic subtraction of smooth fluorescence backgrounds under positive Raman-like bands.

### Limits and validation

Polynomial order controls bias and edge behaviour; broad or negative peaks violate the clipping model. Iterative variants differ (the threshold, the stopping quantity and the initial masking), so parity claims apply to this kernel.

### Implementation

`n4m.transform.baseline.IModPoly` wraps `n4m_transform_imodpoly_*`; the clipping and convergence rules are in `preprocessing/baselines/imodpoly.c`. Primary reference: Python `pybaselines.Baseline.imodpoly` (pybaselines 1.2.1, D. Erb, established package; threshold of one residual standard deviation, `mask_initial_peaks=False`), `polyorder`, `max_iter` and `tol` mapped one-to-one; R baseline has no IModPoly. At order 2, 250 iterations, tol 1e-3 the max abs difference is 3.6e-15, 3.8e-15 and 5.1e-15 on the three campaign scenarios, inside the budget (atol 1e-12 + rtol 1e-10). Parity test: `benchmarks/cross_binding/tests/test_published_references_baselines.py::test_baselines_match_pybaselines_within_the_budget`.

The ABI-2 implementation is the `n4m_transform_imodpoly_*` lifecycle in libn4m.

### Sources and provenance

https://doi.org/10.1366/000370207782597003; https://doi.org/10.1016/j.chemolab.2005.08.009; https://pypi.org/project/pybaselines/; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/baselines/imodpoly.c


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)