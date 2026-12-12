# `pp_modpoly` — Modified-polynomial baseline correction (ModPoly)

_Group_: **Baseline correction** · _C ABI_: `n4m_transform_modpoly_*`

## Description

Modified polynomial baseline correction.

## Parameters

| Name | Type | Default |
|------|------|---------|
| `polyorder` | `int` | `2` |
| `max_iter` | `int` | `250` |
| `tol` | `float` | `0.001` |

## API and bindings

**C ABI (ABI 2):** [`n4m_transform_modpoly_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/baseline.h#L82) · [`n4m_transform_modpoly_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/baseline.h#L85) · [`n4m_transform_modpoly_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/baseline.h#L86). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.transform.baseline import ModPoly
```

Source signature: [`ModPoly(polyorder: int = 2, max_iter: int = 250, tol: float = 0.001)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/baseline.py#L123).

**R:** no current source-verified entry point was found for this catalog method.

**MATLAB / Octave:** no current source-verified entry point was found for this catalog method.

## Explanations

### Bibliographic source

Lieber & Mahadevan-Jansen (2003), *Automated Method for Subtraction of Fluorescence from Biological Raman Spectra*, Applied Spectroscopy 57(11), 1363–1367, https://doi.org/10.1366/000370203322554518. The previous-spectrum clipping rule implemented here is attributed by the pybaselines documentation to Gan, Ruan & Mo (2006), *Baseline correction by improved iterative polynomial fitting with automatic threshold*, Chemometrics and Intelligent Laboratory Systems 82(1–2), 59–65, https://doi.org/10.1016/j.chemolab.2005.08.009.

### Mathematical principle

A polynomial $z$ of order `polyorder` is fitted to the spectrum. Each iteration clips the working spectrum to the fitted baseline, $y\leftarrow\min(y,z)$, refits the polynomial, and stops when the relative L2 change of $z$ is below `tol` or after `max_iter` iterations. The clip is against the previous modified spectrum, so positive peaks lose influence cumulatively; the output is the original spectrum minus the last polynomial.

### Appropriate uses

Subtracting smooth fluorescence from spectra containing mostly positive, relatively narrow peaks.

### Limits and validation

Broad peaks can be clipped into the baseline and high polynomial orders are unstable at edges. Negative bands violate the one-sided clipping assumption. Published ModPoly implementations differ in the clipping rule: R `baseline::modpolyfit` and pybaselines with `use_original=True` clip against the original spectrum at every iteration (the rule pybaselines attributes to Lieber and Mahadevan-Jansen), whereas this kernel and the pybaselines default clip against the previous modified spectrum. The paper's own text could not be read during this review, so which rule it states is not confirmed; Beier & Berger (2009), *Method for automated background subtraction from Raman spectra containing known contaminants*, The Analyst 134, 1198–1202, https://doi.org/10.1039/b821856k, describe the clipping as keeping the minimum of the working spectrum and the fit, the previous-spectrum rule.

### Implementation

`n4m.transform.baseline.ModPoly` wraps `n4m_transform_modpoly_*`; iterative clipping and polynomial fitting are in `preprocessing/baselines/modpoly.c`. Primary reference: Python `pybaselines.Baseline.modpoly` (pybaselines 1.2.1, D. Erb, established package) with `use_original=False` (the default), `polyorder`, `max_iter` and `tol` mapped one-to-one: max abs difference 9.8e-14, 3.7e-14 and 5.0e-14 on the three campaign scenarios (order 2, 250 iterations, tol 1e-3), inside the budget (atol 1e-12 + rtol 1e-10). `use_original=True` differs from the native by 0.43, 1.3e-3 and 0.40. Secondary reference: R `baseline::baseline(method = 'modpolyfit')` (baseline 1.3-7), `known-divergence`: it clips against the original spectrum and agrees with pybaselines `use_original=True` to 2.7e-13, 8.9e-14 and 1.0e-9. Parity tests: `benchmarks/cross_binding/tests/test_published_references_baselines.py::test_native_modpoly_clips_against_the_previous_spectrum_like_the_default_of_pybaselines` and `benchmarks/cross_binding/tests/test_published_references_baselines.py::test_baseline_modpolyfit_clips_against_the_original_spectrum`.

The ABI-2 implementation is the `n4m_transform_modpoly_*` lifecycle in libn4m.

### Sources and provenance

https://doi.org/10.1366/000370203322554518; https://doi.org/10.1016/j.chemolab.2005.08.009; https://doi.org/10.1039/b821856k; https://pypi.org/project/pybaselines/; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/baselines/modpoly.c


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)