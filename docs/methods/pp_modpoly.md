# `pp_modpoly` — Modified-polynomial baseline correction (ModPoly)

_Group_: **Baseline correction** · _C ABI_: `n4m_transform_modpoly_*`

## Description

Modified polynomial baseline correction.

<details>
<summary>Full binding docstring</summary>

```text
Modified polynomial baseline correction.

``reference_spectrum="original"`` clips every iteration against the original spectrum (Lieber and
Mahadevan-Jansen 2003, R ``baseline::modpolyfit``); ``"previous"`` clips against the previous modified
spectrum (Gan, Ruan and Mo 2006, the pybaselines default).
```
</details>

## Parameters

| Name | Type | Default |
|------|------|---------|
| `polyorder` | `int` | `2` |
| `max_iter` | `int` | `250` |
| `tol` | `float` | `0.001` |
| `reference_spectrum` | `str` | `'original'` |

## API and bindings

**C ABI (ABI 2):** [`n4m_transform_modpoly_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/baseline.h#L82) · [`n4m_transform_modpoly_create_v2`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/baseline.h#L91) · [`n4m_transform_modpoly_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/baseline.h#L95) · [`n4m_transform_modpoly_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/baseline.h#L96). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.transform.baseline import ModPoly
```

Source signature: [`ModPoly(polyorder: int = 2, max_iter: int = 250, tol: float = 0.001, reference_spectrum: str = 'original')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/baseline.py#L123).

**R:** no current source-verified entry point was found for this catalog method.

**MATLAB / Octave:** no current source-verified entry point was found for this catalog method.

## Explanations

### Bibliographic source

Lieber & Mahadevan-Jansen (2003), *Automated Method for Subtraction of Fluorescence from Biological Raman Spectra*, Applied Spectroscopy 57(11), 1363–1367, https://doi.org/10.1366/000370203322554518 (the default `reference_spectrum = "original"`). The `"previous"` option is the clipping rule that the pybaselines documentation attributes to Gan, Ruan & Mo (2006), *Baseline correction by improved iterative polynomial fitting with automatic threshold*, Chemometrics and Intelligent Laboratory Systems 82(1–2), 59–65, https://doi.org/10.1016/j.chemolab.2005.08.009. Both records were checked against Crossref.

### Mathematical principle

A least-squares polynomial $z$ of order `polyorder` is fitted to the spectrum $y_0$ and the spectrum is clipped to it, then refitted, up to `max_iter` clippings. With `reference_spectrum = "original"` (default) every iteration clips the original spectrum, $y_{k+1}=\min(y_0,z_k)$ with $z_k$ the fit of $y_k$; the loop stops when $\sum_i|y_{k+1,i}-y_{k,i}|/|y_{k,i}|<$ `tol` (terms $0/0$ skipped) and returns $z_k$, as R `baseline::modpolyfit`. With `"previous"` every iteration clips the working spectrum, $y_{k+1}=\min(y_k,z_k)$, so positive peaks lose influence cumulatively; the loop stops when the relative L2 change of the fitted baseline is below `tol` and returns the newest fit, as the pybaselines default. The output is the original spectrum minus the baseline.

### Appropriate uses

Subtracting smooth fluorescence from spectra containing mostly positive, relatively narrow peaks.

### Limits and validation

Broad peaks can be clipped into the baseline and high polynomial orders are unstable at edges. Negative bands violate the one-sided clipping assumption. `tol` is a different quantity in the two rules (the summed relative change of the clipped spectrum, or the relative L2 change of the baseline), as in the two reference implementations. The default is the original-spectrum rule because R `baseline::modpolyfit` implements it and the pybaselines documentation attributes it to Lieber and Mahadevan-Jansen (2003); the text of the paper was not read here. Methods releases before 1.7.0 used the previous-spectrum rule only, which the ABI 1.0 `n4m_transform_modpoly_create` keeps.

### Implementation

`n4m.transform.baseline.ModPoly` and the generic role use `n4m_transform_modpoly_create_v2` (ABI 2.29); clipping and polynomial fitting (Householder QR on positions mapped to $[-1,1]$) are in `preprocessing/baselines/modpoly.c`. Primary reference for the default rule: R `baseline::baseline(method = 'modpolyfit')` (baseline 1.3-7, Liland & Mevik), with `degree` = `polyorder`, `tol` and `rep` = `max_iter`: on the three campaign scenarios at order 2 (250 iterations), 4 and 5 (100 iterations), tol 1e-3, and at a fixed 30 iterations, max abs difference 3.5e-13 or less, inside the budget (atol 1e-12 + rtol 1e-10). Secondaries: pybaselines 1.2.1 `Baseline.modpoly` with `use_original=True`, equivalent on the domain of a fixed iteration count (`tol = 0`, within 2.5e-14; it produces the same iterates but stops on the baseline change, 0.012 to 0.093 apart at tol 1e-3); and pybaselines `modpoly` with its default `use_original=False` for `reference_spectrum = "previous"`, equivalent on the domain of orders up to 5 (within 7.9e-13; order 6 at tol 1e-6 reaches 1.9 times the budget through conditioning). Parity tests: `benchmarks/cross_binding/tests/test_published_references_baselines.py::test_modpoly_original_rule_matches_baseline_modpolyfit`, `::test_native_modpoly_original_rule_matches_pybaselines_use_original_at_a_fixed_iteration_count` and `::test_native_modpoly_previous_rule_is_the_default_of_pybaselines`.

The ABI-2 implementation is the `n4m_transform_modpoly_*` lifecycle in libn4m.

### Sources and provenance

https://doi.org/10.1366/000370203322554518; https://doi.org/10.1016/j.chemolab.2005.08.009; https://CRAN.R-project.org/package=baseline; https://pypi.org/project/pybaselines/; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/baselines/modpoly.c


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)