# `pp_imodpoly` — Improved modified-polynomial baseline correction (IModPoly)

_Group_: **Baseline correction** · _C ABI_: `n4m_transform_imodpoly_*`

## Description

Improved modified polynomial baseline correction (Zhao, Lui, McLean and Zeng 2007).

<details>
<summary>Full binding docstring</summary>

```text
Improved modified polynomial baseline correction (Zhao, Lui, McLean and Zeng 2007).

The defaults are the paper's: peak removal after the first fit, the residual standard deviation over the retained
points and a stop at a 5 % relative change of that deviation. ``deviation_points="all"`` with ``tol=1e-3``
reproduces pybaselines ``imodpoly``.
```
</details>

## Parameters

| Name | Type | Default |
|------|------|---------|
| `polyorder` | `int` | `2` |
| `max_iter` | `int` | `250` |
| `tol` | `float` | `0.05` |
| `mask_initial_peaks` | `bool` | `True` |
| `deviation_points` | `str` | `'retained'` |

## API and bindings

**C ABI (ABI 2):** [`n4m_transform_imodpoly_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/baseline.h#L111) · [`n4m_transform_imodpoly_create_v2`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/baseline.h#L121) · [`n4m_transform_imodpoly_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/baseline.h#L126) · [`n4m_transform_imodpoly_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/baseline.h#L127). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.transform.baseline import IModPoly
```

Source signature: [`IModPoly(polyorder: int = 2, max_iter: int = 250, tol: float = 0.05, mask_initial_peaks: bool = True, deviation_points: str = 'retained')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/baseline.py#L171).

**R** · [Usage example](https://methods.nirs4all.org/methods/pp_imodpoly.html#panel-r) · [Binding source](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1507)

**MATLAB / Octave** · [Usage example](https://methods.nirs4all.org/methods/pp_imodpoly.html#panel-matlab) · [Binding source](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m)

## Explanations

### Bibliographic source

Zhao, Lui, McLean & Zeng (2007), *Automated Autofluorescence Background Subtraction Algorithm for Biomedical Raman Spectroscopy*, Applied Spectroscopy 61(11), 1225–1232, https://doi.org/10.1366/000370207782597003. It improves the modified polynomial fit (see ModPoly: Lieber & Mahadevan-Jansen (2003), *Automated Method for Subtraction of Fluorescence from Biological Raman Spectra*, Applied Spectroscopy 57(11), 1363–1367, https://doi.org/10.1366/000370203322554518; Gan, Ruan & Mo (2006), *Baseline correction by improved iterative polynomial fitting with automatic threshold*, Chemometrics and Intelligent Laboratory Systems 82(1–2), 59–65, https://doi.org/10.1016/j.chemolab.2005.08.009). The record was checked against Crossref.

### Mathematical principle

The defaults follow Zhao et al. (Fig. 2, Eqs. 1–3). With $O_0$ the input spectrum, a polynomial $P_i$ of order `polyorder` is fitted to $O_{i-1}$, the residual is $R_i=O_{i-1}-P_i$ and $\mathrm{DEV}_i=\sqrt{\sum(R_i-\bar R_i)^2/n}$. In the first iteration only, the points with $O_0>P_1+\mathrm{DEV}_1$ are removed from all following rounds of fitting (`mask_initial_peaks`; "peak removal is limited to the first iteration only"); $\mathrm{DEV}_i$ is then taken over the retained points (`deviation_points = "retained"`). Each iteration reconstructs $O_i=\min(O_{i-1},P_i+\mathrm{DEV}_i)$ and the loop stops when $|\mathrm{DEV}_i-\mathrm{DEV}_{i-1}|/\mathrm{DEV}_i<$ `tol`, 5 % in the paper (default 0.05), or after `max_iter` iterations. The output is $O_0$ minus the final polynomial evaluated on every position.

### Appropriate uses

Automatic subtraction of smooth fluorescence backgrounds under positive Raman-like bands, including noisy spectra.

### Limits and validation

Polynomial order controls bias and edge behaviour; broad or negative peaks violate the clipping model. A peak removal that leaves fewer than `polyorder` + 1 points is refused. pybaselines `imodpoly` cites Zhao et al. but departs from the paper without saying so (`parity/discrepancy_register.json`): its default `tol` is 1e-3 instead of 5 %, and with `mask_initial_peaks` it takes DEV over every point, the removed peak points included, while it fits only the retained points. To compare with it the native adapts to these choices through `deviation_points = "all"` and `tol = 1e-3`. On the campaign scenarios the paper default differs from the pybaselines default by up to 0.010 on spectra (pls-reflectance-wide-v1) and 0.11 to 0.55 on the non-spectral scenarios. Its `use_original` and `num_std` options are not offered: their defaults are the paper's rules. Methods releases before 1.7.0 applied no peak removal and stopped at 1e-3 (the ABI 1.0 `n4m_transform_imodpoly_create`).

### Implementation

`n4m.transform.baseline.IModPoly` and the generic role use `n4m_transform_imodpoly_create_v2` (ABI 2.29) with `mask_initial_peaks` and `deviation_points`; the peak removal, reconstruction and convergence rules are in `preprocessing/baselines/imodpoly.c`. Parity is measured only through the compatibility options. Primary reference: Python `pybaselines.Baseline.imodpoly` (pybaselines 1.2.1, D. Erb, established package; `num_std=1`) against `deviation_points = "all"`, `tol = 1e-3`, `mask_initial_peaks` true and false: order 2, 250 iterations on the three campaign scenarios, max abs difference 1.2e-14, inside the budget (atol 1e-12 + rtol 1e-10). R baseline has no IModPoly. The paper rule has no published implementation to compare with. Parity test: `benchmarks/cross_binding/tests/test_published_references_baselines.py::test_baselines_match_pybaselines_within_the_budget`.

The ABI-2 implementation is the `n4m_transform_imodpoly_*` lifecycle in libn4m.

### Sources and provenance

https://doi.org/10.1366/000370207782597003; https://doi.org/10.1366/000370203322554518; https://doi.org/10.1016/j.chemolab.2005.08.009; https://pypi.org/project/pybaselines/; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/baselines/imodpoly.c


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)