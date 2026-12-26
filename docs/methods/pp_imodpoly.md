# `pp_imodpoly` — Improved modified-polynomial baseline correction (IModPoly)

_Group_: **Baseline correction** · _C ABI_: `n4m_transform_imodpoly_*`

## Description

Improved modified polynomial baseline correction (Zhao, Lui, McLean and Zeng 2007).

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `polyorder` | `int` | `2` | Highest degree of the polynomial used to describe the spectral background. Minimum `0`. |
| `max_iter` | `int` | `250` | Maximum iterations for iterative solvers. Minimum `1`. |
| `tol` | `double` | `0.05` | Relative residual-standard-deviation change used to stop fitting. Minimum `0.0`. |
| `mask_initial_peaks` | `bool` | `true` | Exclude channels above the initial fitted polynomial plus one residual standard deviation from later fits. |
| `deviation_points` | `enum` | `"retained"` | Channels used to estimate residual spread after the first fit. All-channel deviation still fits only the retained channels when masking is enabled. Values are `retained`, `all`. |

## API and bindings

**C ABI (ABI 2):** [`n4m_transform_imodpoly_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/baseline.h#L111) · [`n4m_transform_imodpoly_create_v2`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/baseline.h#L121) · [`n4m_transform_imodpoly_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/baseline.h#L126) · [`n4m_transform_imodpoly_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/baseline.h#L127). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`IModPoly(*, polyorder=2, max_iter=250, tol=0.05, mask_initial_peaks=True, deviation_points='retained')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L5844).

```python
from n4m.roles import IModPoly

model = IModPoly()
model.fit(X_train)
transformed = model.transform(X_new)
```

Use one sample per row. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_imodpoly(polyorder = 2L, max_iter = 250L, tol = 0.05, mask_initial_peaks = TRUE, deviation_points = "retained")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1557).

```r
library(n4m)
spec <- n4m_imodpoly()
fit <- n4m_estimator_fit(spec, X_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'preprocessing.baselines.imodpoly');
model = n4m.RolePipeline({step});
model.fit(X_train, []);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order.

**JavaScript / WASM (source-verified):** [`IModPoly.fit(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L6344).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.IModPoly();
let transformed;
try {
  model.fit(X_train);
  transformed = model.transform(X_new);
} finally {
  model.dispose();
}
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row. Keep the same columns for new samples in X_new.

**Rust (source-verified):** [`n4m::roles::Estimator::new`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{Estimator, FitInputs};

let ctx = Context::new()?;
let id = "preprocessing.baselines.imodpoly";
let inputs = FitInputs::new(x);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. Keep the same column order for new samples in x_new.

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