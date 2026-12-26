# `pp_modpoly` — Modified-polynomial baseline correction (ModPoly)

_Group_: **Baseline correction** · _C ABI_: `n4m_transform_modpoly_*`

## Description

Modified polynomial baseline correction.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `polyorder` | `int` | `2` | Polynomial degree used for the smooth background. Minimum `0`. |
| `max_iter` | `int` | `250` | Maximum number of clipping and refitting steps after the initial fit. Minimum `1`. |
| `tol` | `double` | `0.001` | Threshold for the selected spectrum-change or baseline-change stop, or the previous-spectrum paper rule. Original-spectrum paper stopping uses only the count and ignores this tolerance. Minimum `0.0`. |
| `reference_spectrum` | `enum` | `"original"` | Clip against the original intensities or the preceding clipped spectrum. Values are `original`, `previous`. |
| `stop_rule` | `enum` | `"paper"` | Compare peak counts in the original-spectrum paper profile, compare fitted baselines in the previous-spectrum paper profile, or use one of the explicit change rules. Values are `paper`, `spectrum_change`, `baseline_change`. |

## API and bindings

**C ABI (ABI 2):** [`n4m_transform_modpoly_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/baseline.h#L82) · [`n4m_transform_modpoly_create_v2`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/baseline.h#L95) · [`n4m_transform_modpoly_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/baseline.h#L100) · [`n4m_transform_modpoly_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/baseline.h#L101). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`ModPoly(*, polyorder=2, max_iter=250, tol=0.001, reference_spectrum='original', stop_rule='paper')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L5878).

```python
from n4m.roles import ModPoly

model = ModPoly()
model.fit(X_train)
transformed = model.transform(X_new)
```

Use one sample per row. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_modpoly(polyorder = 2L, max_iter = 250L, tol = 0.001, reference_spectrum = "original", stop_rule = "paper")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1563).

```r
library(n4m)
spec <- n4m_modpoly()
fit <- n4m_estimator_fit(spec, X_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'preprocessing.baselines.modpoly');
model = n4m.RolePipeline({step});
model.fit(X_train, []);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order.

**JavaScript / WASM (source-verified):** [`ModPoly.fit(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L6380).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.ModPoly();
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
let id = "preprocessing.baselines.modpoly";
let inputs = FitInputs::new(x);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. Keep the same column order for new samples in x_new.

## Explanations

### Bibliographic source

Lieber & Mahadevan-Jansen (2003), *Automated Method for Subtraction of Fluorescence from Biological Raman Spectra*, Applied Spectroscopy 57(11), 1363–1367, https://doi.org/10.1366/000370203322554518 (the default, `reference_spectrum = "original"`) and Gan, Ruan & Mo (2006), *Baseline correction by improved iterative polynomial fitting with automatic threshold*, Chemometrics and Intelligent Laboratory Systems 82(1–2), 59–65, https://doi.org/10.1016/j.chemolab.2005.08.009 (`reference_spectrum = "previous"`). The improved variant of Zhao, Lui, McLean & Zeng (2007), *Automated Autofluorescence Background Subtraction Algorithm for Biomedical Raman Spectroscopy*, Applied Spectroscopy 61(11), 1225–1232, https://doi.org/10.1366/000370207782597003 is IModPoly. The three records were checked against Crossref.

### Mathematical principle

A least-squares polynomial of order `polyorder` is fitted to the working spectrum, the working spectrum is clipped to the fit and fitted again. The defaults follow the papers. Lieber and Mahadevan-Jansen (`original`): fit points higher than the input spectrum are "reassigned to the original intensity", $s_k=\min(p_k,y_0)$, and $p_{k+1}$ is fitted to $s_k$; the paper stops "when there are no longer any data points in the fit curve that require reassignment" and adds that "the filtering process can also be halted if there is convergence in the number of data points affected by each iteration, as determined by a standard root test for convergence" (p. 1364). With `stop_rule = "paper"` the native stops when no fit point lies above $y_0$ or when the number $c_k$ of such points equals $c_{k-1}$. This is an interpretation: the root test applied to the integer sequence $d_k=|c_k-c_{k-1}|$ passes, $d_k^{1/k}<1$, only when $d_k=0$; `tol` is not used. Gan, Ruan and Mo (`previous`, Step 3 and Eq. 6): $b_k$ is fitted to $y_{k-1}$, $y_k=\min(y_{k-1},b_k)$, and the loop stops when $\lVert b_k-b_{k-1}\rVert/\lVert b_{k-1}\rVert<$ `tol` (0.001 in the paper) with $b_0=y_0$. Each loop is capped at `max_iter` clippings; the output is $y_0$ minus the last fit.

### Appropriate uses

Subtracting smooth fluorescence from spectra containing mostly positive, relatively narrow peaks.

### Limits and validation

Broad peaks can be clipped into the baseline and high polynomial orders are unstable at edges. Negative bands violate the one-sided clipping assumption. The reference packages cite these papers but implement other stop rules; to compare with them the native adapts to their choices through compatibility options. Divergences, none announced by the packages (`parity/discrepancy_register.json`): R `baseline::modpolyfit` cites Lieber and Mahadevan-Jansen and clips like them, but stops when $\sum_i|s_{k,i}-s_{k-1,i}|/|s_{k-1,i}|<$ `tol` or after `rep` iterations and returns the fit of the previous working spectrum (native `stop_rule = "spectrum_change"`); pybaselines `modpoly(use_original=True)`, attributed to Lieber and Mahadevan-Jansen, stops on the relative change of the baseline from the first fit (native `stop_rule = "baseline_change"`); the pybaselines default, attributed to Gan et al., starts its test at the second fit where Gan et al. test the first fit against $b_0=y_0$; and the pybaselines notes describe Gan et al. as a slight modification of Lieber and Mahadevan-Jansen, whereas Gan et al. do not cite that paper and clip against the previous iterate. On the campaign scenarios the paper default differs from `modpolyfit` by up to 0.023 on spectra (pls-reflectance-wide-v1) and by about 2 on the non-spectral scenarios; the Gan rule equals the pybaselines default there. Methods releases before 1.7.0 used the previous-spectrum clip with the pybaselines stop only (the ABI 1.0 `n4m_transform_modpoly_create`).

### Implementation

`n4m.transform.baseline.ModPoly` and the generic role use `n4m_transform_modpoly_create_v2` (ABI 2.29) with `reference_spectrum` and `stop_rule`; clipping and polynomial fitting (Householder QR on positions mapped to $[-1,1]$) are in `preprocessing/baselines/modpoly.c`. Parity is measured only through the compatibility options. Primary reference: R `baseline::baseline(method = 'modpolyfit')` (baseline 1.3-7, Liland & Mevik) against `reference_spectrum = "original"` with `stop_rule = "spectrum_change"`, `degree` = `polyorder` and `rep` = `max_iter`: three scenarios at order 2 (250 iterations), 4 and 5 (100 iterations) at tol 1e-3 and at a fixed 30 iterations, max abs difference 5.5e-13, inside the budget (atol 1e-12 + rtol 1e-10). Secondaries: pybaselines 1.2.1 `Baseline.modpoly` with `use_original=True` against `original` with `stop_rule = "baseline_change"` (equivalent, max 8.0e-13), and its default `use_original=False` against `previous` with `stop_rule = "baseline_change"` (equivalent for orders up to 5, max 7.9e-13; order 6 at tol 1e-6 reaches 1.9 times the budget through conditioning). The paper stop rules have no published implementation to compare with. Parity tests: `benchmarks/cross_binding/tests/test_published_references_baselines.py::test_modpoly_original_rule_matches_baseline_modpolyfit` and `::test_baselines_match_pybaselines_within_the_budget`.

The ABI-2 implementation is the `n4m_transform_modpoly_*` lifecycle in libn4m.

### Sources and provenance

https://doi.org/10.1366/000370203322554518; https://doi.org/10.1016/j.chemolab.2005.08.009; https://CRAN.R-project.org/package=baseline; https://pypi.org/project/pybaselines/; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/baselines/modpoly.c


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)