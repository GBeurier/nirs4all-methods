# `recursive_pls` — Recursive (moving-window) PLS

_Group_: **Core PLS** · _Registry tolerance_: `1e-08`
 · [Qualification](#qualification)

## Description

Recursive (moving-window) PLS

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `n_components` | `int` | `3` | registry benchmark cell value |
| `window_size` | `int` | `60` | registry benchmark cell value |

## Explanations

### Bibliographic source

Helland, K., Berntsen, H. E., Borgen, O. S. & Martens, H. (1992). *Recursive algorithm for partial least squares regression*. Chemometrics and Intelligent Laboratory Systems 14(1--3), 129--137. DOI [10.1016/0169-7439(92)80098-O](https://doi.org/10.1016/0169-7439(92)80098-O).

### Mathematical principle

Process-analytical instruments produce streams of spectra under drifting conditions (changing humidity, instrument warm-up, fouling). Recursive PLS maintains a fitted model that **adapts as new samples arrive** by re-fitting on a sliding window of the most recent $w$ samples.

At time step $t$, the model is fit on $\{(\mathbf{x}_{t-w+1}, y_{t-w+1}), \ldots, (\mathbf{x}_t, y_t)\}$ and applied to incoming $\mathbf{x}_{t+1}$. Computational cost is $O(wpk)$ per step. The window width $w$ controls a stability/adaptability trade-off: short windows track drift aggressively but are noisier; long windows are stable but lag.

More sophisticated recursive variants (Qin 1998) use exponential forgetting factors instead of a hard window. pls4all's variant uses the hard-window form for deterministic parity with R `pls` rolling refits.

### Appropriate uses

Updating a linear calibration as new observations arrive.

### Limits and validation

The chronological procedure refits SIMPLS on the preceding fixed-size window for each prediction. The estimator retains the fit from the final calibration window. For the R pls 2.8-5 batch SIMPLS secondary, use the full calibration size as `window_size` and disable `scale_x` and `scale_y`. The two held-out cells agree to 5.33e-13 absolute. Shorter windows use earlier observations differently and change predictions.

### Implementation

`n4m_estimators_recursive_pls_run` (returns predictions only — no global coefficient export, since the model changes per step). The Python sklearn wrapper is an in-sample-only estimator.

### Sources and provenance

Current implementation: [cpp/src/core/recursive_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/recursive_pls.cpp).

## Qualification

No published implementation verified. Searched scikit-learn PLSRegression, R pls::plsr and the literature on Qin’s recursive PLS. Batch calls compare the fit on a presliced final window without exercising the ordered update schedule.

- Secondary: pls::plsr(method='simpls', scale=FALSE) on the final window 2.8.5 (`equivalent-on-domain`). Partial output: the fit/predict estimator with scale_x=scale_y=false and one response. Predictions equal the stock fit on the last window_size calibration rows. The chronological per-row C procedure is outside.

The final window recovers a known affine calibration independently of the dropped prefix.
The complete analytic invariant of the fixture.

Compare to the stated analytic result within the tolerance asserted by the witness.
`bindings/python/tests/test_s17a_analytic_witnesses.py:test_recursive_pls_uses_only_the_final_window`


### API and bindings

**C ABI (ABI 2):** [`n4m_estimators_recursive_pls_run`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimators/regression.h#L51). Use the linked public header for the exact signature, configuration, and result handles.

**Python:** no current AST-verified public `n4m` re-export was found for this method. The linked C ABI above is the documented surface in this checkout.

**R (source-verified):** [`recursive_pls(formula, data, ncomp = 2L, window_size = 50L, na.action = stats::na.omit)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/sklearn_extra.R).

The source signature has additional required inputs, so no example call is fabricated.

**MATLAB / Octave (source-verified):** [`recursive_pls(X, Y, n_components, window_size)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/recursive_pls.m).

The source signature has additional required inputs, so no example call is fabricated.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- Qualification is declared in the method's qualification section.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)