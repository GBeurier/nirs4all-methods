# `missing_aware_nipals` — Missing-aware NIPALS

_Group_: **Missing data** · _Registry tolerance_: `1e-08`
 · _Parity reference_: **published reference, recorded draws** (mixOmics::pls(mode='regression', scale=FALSE))

## Description

Missing-aware NIPALS PLS (§13)

> **Registry note** — NIPALS that skips missing X cells (mixOmics pls, regression mode, unscaled); rows with a missing response are not used as targets. On complete inputs it is centred, unscaled PLS, so R pls::plsr is the reference here; the missing-value scenarios use mixOmics::pls 6.26.0.

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `n_components` | `int` | `2` | Number of latent components extracted (k). |
| `tol` | `double` | `1e-26` | Convergence tolerance for iterative solvers (NIPALS / power-iteration). |
| `max_iter` | `int` | `10000` | Maximum iterations for iterative solvers. |
| `on_exhaustion` | `enum` | `error` | Choices: error, keep_last |
| `missing_response` | `enum` | `drop_rows` | Choices: drop_rows, observed_entries |

### Presets

`preset="<id>"` applies the values below. Fixed values are the package's conventions; an explicit other value is refused. Defaults are package argument defaults that an explicit value overrides. An explicit value equal to the catalog default counts as unset under a preset; use `preset="none"` to run with explicit options only.

| Preset | Reference | Fixed | Defaults |
|---|---|---|---|
| `mixomics` | mixOmics pls NIPALS. Use max_iter = max.iter + 1 and missing_response=observed_entries for missing Y cells. | `on_exhaustion=keep_last` | `tol=1e-6`, `max_iter=101` |

## Explanations

### Bibliographic source

Rohart, F., Gautier, B., Singh, A. and Lê Cao, K.-A. (2017). mixOmics: An R package for
'omics feature selection and multiple data integration. PLOS Computational Biology 13(11),
e1005752. [DOI](https://doi.org/10.1371/journal.pcbi.1005752).

### Mathematical principle

Regression NIPALS uses observed predictor values for calibration means, iterative updates and
deflation. The default `drop_rows` policy drops rows with any missing response. The
`observed_entries` profile estimates each response mean, score and loading from the
available cells and uses zero for centred missing response entries in coefficient
reconstruction. Prediction replaces missing predictors with their calibration means.

With $O_i$ the observed channels of spectrum $i$, and loading weight $w_j$, the training score is $t_i=\sum_{j\in O_i}x_{ij}w_j/\sum_{j\in O_i}w_j^2$ for the current centred residual matrix when the denominator is positive. If no observed channel has nonzero weight, set $t_i=0$. For prediction, use calibration means for missing query predictors.

### Appropriate uses

Fit a latent calibration when some wavelength intensities are missing.

Use when predictor spectra contain scattered missing entries. With the default complete-response policy, at least two complete response
rows must remain. Choose the observed-entry policy to fit with partially or entirely missing
response rows when each response column has observations.

### Limits and validation

Sixteen stock held-out cases passed to 6.67e-15 absolute and 1.97e-13 relative. The
forced-exhaustion fixture passed to 4.45e-15 absolute. Fixtures with partially and entirely
missing response rows passed to 2.67e-15 absolute. All 16 tightened-control cells passed in
the matched replay. See the <a href="../divergence-register.html#models.specialized.missing_aware_nipals">mixOmics divergences</a>.

### Implementation

The generic MissingAwareNIPALS regressor exposes the observed-response and exhaustion
controls. Prediction uses the fitted coefficients and training means. [Native
implementation](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/extra_pls.cpp).

The primary is R `mixOmics::pls(mode='regression', scale=FALSE)` 6.26.0. Use `tol=1e-6`,
`max_iter=101` and `on_exhaustion=keep_last` for stock stopping. Set
`missing_response=observed_entries` to match its cellwise missing-Y handling. The tighter
replay uses `tol=1e-26` and `max_iter=10000` and can still require the mixOmics exhaustion
policy. Match the component count for both replays.

### Sources and provenance

Current implementation: [cpp/src/core/extra_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/extra_pls.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_estimators_missing_aware_nipals_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimators/regression.h#L374). Use the linked public header for the exact signature, configuration, and result handles.

**Python:** no current AST-verified public `n4m` re-export was found for this method. The linked C ABI above is the documented surface in this checkout.

**R (source-verified):** [`missing_aware_nipals(formula, data, ncomp = 2L, na.action = stats::na.pass)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/sklearn_extra.R).

The source signature has additional required inputs, so no example call is fabricated.

**MATLAB / Octave (source-verified):** [`missing_aware_nipals(X, Y, n_components)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/missing_aware_nipals.m).

The source signature has additional required inputs, so no example call is fabricated.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **Primary** — mixOmics::pls(mode='regression', scale=FALSE) (R, established-package): Use preset=mixomics for stock stopping. Tight replay used mixOmics 6.26.0 with tol=1e-26, max.iter=10000 and stock predict. Sixteen cases passed with one to three responses and components; native and package both reached the convergence cap on the second component of one stress design.. The native and published calls use the same calibration matrix.

- 📐 **`ref.r_pls`** (R · r) — `pls` 2.8.5 · strict (rmse_rel ≤ 1e-08) — NIPALS that skips missing X cells. The legacy drop_rows policy removes rows with incomplete responses. On complete inputs the fit is centred, unscaled PLS, so R pls::plsr is the reference here. The missing-value scenarios use mixOmics::pls 6.26.0 in unscaled regression mode.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)