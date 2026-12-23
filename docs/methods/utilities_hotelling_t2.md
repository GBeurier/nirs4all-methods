# `hotelling_t2` — n4m.outlier_detection.hotelling_t2

_Namespace_: **`n4m.outlier_detection`** · _Fully-qualified_: `n4m.outlier_detection.hotelling_t2` · _Catalog id_: `utilities.hotelling_t2`

## API surface

**C ABI (ABI 2):** [`n4m_outlier_detection_hotelling_t2`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/outlier_detection.h#L136) · [`n4m_outlier_detection_hotelling_t2_resolved`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/outlier_detection.h#L144). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):** `from n4m.outlier_detection import hotelling_t2`

**Signature:** [`hotelling_t2(X, n_components: int = 5, alpha: float = 0.05)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/native.py#L10734)

**R** · [Usage example](https://methods.nirs4all.org/methods/utilities_hotelling_t2.html#panel-r) · [Binding source](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L2115)

**MATLAB / Octave** · [Usage example](https://methods.nirs4all.org/methods/utilities_hotelling_t2.html#panel-matlab) · [Binding source](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m)

### Parameters

| Name | Type | Default |
|---|---|---|
| `X` | `—` | `required` |
| `n_components` | `int` | `5` |
| `alpha` | `float` | `0.05` |

## Explanations

### Bibliographic source

Hotelling (1931), *The Generalization of Student's Ratio*, Annals of Mathematical Statistics 2, 360–378, https://doi.org/10.1214/aoms/1177732979.

### Mathematical principle

The input matrix is column-centered with a corrected two-pass mean (constant columns centre to exact zeros) and decomposed by compact SVD. Only resolved directions enter, $\sigma_j > 16\max(n,p)\,\varepsilon\,\sigma_1$; with $r\le k$ of them, $T_i^2=\sum_{j=1}^r t_{ij}^2/\lambda_j=(n-1)\sum_{j=1}^r u_{ij}^2$, evaluated in the second, scale-invariant form. The upper control limit is $r(n-1)(n+1)/[n(n-r)]\,F_{1-\alpha}(r,n-r)$, solved directly in the UCL $G$: with $\kappa=(n^2-1)/n$, $G/(\kappa+G)$ follows a Beta$(r/2,(n-r)/2)$ law whose small tail (upper for $\alpha\le 0.5$, lower otherwise) is evaluated in logarithms from $G/\kappa$ and inverted by bisection on the normal doubles; $r=0$ gives $T^2=0$ and UCL $0$.

### Appropriate uses

Flagging multivariate score-space extremes directly from a calibration matrix when no PLS model object is involved.

### Limits and validation

The implementation requires `rows >= cols`, $k< n$, finite dense F64 data, and treats the same input as both PCA fit and scored set. The limit applies to a new row, so fewer than $\alpha$ of the scored rows exceed it: 0.009 instead of 0.05 for 30 normal rows and three components. The finite-sample F limit assumes the classical approximately normal model. The measured relative error of the UCL is below $10^{-12}$ against mpmath references ($n$ up to $10^6$, $\alpha$ from $10^{-300}$ to $1-2^{-53}$), not a proven bound and not uniform in the rank: columns 1–127 of $H_{128}$ with $k=127$ and $\alpha=10^{-100}$ give $7.2\times10^{-12}$. A UCL that is not a finite normal double (only for extreme $\alpha$, e.g. $n=3$, $r=1$, $\alpha<7.4\times10^{-309}$) returns `N4M_ERR_NUMERICAL_FAILURE`.

### Implementation

`n4m.outlier_detection.hotelling_t2` wraps the stateless ABI-2 symbol `n4m_outlier_detection_hotelling_t2`; SVD, statistic, and UCL are in `cpp/src/core/utilities/hotelling_t2.c`.

### Sources and provenance

https://doi.org/10.1214/aoms/1177732979; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/utilities/hotelling_t2.c

## Qualification

Primary reference: specProc::q_residuals 0.9.0.
Fit centered unscaled PCA, pass newdata=X explicitly and use conf_level=1-alpha. This selects the new-observation F limit.

[Package source or manual](https://christiangoueguel.com/specProc/reference/q_residuals.html)

Per-row T² and the upper F control limit.

3 CLI fixtures passed (maximum absolute difference 1.599e-14, maximum relative difference 2.892e-14 for nonzero reference terms). Elementwise budget 1e-12 + 1e-10 × |reference|.
`benchmarks/cross_binding/tests/test_published_diagnostics.py:test_published_diagnostic`


_See also_: [methods index](index.md).