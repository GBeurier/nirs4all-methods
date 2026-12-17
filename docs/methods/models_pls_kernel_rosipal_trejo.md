# `kernel_pls_rosipal_trejo` — n4m.estimators.regression.kernel.kernel_pls_rosipal_trejo

_Namespace_: **`n4m.estimators.regression.kernel`** · _Fully-qualified_: `n4m.estimators.regression.kernel.kernel_pls_rosipal_trejo` · _Catalog id_: `models.pls.kernel_rosipal_trejo`

## API surface

**C ABI:** no standalone exported symbol is declared for this method.

**R** · [Usage example](https://methods.nirs4all.org/methods/models_pls_kernel_rosipal_trejo.html#panel-r) · [Binding source](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1303)

**MATLAB / Octave** · [Usage example](https://methods.nirs4all.org/methods/models_pls_kernel_rosipal_trejo.html#panel-matlab) · [Binding source](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m)

## Explanations

### Bibliographic source

Rosipal, R. and Trejo, L. J. (2001). Kernel Partial Least Squares Regression in Reproducing
Kernel Hilbert Space. Journal of Machine Learning Research 2, 97–123.
[Publication](https://www.jmlr.org/papers/v2/rosipal01a.html).

### Mathematical principle

Centre the training Gram matrix and targets. The default bilateral deflation updates both the Gram matrix and response residuals, with up to 500 score iterations per component. Response-only mode keeps the centred Gram matrix fixed, with up to 1,000 score iterations.

At each step let $t$ be the unit kernel score and $Q=I-tt^\top$. Bilateral deflation uses $K\leftarrow QKQ$ and $Y\leftarrow QY$. Response-only mode applies $Q$ to the response residual only. The prediction is the centred cross-Gram row times fitted dual coefficients plus the training response mean.

### Appropriate uses

Calibrate possibly nonlinear spectral responses using iterated latent scores in kernel space.

Use when a nonlinear relation is plausible and retaining calibration spectra is acceptable. The Gram matrix grows quadratically with the number of training spectra. Tune kernel parameters and latent rank inside the validation design.

### Limits and validation

Both package comparisons passed the strict budget on six held-out cells. The rchemo checks
used `tol=1e-13` and `maxit=500` and the maximum absolute difference was 1.44e-13. See the
<a href="../divergence-register.html#kernel-pls-bigplsr-response-deflation">deflation convention</a>.

### Implementation

Use the generic regressor through `KernelRosipalTrejo` in Python, `n4m_kernel_rosipal_trejo`
in R or the [public C estimator
API](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimator.h).

Use `deflation=bilateral` with uniform row weights in the primary R `rchemo::kplsr` 0.1-4
comparison. Use `deflation=response_only` to match secondary R bigPLSR 0.7.2
`pls_fit(algorithm='rkhs', backend='arma')` with the centred Gram held fixed.

### Sources and provenance

https://www.jmlr.org/papers/v2/rosipal01a.html; https://search.r-project.org/CRAN/refmans/rchemo/html/kplsr.html; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/kernel_pls.cpp

## Catalog note

>-


_See also_: [methods index](index.md).