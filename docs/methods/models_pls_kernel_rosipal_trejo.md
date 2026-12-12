# `kernel_pls_rosipal_trejo` — n4m.estimators.regression.kernel.kernel_pls_rosipal_trejo

_Namespace_: **`n4m.estimators.regression.kernel`** · _Fully-qualified_: `n4m.estimators.regression.kernel.kernel_pls_rosipal_trejo` · _Catalog id_: `models.pls.kernel_rosipal_trejo`

## API surface

**C ABI:** no standalone exported symbol is declared for this method.

**R:** no current source-verified entry point was found for this catalog method.

**MATLAB / Octave:** no current source-verified entry point was found for this catalog method.

## Explanations

### Bibliographic source

Roman Rosipal and Leonard J. Trejo (2001), *Kernel Partial Least Squares Regression in Reproducing Kernel Hilbert Space*, Journal of Machine Learning Research 2, 97–123. https://www.jmlr.org/papers/v2/rosipal01a.html.

### Mathematical principle

Center the training Gram matrix and targets. Extract a unit score t from the current kernel and the iterated response score, deflate the kernel on both sides by I − ttᵀ, and deflate the targets on the left. Predict with the training-centered cross-Gram matrix, the fitted dual coefficients and the training response mean.

### Appropriate uses

Nonlinear one- or multi-target calibration with linear, RBF or polynomial kernels.

### Limits and validation

Fit stores a dense Gram matrix and prediction needs the retained training rows. Rank exhaustion can reduce the effective component count. The profile uses equal observation weights and an explicit convergence failure after 500 updates.

### Implementation

The generic regressor `models.pls.kernel_rosipal_trejo` is exposed in Python as `KernelRosipalTrejo` and R as `n4m_kernel_rosipal_trejo`. Primary `rchemo::kplsr` 0.1.4 with uniform weights, tol=1e-13 and maxit=500 agreed on all six held-out cells within atol 1e-12 + rtol 1e-10 (largest absolute difference 1.44e-13). The dense bigPLSR 0.7.2 `rkhs` fit keeps the centered Gram fixed. Use `deflation='response_only'` for that implementation. It also passes all six held-out cells within the same budget.

### Sources and provenance

https://www.jmlr.org/papers/v2/rosipal01a.html; https://search.r-project.org/CRAN/refmans/rchemo/html/kplsr.html; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/kernel_pls.cpp

## Catalog note

Rosipal and Trejo (2001), JMLR 2, 97-123. Center the training Gram and responses, extract NIPALS scores, and deflate the Gram bilaterally after each component. Prediction uses the original training centering and dual coefficients. The fit can resolve fewer components when the centered rank is exhausted.


_See also_: [methods index](index.md).